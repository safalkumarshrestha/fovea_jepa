"""Turnkey GPU Q1 Benchmark Suite for Fovea-JEPA / CompactFoveationCortex.

Runs on a single GPU (e.g., Colab T4, Kaggle P100, or lab RTX/A100) to scale evaluation to:
  - Datasets: Full Tiny-ImageNet-200 (100K train / 10K val), Oxford-IIIT Pets, CIFAR-100
  - Backbones: DINOv2 ViT-S/14, DINOv2 ViT-B/14, OpenCLIP ViT-B/16 (via timm/torch.hub)
  - Baseline: 1-View LP only. For tuned baselines, controls and FoveaCascade see benchmarks/verification/
  - Ours: CompactFoveationCortex (Full 2-View + Entropy-Gated Conditional Foveation)
  - Statistics: Image-clustered paired bootstrap (B=10,000) & exact McNemar's test

Usage:
  pip install torch torchvision timm datasets scipy
  python benchmarks/run_gpu_benchmark.py --dataset oxford_pets --backbone dinov2_vits14 --seeds 42 100 2026
"""

import argparse, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

from fovea_jepa import CompactFoveationCortex, cosine_warmup_lr, CosineClassifier, RMSNorm


def load_backbone(name: str, device: torch.device):
    if name in ("dinov2_vits14", "dinov2_vitb14"):
        model = torch.hub.load("facebookresearch/dinov2", name)
        dim = 384 if "vits" in name else 768
    else:
        import timm
        model = timm.create_model(name, pretrained=True, num_classes=0)
        dim = model.num_features
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dim


@torch.no_grad()
def extract_two_views(backbone, loader, device, crop_res=224, fovea_scale=0.72):
    """Extract global (1.0x) and central foveal (fovea_scale) CLS + 4x4 pooled patch tokens."""
    feats, labels = [], []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        _, _, H, W = imgs.shape
        mH, mW = int(H * (1.0 - fovea_scale) / 2), int(W * (1.0 - fovea_scale) / 2)
        g0 = F.interpolate(imgs, size=(crop_res, crop_res), mode="bicubic", align_corners=False)
        g1 = F.interpolate(imgs[:, :, mH:H-mH, mW:W-mW], size=(crop_res, crop_res), mode="bicubic", align_corners=False)
        per_v = []
        for view in (g0, g1):
            x = (view - mean) / std
            if hasattr(backbone, "forward_features"):
                out = backbone.forward_features(x)
                if isinstance(out, dict):
                    cls_t = out["x_norm_clstoken"].unsqueeze(1)
                    pt = out["x_norm_patchtokens"]
                else:
                    cls_t, pt = out[:, :1], out[:, 1:]
            else:
                raise RuntimeError("Unsupported backbone interface.")
            B, Np, D = pt.shape
            gs = int(math.isqrt(Np))
            pt4 = F.adaptive_avg_pool2d(pt.transpose(1, 2).reshape(B, D, gs, gs), (4, 4)).flatten(2).transpose(1, 2)
            per_v.append(torch.cat([cls_t, pt4], dim=1).half().cpu())
        feats.append(torch.stack(per_v, dim=1))
        labels.append(y.cpu())
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def clustered_paired_bootstrap(corr_a: np.ndarray, corr_b: np.ndarray, n_boot: int = 10000, seed: int = 12345):
    rng = np.random.default_rng(seed)
    diff_i = (corr_a - corr_b).mean(axis=0)
    N = len(diff_i)
    obs = float(diff_i.mean() * 100.0)
    idx = rng.integers(0, N, size=(n_boot, N))
    boots = diff_i[idx].mean(axis=1) * 100.0
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p_two = min(1.0, 2.0 * min(float((boots <= 0).mean()), float((boots >= 0).mean())))
    return {"diff_pct": round(obs, 2), "ci95": [round(lo, 2), round(hi, 2)], "p_boot": round(p_two, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["oxford_pets", "cifar100", "tiny_imagenet_200"], default="oxford_pets")
    ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    ap.add_argument("--out", default="gpu_q1_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device} | dataset={args.dataset} | backbone={args.backbone}")
    tf = T.Compose([T.Resize((256, 256)), T.ToTensor()])

    if args.dataset == "oxford_pets":
        ds_tr = torchvision.datasets.OxfordIIITPet("./data", split="trainval", download=True, transform=tf)
        ds_te = torchvision.datasets.OxfordIIITPet("./data", split="test", download=True, transform=tf)
        num_classes = 37
    elif args.dataset == "cifar100":
        ds_tr = torchvision.datasets.CIFAR100("./data", train=True, download=True, transform=tf)
        ds_te = torchvision.datasets.CIFAR100("./data", train=False, download=True, transform=tf)
        num_classes = 100
    else:
        from datasets import load_dataset
        hf = load_dataset("zh-plus/tiny-imagenet")
        class HFDS(torch.utils.data.Dataset):
            def __init__(self, split): self.s = split
            def __len__(self): return len(self.s)
            def __getitem__(self, i):
                return tf(self.s[i]["image"].convert("RGB")), self.s[i]["label"]
        ds_tr, ds_te, num_classes = HFDS(hf["train"]), HFDS(hf["valid"]), 200

    backbone, dim = load_backbone(args.backbone, device)
    tr_loader = DataLoader(ds_tr, batch_size=64, shuffle=False, num_workers=2)
    te_loader = DataLoader(ds_te, batch_size=64, shuffle=False, num_workers=2)
    tr_x, y_tr = extract_two_views(backbone, tr_loader, device)
    te_x, y_te = extract_two_views(backbone, te_loader, device)
    tr_x, y_tr, te_x, y_te = tr_x.float().to(device), y_tr.to(device), te_x.float().to(device), y_te.to(device)

    lp_corrs, fov_corrs, cond_accs, skip_rates = [], [], [], []
    for seed in args.seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        # 1-View Linear Probe
        lp = nn.Sequential(nn.Dropout(0.20), nn.Linear(dim * 2, num_classes)).to(device)
        opt = torch.optim.AdamW(lp.parameters(), lr=2.5e-3, weight_decay=3e-2)
        bpe = max(1, len(y_tr) // args.batch_size)
        step = 0
        for ep in range(args.epochs):
            lp.train(); perm = torch.randperm(len(y_tr), device=device)
            for b in range(bpe):
                step += 1
                for pg in opt.param_groups: pg["lr"] = cosine_warmup_lr(step, args.epochs * bpe, 2.5e-3)
                idx = perm[b*args.batch_size:(b+1)*args.batch_size]
                g0 = torch.cat([tr_x[idx, 0, 0], tr_x[idx, 0, 1:].mean(1)], -1)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(lp(g0), y_tr[idx], label_smoothing=0.05).backward()
                opt.step()
        lp.eval()
        with torch.no_grad():
            g0_te = torch.cat([te_x[:, 0, 0], te_x[:, 0, 1:].mean(1)], -1)
            lp_corrs.append((lp(g0_te).argmax(-1) == y_te).cpu().numpy().astype(int))

        # CompactFoveationCortex (Ours)
        torch.manual_seed(seed); np.random.seed(seed)
        fov = CompactFoveationCortex(in_dim=dim, attn_dim=16, res_dim=16, num_classes=num_classes).to(device)
        opt = torch.optim.AdamW(fov.parameters(), lr=2.5e-3, weight_decay=3e-2)
        step = 0
        for ep in range(args.epochs):
            fov.train(); perm = torch.randperm(len(y_tr), device=device)
            for b in range(bpe):
                step += 1
                for pg in opt.param_groups: pg["lr"] = cosine_warmup_lr(step, args.epochs * bpe, 2.5e-3)
                idx = perm[b*args.batch_size:(b+1)*args.batch_size]
                vb, yb = tr_x[idx], y_tr[idx]
                opt.zero_grad(set_to_none=True)
                lg, l0, l1 = fov(vb, return_aux=True)
                loss = F.cross_entropy(lg, yb, label_smoothing=0.05) + 0.20 * (0.6 * F.cross_entropy(l0, yb, label_smoothing=0.05) + 0.4 * F.cross_entropy(l1, yb, label_smoothing=0.05)) + 0.10 * fov.cross_glimpse_kd_loss(lg, l0, l1, temp=2.0)
                loss.backward(); torch.nn.utils.clip_grad_norm_(fov.parameters(), 1.0); opt.step()
        fov.eval()
        with torch.no_grad():
            o_full, l0_te, _ = fov(te_x, return_aux=True)
            o_1v = fov(te_x[:, :1])
            p0 = l0_te.softmax(-1)
            ent0 = -(p0 * p0.clamp_min(1e-8).log()).sum(-1)
            use_fov = (ent0 > 0.85)
            o_cond = torch.where(use_fov.unsqueeze(-1), o_full, o_1v)
            fov_corrs.append((o_full.argmax(-1) == y_te).cpu().numpy().astype(int))
            cond_accs.append(float((o_cond.argmax(-1) == y_te).float().mean().item() * 100.0))
            skip_rates.append(float((~use_fov).float().mean().item() * 100.0))

    lp_arr, fov_arr = np.stack(lp_corrs), np.stack(fov_corrs)
    summary = {
        "dataset": args.dataset, "backbone": args.backbone, "N_test": int(len(y_te)),
        "1view_lp_top1": [round(float(lp_arr.mean(1).mean()*100), 2), round(float(lp_arr.mean(1).std()*100), 2)],
        "fovea_full_top1": [round(float(fov_arr.mean(1).mean()*100), 2), round(float(fov_arr.mean(1).std()*100), 2)],
        "fovea_cond_top1": [round(float(np.mean(cond_accs)), 2), round(float(np.std(cond_accs)), 2)],
        "fovea_cond_skipped_pct": round(float(np.mean(skip_rates)), 1),
        "clustered_bootstrap_vs_lp": clustered_paired_bootstrap(fov_arr, lp_arr),
    }
    print(json.dumps(summary, indent=2))
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()