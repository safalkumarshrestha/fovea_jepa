"""Extract and cache frozen-backbone tokens for every view used in the verification study.

Views (all fed to the backbone at 224x224 unless stated):
  g224  global view, image resized to 256x256 first          (original paper protocol)
  c224  central 0.72x crop taken from the 256x256 image      (original paper protocol)
  n224  central 0.72x crop taken from the NATIVE image       (a fovea with real extra detail)
  s224  salience-guided crop taken from the NATIVE image     (gaze from g224 patch tokens, no labels)
  g308  global view at 308x308 (304x304 for patch-16 models)  (single view, ~2x tokens: compute-matched to 2 views)
  *f    mirrored copy of a view, e.g. g224f (training-time augmentation only)

Each view is stored as float16 [N, 1 + 16, D] (CLS + 4x4 pooled patches), plus the CLS tokens of the
last four blocks when the backbone exposes them.
"""
import argparse, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

NORMS = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}
FOVEA = 0.72


def load_split(name, split, root):
    if name == "oxford_pets":
        return torchvision.datasets.OxfordIIITPet(root, split="trainval" if split == "train" else "test", download=True)
    if name == "cifar100":
        return torchvision.datasets.CIFAR100(root, train=split == "train", download=True)
    if name == "tiny_imagenet_200":
        from datasets import load_dataset
        hf = load_dataset("zh-plus/tiny-imagenet", split="train" if split == "train" else "valid")
        return [(hf, i) for i in range(len(hf))]
    if name == "flowers102":  # official train + val (2,040 images) for training, official test (6,149) for testing
        F102 = lambda s: torchvision.datasets.Flowers102(root, split=s, download=True)
        return torch.utils.data.ConcatDataset([F102("train"), F102("val")]) if split == "train" else F102("test")
    if name == "aircraft":
        return torchvision.datasets.FGVCAircraft(root, split="trainval" if split == "train" else "test", annotation_level="variant", download=True)
    if name in HF:
        from datasets import load_dataset
        repo, tr, te = HF[name]
        return HFImages(load_dataset(repo, split=tr if split == "train" else te))
    raise ValueError(name)


HF = {"cub200": ("bentrevett/caltech-ucsd-birds-200-2011", "train", "test"), "cars": ("tanganke/stanford_cars", "train", "test"), "food101": ("ethz/food101", "train", "validation")}


class HFImages(Dataset):
    def __init__(self, hf): self.hf = hf
    def __len__(self): return len(self.hf)
    def __getitem__(self, i): row = self.hf[i]; return row["image"], row["label"]


class Small(Dataset):
    """Low-resolution datasets (32/64px): return raw uint8 pixels and upsample on the GPU."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        if hasattr(item[0], "features"):
            row = item[0][item[1]]
            item = (row["image"], row["label"])
        return TF.pil_to_tensor(item[0].convert("RGB")), item[1]


class Views(Dataset):
    """Returns the 256x256 image plus a high-resolution square copy (native detail, at most 512px)."""

    def __init__(self, base, hi):
        self.base, self.hi = base, hi

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        img, y = item
        img = img.convert("RGB")
        lo = TF.to_tensor(TF.resize(img, [256, 256], antialias=True))
        hi = TF.to_tensor(TF.resize(img, [self.hi, self.hi], antialias=True)) if self.hi else lo
        return lo, hi, y


def load_backbone(name):
    if name.startswith("dinov2"):
        m = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
    else:
        import timm
        m = timm.create_model(name, pretrained=True, num_classes=0, dynamic_img_size=True)
    return m.eval().requires_grad_(False)


def encode(m, x):
    if hasattr(m, "get_intermediate_layers") and hasattr(m, "interpolate_pos_encoding"):  # DINOv2 hub model
        outs = m.get_intermediate_layers(x, n=4, return_class_token=True, norm=True)
        patches, cls = outs[-1]
        cls4 = torch.stack([o[1] for o in outs], 1)
    else:  # timm ViT: final-norm output of the last four blocks
        outs = m.forward_intermediates(x, indices=4, norm=True, return_prefix_tokens=True,
                                       output_fmt="NLC", intermediates_only=True)
        patches, cls = outs[-1][0], outs[-1][1][:, 0]
        cls4 = torch.stack([o[1][:, 0] for o in outs], 1)
    return cls, patches, cls4


def pool(cls, patches):
    B, N, D = patches.shape
    g = math.isqrt(N)
    p = F.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(B, D, g, g), 4).flatten(2).transpose(1, 2)
    return torch.cat([cls.unsqueeze(1), p], 1)


def salience_boxes(cls, patches, lo=0.50, hi=0.85):
    """Unsupervised gaze: weight patches by similarity to CLS, box = weighted mean +/- 2 std. Returns x0,y0,side in [0,1]."""
    B, N, _ = patches.shape
    g = math.isqrt(N)
    s = (F.normalize(patches, dim=-1) @ F.normalize(cls, dim=-1).unsqueeze(-1)).squeeze(-1)
    s = (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True).clamp_min(1e-6)
    w = s.clamp_min(0)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
    c = (torch.arange(g, device=s.device) + 0.5) / g
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    xx, yy = xx.flatten(), yy.flatten()
    mx, my = (w * xx).sum(1), (w * yy).sum(1)
    sx = (w * (xx - mx[:, None]) ** 2).sum(1).sqrt()
    sy = (w * (yy - my[:, None]) ** 2).sum(1).sqrt()
    side = (4 * torch.maximum(sx, sy)).clamp(lo, hi)
    return torch.minimum((mx - side / 2).clamp_min(0), 1 - side), torch.minimum((my - side / 2).clamp_min(0), 1 - side), side


def crop_resize(img, x0, y0, side, out):
    """Differentiable per-sample square crop using an affine grid."""
    B = img.shape[0]
    th = torch.zeros(B, 2, 3, device=img.device)
    th[:, 0, 0] = th[:, 1, 1] = side
    th[:, 0, 2] = 2 * x0 + side - 1
    th[:, 1, 2] = 2 * y0 + side - 1
    grid = F.affine_grid(th, (B, 3, out, out), align_corners=False)
    return F.grid_sample(img, grid, mode="bicubic", padding_mode="border", align_corners=False)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--norm", default="imagenet", choices=list(NORMS))
    ap.add_argument("--views", nargs="+", default=["g224", "c224", "n224", "s224", "g308"])
    ap.add_argument("--root", default="data"); ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="only time this many images, save nothing")
    a = ap.parse_args()
    dev = torch.device(a.device)
    mean, std = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in NORMS[a.norm])
    m = load_backbone(a.backbone).to(dev)
    small = a.dataset in ("cifar100", "tiny_imagenet_200")
    amp = torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda")
    hi = 512 if not small and any(v.rstrip("f") in ("n224", "s224", "g308") for v in a.views) else 0
    tag = f"{a.dataset}__{a.backbone}__{a.norm}"
    os.makedirs(a.out, exist_ok=True)
    for split in a.splits:
        base = load_split(a.dataset, split, a.root)
        ds = Small(base) if small else Views(base, hi)
        N = len(ds)
        dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=False)
        store, labels, t0, n = {}, np.zeros(N, np.int64), time.time(), 0
        for batch in dl:
            y, b = batch[-1], len(batch[-1])
            lo_img = batch[0].to(dev, non_blocking=True)
            if small:
                lo_img = F.interpolate(lo_img.float() / 255, size=256, mode="bilinear", align_corners=False)
                hi_img = lo_img
            else:
                hi_img = batch[1].to(dev, non_blocking=True)
            H = lo_img.shape[-1]
            mg = int(H * (1 - FOVEA) / 2)
            full = lambda v: torch.full((b,), v, device=dev)
            g_cls = g_pat = None
            for name in a.views:
                v = name.rstrip("f")
                if v == "g224":
                    x = F.interpolate(lo_img, size=224, mode="bicubic", align_corners=False)
                elif v == "c224":
                    x = F.interpolate(lo_img[:, :, mg:H - mg, mg:H - mg], size=224, mode="bicubic", align_corners=False)
                elif v == "n224":
                    x = crop_resize(hi_img, full((1 - FOVEA) / 2), full((1 - FOVEA) / 2), full(FOVEA), 224)
                elif v == "s224":
                    x = crop_resize(hi_img, *salience_boxes(g_cls, g_pat), 224)
                elif v == "g308":
                    x = F.interpolate(hi_img, size=308 if a.backbone.startswith("dinov2") else 304, mode="bicubic", align_corners=False, antialias=True)
                if name != v: x = x.flip(-1)
                with amp:
                    cls, pat, cls4 = encode(m, (x - mean) / std)
                cls, pat = cls.float(), pat.float()
                if n == 0 and split == "train" and dev.type == "cuda":  # half precision must match full precision
                    ref = encode(m, (x - mean) / std)[0]
                    print(f"{tag} {name}: min cosine(fp16, fp32) = {F.cosine_similarity(cls, ref).min().item():.6f}", flush=True)
                if name == "g224":  # must come first: s224 uses it to choose the gaze
                    g_cls, g_pat = cls, pat
                for key, val in ((name, pool(cls, pat)), (f"{name}_cls4", cls4)):
                    if val is None:
                        continue
                    if key not in store:
                        path = os.path.join(a.out, f"{tag}__{split}__{key}.npy.part")
                        store[key] = (np.zeros((N, *val.shape[1:]), np.float16) if a.limit else
                                      np.lib.format.open_memmap(path, "w+", np.float16, (N, *val.shape[1:])))
                    store[key][n:n + b] = val.half().cpu().numpy()
            labels[n:n + b] = y.numpy()
            n += b
            if a.limit and n >= a.limit:
                break
            if (n // b) % 50 == 0:
                print(f"{tag} {split} {n}/{N} {n / (time.time() - t0):.1f} img/s", flush=True)
        rate = n / (time.time() - t0)
        if a.limit:
            print(f"TIMING {tag} views={a.views}: {rate:.1f} img/s ({rate * len(a.views):.1f} view passes/s)")
            return
        for k, arr in store.items():
            arr.flush()
            path = os.path.join(a.out, f"{tag}__{split}__{k}.npy")
            os.replace(path + ".part", path)
        np.save(os.path.join(a.out, f"{tag}__{split}__labels.npy"), labels)
        print(f"SAVED {tag} {split} N={N} views={list(store)} {rate:.1f} img/s", flush=True)


if __name__ == "__main__":
    main()
