"""Re-run the paper's protocol exactly, then add the controls the paper is missing.

Paper protocol: 10 epochs, batch 128, AdamW lr 2.5e-3 wd 3e-2, label smoothing 0.05, cosine warmup, seeds 42/100/2026.
Controls answer: does the gain come from the second (foveal) view, or from the better head and losses?
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from fovea_jepa import CompactFoveationCortex, RMSNorm

CLASSES = {"oxford_pets": 37, "cifar100": 100, "tiny_imagenet_200": 200, "flowers102": 102, "aircraft": 100}


def lr_at(step, total, base, warm=0.10):  # schedule from the Colab notebook that produced the paper's numbers
    w = max(1, int(total * warm))
    if step <= w:
        return base * step / w
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - w) / max(1, total - w))))


def summ(v):  # CLS + mean patch
    return torch.cat([v[:, 0], v[:, 1:].mean(1)], -1)


ce = lambda o, y: F.cross_entropy(o, y, label_smoothing=0.05)


class Base(nn.Module):
    clip = 1.0
    def loss(self, v, y): return ce(self(v), y)


class LP1(Base):
    clip = 0.0  # the paper trains this baseline without gradient clipping
    def __init__(s, D, C): super().__init__(); s.f = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * D, C))
    def forward(s, v): return s.f(summ(v[:, 0]))


class Concat2(Base):
    def __init__(s, D, C): super().__init__(); s.f = nn.Sequential(nn.Dropout(0.2), nn.Linear(4 * D, C))
    def forward(s, v): return s.f(torch.cat([summ(v[:, 0]), summ(v[:, 1])], -1))


class Avg2(Base):
    def __init__(s, D, C): super().__init__(); s.f = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * D, C))
    def forward(s, v): return s.f(0.5 * (summ(v[:, 0]) + summ(v[:, 1])))


class LateEnsemble2(Base):
    """Two independent linear probes, probabilities averaged."""
    def __init__(s, D, C): super().__init__(); s.a, s.b = (nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * D, C)) for _ in range(2))
    def loss(s, v, y): return ce(s.a(summ(v[:, 0])), y) + ce(s.b(summ(v[:, 1])), y)
    def forward(s, v): return (s.a(summ(v[:, 0])).softmax(-1) + s.b(summ(v[:, 1])).softmax(-1)).clamp_min(1e-9).log()


class Adapter1(Base):
    def __init__(s, D, C, r=16):
        super().__init__(); d = 2 * D
        s.drop, s.norm = nn.Dropout(0.2), RMSNorm(d)
        s.down, s.up, s.fc = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False), nn.Linear(d, C)
        nn.init.zeros_(s.up.weight)
    def forward(s, v):
        g = s.drop(summ(v[:, 0]))
        return s.fc(g + s.up(F.gelu(s.down(s.norm(g)))))


class Cortex2(Base):
    def __init__(s, D, C): super().__init__(); s.m = CompactFoveationCortex(in_dim=D, attn_dim=16, res_dim=16, num_classes=C)
    def loss(s, v, y):
        o, l0, l1 = s.m(v, return_aux=True)
        return ce(o, y) + 0.2 * (0.6 * ce(l0, y) + 0.4 * ce(l1, y)) + 0.1 * s.m.cross_glimpse_kd_loss(o, l0, l1, temp=2.0)
    def forward(s, v): return s.m(v)


class Cortex1(Cortex2):
    """CONTROL: the paper's head, trained and tested on the global view only."""
    def loss(s, v, y): return ce(s.m(v[:, :1]), y)
    def forward(s, v): return s.m(v[:, :1])


class CortexDup(Cortex2):
    """CONTROL: the paper's full 2-view model and losses, but the 'fovea' is a copy of the global view."""
    def loss(s, v, y): return super().loss(v[:, [0, 0]], y)
    def forward(s, v): return s.m(v[:, [0, 0]])


PAPER = {"1v_lp": LP1, "2v_concat": Concat2, "adapter_1v": Adapter1, "ours_full": Cortex2}
CONTROLS = {"2v_avg": Avg2, "2v_late_ensemble": LateEnsemble2, "ctrl_ourhead_1view": Cortex1, "ctrl_ourhead_dupview": CortexDup}


def train(cls, X, y, C, seed, lr=2.5e-3, wd=3e-2, epochs=10, bs=128):
    torch.manual_seed(seed); np.random.seed(seed)
    m = cls(X.shape[-1], C).to(X.device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    bpe = max(1, len(y) // bs)
    step = 0
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(y), device=y.device)
        for b in range(bpe):
            step += 1
            for g in opt.param_groups: g["lr"] = lr_at(step, epochs * bpe, lr)
            i = perm[b * bs:(b + 1) * bs]
            opt.zero_grad(set_to_none=True)
            m.loss(X[i].float(), y[i]).backward()
            if m.clip: nn.utils.clip_grad_norm_(m.parameters(), m.clip)
            opt.step()
    return m.eval()


@torch.no_grad()
def predict(f, X, bs=2000):
    return torch.cat([f(X[i:i + bs].float()) for i in range(0, len(X), bs)])


def boot(a, b, B=10000, seed=12345):
    """Image-clustered paired bootstrap. Two-sided p cannot be resolved below 2/B."""
    d = (a - b).mean(0); rng = np.random.default_rng(seed); N = len(d)
    s = np.concatenate([d[rng.integers(0, N, size=(500, N))].mean(1) for _ in range(B // 500)]) * 100
    p = min(1.0, 2 * min((s <= 0).mean(), (s >= 0).mean()))
    return {"diff": round(float(d.mean() * 100), 2), "ci95": [round(float(np.percentile(s, q)), 2) for q in (2.5, 97.5)],
            "p": f"<{2 / B:g}" if p == 0 else round(float(p), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--norm", default="imagenet"); ap.add_argument("--views", nargs=2, default=["g224", "c224"])
    ap.add_argument("--features", default="data/features"); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2026])
    ap.add_argument("--theta", type=float, default=0.85); ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    tag, C = f"{a.dataset}__{a.backbone}__{a.norm}", CLASSES[a.dataset]
    L = lambda sp, k: torch.from_numpy(np.load(os.path.join(a.features, f"{tag}__{sp}__{k}.npy")))
    Xtr, Xte = (torch.stack([L(sp, v) for v in a.views], 1) for sp in ("train", "test"))
    ytr, yte = L("train", "labels"), L("test", "labels")
    Xtr, Xte, ytr, yte = (t.to(a.device) for t in (Xtr, Xte, ytr, yte))
    corr, params, skip = {}, {}, []
    for name, cls in {**PAPER, **CONTROLS}.items():
        t0 = time.time()
        for s in a.seeds:
            m = train(cls, Xtr, ytr, C, s)
            params[name] = sum(p.numel() for p in m.parameters())
            o = predict(m, Xte)
            corr.setdefault(name, []).append((o.argmax(-1) == yte).cpu().numpy().astype(float))
            if name == "ours_full":
                l0 = predict(lambda v: m.m(v, return_aux=True)[1], Xte)
                o1 = predict(lambda v: m.m(v[:, :1]), Xte)
                p = l0.softmax(-1); H = -(p * p.clamp_min(1e-8).log()).sum(-1)
                use = H > a.theta; skip.append(100 * (~use).float().mean().item())
                corr.setdefault("ours_cond", []).append((torch.where(use[:, None], o, o1).argmax(-1) == yte).cpu().numpy().astype(float))
                corr.setdefault("ours_exit_always", []).append((o1.argmax(-1) == yte).cpu().numpy().astype(float))
        acc = np.array(corr[name]).mean(1) * 100
        print(f"{tag} {name:22s} {acc.mean():.2f} +/- {acc.std(ddof=1):.2f}  ({time.time() - t0:.0f}s)", flush=True)
    A = {k: np.array(v) for k, v in corr.items()}
    res = {"dataset": a.dataset, "backbone": a.backbone, "norm": a.norm, "views": a.views, "seeds": a.seeds, "N_test": len(yte),
           "acc": {k: [round(float(v.mean() * 100), 2), round(float((v.mean(1) * 100).std(ddof=1)), 2)] for k, v in A.items()},
           "params": params, "cond_skipped_pct": round(float(np.mean(skip)), 1),
           "ours_full_vs": {k: boot(A["ours_full"], v) for k, v in A.items() if k != "ours_full"}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out.replace(".json", ".npz"), **{k: v.astype(np.uint8) for k, v in A.items()})
    json.dump(res, open(a.out, "w"), indent=2); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
