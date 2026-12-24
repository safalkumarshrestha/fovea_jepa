"""Second design round. Cross-validation on TRAINING data only: accuracy at several average compute budgets, not only at full cost.
Never opens a test split."""
import argparse, json, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap
import numpy as np
from fair_compare import CLASSES, PaperCortex, SharedEvidence, ce, fit, load, standardise

HI = {"dinov2_vits14": 1.858, "vit_base_patch16_clip_224.openai": 1.848}
BUDGETS = (1.25, 1.5, 1.86, 2.5)


class Staged(SharedEvidence):
    """FoveaCascade whose prediction can be read after every view. `prefix` also trains the intermediate fusions;
    `lg` starts the intermediate-layer features at a reduced, learned scale."""
    def __init__(s, D, C, V=3, r=64, kd=0.1, feat="multi", prefix=False, lg=None, drop=0.2):
        super().__init__(D, C, V, feat=feat, sal=True, r=r, kd=kd, drop=drop); s.prefix = prefix
        s.lg = nn.Parameter(torch.full((3, 1), float(lg))) if lg is not None else None
        s.pt = nn.Parameter(torch.ones(V)) if prefix else None
    def u(s, v):
        return super().u(v if s.lg is None else torch.cat([v[:, :17], v[:, 17:] * s.lg], 1))
    def stages(s, x):
        ls = torch.stack([s.h(s.u(x[:, i])) for i in range(s.V)], 1); out = [ls[:, 0]]
        for k in range(2, s.V + 1):
            t = s.temp if s.pt is None or k == s.V else s.pt[k - 1]; out.append(t * (s.bias[:k].softmax(0).view(1, -1, 1) * ls[:, :k]).sum(1))
        return torch.stack(out, 1), ls
    def loss(s, x, y):
        if not s.prefix: return super().loss(x, y)
        st, ls = s.stages(x); o = st[:, -1]; L = ce(o, y) + 0.5 * sum(ce(ls[:, i], y) for i in range(s.V)) / s.V
        t = (o.detach() / 2).softmax(-1); kl = lambda l: F.kl_div((l / 2).log_softmax(-1), t, reduction="sum") * 4 / len(y)
        mid = [st[:, k] for k in range(1, s.V - 1)]
        return L + s.kd * sum(kl(ls[:, i]) for i in range(s.V)) / s.V + sum(0.5 * ce(m, y) + s.kd * kl(m) for m in mid)


class Cortex(PaperCortex):
    def stages(s, x):
        o, l0, _ = s.parts(x); return torch.stack([l0, o], 1), None


class Flip(nn.Module):
    """Training only: each image is replaced by its mirrored copy (all views together) with probability 1/2."""
    def __init__(s, m, V): super().__init__(); s.m, s.V = m, V
    def loss(s, x, y):
        k = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
        return s.m.loss(torch.where(k, x[:, s.V:2 * s.V], x[:, :s.V]), y)
    def stages(s, x): return s.m.stages(x[:, :s.V])


def candidates():
    S = lambda **k: (lambda D, C: Staged(D, C, **k)); P = lambda D, C: Cortex(D, C, 2); g3, g2 = ["g224", "c224", "g308"], ["g224", "c224"]
    fl = lambda mk, V: (lambda D, C: Flip(mk(D, C), V)); f = lambda g: g + [v + "f" for v in g]
    return {"cfc": (P, g2), "cfc+flip": (fl(P, 2), f(g2)), "cur": (S(), g3), "cur+flip": (fl(S(), 3), f(g3)), "prefix": (S(prefix=True), g3), "prefix+flip": (fl(S(prefix=True), 3), f(g3)),
            "prefix+lg.5": (S(prefix=True, lg=0.5), g3), "prefix+lg.2": (S(prefix=True, lg=0.2), g3), "prefix+last": (S(prefix=True, feat="summ"), g3), "prefix+flip+lg.5": (fl(S(prefix=True, lg=0.5), 3), f(g3)),
            "prefix+flip+lg.2": (fl(S(prefix=True, lg=0.2), 3), f(g3)), "prefix+flip+last": (fl(S(prefix=True, feat="summ"), 3), f(g3)), "prefix+flip+kd.3": (fl(S(prefix=True, kd=0.3), 3), f(g3)),
            "prefix+flip+r128": (fl(S(prefix=True, r=128), 3), f(g3)), "prefix+flip+d.4": (fl(S(prefix=True, drop=0.4), 3), f(g3))}


@torch.no_grad()
def staged(base, P, X, y, bs=1000):
    """Correctness and entropy after every stage, each [K, N, S]."""
    class W(nn.Module):
        def __init__(s): super().__init__(); s.m = base
        def forward(s, x): o = s.m.stages(x)[0]; p = o.log_softmax(-1); return o.argmax(-1), -(p.exp() * p).sum(-1)
    w = W(); f = vmap(lambda p, x: functional_call(w, {f"m.{k}": v for k, v in p.items()}, (x,)), in_dims=(0, None))
    out = [f(P, X[i:i + bs].float()) for i in range(0, len(X), bs)]
    return torch.cat([o[0] for o in out], 1) == y.view(1, -1, 1), torch.cat([o[1] for o in out], 1)


def policy(ok, H, cost, use, q=201):
    """Sweep one entropy threshold shared by the exits in `use` (last entry = always stop). Returns average cost and accuracy arrays."""
    hs = H[:, use[:-1]].flatten().sort().values; th = torch.cat([hs[:1] - 1, hs[torch.linspace(0, len(hs) - 1, q, device=hs.device).long()]]); cs, ac = [], []
    for t in th:
        c = torch.full((len(ok),), float(cost[use[-1]]), device=ok.device); a = ok[:, use[-1]].float()
        for k in reversed(use[:-1]): e = H[:, k] <= t; c = torch.where(e, torch.full_like(c, float(cost[k])), c); a = torch.where(e, ok[:, k].float(), a)
        cs.append(c.mean().item()); ac.append(a.mean().item() * 100)
    return np.array(cs), np.array(ac)


def at(cs, ac, b):
    o = np.argsort(cs); return float(np.interp(b, cs[o], ac[o]))


def main():
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--backbone", default="dinov2_vits14"); ap.add_argument("--norm", default="imagenet"); ap.add_argument("--features", default="data/features")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--only", nargs="*"); ap.add_argument("--split_seed", type=int, default=1); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda"); C = CLASSES[a.dataset]; y = torch.from_numpy(np.load(f"{a.features}/{a.dataset}__{a.backbone}__{a.norm}__train__labels.npy")).to(dev)
    n, K = len(y), 5; use = K if n < 20000 else 1; g = torch.Generator().manual_seed(a.split_seed); fold = torch.empty(n, dtype=torch.long)
    for c in range(C): i = (y.cpu() == c).nonzero().flatten(); fold[i[torch.randperm(len(i), generator=g)]] = torch.arange(len(i)) % K
    fold = fold.to(dev); lrs = (5e-4, 1e-3, 2.5e-3, 5e-3); m = min(int((fold != k).sum()) for k in range(use)); G = torch.Generator(dev).manual_seed(2)
    pools = torch.stack([t[torch.randperm(len(t), device=dev, generator=G)[:m]] for k in range(use) for t in [(fold != k).nonzero().flatten()] for _ in lrs]); hps = [(lr, 0.03, 0) for _ in range(use) for lr in lrs]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, (mk, views) in candidates().items():
        if name in res or (a.only and name not in a.only): continue
        t0 = time.time(); best = None; V = 2 if name.startswith("cfc") else 3; cost = [1, 2, 2 + HI[a.backbone]][:V]
        for mode in ("none", "centre", "zscore"):
            X = load(a, "train", views, dev); D = X.shape[-1]; f = standardise(X[:, :V], torch.arange(n, device=dev), mode); f(X[:, :V])
            if len(views) > V: f(X[:, V:])
            base, P = fit(lambda: mk(D, C), X, y, hps, a.epochs, pools=pools); ok, H = [], []
            for k in range(use):
                iv = (fold == k).nonzero().flatten(); q = staged(base, {z: v[k * len(lrs):(k + 1) * len(lrs)] for z, v in P.items()}, X[:, :V][iv], y[iv]); ok.append(q[0]); H.append(q[1])
            ok, H = torch.cat(ok, 1), torch.cat(H, 1); full = ok[:, :, -1].float().mean(1); j = int(full.argmax()); del X, P
            if best is None or full[j] > best[0]: best = (full[j].item(), mode, lrs[j], ok[j], H[j])
        r = {"full": round(best[0] * 100, 2), "first": round(best[3][:, 0].float().mean().item() * 100, 2), "mode": best[1], "lr": best[2]}
        for tag, u in ((("2stage", [0, V - 1]), ("3stage", [0, 1, 2])) if V == 3 else (("2stage", [0, 1]),)):
            cs, ac = policy(best[3], best[4], cost, u); r[tag] = [round(at(cs, ac, b), 2) for b in BUDGETS if b <= cost[-1]]
        res[name] = r; json.dump(res, open(a.out, "w"), indent=1); torch.cuda.empty_cache(); print(f"{a.dataset} {a.norm:8s} {name:18s} {r}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
