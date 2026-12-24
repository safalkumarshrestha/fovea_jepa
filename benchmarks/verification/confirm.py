"""Round-2 confirmation (see results/verification/round2/PLAN.md). Every method: mirrored training images, the same tuning grid on the same 10%
validation split, 5 seeds on the full training set, one test evaluation. Exit thresholds come from 5-fold out-of-fold predictions on the training set."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, vmap
from fair_compare import CLASSES, LRS, SEEDS, WDS, LateEnsemble, PaperCortex, Probe, SharedEvidence, Transformer2, fit, load, logits, standardise
from improve import HI, Flip, Staged, candidates

CLASSES.update(cub200=200, cars=196, food101=101)
G3, G2 = ["g224", "c224", "g308"], ["g224", "c224"]


class FlipF(Flip):
    def forward(s, x): return s.m(x[:, :s.V])


class OriginalExit(PaperCortex):
    """The original head with the exit of the released code: entropy from the auxiliary logits, answer from the one-view forward pass."""
    def stages(s, x):
        o, l0, _ = s.parts(x); return torch.stack([s.h(s.res(s.g(x[:, 0]))), o], 1), torch.stack([l0, o], 1)


@torch.no_grad()
def staged(base, P, X, y, bs=1000):
    """Correctness and entropy after every stage, each [K, N, S]."""
    own = isinstance(base.m, OriginalExit)
    class W(nn.Module):
        def __init__(s): super().__init__(); s.m = base
        def forward(s, x): o, q = s.m.stages(x); p = (q if own else o).log_softmax(-1); return o.argmax(-1), -(p.exp() * p).sum(-1)
    w = W(); f = vmap(lambda p, x: functional_call(w, {f"m.{k}": v for k, v in p.items()}, (x,)), in_dims=(0, None)); out = [f(P, X[i:i + bs].float()) for i in range(0, len(X), bs)]
    return torch.cat([o[0] for o in out], 1) == y.view(1, -1, 1), torch.cat([o[1] for o in out], 1)


def methods(design):
    new = candidates()[design][0]  # already wrapped with Flip when its name says so
    def locked(D, C):
        m = new(D, C); return FlipF(m.m if isinstance(m, Flip) else m, 3)
    w = lambda mk, V: (lambda D, C: FlipF(mk(D, C), V))
    return {  # name: (constructor, views, exits used)
        "LP 1-view": (w(lambda D, C: Probe(D, C, 1), 1), ["g224"], None),
        "Late ensemble 2-view, multi-layer": (w(lambda D, C: LateEnsemble(D, C, 2, "multi"), 2), G2, None),
        "Late ensemble 3-view, multi-layer": (w(lambda D, C: LateEnsemble(D, C, 3, "multi"), 3), G3, None),
        "Our head, 308px 1-view": (w(lambda D, C: SharedEvidence(D, C, 1, feat="multi", sal=True, r=64), 1), ["g308"], None),
        "CFC 2-view": (w(lambda D, C: OriginalExit(D, C, 2), 2), G2, [0, 1]),
        "FoveaCascade round 1": (w(lambda D, C: Staged(D, C), 3), G3, [0, 2]),
        "FoveaCascade round 2": (locked, G3, [0, 1, 2]),
        "Transformer 2-view": (w(lambda D, C: Transformer2(D, C, 2, tokens=20), 2), G2, None),
        "Transformer 3-view": (w(lambda D, C: Transformer2(D, C, 3, tokens=20), 3), G3, None)}


def choose(ok, H, cost, use, tol=0.1):
    """Cheapest shared entropy threshold whose out-of-fold accuracy is within `tol` points of never exiting."""
    hs = H[:, use[:-1]].flatten().sort().values; th = hs[torch.linspace(0, len(hs) - 1, 1001, device=hs.device).long()]; full = ok[:, use[-1]].float().mean().item() * 100; best = -1.0
    for t in th.tolist():
        if apply(ok, H, cost, use, t)[0].float().mean().item() * 100 >= full - tol: best = t
    return best


def apply(ok, H, cost, use, t):
    a, c = ok[..., use[-1]], torch.full(ok.shape[:-1], float(cost[use[-1]]), device=ok.device)
    for k in reversed(use[:-1]): e = H[..., k] <= t; a = torch.where(e, ok[..., k], a); c = torch.where(e, torch.full_like(c, float(cost[k])), c)
    return a, c


def main():
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--backbone", default="dinov2_vits14"); ap.add_argument("--norm", default="imagenet"); ap.add_argument("--features", default="data/features")
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--design", required=True); ap.add_argument("--only", nargs="*"); ap.add_argument("--chunk", type=int, default=5); ap.add_argument("--no_test", action="store_true", help="smoke test: evaluate on the validation split instead of the test split"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda"); C = CLASSES[a.dataset]; tag = f"{a.features}/{a.dataset}__{a.backbone}__{a.norm}__"; lab = lambda s: torch.from_numpy(np.load(tag + s + "__labels.npy")).to(dev)
    y = lab("train"); n = len(y); g = torch.Generator().manual_seed(0); val = torch.zeros(n, dtype=torch.bool); fold = torch.empty(n, dtype=torch.long)
    for c in range(C):
        i = (y.cpu() == c).nonzero().flatten(); i = i[torch.randperm(len(i), generator=g)]; val[i[:max(1, len(i) // 10)]] = True; fold[i] = torch.arange(len(i)) % 5
    iv, it, al, fold = val.nonzero().flatten().to(dev), (~val).nonzero().flatten().to(dev), torch.arange(n, device=dev), fold.to(dev)
    npz = a.out.replace(".json", ".npz"); res, cor = (json.load(open(a.out)), dict(np.load(npz))) if os.path.exists(a.out) and os.path.exists(npz) else ({"args": vars(a)}, {})
    bad = [k for k in ("dataset", "backbone", "norm", "epochs", "design", "chunk", "no_test") if res["args"].get(k) != getattr(a, k)]
    if bad: raise SystemExit(f"{a.out} was made with other settings: {bad}")
    for name, (mk0, views, use) in methods(a.design).items():
        if name in res or (a.only and name not in a.only): continue
        t0 = time.time(); V, best = len(views), None; ck, eb = (a.chunk, 200) if "Transformer" in name else (0, 1000); cost = [1, 2, 2 + HI[a.backbone]]
        def data(idx, mode):
            X = load(a, "train", views + [v + "f" for v in views], dev); f = standardise(X[:, :V], idx, mode); f(X[:, :V]); f(X[:, V:]); return X, f
        for mode in ("none", "centre", "zscore"):
            X, _ = data(it, mode); D = X.shape[-1]; mk = lambda: mk0(D, C); hps = [(lr, wd, 0) for lr in LRS for wd in WDS]
            base, P = fit(mk, X, y, hps, a.epochs, pools=it.expand(len(hps), -1), chunk=ck); acc = (logits(base, P, X[:, :V][iv], eb).argmax(-1) == y[iv]).float().mean(1); j = int(acc.argmax())
            if best is None or acc[j].item() > best[0]: best = (acc[j].item(), mode, *hps[j][:2])
            del X, P; torch.cuda.empty_cache()
        X, f = data(al, best[1]); theta = None
        if use:  # out-of-fold threshold at the selected setting
            m = min(int((fold != k).sum()) for k in range(5)); G = torch.Generator(dev).manual_seed(3); pools = torch.stack([t[torch.randperm(len(t), device=dev, generator=G)[:m]] for k in range(5) for t in [(fold != k).nonzero().flatten()]])
            base, P = fit(mk, X, y, [(best[2], best[3], 0)] * 5, a.epochs, pools=pools); q = [staged(base, {z: v[k:k + 1] for z, v in P.items()}, X[:, :V][fold == k], y[fold == k]) for k in range(5)]
            ok, H = torch.cat([z[0][0] for z in q]), torch.cat([z[1][0] for z in q]); theta = choose(ok, H, cost, use); oof = apply(ok, H, cost, use, theta); del P
        base, P = fit(mk, X, y, [(best[2], best[3], s) for s in SEEDS], a.epochs, chunk=ck)
        if a.no_test: Z, yt = X[:, :V][iv], y[iv]
        del X; torch.cuda.empty_cache()
        if not a.no_test: Z, yt = f(load(a, "test", views, dev)), lab("test")
        c = logits(base, P, Z, eb).argmax(-1) == yt; cor[name] = c.cpu().numpy().astype(np.uint8); s = c.float().mean(1) * 100
        r = {"views": views, "val": round(best[0] * 100, 2), "norm": best[1], "lr": best[2], "wd": best[3], "params": sum(p.numel() for p in mk().parameters()), "test": [round(s.mean().item(), 2), round(s.std().item(), 2)]}
        if use:
            ok, H = staged(base, P, Z, yt); e, cs = apply(ok, H, cost, use, theta); cor[name + " | exit"] = e.cpu().numpy().astype(np.uint8); cor[name + " | exit cost"] = cs.cpu().numpy().astype(np.float32)
            cor[name + " | stage ok"], cor[name + " | stage H"] = ok.cpu().numpy().astype(np.uint8), H.cpu().numpy().astype(np.float32)
            r["exit"] = {"theta": round(theta, 4), "oof_acc": round(oof[0].float().mean().item() * 100, 2), "oof_cost": round(oof[1].mean().item(), 3), "test": [round((e.float().mean(1) * 100).mean().item(), 2), round((e.float().mean(1) * 100).std().item(), 2)], "cost": round(cs.mean().item(), 3)}
            assert torch.equal(ok[..., -1], c)  # the last stage is the full model
        res[name] = r; del Z, P; torch.cuda.empty_cache(); print(f"{a.dataset} {a.norm} {name:34s} {r} {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(npz, **cor); json.dump(res, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
