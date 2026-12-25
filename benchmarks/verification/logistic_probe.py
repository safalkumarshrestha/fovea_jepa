"""Converged linear probes: L2-regularised logistic regression (L-BFGS, to convergence) on the cached frozen features, as DINOv2 and CLIP report them.
C is chosen on the same stratified 10% validation split as every other method, then refitted on the full training set. One test evaluation.
Example: python benchmarks/verification/logistic_probe.py cub200 cars --features data/standard --out results/verification/cropping/probes"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("sets", nargs="+", help="dataset names; add _clip for the CLIP features"); ap.add_argument("--out", default="logistic_probe"); ap.add_argument("--features", default="data/features"); ap.add_argument("--only", nargs="*"); ap.add_argument("--plain", default="-", help="probes whose name starts with this are trained without the mirrored copies (memory)"); a = ap.parse_args(); dev = "cuda"
try: open("/proc/self/oom_score_adj", "w").write("1000")
except OSError: pass
DINO, CLIP = "dinov2_vits14__imagenet", "vit_base_patch16_clip_224.openai__clip"; CS = [10 ** e for e in np.linspace(-2, 5, 15)]
def feats(tag, split, views, kind):
    out = []
    for v in views:
        t = torch.from_numpy(np.load(f"{tag}{split}__{v}.npy")).to(dev).float(); b = [t[:, 0]]
        if kind != "cls": b.append(t[:, 1:].mean(1))
        if kind == "multi": c = torch.from_numpy(np.load(f"{tag}{split}__{v}_cls4.npy")).to(dev).float(); b += [c[:, i] for i in range(3)]
        out += [F.normalize(x, dim=-1) for x in b]
    return torch.cat(out, -1)
def solve(X, y, K, C, W=None, iters=400):
    W = torch.zeros(X.shape[1] + 1, K, device=dev) if W is None else W.clone(); W.requires_grad_(); lam = 1 / (C * len(X))
    o = torch.optim.LBFGS([W], lr=1, max_iter=iters, max_eval=int(iters * 1.5), tolerance_grad=1e-7, tolerance_change=1e-10, history_size=10, line_search_fn="strong_wolfe")
    def f(): o.zero_grad(); l = F.cross_entropy(X @ W[:-1] + W[-1], y) + 0.5 * lam * W[:-1].pow(2).sum(); l.backward(); return l
    o.step(f); return W.detach()
pred = lambda X, W: (X @ W[:-1] + W[-1]).argmax(-1)
for s in a.sets:
    ds, clip = s.replace("_clip", ""), s.endswith("_clip"); tag = f"{a.features}/{ds}__{CLIP if clip else DINO}__"; lab = lambda q: torch.from_numpy(np.load(tag + q + "__labels.npy")).to(dev)
    y, yt = lab("train"), lab("test"); K = int(y.max()) + 1; g = torch.Generator().manual_seed(0); val = torch.zeros(len(y), dtype=torch.bool)
    for c in range(K): i = (y.cpu() == c).nonzero().flatten(); val[i[torch.randperm(len(i), generator=g)[:max(1, len(i) // 10)]]] = True
    val = val.to(dev); R, cor = {}, {}; G3 = ["g224", "c224", "g308"]; mirrored = os.path.exists(f"{tag}train__g224f.npy")
    for name, views, kind, fl in (("1-view CLS", ["g224"], "cls", False), ("1-view CLS, mirrored", ["g224"], "cls", True), ("308px CLS+patch", ["g308"], "clsp", True), ("308px multi-layer", ["g308"], "multi", True), ("3-view CLS+patch", G3, "clsp", True), ("3-view multi-layer", G3, "multi", True)):
        if (name == "1-view CLS, mirrored" and not mirrored) or (a.only and name not in a.only): continue
        t0 = time.time(); fl = fl and mirrored and not name.startswith(a.plain); X = feats(tag, "train", views, kind); Xf = feats(tag, "train", [v + "f" for v in views], kind) if fl else None
        cat = lambda m: (torch.cat([X[m], Xf[m]]), torch.cat([y[m], y[m]])) if fl else (X[m], y[m])
        A, b = cat(~val); W, best, acc = None, (-1,), []
        for C in CS:
            W = solve(A, b, K, C, W); v = (pred(X[val], W) == y[val]).float().mean().item() * 100; acc.append(round(v, 2))
            if v > best[0]: best = (v, C)
        del A; A, b = cat(torch.ones_like(val)); W = None
        for C in [c for c in CS if c <= best[1]][-4:]: W = solve(A, b, K, C, W)
        del A, X, Xf; torch.cuda.empty_cache(); ok = pred(feats(tag, "test", views, kind), W) == yt; pc = np.mean([ok[yt == c].float().mean().item() for c in range(K)]) * 100
        R[name] = {"val": round(best[0], 2), "C": best[1], "edge": best[1] in (CS[0], CS[-1]), "test": round(ok.float().mean().item() * 100, 2), "per_class": round(pc, 2), "params": W.numel(), "val_curve": acc}; cor[name] = ok.cpu().numpy().astype(np.uint8)
        print(f"{s:12s} {name:22s} val {best[0]:.2f} C {best[1]:.3g}{' EDGE' if R[name]['edge'] else ''} test {R[name]['test']:.2f} per-class {pc:.2f} params {W.numel()} {time.time() - t0:.0f}s", flush=True)
        json.dump(R, open(f"{a.out}_{s}.json", "w"), indent=1); np.savez_compressed(f"{a.out}_{s}.npz", **cor)
