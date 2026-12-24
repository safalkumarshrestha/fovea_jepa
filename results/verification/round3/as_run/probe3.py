"""Pooled features for the converged logistic probes (logistic_probe.py), from the same images, views and backbone as final3.py."""
import argparse, os, sys, time
import numpy as np, torch
sys.path[:0] = ["data/logs", "benchmarks/verification"]
import attend as A, extract_features as E, final3 as X
ap = argparse.ArgumentParser(); ap.add_argument("sets", nargs="+"); ap.add_argument("--backbone", default="dinov2"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default="data/std3"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tok = X.Tokens(a.backbone); n, norm = X.BB[a.backbone][:2]
for ds in a.sets:
    for sp in ("train", "test"):
        tag = f"{a.out}/{ds}__{n}__{norm}__{sp}__"; t0 = time.time()
        if os.path.exists(tag + "labels.npy"): continue
        d = X.Pack(ds, sp, tok.hi); S = {}; i = 0
        def put(g, x):  # straight to disk, so that little is held in main memory
            x = x.half().cpu().numpy()
            if g not in S: S[g] = np.lib.format.open_memmap(tag + g + ".npy", "w+", np.float16, (len(d), *x.shape[1:]))
            S[g][i:i + len(x)] = x
        for *v, y in X.loader(d, [np.arange(i, min(i + 128, len(d))) for i in range(0, len(d), 128)], a.workers):
            for f in ("", "f") if sp == "train" else ("",):
                t = tok(v, torch.ones(len(y), dtype=torch.bool, device="cuda") if f else None).float()
                for k, g in enumerate(("g224", "c224", "g308")): c = t[:, A.VC[k]]; put(g + f, E.pool(c[:, 3], t[:, A.VP[k]])); put(g + f + "_cls4", c)
            i += len(y)
        assert i == len(d); [v.flush() for v in S.values()]
        np.save(tag + "labels.npy", d.y); print(ds, a.backbone, sp, len(d), f"{time.time() - t0:.0f}s", flush=True)
