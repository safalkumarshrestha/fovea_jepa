"""Paired differences between round 4 heads on the held-out TRAINING images, per dataset and pooled."""
import glob, json, sys
import numpy as np
sys.path[:0] = ["benchmarks/verification"]
from improve import at, policy
import torch
seed = sys.argv[1] if len(sys.argv) > 1 else "200"; R = {}; K = {}
for p in sorted(glob.glob(f"data/logs/r4/design_*_dinov2_{seed}.json")): ds = p.split("design_")[1].split("_dinov2")[0]; R[ds] = json.load(open(p)); K[ds] = np.load(p[:-4] + "npz")
names = sorted(next(iter(R.values())), key=lambda n: -np.mean([R[d][n]["rule"] for d in R]))
print("head".ljust(20), *[d[:9].rjust(9) for d in R], "   mean   full  stage1 params(K)")
for n in names: print(n.ljust(20), *[f"{R[d][n]['rule']:9.2f}" for d in R], f"{np.mean([R[d][n]['rule'] for d in R]):7.2f}{np.mean([R[d][n]['full'] for d in R]):7.2f}{np.mean([R[d][n]['stages'][0] for d in R]):7.2f}{np.mean([R[d][n]['params'] for d in R])/1e3:8.0f}")
def pair(a, b, k=2):
    o = []
    for d in R: x = K[d][a][:, k].astype(float) - K[d][b][:, k]; o.append((x.mean() * 100, x.std() / len(x) ** .5 * 100))
    m = np.mean([q[0] for q in o]); s = np.sqrt(sum(q[1] ** 2 for q in o)) / len(o); print(f"{a} - {b}, view {k+1}: ", " ".join(f"{q[0]:+.2f}({q[1]:.2f})" for q in o), f" mean {m:+.2f} se {s:.2f}")
for a, b in (("shared + verify", "current"), ("private + verify", "private"), ("separate + verify", "separate"), ("private + own", "private"), ("private + mix", "private"), ("separate", "current"), ("private", "current"), ("current", "rival late m64")):
    for k in (0, 2): pair(a, b, k)
