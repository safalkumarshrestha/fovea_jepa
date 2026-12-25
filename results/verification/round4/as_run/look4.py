"""Rounds 4 and 4b: all heads in one table, and paired differences, on the held-out TRAINING images. look4.py [split seed]"""
import glob, json, os, sys
import numpy as np
seed = sys.argv[1] if len(sys.argv) > 1 else "200"; R, K = {}, {}
for p in sorted(glob.glob(f"data/logs/r4/design_*_dinov2_{seed}.json") + glob.glob(f"data/logs/r4/part*_dinov2_{seed}.json")):
    ds = os.path.basename(p).split("_", 1)[1].split("_dinov2")[0]; R.setdefault(ds, {}).update(json.load(open(p))); z = np.load(p[:-4] + "npz"); K.setdefault(ds, {}).update({k: z[k] for k in z.files})
allh = sorted({n for d in R.values() for n in d}); mean = lambda n, f: np.mean([f(R[d][n]) for d in R if n in R[d]]); full = [n for n in allh if all(n in R[d] for d in R)]; base = "attn"
print("head".ljust(20), *[d[:9].rjust(9) for d in R], "   mean  all views  view 1  params(K)")
for n in sorted(allh, key=lambda n: (n not in full, -mean(n, lambda q: q["rule"]))): print(n.ljust(20), *[f"{R[d][n]['rule']:9.2f}" if n in R[d] else " " * 9 for d in R], (f"{mean(n, lambda q: q['rule']):7.2f}{mean(n, lambda q: q['full']):9.2f}{mean(n, lambda q: q['stages'][0]):10.2f}{mean(n, lambda q: q['params']) / 1e3:9.0f}" if n in full else "      (not finished)"))
def pair(a, b, k):
    o = [(d, K[d][a][:, k].astype(float) - K[d][b][:, k]) for d in R if a in K[d] and b in K[d]]
    if o: m = [x.mean() * 100 for _, x in o]; e = [x.std() / len(x) ** .5 * 100 for _, x in o]; print(f"{a} - {b}, {k + 1} view(s):".ljust(48), " ".join(f"{d[:5]} {q:+.2f}({s:.2f})" for (d, _), q, s in zip(o, m, e)), f" mean {np.mean(m):+.2f} se {np.sqrt(np.sum(np.square(e))) / len(e):.2f}")
print("\npaired differences in accuracy (standard error)")
for a, b in (("grid light", "rival late m64"), ("grid light equal", "rival late m64"), ("late x3", "rival late m64"), ("grid light", "late x3"), ("grid light", "grid light equal"), ("grid light", "current"), ("grid full", "current"), ("grid full equal", "current"), ("grid heads", "current"), ("grid full", "rival late m64"), ("grid full equal", "rival late m64"), ("grid full equal", "late x3"), ("grid full equal", "grid full"),
             ("shared + verify", "current"), ("private + verify", "private"), ("separate + verify", "separate"), ("private + own", "private"), ("private + mix", "private"), ("separate", "current"), ("private", "current"), ("current", "rival late m64")):
    for k in (0, 2): pair(a, b, k)
W = {}
for p in sorted(glob.glob(f"data/logs/r4/wide*_dinov2_{seed}.json")): W.setdefault(os.path.basename(p).split("_", 1)[1].split("_dinov2")[0], {}).update(json.load(open(p)))
if W:  # settings are ordered: learning rate, then weight decay 0.3, 1, 3
    print("\nround 4c, best accuracy with all views for weight decay 0.3 | 1 | 3")
    for n in sorted({n for d in W.values() for n in d}): b = {d: [max(W[d][n]["all"][k::3]) for k in range(3)] for d in W if n in W[d]}; print(n.ljust(18), " ".join(f"{d}: " + " | ".join(f"{q:.2f}" for q in v) for d, v in b.items()), f"  mean gain of the best above 0.3: {np.mean([max(v[1:]) - v[0] for v in b.values()]):+.2f}")
