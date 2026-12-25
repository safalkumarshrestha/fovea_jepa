"""The planned comparisons of round 3 (results/verification/round3/PLAN.md): 3 tests on each of 7 pairs, Holm-corrected over all 21, plus the secondary comparisons.
Reads final_<set>_<backbone>.npz, probe_<set>.npz and imagenet.npz; writes analysis.json and prints a table. Missing pairs are listed and leave the corrected p-values open."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paper_assets import boot, holm

NEW, OLD, ORIGINAL = "new m32 last", "FoveaCascade-S", "CFC 2-view"  # everything else is a rival
PAIRS = ["dtd_dinov2", "resisc45_dinov2", "sun397_dinov2", "imagenet_dinov2", "dtd_clip", "resisc45_clip", "sun397_clip"]
USED = ["cub200_dinov2", "cars_dinov2", "aircraft_dinov2", "oxford_pets_dinov2"]
LATE = ("attn late ensemble m32", "attn late ensemble m64")
PROBES = ["logistic " + n for n in ("1-view CLS", "1-view CLS, mirrored", "308px CLS+patch", "308px multi-layer", "3-view CLS+patch", "3-view multi-layer")]  # planned on every pair except ImageNet and the four datasets used before

def at_budget(ok, H, cost, b, steps=40):
    """Answers with one shared entropy threshold per seed, moved until the average cost is just not above b. Uses the entropies of the test images, not their labels."""
    out, real = [], []
    for k in range(len(ok)):
        def run(t):
            a, c = ok[k][:, -1], np.full(ok.shape[1], cost[-1], float)
            for s in reversed(range(len(cost) - 1)): e = H[k][:, s] <= t; a, c = np.where(e, ok[k][:, s], a), np.where(e, cost[s], c)
            return a, c.mean()
        lo, hi = -1.0, float(H[k].max()) + 1  # lo: everything uses all views, hi: everything stops after the first
        for _ in range(steps):
            m = (lo + hi) / 2; lo, hi = (lo, m) if run(m)[1] <= b else (m, hi)
        a, c = run(hi); assert c <= b + 1e-9; out.append(a); real.append(c)
    return np.stack(out), float(np.mean(real))

def load(d, pair):
    """{method: (correct [seed, image, stage], entropy or None, cost after every stage, parameters)}"""
    ds, bb = pair.rsplit("_", 1); M = {}; hi = 1.858 if bb == "dinov2" else 1.848
    if ds == "imagenet": J, z, key = json.load(open(f"{d}/imagenet.json")), np.load(f"{d}/imagenet.npz"), "imagenet | "
    else: J, z, key = json.load(open(f"{d}/final_{pair}.json")), np.load(f"{d}/final_{pair}.npz"), ""
    for n, r in J.items(): M[n] = (z[key + n].astype(float), z[f"{key}{n} | H"].astype(float), r["cost"], r["params"])
    p = f"{d}/probe_{ds}{'_clip' if bb == 'clip' else ''}"
    if os.path.exists(p + ".npz"):
        J, z = json.load(open(p + ".json")), np.load(p + ".npz")
        for n, r in J.items(): c = 1.0 if n.startswith("1-view") else hi if n.startswith("308px") else 2 + hi; M["logistic " + n] = (np.asarray(z[n], float).reshape(1, -1, 1), None, [c], r["params"])
    return M, hi

def compare(M, hi):
    acc = {n: m[0][:, :, -1].mean() * 100 for n, m in M.items()}; last = lambda n: M[n][0][:, :, -1]; rivals = [n for n in M if n not in (NEW, OLD, ORIGINAL) and not n.startswith("grid ") and n != "late x3"]; assert len({m[0].shape[1] for m in M.values()}) == 1
    best = max(rivals, key=acc.get); one = max((n for n in rivals if len(M[n][2]) == 1 and M[n][2][0] <= hi + 1e-9), key=acc.get); cheap, c = at_budget(*M[NEW][:3], hi); t = lambda a, b: dict(zip(("diff", "lo", "hi", "p"), map(float, boot(a, b))))
    P = {"vs previous design, all views": t(last(NEW), last(OLD)), "vs strongest rival, all views": t(last(NEW), last(best)) | {"rival": best}, "vs best one-view rival, at its cost": t(cheap, last(one)) | {"rival": one, "cost": c, "accuracy": cheap.mean() * 100}}; S = {"vs original head": t(last(NEW), last(ORIGINAL))}
    for l in LATE: a, cl = at_budget(*M[l][:3], hi); S[f"vs {l}, both at cost {hi}"] = t(cheap, a) | {"cost": cl, "accuracy": a.mean() * 100}; S[f"vs {l}, all views"] = t(last(NEW), last(l))
    return {"images": int(M[NEW][0].shape[1]), "accuracy": {n: [round(acc[n], 2), round(float(m[0][:, :, -1].mean(1).std(ddof=1)) * 100, 2) if len(m[0]) > 1 else None, m[2][-1], int(m[3])] for n, m in sorted(M.items(), key=lambda q: -acc[q[0]])}, "primary": P, "secondary": S}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/verification/round3"); ap.add_argument("--out"); a = ap.parse_args(); R, missing = {}, []
    for k in PAIRS + USED:
        if os.path.exists(f"{a.dir}/" + ("imagenet.npz" if k.startswith("imagenet") else f"final_{k}.npz")): R[k] = compare(*load(a.dir, k))
        else: missing.append(k); continue
        if k in PAIRS and not k.startswith("imagenet"): missing += [f"{k}: {n}" for n in PROBES if n not in R[k]["accuracy"]]  # a missing rival could be the strongest one
    T = [(k, n) for k in PAIRS if k in R for n in R[k]["primary"]]; full = not [k for k in missing if k.split(":")[0] in PAIRS]
    for (k, n), h in zip(T, holm([R[k]["primary"][n]["p"] for k, n in T])): R[k]["primary"][n]["holm" if full else "holm so far"] = float(h)
    json.dump({"complete": full, "missing": missing, "pairs": R}, open(a.out or f"{a.dir}/analysis.json", "w"), indent=1)
    for k, r in R.items():
        print(f"\n{k} ({r['images']} images)" + ("  [secondary evidence]" if k in USED else "")); [print(f"  {n:36s} {v[0]:.2f} {'' if v[1] is None else f'+/- {v[1]:.2f}':10s} cost {v[2]:.2f}  {v[3] / 1e3:.0f}K") for n, v in r["accuracy"].items()]
        for n, v in list(r["primary"].items()) + list(r["secondary"].items()): h = v.get("holm", v.get("holm so far")); print(f"    {n:58s} {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] p={v['p']:.4f}" + (f" corrected {h:.4f}" if h is not None else "") + (f"  ({v['rival']})" if "rival" in v else ""))
    print("\nmissing:", missing or "nothing")

if __name__ == "__main__": main()
