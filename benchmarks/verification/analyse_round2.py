"""Round-2 analysis. Primary comparisons follow results/verification/round2/PLAN.md. Written before any confirmation result existed; corrected afterwards
(see "Corrections" in PLAN.md): intervals include the variation between training seeds, and three methods use the reruns in round2/corrected/.
The output of the original, planned analysis is kept in round2/analysis_as_planned.json.

Equal cost: the round-2 threshold is moved until its average cost on the test images is not above the cost of the original head's own exit.
This uses the entropies of the test images but not their labels."""
import argparse, json, os
import numpy as np
from make_paper_assets import boot, holm

R = "results/verification/round2/"; HI = {"clip": 1.848, "imagenet": 1.858}
PAIRS = [("cub200", "CUB-200", "DINOv2-S"), ("cars", "Stanford Cars", "DINOv2-S"), ("food101", "Food-101", "DINOv2-S"), ("cub200_clip", "CUB-200", "CLIP-B"), ("cars_clip", "Stanford Cars", "CLIP-B")]
NEW, OLD, CFC = "FoveaCascade round 2", "FoveaCascade round 1", "CFC 2-view"


def results(key, root=R):
    """Confirmation results of one dataset/backbone pair with the corrected reruns. The original head's rerun replaces its first run (same training, exit fixed).
    The transformer reruns see all 20 tokens per view; the first runs saw 17 and are KEPT under their own name, because they are valid rivals and sometimes the stronger ones."""
    p = f"{root}/confirm_{key}.json"; r, z = json.load(open(p)), dict(np.load(p.replace(".json", ".npz"))); q = f"{root}/corrected/confirm_{key}.json"
    if os.path.exists(q):
        n, w = json.load(open(q)), dict(np.load(q.replace(".json", ".npz"))); names = [m for m in n if m != "args"]; keep = {m: m + ", last-layer tokens" for m in names if m.startswith("Transformer")}
        r = {keep.get(m, m): v for m, v in r.items()} | {m: n[m] for m in names}; z = {keep.get(k, k): v for k, v in z.items() if k.split(" | ")[0] not in names or k in keep} | w
    return r, z


def at_cost(z, name, use, cost, target):
    """Per seed: loosest exit policy (one shared threshold) whose average cost is <= target. Returns correctness [K, N] and realised cost."""
    ok, H = z[name + " | stage ok"], z[name + " | stage H"]; out, real = [], []
    for k in range(len(ok)):
        lo, hi = -1.0, float(H[k].max()) + 1  # cost falls as the threshold rises
        def run(t):
            a, c = ok[k][:, use[-1]], np.full(ok.shape[1], cost[use[-1]], float)
            for s in reversed(use[:-1]): e = H[k][:, s] <= t; a = np.where(e, ok[k][:, s], a); c = np.where(e, cost[s], c)
            return a, c.mean()
        for _ in range(40):
            mid = (lo + hi) / 2
            if run(mid)[1] <= target: hi = mid
            else: lo = mid
        a, c = run(hi); out.append(a); real.append(c)
    return np.stack(out), float(np.mean(real))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=R); a = ap.parse_args(); tests, table = [], {}
    for key, ds, bb in PAIRS:
        p = f"{a.dir}/confirm_{key}.json"
        if not os.path.exists(p): print("missing", key); continue
        r, z = results(key, a.dir); cost = [1, 2, 2 + HI["clip" if key.endswith("clip") else "imagenet"]]
        acc = {m: v["test"][0] for m, v in r.items() if m != "args"}; table[key] = r
        rivals = [m for m in acc if not m.startswith("FoveaCascade")]; best = max(rivals, key=acc.get)
        c0 = float(z[CFC + " | exit cost"].mean()); same, real = at_cost(z, NEW, [0, 1, 2], cost, c0)
        rows = [("1 all views vs original", CFC, z[NEW], z[CFC]), ("2 equal cost vs original exit", f"cost {c0:.2f}, ours {real:.2f}", same, z[CFC + " | exit"]), ("3 vs strongest baseline", best, z[NEW], z[best])]
        for kind, rival, x, y in rows: tests.append(dict(set=f"{ds} / {bb}", key=key, kind=kind, rival=rival, ours=round(x.mean() * 100, 2), theirs=round(y.mean() * 100, 2), **dict(zip(("diff", "lo", "hi", "p"), map(float, boot(x, y))))))
        old, oc = at_cost(z, OLD, [0, 2], cost, c0); d = boot(z[NEW], z[OLD]); e = boot(same, old)
        table[key]["secondary"] = {"round 2 - round 1, all views": [round(float(v), 4) for v in d], "round 2 - round 1, equal cost": [round(float(v), 4) for v in e]}
    for t, q in zip(tests, holm([t["p"] for t in tests])): t["p_holm"] = float(q)
    for t in tests: print(f"{t['set']:26s} {t['kind']:30s} {t['rival']:36s} {t['ours']:.2f} vs {t['theirs']:.2f}  {t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}]  p={t['p']:.5f}  Holm={t['p_holm']:.4f}")
    for k, r in table.items():
        print("\n" + k); [print(f"  {m:36s} {v['test'][0]:.2f} +/- {v['test'][1]:.2f}   " + (f"exit {v['exit']['test'][0]:.2f} at cost {v['exit']['cost']:.2f}" if "exit" in v else "")) for m, v in r.items() if m not in ("args", "secondary")]; print("  ", r["secondary"])
    json.dump({"tests": tests}, open(f"{a.dir}/analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
