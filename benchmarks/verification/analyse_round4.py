"""The planned comparisons of round 4 (results/verification/round4/PLAN.md): 6 tests on each of 7 pairs, Holm-corrected over all 42.
Reads final_<set>_<backbone>.npz, probe_<set>[_clip].npz and imagenet.npz; writes analysis4.json and prints a table. A missing pair or a missing rival is listed and the corrected p-values stay open."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse_round3 import PROBES, at_budget, load
from make_paper_assets import boot, holm

NEW, LIGHT, ROUND3, MORE, LATE = "grid full equal", "grid light", "new m32 last", "late x3", "attn late ensemble m64"; OURS = (NEW, LIGHT, ROUND3, "FoveaCascade-S", "CFC 2-view")  # everything else is a rival, also the control "late x3"
PAIRS = ["dogs_dinov2", "caltech256_dinov2", "places_dinov2", "imagenet_dinov2", "dogs_clip", "caltech256_clip", "places_clip"]; COSTS = (1.25, 1.5, 1.86, 2.5)
RIVALS = ["attn late ensemble m32", LATE, MORE, "attn+mlp 3-view m32", "attn 3-view m64", "attn+mlp 308 m32", "attn 308 m32", "attn 224 m32"]

def value(m):
    """Per seed and image: correct answers averaged over the average costs 1.25, 1.5, 1.86, 2.5 and all views (the value used to choose the head)."""
    return np.mean([at_budget(*m[:3], c)[0] for c in COSTS] + [m[0][:, :, -1]], 0)

def compare(M, hi):
    last = lambda n: M[n][0][:, :, -1]; acc = {n: last(n).mean() * 100 for n in M}; first = {n: M[n][0][:, :, 0] for n in M if M[n][2][0] == 1}; rivals = [n for n in M if n not in OURS]; t = lambda a, b: dict(zip(("diff", "lo", "hi", "p"), map(float, boot(a, b))))
    best = max(rivals, key=acc.get); look = max((n for n in rivals if n in first), key=lambda n: first[n].mean()); one = max((n for n in rivals if len(M[n][2]) == 1 and M[n][2][0] <= hi + 1e-9), key=acc.get); cheap, c = at_budget(*M[NEW][:3], hi); V = {n: value(M[n]) for n in (NEW, LIGHT, ROUND3, MORE, LATE)}
    P = {"1 all views, vs strongest rival": t(last(NEW), last(best)) | {"rival": best}, "2 first view, vs strongest rival at cost 1": t(first[NEW], first[look]) | {"rival": look}, "3 at the cost of the best one-view rival": t(cheap, last(one)) | {"rival": one, "cost": c, "accuracy": cheap.mean() * 100},
         "4 mean over costs, vs more opinions (late x3)": t(V[NEW], V[MORE]), "5 mean over costs, grid light vs same probes (late m64)": t(V[LIGHT], V[LATE]), "6 mean over costs, vs round 3 head": t(V[NEW], V[ROUND3])}
    S = {"all views, vs late m64": t(last(NEW), last(LATE)), "all views, vs late x3": t(last(NEW), last(MORE)), "all views, vs round 3 head": t(last(NEW), last(ROUND3)), "all views, grid light vs late m64": t(last(LIGHT), last(LATE)), "first view, grid light vs late m64": t(first[LIGHT], first[LATE]), "first view, vs late x3": t(first[NEW], first[MORE])}
    return {"images": int(M[NEW][0].shape[1]), "accuracy": {n: [round(acc[n], 2), round(float(m[0][:, :, -1].mean(1).std(ddof=1)) * 100, 2) if len(m[0]) > 1 else None, m[2][-1], int(m[3])] for n, m in sorted(M.items(), key=lambda q: -acc[q[0]])}, "stages": {n: [round(float(q) * 100, 2) for q in M[n][0].mean((0, 1))] for n in V}, "value": {n: round(float(v.mean()) * 100, 2) for n, v in V.items()}, "primary": P, "secondary": S}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/verification/round4"); ap.add_argument("--out"); a = ap.parse_args(); R, missing = {}, []
    for k in PAIRS:
        if not os.path.exists(f"{a.dir}/" + ("imagenet.npz" if k.startswith("imagenet") else f"final_{k}.npz")): missing.append(k); continue
        M, hi = load(a.dir, k); lost = [n for n in RIVALS + ([] if k.startswith("imagenet") else PROBES) if n not in M]; missing += [f"{k}: {n}" for n in lost]
        if all(n in M for n in (NEW, LIGHT, ROUND3, MORE, LATE)): R[k] = compare(M, hi)
    T = [(k, n) for k in R for n in R[k]["primary"]]
    for (k, n), h in zip(T, holm([R[k]["primary"][n]["p"] for k, n in T])): R[k]["primary"][n]["holm so far" if missing else "holm"] = float(h)
    json.dump({"complete": not missing, "missing": missing, "pairs": R}, open(a.out or f"{a.dir}/analysis4.json", "w"), indent=1)
    for k, r in R.items():
        print(f"\n{k} ({r['images']} images)"); [print(f"  {n:36s} {v[0]:.2f} {'' if v[1] is None else f'+/- {v[1]:.2f}':10s} cost {v[2]:.2f}  {v[3] / 1e3:.0f}K" + (f"  views {r['stages'][n]} mean over costs {r['value'][n]}" if n in r["value"] else "")) for n, v in r["accuracy"].items()]
        for n, v in list(r["primary"].items()) + list(r["secondary"].items()): h = v.get("holm", v.get("holm so far")); print(f"    {n:58s} {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] p={v['p']:.4f}" + (f" corrected {h:.4f}" if h is not None else "") + (f"  ({v['rival']})" if "rival" in v else ""))
    print("\nmissing:", missing or "nothing")

if __name__ == "__main__": main()
