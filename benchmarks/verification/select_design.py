"""Applies the selection rule in PLAN.md."""
import json
R = "results/verification/round2/search_"; S = [json.load(open(R + d + ".json")) for d in ("aircraft", "pets", "clip_pets", "cifar100")]
big = {"prefix+flip+r128"}; rows = []
need = {"cur", "cur+flip", "prefix+flip", "prefix+flip+lg.5", "prefix+flip+lg.2", "prefix+flip+r128"}  # every design run on all four sets
missing = [(k, i) for k in need for i, s in enumerate(S) if k not in s]
if missing: raise SystemExit(f"search incomplete: {missing}")
for k in S[0]:
    if all(k in s for s in S) and not k.startswith("cfc"):
        per = [sum(s[k].get("3stage", s[k]["2stage"]) + [s[k]["full"]]) / 5 for s in S]; rows.append((sum(per) / 4, k, per))
rows.sort(reverse=True)
for a, k, per in rows: print(f"{k:18s} {a:.3f}  per set", [round(p, 2) for p in per])
top = rows[0]; small = [r for r in rows if r[1] not in big and top[0] - r[0] <= 0.1]; pick = small[0] if top[1] in big and small else top
print("LOCKED:", pick[1]); json.dump({"locked": pick[1], "scores": {k: round(a, 3) for a, k, _ in rows}}, open("results/verification/round2/selection.json", "w"), indent=1)
