import json, os, numpy as np
S = [k for k in ("oxford_pets", "cub200", "aircraft", "cars") if os.path.exists(f"data/logs/r3/searchB_{k}.json")]; R = {k: json.load(open(f"data/logs/r3/searchB_{k}.json")) for k in S}; N = list(R[S[0]]); f5 = lambda k, n: np.mean(list(R[k][n]["budget"].values()) + [R[k][n]["full"]])
print("sets", S); print("RULE (new variants): mean of accuracy at 4 budgets and full, averaged over sets")
for n in sorted([n for n in N if n.startswith("new")], key=lambda n: -np.mean([f5(k, n) for k in S])): print(f"  {n:26s} rule {np.mean([f5(k, n) for k in S]):.3f}  full {np.mean([R[k][n]['full'] for k in S]):.2f}  per set", [R[k][n]["full"] for k in S], "params", [R[k][n]["params"] for k in S], "edge lr", sum(R[k][n]["lr"] == .01 for k in S))
print("rivals, all views")
for n in sorted([n for n in N if not n.startswith("new")], key=lambda n: -np.mean([R[k][n]["full"] for k in S])): print(f"  {n:30s} full {np.mean([R[k][n]['full'] for k in S]):.2f}", [R[k][n]["full"] for k in S], "params", [R[k][n]["params"] for k in S], "edge lr", sum(R[k][n]["lr"] == .01 for k in S))
