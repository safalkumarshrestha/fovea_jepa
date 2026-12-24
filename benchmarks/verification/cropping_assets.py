"""Tables and numbers for the check with standard image cropping and converged linear probes (results/verification/cropping/).
This check was made AFTER the confirmation study, on test sets that were already used. Its p-values are not corrected for multiple tests."""
import argparse, json, os, re
import numpy as np
from make_paper_assets import boot, pm, pv

C = "results/verification/cropping/"; R2 = "results/verification/round2/"; NEW = "FoveaCascade round 2"
SETS = [("cub200", "CUB-200", "cub"), ("cars", "Stanford Cars", "cars"), ("aircraft", "Aircraft", "aircraft"), ("oxford_pets", "Pets", "pets")]
PROBES = {"1-view CLS": "Logistic probe, 224px view", "1-view CLS, mirrored": "Logistic probe, 224px view, mirrored images", "3-view CLS+patch": "Logistic probe, three views, mirrored images"}
HEADS = {"Transformer 3-view": "Transformer 3-view", "CFC 2-view": "CompactFoveationCortex 2-view", "Our head, 308px 1-view": "Our head, 308px view", "FoveaCascade round 1": "FoveaCascade", NEW: "FoveaCascade-S"}
COST = {"1-view CLS": "1", "1-view CLS, mirrored": "1", "3-view CLS+patch": "3.86", "Transformer 3-view": "3.86", "CFC 2-view": "2", "Our head, 308px 1-view": "1.86", "FoveaCascade round 1": "3.86", NEW: "3.86"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper"); a = ap.parse_args(); T = a.out + "/tables/"; acc, cor, mac = {}, {}, {}
    for k, _, _ in SETS:
        h, p = json.load(open(f"{C}confirm_{k}.json")), json.load(open(f"{C}probes_{k}.json")); zh, zp = np.load(f"{C}confirm_{k}.npz"), np.load(f"{C}probes_{k}.npz")
        acc[k] = {m: (p[m]["test"], None) for m in PROBES} | {m: tuple(h[m]["test"]) for m in HEADS}; cor[k] = {m: zp[m][None] for m in PROBES} | {m: zh[m] for m in HEADS}
    names = PROBES | HEADS; best = {k: max(v[0] for v in acc[k].values()) for k in acc}; L, md = [], ["| Method | Cost | " + " | ".join(n for _, n, _ in SETS) + " |", "| :--- | ---: |" + " ---: |" * len(SETS)]
    for m, s in names.items():
        c = [f"{acc[k][m][0]:.2f}" if acc[k][m][1] is None else pm(acc[k][m]) for k, _, _ in SETS]; c = [f"\\textbf{{{x}}}" if acc[k][m][0] == best[k] else x for x, (k, _, _) in zip(c, SETS)]
        if m in ("Transformer 3-view", "Our head, 308px 1-view"): L.append("\\midrule")
        L.append(f"{s} & {COST[m]} & " + " & ".join(c) + " \\\\"); md.append(f"| {s} | {COST[m]} | " + " | ".join(("**%.2f**" if acc[k][m][0] == best[k] else "%.2f") % acc[k][m][0] for k, _, _ in SETS) + " |")
    open(T + "cropping.tex", "w").write("\n".join(L)); open(C + "summary.md", "w").write("\n".join(md) + "\n"); L, out = [], []
    for k, n, t in SETS:
        rivals = [m for m in names if not m.startswith("FoveaCascade")]; b = max(rivals, key=lambda m: acc[k][m][0]); pb = max(PROBES, key=lambda m: acc[k][m][0])
        for i, (kind, r) in enumerate((("strongest rival", b), ("best logistic probe", pb), ("original head", "CFC 2-view"))):
            d, lo, hi, p = boot(cor[k][NEW], cor[k][r]); out.append(dict(set=n, kind=kind, rival=names[r], diff=d, lo=lo, hi=hi, p=p)); L.append(f"{n if i == 0 else ''} & {kind[0].upper() + kind[1:]}: {names[r]} & {d:+.2f} [{lo:+.2f}, {hi:+.2f}] & {pv(p)} \\\\" + ("\\addlinespace[2pt]" if i == 2 else ""))
            mac[f"S{'ABC'[i]}d{t}"], mac[f"S{'ABC'[i]}p{t}"] = f"{d:+.2f}", pv(p); mac[f"S{'ABC'[i]}u{t}"] = f"{abs(d):.2f}"; print(n, kind, names[r], f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.4f}")
        mac[f"Sacc{t}"], mac[f"Sprobe{t}"] = f"{acc[k][NEW][0]:.2f}", f"{acc[k][pb][0]:.2f}"
    open(T + "cropping_sig.tex", "w").write(re.sub(r"(?<=[ \[])-(?=\d)", "$-$", "\n".join(L))); json.dump(out, open(C + "analysis.json", "w"), indent=1, default=float); L = []
    for k, n in (("aircraft", "Aircraft / DINOv2-S"), ("cub200", "CUB-200 / DINOv2-S"), ("cars", "Stanford Cars / DINOv2-S"), ("oxford_pets", "Pets / DINOv2-S"), ("cub200_clip", "CUB-200 / CLIP-B"), ("cars_clip", "Stanford Cars / CLIP-B")):
        p = json.load(open(f"{C}squashed_probes_{k}.json")); f = lambda m: f"{p[m]['test']:.2f}" if m in p else "--"
        o = json.load(open(f"{R2}confirm_{k}.json")) if os.path.exists(f"{R2}confirm_{k}.json") else None; old = f"{o['LP 1-view']['test'][0]:.2f}" if o else {"aircraft": OLD["aircraft"], "oxford_pets": OLD["pets"]}[k]
        L.append(f"{n} & {old} & " + " & ".join(f(m) for m in ("1-view CLS", "1-view CLS, mirrored", "308px multi-layer", "3-view CLS+patch")) + " \\\\")
    open(T + "probes.tex", "w").write("\n".join(L)); open(T + "macros_cropping.tex", "w").write("\n".join(f"\\newcommand{{\\{m}}}{{{v}}}".replace("-0.", "$-$0.") for m, v in mac.items()) + "\n")


def first_study(key):
    """Test accuracy of the AdamW-trained one-view probe in the first study."""
    from make_paper_assets import R, SETS as S1
    for k, _, _, files, _ in S1:
        if k == key:
            for f in files:
                r = json.load(open(R + f + ".json"))["results"]
                if "LP 1-view" in r: return f"{r['LP 1-view']['test'][0]:.2f}"
    raise SystemExit("no first-study probe for " + key)


if __name__ == "__main__":
    OLD = {k: first_study(k) for k in ("aircraft", "pets")}; main()
