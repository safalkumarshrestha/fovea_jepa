"""Tables, macros and figure for the confirmation study, built from results/verification/round2/ (run analyse_round2.py first)."""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_paper_assets import AQUA, BLUE, MUTED, ORANGE, boot, pm, pv
from analyse_round2 import CFC, HI, NEW, OLD, PAIRS, R, at_cost, results

SHOW = {"LP 1-view": "LP 1-view", "Late ensemble 2-view, multi-layer": "Late ensemble 2-view, multi-layer", "Late ensemble 3-view, multi-layer": "Late ensemble 3-view, multi-layer", "Transformer 2-view, last-layer tokens": "Transformer 2-view, last-layer tokens",
        "Transformer 3-view, last-layer tokens": "Transformer 3-view, last-layer tokens", "Transformer 2-view": "Transformer 2-view, all tokens", "Transformer 3-view": "Transformer 3-view, all tokens", CFC: "CompactFoveationCortex 2-view", "Our head, 308px 1-view": "Our head, 308px view", OLD: "FoveaCascade", NEW: "FoveaCascade-S"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper"); ap.add_argument("--draft", action="store_true"); a = ap.parse_args(); T, G = a.out + "/tables/", a.out + "/figures/"; os.makedirs(T, exist_ok=True); os.makedirs(G, exist_ok=True)
    J, Z = {}, {}
    for k, _, _ in PAIRS:
        p = f"{R}confirm_{k}.json"
        if os.path.exists(p): J[k], Z[k] = results(k)
        if not a.draft and not all(m in J.get(k, {}) for m in SHOW): raise SystemExit("incomplete: " + k)
    keys = [k for k, _, _ in PAIRS if k in J]; nm = {k: (d, b) for k, d, b in PAIRS}; L = []; mac = {}
    md = ["| Method | " + " | ".join(f"{nm[k][0]} ({nm[k][1]})" for k in keys) + " |", "| :--- |" + " ---: |" * len(keys)]
    best = {k: max(J[k][m]["test"][0] for m in SHOW) for k in keys}
    for m, s in SHOW.items():
        if m == "Our head, 308px 1-view": L.append("\\midrule")
        c = [pm(J[k][m]["test"]) for k in keys]; c = [f"\\textbf{{{x}}}" if J[k][m]["test"][0] == best[k] else x for x, k in zip(c, keys)]
        L.append(f"{s} & " + " & ".join(c) + " \\\\"); md.append(f"| {s} | " + " | ".join(("**%.2f**" if J[k][m]["test"][0] == best[k] else "%.2f") % J[k][m]["test"][0] for k in keys) + " |")
    open(T + "confirm.tex", "w").write("\n".join(L)); open(R + "summary.md", "w").write("\n".join(md) + "\n")
    an = json.load(open(R + "analysis.json"))["tests"]; L = []
    for kind, title in (("1", "All views, against the original head"), ("2", "Equal cost, against the original head with exit"), ("3", "All views, against the strongest baseline")):
        L.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for t in an:
            if t["kind"][0] != kind: continue
            d, b = t["set"].split(" / "); rv = {"1": "CompactFoveationCortex", "2": "CompactFoveationCortex, " + t["rival"].split(",")[0], "3": SHOW.get(t["rival"], t["rival"])}[kind]
            L.append(f"{t['set']} & {rv} & {t['ours']:.2f} / {t['theirs']:.2f} & {t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}] & {pv(t['p'])} & {pv(t['p_holm'], 0)} \\\\"); n = t["key"].replace("200", "").replace("101", "").replace("_", "")
            mac[f"R{'ABC'[int(kind) - 1]}d{n}"], mac[f"R{'ABC'[int(kind) - 1]}p{n}"] = f"{t['diff']:+.2f}", pv(t["p_holm"], 0)
        if kind != "3": L.append("\\addlinespace[3pt]")
    open(T + "confirm_sig.tex", "w").write("\n".join(L).replace("-0.", "$-$0.")); L = []
    for k in keys:
        c = [(J[k][m], float(Z[k][m + " | exit cost"].mean())) for m in (CFC, OLD, NEW)]; L.append(f"{nm[k][0]} / {nm[k][1]} & " + " & ".join(f"{x['test'][0]:.2f} & {x['exit']['test'][0]:.2f} & {z:.2f}" for x, z in c) + " \\\\")
        n = k.replace("200", "").replace("101", "").replace("_", ""); cost = [1, 2, 2 + HI["clip" if k.endswith("clip") else "imagenet"]]; c0 = float(Z[k][CFC + " | exit cost"].mean())
        d, lo, hi, _ = boot(Z[k][NEW], Z[k][OLD]); e, elo, ehi, _ = boot(at_cost(Z[k], NEW, [0, 1, 2], cost, c0)[0], at_cost(Z[k], OLD, [0, 2], cost, c0)[0])  # secondary, not corrected
        mac[f"RSa{n}"], mac[f"RSb{n}"] = f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]", f"{e:+.2f} [{elo:+.2f}, {ehi:+.2f}]"
    open(T + "confirm_exit.tex", "w").write("\n".join(L)); open(T + "macros_round2.tex", "w").write("\n".join(f"\\newcommand{{\\{m}}}{{{v}}}".replace("-0.", "$-$0.") for m, v in mac.items()) + "\n")
    fig, axs = plt.subplots(1, len(keys), figsize=(7.1, 2.35)); axs = np.atleast_1d(axs)
    for i, (ax, k) in enumerate(zip(axs, keys)):
        hi = HI["clip" if k.endswith("clip") else "imagenet"]; cost = [1, 2, 2 + hi]
        for m, use, col, lb in ((CFC, [0, 1], AQUA, "Original head"), (OLD, [0, 2], ORANGE, "FoveaCascade"), (NEW, [0, 1, 2], BLUE, "FoveaCascade-S")):
            g = np.linspace(1, cost[use[-1]], 25); pts = [at_cost(Z[k], m, use, cost, c) for c in g]; ax.plot([p[1] for p in pts], [p[0].mean() * 100 for p in pts], color=col, lw=1.8, solid_capstyle="round", label=lb)
            e = J[k][m]["exit"]; ax.plot(e["cost"], e["test"][0], "o", color=col, ms=5.5, mec="white", mew=1, zorder=5)
        ax.plot(cost[2], max(J[k][m]["test"][0] for m in SHOW if m.startswith("Transformer 3-view")), "D", color=MUTED, ms=5.5, mec="white", mew=1, label="Best transformer, 3 views", zorder=4)
        ax.set_title(f"{nm[k][0]}\n({nm[k][1]})", loc="left", fontsize=8); ax.tick_params(length=0, labelsize=7); ax.set_xlim(0.85, 4.1); ax.set_xticks([1, 2, 3, 4])
        if i == 0: ax.set_ylabel("Test accuracy (%)")
        if i == len(keys) // 2: ax.set_xlabel("Average backbone cost (1 = one 224px view)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5); fig.tight_layout(pad=0.4, w_pad=0.6, rect=(0, 0.08, 1, 1)); fig.savefig(G + "confirm.pdf"); fig.savefig(G + "confirm.png", dpi=200); print("built", keys)


if __name__ == "__main__":
    main()
