"""Build every table, number and figure in the paper from the saved result files (nothing is typed by hand)."""
import argparse, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results/verification/"; CLIP = "vit_base_patch16_clip_224.openai"
SETS = [("aircraft", "Aircraft", "DINOv2-S", ["fair_aircraft_base", "final_aircraft"], "aircraft__dinov2_vits14"),
        ("cifar", "CIFAR-100", "DINOv2-S", ["fair_cifar100", "final_cifar100", "cfc_exit_cifar100"], "cifar100__dinov2_vits14"),
        ("tiny", "Tiny-ImageNet", "DINOv2-S", ["fair_tiny_imagenet_200", "final_tiny_imagenet_200"], "tiny_imagenet_200__dinov2_vits14"),
        ("pets", "Pets", "DINOv2-S", ["fair_pets_a", "fair_pets_b", "final_oxford_pets", "cfc_exit_oxford_pets"], "oxford_pets__dinov2_vits14__imagenet"),
        ("clip", "Pets", "CLIP-B", ["final_clip_pets", "final_clip_pets_transformers"], f"oxford_pets__{CLIP}__clip"),
        ("flowers", "Flowers-102", "DINOv2-S", ["fair_flowers102", "final_flowers102", "cfc_exit_flowers102"], "flowers102__dinov2_vits14")]
CAS, TWO, ONE, HI, PAPER = "Ours (cascade)", "Ours (2-view)", "Ours head, 1 view only", "Ours head, 308px 1-view", "Paper cortex 2-view"
ROWS = ["LP 1-view", "LP 1-view, multi-layer", "Hybrid head 1-view", "Paper head, 1 view only", "LP 308px 1-view", "LP 308px 1-view, multi-layer", "Concat LP 2-view",
        "Concat LP 2-view, multi-layer", "Late ensemble 2-view", "Late ensemble 2-view, multi-layer", "Transformer 2-view", PAPER, "Concat LP 3-view, multi-layer",
        "Late ensemble 3-view, multi-layer", "Transformer 3-view", ONE, HI, TWO, CAS]
SHOW = {PAPER: "CompactFoveationCortex 2-view", "Paper head, 1 view only": "CompactFoveationCortex head, 1 view", ONE: "Our head, 1 view", HI: "Our head, 308px view", TWO: "Our head, 2 views", CAS: "FoveaCascade (3 views)"}
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42, "text.color": INK, "axes.titlesize": 8.5})


def boot(a, b, B=100000, seed=12345):
    """Paired bootstrap over test images, plus the variation between training seeds (normal, from the spread of the per-seed accuracies).
    Per-image differences take few distinct values, so resampling images is a multinomial draw over them."""
    noise = sum(x.astype(float).mean(1).var(ddof=1) / len(x) for x in (a, b) if len(x) > 1) ** 0.5 * 100
    d = (a.astype(float) - b.astype(float)).mean(0); rng = np.random.default_rng(seed); N = len(d)
    v, n = np.unique(np.round(d, 6), return_counts=True); s = rng.multinomial(N, n / N, size=B) @ v / N * 100 + rng.normal(0, noise, B)
    return d.mean() * 100, np.percentile(s, 2.5), np.percentile(s, 97.5), max(2 / B, min(1, 2 * min((s <= 0).mean(), (s >= 0).mean())))


def holm(ps):
    o = np.argsort(ps); out = np.zeros(len(ps)); m = 0
    for i, j in enumerate(o): m = max(m, min(1, (len(ps) - i) * ps[j])); out[j] = m
    return out


minus = lambda t: re.sub(r"(?<=[ \[{])-(?=\d)", "$-$", t)  # a real minus sign instead of a hyphen
pv = lambda p, floor=2e-5: "$<$0.00002" if p <= floor else "$<$0.0001" if p < 1e-4 else (f"{p:.4f}" if p < 0.01 else f"{p:.3f}")
pm = lambda t: f"{t[0]:.2f}{{\\scriptsize$\\pm${t[1]:.2f}}}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper"); ap.add_argument("--draft", action="store_true", help="allow missing results"); a = ap.parse_args(); T, G = a.out + "/tables/", a.out + "/figures/"
    os.makedirs(T, exist_ok=True); os.makedirs(G, exist_ok=True); J = lambda f: json.load(open(R + f + ".json")); mac = {}
    res, cor, ver = {}, {}, {}
    for key, name, bb, files, vf in SETS:
        res[key], cor[key] = {}, {}
        for f in files:
            if os.path.exists(R + f + ".json"): res[key].update(J(f)["results"]); cor[key].update(dict(np.load(R + f + ".npz")))
        ver[key] = J(vf); missing = [r for r in ROWS if r not in res[key]]
        if missing: print("MISSING", key, missing)
        if missing and not a.draft: raise SystemExit("Incomplete results; use --draft for a preview.")
    keys = [s[0] for s in SETS if all(r in res[s[0]] for r in (CAS, HI, ONE, PAPER))]; nm = {s[0]: s[1] for s in SETS}; bbn = {s[0]: s[2] for s in SETS}; cost = J("cost")
    ratio = {k: cost[CLIP if k == "clip" else "dinov2_vits14"]["cost_ratio_bs64"] for k in nm}

    # Table: replication of the original protocol
    orig = {"pets": (93.72, 93.24, 93.24, 94.66, 72.0), "clip": (91.08, 91.76, 91.47, 93.29, 55.9), "cifar": (84.83, 84.10, 84.74, 87.05, 64.0), "tiny": (82.66, 81.32, 82.80, 84.60, 61.9)}
    L = []
    for k in ("pets", "clip", "cifar", "tiny"):
        v = J(f"oxford_pets__{CLIP}__imagenet") if k == "clip" else ver[k]; A = v["acc"]
        L.append(f"{nm[k]} / {bbn[k]} & " + " & ".join(f"{o:.2f} & {A[m][0]:.2f}" for o, m in zip(orig[k][:4], ("1v_lp", "2v_concat", "adapter_1v", "ours_full"))) + f" & {orig[k][4]:.1f} & {v['cond_skipped_pct']:.1f} \\\\")
        mac[f"Rep{k}"] = f"{A['ours_full'][0]:.2f}"
    open(T + "replication.tex", "w").write("\n".join(L)); mac["RepMaxGap"] = f"{max(abs(orig[k][3] - float(mac['Rep' + k])) for k in orig):.2f}"

    # Table + figure: where the original gain comes from
    L, dec = [], {}
    for k in ("aircraft", "clip", "tiny", "cifar", "pets", "flowers"):
        A, V = ver[k]["acc"], ver[k]["ours_full_vs"]["ctrl_ourhead_1view"]; h = A["ctrl_ourhead_1view"][0] - A["1v_lp"][0]; w = A["ours_full"][0] - A["ctrl_ourhead_1view"][0]; dec[k] = (h, w)
        p = V["p"] if isinstance(V["p"], str) else f"{V['p']:.4f}"
        L.append(f"{nm[k]} / {bbn[k]} & {A['1v_lp'][0]:.2f} & {A['ctrl_ourhead_1view'][0]:.2f} & {A['ctrl_ourhead_dupview'][0]:.2f} & {A['ours_full'][0]:.2f} & {h:+.2f} & {w:+.2f} [{V['ci95'][0]:.2f}, {V['ci95'][1]:.2f}] & {p.replace('<', '$<$')} & {ver[k]['cond_skipped_pct']:.1f} \\\\")
        mac[f"Head{k}"], mac[f"View{k}"], mac[f"Skip{k}"] = f"{h:.2f}", f"{w:.2f}", f"{ver[k]['cond_skipped_pct']:.1f}"; mac[f"Share{k}"] = f"{100 * h / (h + w):.0f}"
    open(T + "decomposition.tex", "w").write("\n".join(L))
    fig, ax = plt.subplots(figsize=(3.5, 2.15)); ys = np.arange(len(dec))[::-1]
    for y, (k, (h, w)) in zip(ys, dec.items()):
        ax.barh(y, h, 0.5, color=BLUE, edgecolor="white", linewidth=1.2); ax.barh(y, w, 0.5, left=h, color=ORANGE, edgecolor="white", linewidth=1.2); ax.text(h + w + 0.1, y, f"{h + w:.1f}", va="center", fontsize=7.5)
    ax.set_yticks(ys, [f"{nm[k]} ({bbn[k]})" for k in dec]); ax.tick_params(length=0); ax.grid(axis="y", visible=False); ax.set_xlabel("Gain over 1-view probe (points)", loc="left"); ax.spines["left"].set_visible(False); ax.set_xlim(0, max(sum(v) for v in dec.values()) * 1.12)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)], ["Better classifier head", "Second (foveal) view"], frameon=False, loc="lower right", fontsize=7.5, handlelength=1, handleheight=1)
    fig.tight_layout(pad=0.4); fig.savefig(G + "decomposition.pdf"); fig.savefig(G + "decomposition.png", dpi=200); plt.close(fig)

    # Main table: equal tuning for all methods
    L = []; best = {k: max((res[k][r]["test"][0] for r in ROWS if r in res[k])) for k in keys}
    for r in ROWS:
        if r in (ONE, "LP 308px 1-view", "Concat LP 2-view", "Concat LP 3-view, multi-layer"): L.append("\\addlinespace[2pt]")
        if r == ONE: L.append("\\midrule")
        c = [("\\textbf{%s}" % pm(res[k][r]["test"]) if abs(res[k][r]["test"][0] - best[k]) < 0.005 else pm(res[k][r]["test"])) if r in res[k] else "--" for k in keys]
        L.append(f"{SHOW.get(r, r)} & {res['pets'][r]['params'] / 1e3:.0f}K & " + " & ".join(c) + " \\\\")
    open(T + "main.tex", "w").write("\n".join(L))

    md = ["| Method | " + " | ".join(f"{nm[k]} ({bbn[k]})" for k in keys) + " |", "| :--- |" + " ---: |" * len(keys)]
    for r in ROWS: md.append(f"| {SHOW.get(r, r)} | " + " | ".join((("**%.2f**" if abs(res[k][r]["test"][0] - best[k]) < 0.005 else "%.2f") % res[k][r]["test"][0]) if r in res[k] else "-" for k in keys) + " |")
    open(R + "summary.md", "w").write("\n".join(md) + "\n")

    # Significance: cascade against the strongest baseline (picked on test, in the baselines' favour), the original method, and the 308px control
    tests, base = [], [r for r in ROWS if not r.startswith("Ours")]
    for k in keys:
        b = max((r for r in base if r in res[k]), key=lambda r: res[k][r]["test"][0])
        for kind, r in (("strongest", b), ("original", PAPER), ("hires", HI)):
            if r in cor[k] and not (kind == "original" and r == b): tests.append((k, kind, r, *boot(cor[k][CAS], cor[k][r])))
    adj = holm([t[6] for t in tests]); L = []
    for (k, kind, r, d, lo, hi, p), q in zip(tests, adj):
        L.append(f"{nm[k] + ' / ' + bbn[k] if kind == 'strongest' else ''} & {SHOW.get(r, r)} & {d:+.2f} [{lo:+.2f}, {hi:+.2f}] & {pv(p)} & {pv(q, 0)} \\\\" + ("\\addlinespace[2pt]" if kind == "hires" else ""))
        mac[f"D{kind}{k}"], mac[f"P{kind}{k}"] = f"{d:+.2f}", pv(q, 0)
        if kind == "strongest" and r == PAPER: mac[f"Doriginal{k}"], mac[f"Poriginal{k}"] = f"{d:+.2f}", pv(q, 0)
        if kind == "strongest": mac[f"Best{k}"] = SHOW.get(r, r)
    open(T + "significance.tex", "w").write(minus("\n".join(L))); json.dump([dict(zip(("set", "kind", "baseline", "diff", "lo", "hi", "p"), t), p_holm=float(q)) for t, q in zip(tests, adj)], open(R + "significance.json", "w"), indent=2, default=float)
    if "aircraft" in keys: d, lo, hi, p = boot(cor["aircraft"]["Transformer 2-view"], cor["aircraft"][PAPER]); mac.update(TrCfcD=f"{d:+.2f}", TrCfcLo=f"{lo:+.2f}", TrCfcHi=f"{hi:+.2f}", TrCfcP=pv(p)); print("Transformer 2-view minus CFC, Aircraft:", d, lo, hi, p)
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.0), sharey=True); ys = {k: i for i, k in enumerate(keys[::-1])}
    for ax, (kind, title) in zip(axs, (("original", "vs. original method"), ("strongest", "vs. strongest baseline"), ("hires", "vs. our head, 308px view"))):
        ax.axvline(0, color=MUTED, lw=1, ls=(0, (6, 4)))
        for (k, kd, r, d, lo, hi, p) in tests:
            if kd == kind or (kind == "original" and kd == "strongest" and r == PAPER): ax.plot([lo, hi], [ys[k]] * 2, color=BLUE, lw=2, solid_capstyle="round"); ax.plot(d, ys[k], "o", color=BLUE, ms=6.5, mec="white", mew=1.2)
        ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False); ax.tick_params(length=0); ax.spines["left"].set_visible(False); ax.set_xlabel("Difference (points)")
    axs[0].set_yticks(list(ys.values()), [f"{nm[k]} ({bbn[k]})" for k in ys]); axs[0].set_ylim(-0.5, len(keys) - 0.5); fig.tight_layout(pad=0.4, w_pad=1.2); fig.savefig(G + "differences.pdf"); fig.savefig(G + "differences.png", dpi=200); plt.close(fig)

    # Early exit: table and accuracy-cost figure
    L = []
    for k in keys:
        e, f, h, n = res[k][CAS]["exit"], res[k][CAS]["test"], res[k][HI]["test"], ratio[k]; c = 1 + (1 - e["skipped_pct"] / 100) * (1 + n)
        cv = np.array(e["curve"]); ce = res[k][PAPER]["exit"]; cc = 2 - ce["skipped_pct"] / 100; at = float(np.interp(1 - (cc - 1) / (n + 1), cv[:, 0], cv[:, 1]))
        mac[f"CfcCost{k}"], mac[f"CfcExit{k}"], mac[f"AtCfc{k}"] = f"{cc:.2f}", f"{ce['test'][0]:.2f}", f"{at:.2f}"; print(f"cost of CFC exit {k}: {cc:.2f}  CFC {ce['test'][0]:.2f}  cascade at that cost {at:.2f}")
        eq = float(np.interp(1 - (n - 1) / (n + 1), cv[:, 0], cv[:, 1])); mac[f"Eq{k}"], mac[f"EqD{k}"], mac[f"First{k}"], mac[f"One{k}"] = f"{eq:.2f}", f"{eq - h[0]:+.2f}", f"{e['first_view_only']:.2f}", f"{res[k][ONE]['test'][0]:.2f}"
        L.append(f"{nm[k]} / {bbn[k]} & {f[0]:.2f} & {e['test'][0]:.2f} & {e['skipped_pct']:.1f} & {c:.2f} & {eq:.2f} & {h[0]:.2f} & {res[k][ONE]['test'][0]:.2f} & {e['first_view_only']:.2f} \\\\"); mac[f"Cost{k}"], mac[f"Exit{k}"], mac[f"ExitSkip{k}"] = f"{c:.2f}", f"{e['test'][0]:.2f}", f"{e['skipped_pct']:.0f}"
    open(T + "exit.tex", "w").write("\n".join(L)); mac["FullCost"] = f"{2 + ratio['pets']:.2f}"; mac["HiCost"] = f"{ratio['pets']:.2f}"
    show = [k for k in keys if k != "flowers"]; fig, axs = plt.subplots(2, 3, figsize=(7.1, 3.7)); axs = axs.ravel()
    for i, (ax, k) in enumerate(zip(axs, show)):
        n = ratio[k]; cv = np.array(res[k][CAS]["exit"]["curve"]); x = 1 + (1 - cv[:, 0]) * (1 + n); ax.plot(x, cv[:, 1], color=BLUE, lw=2, solid_capstyle="round", label="FoveaCascade, early exit")
        cc = np.array(res[k][PAPER]["exit"]["curve"]); ax.plot(2 - cc[:, 0], cc[:, 1], color=AQUA, lw=2, solid_capstyle="round", label="Original method, early exit")
        for r, X, col, mk, lb in ((HI, n, ORANGE, "o", "Our head, 308px view"), ("Transformer 3-view", 2 + n, MUTED, "D", "Transformer, 3 views")):
            if r in res[k]: ax.plot(X, res[k][r]["test"][0], mk, color=col, ms=6.5, mec="white", mew=1.2, label=lb)
        e = res[k][CAS]["exit"]; ax.plot(1 + (1 - e["skipped_pct"] / 100) * (1 + n), e["test"][0], "o", color=BLUE, ms=7, mec="white", mew=1.2, label="FoveaCascade, chosen threshold")
        ax.set_title(f"{nm[k]} ({bbn[k]})", loc="left"); ax.tick_params(length=0); ax.set_xlim(0.85, 4.1); ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("Average backbone cost")
        if i % 3 == 0: ax.set_ylabel("Test accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    for ax in axs[len(show):]: ax.axis("off")
    axs[len(show)].legend(h, l, loc="center", frameon=False, fontsize=8, labelspacing=0.9); fig.tight_layout(pad=0.4, w_pad=1.0, h_pad=1.0); fig.savefig(G + "tradeoff.pdf"); fig.savefig(G + "tradeoff.png", dpi=200); plt.close(fig)
    for k in keys: mac[f"Acc{k}"], mac[f"Orig{k}"], mac[f"Hi{k}"], mac[f"BestAcc{k}"] = (f"{res[k][r]['test'][0]:.2f}" for r in (CAS, PAPER, HI, max((r for r in base if r in res[k]), key=lambda r: res[k][r]["test"][0])))
    open(T + "macros.tex", "w").write(minus("\n".join(f"\\newcommand{{\\{m}}}{{{v}}}" for m, v in mac.items()) + "\n")); print(open(T + "significance.tex").read()); print(open(T + "exit.tex").read()); print(open(T + "decomposition.tex").read())


if __name__ == "__main__":
    main()
