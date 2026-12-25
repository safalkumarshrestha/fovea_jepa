"""Round 4 design search. TRAINING images only: 80% to train, 20% to compare (split seed 200, not the split used for tuning in round 3). Never opens a test split."""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path[:0] = ["data/logs", "benchmarks/verification"]
import attend as A, ask, grid, final3 as X
from improve import at, policy
HP = [(lr, wd) for lr in (1e-3, 2.5e-3, 5e-3, 1e-2) for wd in (0.03, 0.3)]; WIDE = [(lr, wd) for lr in (1e-3, 2.5e-3, 5e-3, 1e-2) for wd in (0.3, 1.0, 3.0)]

GROUPS = [("rival late m64", "current", "private", "private + verify", "private + own"), ("separate", "private + mix", "separate + verify", "shared + verify"),  # round 4
          ("grid light", "grid heads"), ("grid full", "late x3"), ("grid light equal", "grid full equal"),  # round 4b
          ("rival late m64", "current"), ("grid light",), ("grid full",),  # round 4c, with --wide
          ("rival late m64", "current", "grid light"), ("grid full equal", "late x3")]  # second split: winner, current head, rival, and the two controls

def heads(hi):
    H = {n: X.heads(hi)[o] for n, o in (("rival late m64", "attn late ensemble m64"), ("current", "new m32 last"))}; a = [1, 2, 2 + hi]
    for n, kw in ask.NEW4.items(): H[n] = ((lambda kw: lambda D, C: ask.Ask(D, C, **kw))(kw), a)
    H |= {n: (f, a) for n, f in grid.NEW4B.items()}
    return H

def main():
    global HP; open("/proc/self/oom_score_adj", "w").write("1000"); ap = argparse.ArgumentParser(); ap.add_argument("dataset"); ap.add_argument("--backbone", default="dinov2"); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--only", nargs="*"); ap.add_argument("--seed", type=int, default=200); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--dir", default="data/logs/r4"); ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--gpu", type=float, default=0.29, help="largest share of the GPU memory"); ap.add_argument("--wide", action="store_true", help="round 4c: stronger weight decays"); ap.add_argument("--group", type=int, default=-1, help="only this group of heads, to fit in memory; images and batches do not depend on it"); a = ap.parse_args(); os.makedirs(a.dir, exist_ok=True); torch.cuda.set_per_process_memory_fraction(a.gpu); HP = WIDE if a.wide else HP
    tok = X.Tokens(a.backbone); d = X.Pack(a.dataset, "train", tok.hi); y = d.y; C = int(y.max()) + 1; H = heads(tok.cost); names = a.only or [n for n in H if a.group < 0 or n in GROUPS[a.group]]; r = np.random.default_rng(a.seed); val = np.zeros(len(y), bool)
    for c in range(C): i = r.permutation(np.flatnonzero(y == c)); val[i[:max(1, round(len(i) * 0.2))]] = True
    tr, va = np.flatnonzero(~val), np.flatnonzero(val); mu, sd = X.scale(tok, d, np.sort(r.permutation(tr)[:1500]), a.workers); D = mu.shape[-1]; norm = lambda t: (t.float() - mu) / sd; bpe = len(tr) // 128; total = a.epochs * bpe; t0 = time.time()
    print(f"{a.dataset}_{a.backbone} design: {len(tr)} train, {len(va)} held out, {C} classes, {total} steps, {len(names)} heads x {len(HP)}", flush=True); runs = {n: A.Runs(lambda: H[n][0](D, C), HP, total, "cuda") for n in names}; g = torch.Generator("cuda").manual_seed(a.seed)
    B = [p[b * 128:(b + 1) * 128] for _ in range(a.epochs) for p in [r.permutation(tr)] for b in range(bpe)]
    for t, (*v, yb) in enumerate(X.loader(d, B[:a.max_steps or None], a.workers), 1):
        x = norm(tok(v, torch.rand(len(yb), device="cuda", generator=g) < 0.5)); yb = yb.cuda(); [q.step(x, yb) for q in runs.values()]
        if t in (10, 30) or t % 200 == 0: torch.cuda.synchronize(); print(f"  step {t}/{total} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    if a.max_steps: return
    out = {n: [] for n in names}
    with torch.no_grad():
        [q.base.eval() for q in runs.values()]
        for *v, yb in X.loader(d, [va[i:i + 128] for i in range(0, len(va), 128)], a.workers):
            x = norm(tok(v)); yb = yb.cuda()
            for n, q in runs.items(): o = q.E(q.P, x); l = o.log_softmax(-1); out[n].append(((o.argmax(-1) == yb.view(1, -1, 1)).cpu(), -(l.exp() * l).sum(-1).cpu()))
    res, keep = {}, {}
    for n in names:
        ok, Hn = (torch.cat([o[i] for o in out[n]], 1) for i in (0, 1)); f = ok[:, :, -1].float().mean(1); j = int(f.argmax()); cs, ac = policy(ok[j], Hn[j], H[n][1], [0, 1, 2]); b = {q: round(at(cs, ac, q), 2) for q in (1.25, 1.5, 1.86, 2.5)}; full = round(float(f[j]) * 100, 2)
        res[n] = {"rule": round(float(np.mean([*b.values(), full])), 3), "full": full, "stages": [round(float(ok[j, :, k].float().mean()) * 100, 2) for k in range(3)], "budget": b, "lr": HP[j][0], "wd": HP[j][1], "params": runs[n].n, "all": [round(float(q) * 100, 2) for q in f]}; keep[n] = ok[j].numpy(); keep[n + " | H"] = Hn[j].numpy().astype(np.float16); print(f"{a.dataset} {n:20s} {res[n]}", flush=True)
    out = f"{a.dir}/design_{a.dataset}_{a.backbone}_{a.seed}"; other = f"{a.dir}/part{1 - a.group}_{a.dataset}_{a.backbone}_{a.seed}"; mine = f"{a.dir}/{"wide" if a.wide else "part"}{a.group}_{a.dataset}_{a.backbone}_{a.seed}" if a.group >= 0 else out
    np.savez_compressed(mine + ".npz", **keep); json.dump(res, open(mine + ".json", "w"), indent=1)
    if a.group in (0, 1) and os.path.exists(other + ".json"): np.savez_compressed(out + ".npz", **keep, **np.load(other + ".npz")); json.dump(res | json.load(open(other + ".json")), open(out + ".json", "w"), indent=1)

if __name__ == "__main__": main()
