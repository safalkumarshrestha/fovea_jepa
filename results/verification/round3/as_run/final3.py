"""Round 3 evaluation (see PLAN.md). The frozen backbone runs on the original photographs (standard resize and centre crop), heads see every patch token.
tune:  all heads on 80% of the training images, 10 settings each, the best is picked on the other 20%; the exit threshold comes from the same images.
final: the picked setting on all training images, 5 seeds (own initialisation, own batches), then ONE pass over the test set."""
import argparse, io, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
sys.path[:0] = ["data/logs", "benchmarks/verification"]
import attend as A, extract_features as E
from fair_compare import PaperCortex
from improve import policy
SEEDS = (42, 100, 2026, 7, 1234); HP = [(lr, wd) for lr in (1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2) for wd in (0.03, 0.3)]
BB = {"dinov2": ("dinov2_vits14", "imagenet", 308, (16, 16, 22), 1.858), "clip": ("vit_base_patch16_clip_224.openai", "clip", 304, (14, 14, 19), 1.848)}

class CFC(PaperCortex):
    """The original two-view head on 16 averaged patches per view, with the exit of the released code."""
    def __init__(s, D, C): super().__init__(D, C, 2)
    def toks(s, x): return torch.stack([E.pool(x[:, A.VC[v]][:, 3], x[:, A.VP[v]]) for v in (0, 1)], 1)
    def stages(s, x): t = s.toks(x); o, l0, _ = s.parts(t); return torch.stack([s.h(s.res(s.g(t[:, 0]))), o], 1)
    def conf(s, x): t = s.toks(x); o, l0, _ = s.parts(t); return torch.stack([l0, o], 1)
    def loss(s, x, y): return super().loss(s.toks(x), y)

class LateExit(A.LateAttn):
    """One attentive probe per view, averaged logits, readable after every view (so it can exit early like our head)."""
    def stages(s, x): l = s.ls(x); return torch.stack([l[:, :k].mean(1) for k in (1, 2, 3)], 1)

def heads(hi):
    a = [1, 2, 2 + hi]; H = {  # name: (constructor, cost after every stage)
        "attn 224 m32": (lambda D, C: A.Probe(D, C, [0], 32), a[:1]), "attn 308 m32": (lambda D, C: A.Probe(D, C, [2], 32), [hi]), "attn+mlp 308 m32": (lambda D, C: A.Probe(D, C, [2], 32, True), [hi]),
        "attn 3-view m64": (lambda D, C: A.Probe(D, C, [0, 1, 2], 64), a[2:]), "attn+mlp 3-view m32": (lambda D, C: A.Probe(D, C, [0, 1, 2], 32, True), a[2:]), "attn late ensemble m32": (lambda D, C: LateExit(D, C, 32), a), "attn late ensemble m64": (lambda D, C: LateExit(D, C, 64), a),
        "CFC 2-view": (CFC, a[:2]), "FoveaCascade-S": (lambda D, C: A.Current(D, C, prefix=True, lg=0.2), a)}
    for n, f in A.CAND_B.items():
        if n.startswith("new"): H[n] = (f, a)
    return H

class Pack(Dataset):
    def __init__(s, ds, split, hi): z = np.load(f"data/pack/{ds}__{split}.npz"); s.off, s.y, s.p, s.hi, s.f = z["off"], z["y"], f"data/pack/{ds}__{split}.bin", hi, None
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        if s.f is None: s.f = np.memmap(s.p, np.uint8, "r")
        im = Image.open(io.BytesIO(s.f[s.off[i]:s.off[i + 1]].tobytes())).convert("RGB"); w, h = im.size; q = min(w, h) * 224 / 256  # the views of extract_standard_crop.py
        cut = lambda f, o: torch.from_numpy(np.array(im.resize((o, o), 3, box=((w - q * f) / 2, (h - q * f) / 2, (w + q * f) / 2, (h + q * f) / 2)))).permute(2, 0, 1); return cut(1, 224), cut(.72, 224), cut(1, s.hi), int(s.y[i])

class Tokens:
    """Frozen backbone: all patches of the three views, each view followed by the CLS tokens of the last four blocks (the layout of attend.py)."""
    def __init__(s, bb):
        n, norm, s.hi, g, s.cost = BB[bb]; s.m = E.load_backbone(n).cuda(); s.mean, s.std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in E.NORMS[norm]); A.HP = list(g); A.VP, A.VC, o = [], [], 0
        for q in g: A.VP.append(slice(o, o + q * q)); A.VC.append(slice(o + q * q, o + q * q + 4)); o += q * q + 4
        s.T = o; A.COST = [1, 2, 2 + s.cost]
    @torch.inference_mode()
    def __call__(s, views, flip=None, bs=128):
        out = []
        for x in views:
            t = []
            for i in range(0, len(x), bs):
                z = (x[i:i + bs].cuda(non_blocking=True).float() / 255 - s.mean) / s.std
                if flip is not None: z = torch.where(flip[i:i + bs].view(-1, 1, 1, 1), z.flip(-1), z)
                with torch.autocast("cuda", dtype=torch.float16): c, p, c4 = E.encode(s.m, z)
                t.append(torch.cat([p.half(), c4.half()], 1))
            out.append(torch.cat(t))
        t = torch.cat(out, 1); assert t.shape[1] == s.T, t.shape; return t.clone()

def loader(d, batches, workers): return DataLoader(d, batch_sampler=batches, num_workers=workers, pin_memory=True, prefetch_factor=2)

def scale(tok, d, idx, workers):
    """Mean and scale of the patches of every view and of every CLS token, from 1,500 training images."""
    n = sq = 0; G = A.VP + [slice(k, k + 1) for v in A.VC for k in range(v.start, v.stop)]
    for *v, _ in loader(d, [idx[i:i + 128] for i in range(0, len(idx), 128)], workers): t = tok(v).float(); n = n + t.sum(0, dtype=torch.float64); sq = sq + (t.double() ** 2).sum(0)
    mu, sd = torch.zeros(1, tok.T, t.shape[-1], device="cuda"), torch.ones(1, tok.T, t.shape[-1], device="cuda")
    for q in G: c = len(idx) * (q.stop - q.start); m = n[q].sum(0) / c; mu[:, q], sd[:, q] = m.float(), ((sq[q].sum(0) - c * m ** 2) / (c - 1)).sqrt().float()
    return mu, sd

def threshold(ok, H, cost):
    """Largest shared entropy threshold that stays within 0.1 points of using all views, on held-out training images."""
    full = ok[:, -1].mean(); best = -1.0
    for t in np.unique(np.quantile(H[:, :-1], np.linspace(0, 1, 400))):
        a = ok[:, -1].astype(float)
        for k in reversed(range(len(cost) - 1)): a = np.where(H[:, k] <= t, ok[:, k], a)
        if a.mean() >= full - 0.001: best = float(t)
    return best

def exits(ok, H, cost, t):
    a, c = ok[:, -1].astype(float), np.full(len(ok), cost[-1], float)
    for k in reversed(range(len(cost) - 1)): e = H[:, k] <= t; a, c = np.where(e, ok[:, k], a), np.where(e, cost[k], c)
    return a, c

def main():
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["tune", "final"]); ap.add_argument("dataset"); ap.add_argument("--backbone", default="dinov2", choices=list(BB)); ap.add_argument("--heads", nargs="+", required=True); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--dir", default="data/logs/final3"); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--max_steps", type=int, default=0, help="stop early, for timing only"); a = ap.parse_args(); os.makedirs(a.dir, exist_ok=True)
    key = f"{a.dataset}_{a.backbone}"; tok = Tokens(a.backbone); d = Pack(a.dataset, "train", tok.hi); y = d.y; C = int(y.max()) + 1; H = heads(tok.cost); names = a.heads; tf = f"{a.dir}/tune_{key}.json"; r = np.random.default_rng(100); val = np.zeros(len(y), bool)
    for c in range(C): i = r.permutation(np.flatnonzero(y == c)); val[i[:max(1, round(len(i) * 0.2))]] = True
    tr = np.flatnonzero(~val) if a.mode == "tune" else np.arange(len(y)); mu, sd = scale(tok, d, np.sort(np.random.default_rng(5).permutation(tr)[:1500]), a.workers); D = mu.shape[-1]; norm = lambda t: (t.float() - mu) / sd; bpe = len(tr) // 128; total = a.epochs * bpe; t0 = time.time(); step = 0
    print(f"{key} {a.mode}: {len(tr)} training images, {C} classes, {total} steps, {len(names)} heads", flush=True)
    if a.mode == "tune":
        runs = {n: A.Runs(lambda: H[n][0](D, C), HP, total, "cuda") for n in names}; batches = [p[b * 128:(b + 1) * 128] for _ in range(a.epochs) for p in [r.permutation(tr)] for b in range(bpe)]; g = torch.Generator("cuda").manual_seed(1)
        for *v, yb in loader(d, batches[:a.max_steps or None], a.workers):
            x = norm(tok(v, torch.rand(len(yb), device="cuda", generator=g) < 0.5)); yb = yb.cuda(); step += 1
            for q in runs.values(): q.step(x, yb)
            if step in (30, total // 4, total // 2): print(f"  step {step}/{total} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        va = np.flatnonzero(val); out = {n: [] for n in names}
        with torch.no_grad():
            for q in runs.values(): q.base.eval()
            for *v, yb in loader(d, [va[i:i + 128] for i in range(0, len(va), 128)], a.workers):
                x = norm(tok(v)); yb = yb.cuda()
                for n, q in runs.items(): o = q.E(q.P, x); l = o.log_softmax(-1); out[n].append(((o.argmax(-1) == yb.view(1, -1, 1)).cpu(), -(l.exp() * l).sum(-1).cpu()))
        res = json.load(open(tf)) if os.path.exists(tf) else {}
        for n in names:
            ok, Hn = (torch.cat([o[i] for o in out[n]], 1).numpy() for i in (0, 1)); f = ok[:, :, -1].mean(1); j = int(f.argmax()); cost = H[n][1]
            res[n] = {"val": round(f[j] * 100, 2), "lr": HP[j][0], "wd": HP[j][1], "params": runs[n].n, "all": np.round(f * 100, 2).tolist(), "stages": np.round(ok[j].mean(0) * 100, 2).tolist()} | ({"theta": threshold(ok[j], Hn[j], cost)} if len(cost) > 1 else {}); print(f"{key} {n:26s} {res[n]}", flush=True)
        if not a.max_steps: json.dump(res, open(tf, "w"), indent=1)
        return
    tune = json.load(open(tf)); rf = f"{a.dir}/final_{key}"; res, cor = (json.load(open(rf + ".json")), dict(np.load(rf + ".npz"))) if os.path.exists(rf + ".json") else ({}, {})
    if [n for n in names if n in res]: raise SystemExit("already tested, a test set is used once: " + str([n for n in names if n in res]))
    K = len(SEEDS); M = {}; warm = max(1, total // 10); sched = lambda t: (t + 1) / warm if t + 1 <= warm else 0.5 * (1 + math.cos(math.pi * (t + 1 - warm) / max(1, total - warm)))
    for n in names:
        for s in SEEDS: torch.manual_seed(s); m = H[n][0](D, C).cuda().train(); o = torch.optim.AdamW(m.parameters(), lr=tune[n]["lr"], weight_decay=tune[n]["wd"], fused=True); M[n, s] = (m, o, torch.optim.lr_scheduler.LambdaLR(o, sched))
    # every group of 5 batches is shared by the seeds, but each seed splits it into batches in its own way
    big = [p[b * 128 * K:(b + 1) * 128 * K] for _ in range(a.epochs) for p in [r.permutation(tr)] for b in range(math.ceil(bpe / K))]; g = torch.Generator("cuda").manual_seed(2); gs = [torch.Generator("cuda").manual_seed(s) for s in SEEDS]
    big = big[:math.ceil(a.max_steps / K)] if a.max_steps else big; it = iter(loader(d, [b[j:j + 128] for b in big for j in range(0, len(b), 128)], a.workers))  # small pieces, so that little is held in main memory
    for q in big:
        T, yb = [], []
        for _ in range(0, len(q), 128): *v, z = next(it); T.append(tok(v, torch.rand(len(z), device="cuda", generator=g) < 0.5)); yb.append(z.cuda(non_blocking=True))
        T, yb = torch.cat(T), torch.cat(yb); P = [torch.randperm(len(yb), device="cuda", generator=q) for q in gs]
        for b in range(len(yb) // 128):
            if step >= total: break
            step += 1
            for k, s in enumerate(SEEDS):
                i = P[k][b * 128:(b + 1) * 128]; x = norm(T[i]); yy = yb[i]
                for n in names: m, o, l = M[n, s]; o.zero_grad(set_to_none=True); m.loss(x, yy).backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step(); l.step()
        if step // (128) != (step - 5) // 128 and step < 140 or step == total: print(f"  step {step}/{total} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    if a.max_steps: print(f"timing only: {step} steps in {time.time() - t0:.0f}s"); return
    te = Pack(a.dataset, "test", tok.hi); out = {n: [[] for _ in SEEDS] for n in names}
    with torch.no_grad():
        for m, _, _ in M.values(): m.eval()
        for *v, yb in loader(te, [np.arange(i, min(i + 128, len(te))) for i in range(0, len(te), 128)], a.workers):
            x = norm(tok(v)); yb = yb.cuda()
            for n in names:
                for k, s in enumerate(SEEDS): m = M[n, s][0]; o = m.stages(x); l = (m.conf(x) if hasattr(m, "conf") else o).log_softmax(-1); out[n][k].append(((o.argmax(-1) == yb.view(-1, 1)).cpu(), -(l.exp() * l).sum(-1).cpu()))
    for n in names:
        ok, Hn = (np.stack([torch.cat([o[i] for o in q]).numpy() for q in out[n]]) for i in (0, 1)); cost = H[n][1]; acc = ok[:, :, -1].mean(1) * 100; e = {"test": [round(acc.mean(), 2), round(acc.std(ddof=1), 2)], "stages": np.round(ok.mean((0, 1)) * 100, 2).tolist(), "cost": cost} | {k: tune[n][k] for k in ("lr", "wd", "params", "val")}; cor[n] = ok; cor[n + " | H"] = Hn.astype(np.float16)
        if len(cost) > 1: q = [exits(ok[k], Hn[k], cost, tune[n]["theta"]) for k in range(K)]; e["exit"] = {"theta": tune[n]["theta"], "test": round(float(np.mean([z[0].mean() for z in q])) * 100, 2), "cost": round(float(np.mean([z[1].mean() for z in q])), 3)}
        res[n] = e; print(f"{key} {n:26s} {e}", flush=True)
    np.savez_compressed(rf + ".npz", **cor); json.dump(res, open(rf + ".json", "w"), indent=1)

if __name__ == "__main__": main()
