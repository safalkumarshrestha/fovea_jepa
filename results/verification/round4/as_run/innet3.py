"""ImageNet-1k part of the round 3 evaluation (protocol in PLAN.md). Same views, heads, losses and exit rule as final3.py; larger batches, fewer epochs, three seeds, checkpoints.
tune:  every head with 10 settings on a class-balanced part of the training images; the setting and the exit threshold come from other training images.
final: the chosen setting on all training images, then one pass over the validation images and, without retraining, over ImageNet-V2, -R and -A."""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn
sys.path[:0] = ["data/logs", "benchmarks/verification"]
import attend as A, final3 as X
SEEDS = (42, 100, 2026); HP = X.HP
HEADS = ["new m32 last", "attn late ensemble m32", "attn late ensemble m64", "attn+mlp 3-view m32", "attn 3-view m64", "attn+mlp 308 m32", "attn 308 m32", "attn 224 m32", "FoveaCascade-S", "CFC 2-view", "linear 224", "linear 3-view"]

def heads(): H = X.heads(1.858); H["linear 224"] = (lambda D, C: A.Lin(D, C, [0], False), [1]); H["linear 3-view"] = (lambda D, C: A.Lin(D, C, [0, 1, 2], True), [3.858]); return H

class Runs(A.Runs):
    """A.Runs with the gradient of a large batch summed over small parts, to fit in memory."""
    def __init__(s, *a, part=128):
        super().__init__(*a); one = s.G
        def acc(P, x, y):
            g, n = None, len(y)
            for i in range(0, n, part):
                q = one(P, x[i:i + part], y[i:i + part]); w = len(y[i:i + part]) / n
                g = {k: v * w for k, v in q.items()} if g is None else {k: g[k].add_(v, alpha=w) for k, v in q.items()}
            return g
        s.G = acc

def split(y, per, hold):
    """hold images per class for choosing, per other images per class for tuning; both from the training images."""
    r = np.random.default_rng(100); va, tr = [], []
    for c in range(int(y.max()) + 1): i = r.permutation(np.flatnonzero(y == c)); va.append(i[:hold]); tr.append(i[hold:hold + per])
    return np.concatenate(tr), np.concatenate(va)

class Pack(X.Pack):
    """Same pixels as X.Pack, kept as height x width x colour until they are on the GPU (faster to collect into batches)."""
    def __getitem__(s, i):
        im = X.Image.open(X.io.BytesIO(X.pool.read(s.p, s.off[i], s.end[i]))).convert("RGB"); w, h = im.size; q = min(w, h) * 224 / 256
        cut = lambda f, o: np.asarray(im.resize((o, o), 3, box=((w - q * f) / 2, (h - q * f) / 2, (w + q * f) / 2, (h + q * f) / 2))); return cut(1, 224), cut(.72, 224), cut(1, s.hi), int(s.y[i])

def collate(b): return [torch.from_numpy(np.stack(v)) for v in list(zip(*b))[:3]] + [torch.tensor([x[3] for x in b])]
def loader(d, batches, workers):
    for *v, y in X.DataLoader(d, batch_sampler=batches, num_workers=workers, pin_memory=True, prefetch_factor=2, collate_fn=collate): yield *[x.permute(0, 3, 1, 2) for x in v], y

def stream(d, groups, workers, tok, g):
    """Tokens of whole groups of images, read in pieces of 128, mirrored at random."""
    it = iter(loader(d, [q[j:j + 128] for q in groups for j in range(0, len(q), 128)], workers))
    for q in groups:
        T, Y, n = None, [], 0
        for _ in range(0, len(q), 128):
            *v, z = next(it); t = tok(v, torch.rand(len(z), device="cuda", generator=g) < 0.5)
            if T is None: T = torch.empty(len(q), *t.shape[1:], dtype=t.dtype, device="cuda")
            T[n:n + len(z)] = t; n += len(z); Y.append(z.cuda(non_blocking=True))
        yield T, torch.cat(Y)

def entropy(o): l = o.float().log_softmax(-1); return -(l.exp() * l).sum(-1)

def main():
    open("/proc/self/oom_score_adj", "w").write("1000"); torch.backends.cuda.matmul.allow_tf32 = True
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["tune", "final"]); ap.add_argument("--dataset", default="imagenet"); ap.add_argument("--heads", nargs="+", default=HEADS); ap.add_argument("--dir", default="data/logs/innet3"); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--per", type=int, default=250, help="tune: images per class"); ap.add_argument("--hold", type=int, default=20); ap.add_argument("--tune_epochs", type=int, default=2); ap.add_argument("--part", type=int, default=128); ap.add_argument("--fpart", type=int, default=512, help="final: the gradient of a batch is summed over parts of this size, to fit in memory")
    ap.add_argument("--classes", type=int, default=0); ap.add_argument("--max_steps", type=int, default=0, help="timing only"); ap.add_argument("--tests", nargs="+", default=["imagenet", "imagenet_v2", "imagenet_r", "imagenet_a"]); a = ap.parse_args(); os.makedirs(a.dir, exist_ok=True)
    tok = X.Tokens("dinov2"); d = Pack(a.dataset, "train", tok.hi); y = d.y; C = a.classes or int(y.max()) + 1; H = heads(); names = a.heads; tf = f"{a.dir}/tune.json"; sf = f"{a.dir}/scale.pt"; t0 = time.time()
    tr, va = split(y, a.per, a.hold); tr = tr if a.mode == "tune" else np.arange(len(y))
    if os.path.exists(sf) and not a.max_steps: mu, sd = torch.load(sf, map_location="cuda")
    else:
        mu, sd = X.scale(tok, X.Pack(a.dataset, "train", tok.hi), np.sort(np.random.default_rng(5).permutation(split(y, a.per, a.hold)[0])[:1500]), a.workers)
        if not a.max_steps: torch.save((mu, sd), sf)
    D = mu.shape[-1]; norm = lambda t: (t.float() - mu) / sd; say = lambda *q: print(*q, flush=True)
    if a.mode == "tune":
        bpe = len(tr) // a.bs; total = a.tune_epochs * bpe; r = np.random.default_rng(7); groups = [p[b * a.bs:(b + 1) * a.bs] for _ in range(a.tune_epochs) for p in [r.permutation(tr)] for b in range(bpe)]; g = torch.Generator("cuda").manual_seed(1)
        say(f"tune: {len(tr)} images, {len(va)} held out, {C} classes, {total} steps of {a.bs}, {len(names)} heads x {len(HP)} settings"); runs = {n: Runs(lambda: H[n][0](D, C), HP, total, "cuda", part=a.part) for n in names}
        for t, (T, yb) in enumerate(stream(d, groups[:a.max_steps or None], a.workers, tok, g), 1):
            x = norm(T); [q.step(x, yb) for q in runs.values()]
            if t in (5, 20) or t % 100 == 0 or t == a.max_steps: torch.cuda.synchronize(); say(f"  step {t}/{total} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        if a.max_steps: return
        out = {n: [] for n in names}; [q.base.eval() for q in runs.values()]
        with torch.no_grad():
            for *v, yb in loader(d, [va[i:i + 128] for i in range(0, len(va), 128)], a.workers):
                x = norm(tok(v)); yb = yb.cuda()
                for n, q in runs.items(): o = q.E(q.P, x); out[n].append(((o.argmax(-1) == yb.view(1, -1, 1)).cpu(), entropy(o).cpu()))
        res = {}
        for n in names:
            ok, Hn = (torch.cat([o[i] for o in out[n]], 1).numpy() for i in (0, 1)); f = ok[:, :, -1].mean(1); j = int(f.argmax()); cost = H[n][1]
            res[n] = {"val": round(float(f[j]) * 100, 2), "lr": HP[j][0], "wd": HP[j][1], "params": runs[n].n, "all": np.round(f * 100, 2).tolist(), "stages": np.round(ok[j].mean(0) * 100, 2).tolist()} | ({"theta": X.threshold(ok[j], Hn[j], cost)} if len(cost) > 1 else {}); say(n, res[n])
        json.dump(res, open(tf, "w"), indent=1); say(f"tune done {time.time() - t0:.0f}s"); return
    if os.path.exists(f"{a.dir}/final.json"): raise SystemExit("already tested, a test set is used once")
    tune = json.load(open(tf)) if not a.max_steps else {n: {"lr": 1e-3, "wd": 0.03} for n in names}; K = len(SEEDS); G = a.bs * K; gpe = len(tr) // G; total = a.epochs * gpe * K; warm = max(1, total // 10); M = {}
    sched = lambda t: (t + 1) / warm if t + 1 <= warm else 0.5 * (1 + math.cos(math.pi * (t + 1 - warm) / max(1, total - warm)))
    for n in names:
        for s in SEEDS: torch.manual_seed(s); m = H[n][0](D, C).cuda().train(); o = torch.optim.AdamW(m.parameters(), lr=tune[n]["lr"], weight_decay=tune[n]["wd"], fused=True); M[n, s] = (m, o, torch.optim.lr_scheduler.LambdaLR(o, sched))
    ck = f"{a.dir}/state.pt"; e0 = 0
    if os.path.exists(ck) and not a.max_steps:
        S = torch.load(ck, map_location="cpu"); e0 = S["epoch"]
        for k, (m, o, l) in M.items(): m.load_state_dict(S["m"][k]); o.load_state_dict(S["o"][k]); l.load_state_dict(S["l"][k])
        del S; say(f"resumed after epoch {e0}")
    say(f"final: {len(tr)} images, {C} classes, {total} steps of {a.bs}, {len(names)} heads x {K} seeds"); step = e0 * gpe * K
    for e in range(e0, a.epochs):  # every group of 3 batches is shared by the seeds, but each seed splits it into batches in its own way
        p = np.random.default_rng(1000 + e).permutation(tr); groups = [p[b * G:(b + 1) * G] for b in range(gpe)]; groups = groups[:math.ceil(a.max_steps / K)] if a.max_steps else groups; g = torch.Generator("cuda").manual_seed(2000 + e); gs = [torch.Generator("cuda").manual_seed(s * 100 + e) for s in SEEDS]; torch.manual_seed(3000 + e)
        for T, yb in stream(d, groups, a.workers, tok, g):
            P = [torch.randperm(G, device="cuda", generator=q) for q in gs]
            for b in range(K):
                step += 1
                for k, s in enumerate(SEEDS):
                    i = P[k][b * a.bs:(b + 1) * a.bs]; x = norm(T[i]); yy = yb[i]
                    for n in names: m, o, l = M[n, s]; o.zero_grad(set_to_none=True); [(m.loss(x[j:j + a.fpart], yy[j:j + a.fpart]) * (len(yy[j:j + a.fpart]) / len(yy))).backward() for j in range(0, len(yy), a.fpart)]; nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step(); l.step()
            if step % (100 * K) == 0 or a.max_steps: torch.cuda.synchronize(); say(f"  step {step}/{total} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        if a.max_steps: return
        torch.save({"epoch": e + 1, "m": {k: v[0].state_dict() for k, v in M.items()}, "o": {k: v[1].state_dict() for k, v in M.items()}, "l": {k: v[2].state_dict() for k, v in M.items()}}, ck + ".tmp"); os.replace(ck + ".tmp", ck); say(f"epoch {e + 1}/{a.epochs} saved {time.time() - t0:.0f}s")
    [m.eval() for m, _, _ in M.values()]; res = {n: {k: tune[n].get(k) for k in ("lr", "wd", "params", "val")} | {"cost": H[n][1]} for n in names}; cor = {}
    for ds in a.tests:
        te = Pack(ds, "test", tok.hi); keep = torch.from_numpy(np.unique(te.y)).cuda(); mask = torch.full((C,), -1e4, device="cuda"); mask[keep] = 0; out = {k: [] for k in M}  # -R and -A have 200 of the classes; only those can be answered, as usual
        with torch.no_grad():
            for *v, yb in loader(te, [np.arange(i, min(i + 128, len(te))) for i in range(0, len(te), 128)], a.workers):
                x = norm(tok(v)); yb = yb.cuda()
                for k, (m, _, _) in M.items(): o = m.stages(x) + mask; q = m.conf(x) + mask if hasattr(m, "conf") else o; out[k].append(((o.argmax(-1) == yb.view(-1, 1)).cpu(), entropy(q).cpu()))
        for n in names:
            ok, Hn = (np.stack([torch.cat([o[i] for o in out[n, s]]).numpy() for s in SEEDS]) for i in (0, 1)); cost = H[n][1]; acc = ok[:, :, -1].mean(1) * 100; r = {"test": [round(float(acc.mean()), 2), round(float(acc.std(ddof=1)), 2)], "stages": np.round(ok.mean((0, 1)) * 100, 2).tolist()}; cor[f"{ds} | {n}"] = ok; cor[f"{ds} | {n} | H"] = Hn.astype(np.float16)
            if len(cost) > 1: q = [X.exits(ok[k], Hn[k], cost, tune[n]["theta"]) for k in range(K)]; r["exit"] = {"theta": tune[n]["theta"], "test": round(float(np.mean([z[0].mean() for z in q])) * 100, 2), "cost": round(float(np.mean([z[1].mean() for z in q])), 3)}
            res[n][ds] = r; say(ds, n, r)
        np.savez_compressed(f"{a.dir}/final.npz", **cor)
    json.dump(res, open(f"{a.dir}/final.json", "w"), indent=1); say(f"final done {time.time() - t0:.0f}s")

if __name__ == "__main__": main()
