"""Round 3 design search. TRAINING images only (20% held out, two splits); never opens a test split. All candidates see the same batches in one pass over the
full patch tokens, with the same mirrored images and the same tuning grid. Token layout: 256 patches + 4 CLS (g224), 256 + 4 (c224), 484 + 4 (g308); CLS order: blocks -4,-3,-2,-1."""
import argparse, copy, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.func import functional_call, grad, stack_module_state, vmap
sys.path.insert(0, "benchmarks/verification")
from fair_compare import RMS, Hybrid, ce
from improve import Staged, at, policy
VP, VC, HP = [slice(0, 256), slice(260, 516), slice(520, 1004)], [slice(256, 260), slice(516, 520), slice(1004, 1008)], [16, 16, 22]; COST = [1, 2, 3.858]
ln = lambda x: F.layer_norm(x, x.shape[-1:])

class Pool(nn.Module):
    """m learned queries attend over all patches; each query keeps D/m projected channels (efficient probing). One query per head equals a standard attentive probe's cross-attention."""
    def __init__(s, D, m, V=3): super().__init__(); s.q = nn.Parameter(torch.randn(m, D) * 0.02); s.e = nn.Parameter(torch.zeros(V, m, D)); s.b = nn.Parameter(torch.zeros(V, m)); s.o = nn.Parameter(torch.randn(m, D, D // m) * D ** -0.5); s.t = nn.Parameter(torch.tensor(1.0))
    def forward(s, ps):  # ps: list of (patches, view). The view changes the queries, never the patches, so the patches stay shared between runs (memory)
        a = torch.cat([ln(p) @ (s.q + s.e[v]).T * s.t + s.b[v] for p, v in ps], 1).softmax(1); z, k = 0, 0
        for p, _ in ps: z = z + torch.einsum("btm,btd->bmd", a[:, k:k + p.shape[1]], p); k += p.shape[1]
        return torch.einsum("bmd,mde->bme", z, s.o).flatten(1)

class Lin(nn.Module):  # linear probe on CLS (+ mean patch) of the chosen views
    def __init__(s, D, C, views, mean): super().__init__(); s.v, s.mean = views, mean; s.f = nn.Linear(D * len(views) * (1 + mean), C); s.d = nn.Dropout(0.2)
    def stages(s, x): return s.f(s.d(torch.cat([z for v in s.v for z in ([x[:, VC[v]][:, 3]] + ([x[:, VP[v]].mean(1)] if s.mean else []))], -1))).unsqueeze(1)
    def loss(s, x, y): return ce(s.stages(x)[:, 0], y)

class Probe(nn.Module):  # attentive probe over the patches (and last CLS) of the chosen views together; mlp=True adds the usual transformer MLP block
    def __init__(s, D, C, views, m, mlp=False, layers=1):
        super().__init__(); s.v = views; s.l = layers; s.p = Pool(D, m); s.d = nn.Dropout(0.2); s.f = nn.Linear(D, C); s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)) if mlp else None
    def stages(s, x):
        z = s.p([(torch.cat([x[:, VP[v]], x[:, VC[v]][:, 4 - s.l:]], 1), v) for v in s.v])
        if s.mlp is not None: z = z + s.mlp(ln(z))
        return s.f(s.d(ln(z))).unsqueeze(1)
    def loss(s, x, y): return ce(s.stages(x)[:, 0], y)

class LateAttn(nn.Module):  # one attentive probe per view with its own classifier, averaged logits
    def __init__(s, D, C, m): super().__init__(); s.m = nn.ModuleList([Probe(D, C, [v], m) for v in range(3)])
    def ls(s, x): return torch.cat([q.stages(x) for q in s.m], 1)
    def stages(s, x): return s.ls(x).mean(1, keepdim=True)
    def loss(s, x, y): l = s.ls(x); return ce(l.mean(1), y) + 0.5 * sum(ce(l[:, i], y) for i in range(3)) / 3

class Current(Staged):  # FoveaCascade-S: 16 averaged patches per view
    def toks(s, x):
        g = [F.adaptive_avg_pool2d(x[:, VP[v]].transpose(1, 2).unflatten(2, (HP[v], HP[v])), 4).flatten(2).transpose(1, 2) for v in range(3)]
        return torch.stack([torch.cat([x[:, VC[v]][:, 3:], g[v], x[:, VC[v]][:, :3]], 1) for v in range(3)], 1)
    def stages(s, x): return super().stages(s.toks(x))[0]
    def loss(s, x, y): s2 = super(); t = s.toks(x); st, ls = s2.stages(t); return staged_loss(st, ls, y, s.kd)

def staged_loss(st, ls, y, kd):
    o = st[:, -1]; V = ls.shape[1]; t = (o.detach() / 2).softmax(-1); kl = lambda l: F.kl_div((l / 2).log_softmax(-1), t, reduction="sum") * 4 / len(y)
    return ce(o, y) + 0.5 * sum(ce(ls[:, i], y) for i in range(V)) / V + kd * sum(kl(ls[:, i]) for i in range(V)) / V + sum(0.5 * ce(st[:, k], y) + kd * kl(st[:, k]) for k in range(1, V - 1))

class Attend(nn.Module):
    """New head: every view gives CLS tokens of four blocks, the mean patch and m attention-pooled patch summaries; one classifier shared by all views; logits are fused after each view."""
    def __init__(s, D, C, m=8, r=64, kd=0.1, inter=True, drop=0.2, joint=False, head="hybrid"):
        super().__init__(); s.inter, s.kd = inter, kd; d = D * (6 if inter else 3); s.p = Pool(D, m); s.lg = nn.Parameter(torch.full((3, 1), 0.2)); s.d = nn.Dropout(drop); s.h = Hybrid(d, C) if head == "hybrid" else nn.Linear(d, C)
        s.r = nn.Sequential(RMS(d), nn.Linear(d, r, bias=False), nn.GELU(), nn.Linear(r, d, bias=False)) if r else None
        if r: nn.init.zeros_(s.r[-1].weight)
        s.b = nn.Parameter(torch.tensor([0.5, 0., 0.])); s.t = nn.Parameter(torch.ones(3)); s.j = nn.Parameter(torch.zeros(3)) if joint else None
    def both(s, x):
        ls, us = [], []
        for v in range(3):
            p, c = x[:, VP[v]], x[:, VC[v]]; u = [c[:, 3], p.mean(1), s.p([(p, v)])] + ([(c[:, :3] * s.lg).flatten(1)] if s.inter else []); u = s.d(torch.cat(u, -1)); u = u + s.r(u) if s.r is not None else u; us.append(u); ls.append(s.h(u))
        ls = torch.stack(ls, 1); st = [ls[:, 0]]
        for k in (2, 3):
            o = (s.b[:k].softmax(0).view(1, -1, 1) * ls[:, :k]).sum(1)
            if s.j is not None: g = torch.sigmoid(s.j[k - 1]); o = (1 - g) * o + g * s.h(sum(us[:k]) / k)  # also classify the averaged feature
            st.append(s.t[k - 1] * o)
        return torch.stack(st, 1), ls
    def stages(s, x): return s.both(x)[0]
    def loss(s, x, y): st, ls = s.both(x); return staged_loss(st, ls, y, s.kd)

CAND = {"linear 224": lambda D, C: Lin(D, C, [0], False), "linear 3-view": lambda D, C: Lin(D, C, [0, 1, 2], True), "attn 224 m8": lambda D, C: Probe(D, C, [0], 8), "attn 308 m8": lambda D, C: Probe(D, C, [2], 8), "attn 3-view m8": lambda D, C: Probe(D, C, [0, 1, 2], 8),
        "attn 3-view m32": lambda D, C: Probe(D, C, [0, 1, 2], 32), "attn+mlp 308 m12": lambda D, C: Probe(D, C, [2], 12, True), "attn+mlp 3-view m12": lambda D, C: Probe(D, C, [0, 1, 2], 12, True), "current S": lambda D, C: Current(D, C, prefix=True, lg=0.2),
        "new m4": lambda D, C: Attend(D, C, 4), "new m8": lambda D, C: Attend(D, C, 8), "new m32": lambda D, C: Attend(D, C, 32), "new m8 last": lambda D, C: Attend(D, C, 8, inter=False), "new m8 joint": lambda D, C: Attend(D, C, 8, joint=True)}
CAND_B = {"new m32": lambda D, C: Attend(D, C, 32), "new m32 last": lambda D, C: Attend(D, C, 32, inter=False), "new m64": lambda D, C: Attend(D, C, 64), "new m32 joint": lambda D, C: Attend(D, C, 32, joint=True), "new m32 no residual": lambda D, C: Attend(D, C, 32, r=0),
          "new m32 linear": lambda D, C: Attend(D, C, 32, head="linear"), "new m32 no distill": lambda D, C: Attend(D, C, 32, kd=0.0), "new m32 last, no residual": lambda D, C: Attend(D, C, 32, inter=False, r=0),
          "attn 3-view m32": lambda D, C: Probe(D, C, [0, 1, 2], 32), "attn 3-view m64": lambda D, C: Probe(D, C, [0, 1, 2], 64), "attn 3-view m32, 4 layers CLS": lambda D, C: Probe(D, C, [0, 1, 2], 32, layers=4), "attn 308 m32": lambda D, C: Probe(D, C, [2], 32),
          "attn+mlp 3-view m32": lambda D, C: Probe(D, C, [0, 1, 2], 32, True), "attn late ensemble m32": lambda D, C: LateAttn(D, C, 32)}

class Runs:
    """K runs of one candidate, trained together on shared batches: AdamW, warm-up + cosine, gradient clipping (as in fair_compare.fit)."""
    def __init__(s, mk, hps, total, dev):
        torch.manual_seed(0); m0 = mk().to(dev); ms = [copy.deepcopy(m0) for _ in hps]; P, _ = stack_module_state(ms); s.base = copy.deepcopy(m0).to("meta").train(); s.P = {k: v.detach() for k, v in P.items()}; s.M = {k: torch.zeros_like(v) for k, v in P.items()}; s.S = {k: torch.zeros_like(v) for k, v in P.items()}
        s.lr, s.wd = torch.tensor([h[0] for h in hps], device=dev), torch.tensor([h[1] for h in hps], device=dev); s.K, s.t, s.total, s.warm = len(hps), 0, total, max(1, total // 10); base = s.base; s.n = sum(p.numel() for p in m0.parameters())
        class L(nn.Module):
            def __init__(q): super().__init__(); q.m = base
            def forward(q, x, y): return q.m.loss(x, y)
        w = L(); s.G = vmap(grad(lambda p, x, y: functional_call(w, {f"m.{k}": v for k, v in p.items()}, (x, y))), in_dims=(0, None, None), randomness="different")
        class T(nn.Module):
            def __init__(q): super().__init__(); q.m = base
            def forward(q, x): return q.m.stages(x)
        tw = T(); s.E = vmap(lambda p, x: functional_call(tw, {f"m.{k}": v for k, v in p.items()}, (x,)), in_dims=(0, None))
    def step(s, x, y):
        s.t += 1; t = s.t; sc = t / s.warm if t <= s.warm else 0.5 * (1 + math.cos(math.pi * (t - s.warm) / max(1, s.total - s.warm))); g = s.G(s.P, x, y); n = torch.stack([v.reshape(s.K, -1).pow(2).sum(1) for v in g.values()]).sum(0).sqrt(); c = (1 / (n + 1e-6)).clamp(max=1); lr = s.lr * sc
        for k, p in s.P.items():
            w = lambda a: a.view(-1, *([1] * (p.dim() - 1))); q = g[k] * w(c); s.M[k].mul_(0.9).add_(q, alpha=0.1); s.S[k].mul_(0.999).addcmul_(q, q, value=0.001); p.mul_(1 - w(lr * s.wd)).sub_(w(lr) * (s.M[k] / (1 - 0.9 ** t)) / ((s.S[k] / (1 - 0.999 ** t)).sqrt() + 1e-8))

def main():
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    ap = argparse.ArgumentParser(); ap.add_argument("dataset"); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--splits", type=int, default=2); ap.add_argument("--only", nargs="*"); ap.add_argument("--dir", default="data/full"); ap.add_argument("--round", default="a"); ap.add_argument("--lrs", type=float, nargs="+", default=[5e-4, 1e-3, 2.5e-3, 5e-3]); ap.add_argument("--out", required=True); a = ap.parse_args(); dev = "cuda"
    X = [np.load(f"{a.dir}/{a.dataset}__train{f}.npy", mmap_mode="r") for f in ("", "f")]; Y = np.load(f"{a.dir}/{a.dataset}__labels.npy"); C = int(Y.max()) + 1; D = X[0].shape[-1]; hps = [(lr, wd) for lr in a.lrs for wd in (0.03, 0.3)]; tot = {}
    CAND = globals()["CAND" if a.round == "a" else "CAND_B"]; names = [c for c in CAND if not a.only or c in a.only]; pool = ThreadPoolExecutor(6)
    for sp in range(a.splits):
        r = np.random.default_rng(100 + sp); val = np.zeros(len(Y), bool)
        for c in range(C): i = r.permutation(np.flatnonzero(Y == c)); val[i[:max(1, round(len(i) * 0.2))]] = True
        tr, va = np.flatnonzero(~val), np.flatnonzero(val); bpe = len(tr) // 128; S = torch.from_numpy(np.stack([X[0][i] for i in np.sort(r.permutation(tr)[:1500])])).to(dev).float(); mu, sd = torch.zeros(1, 1008, D, device=dev), torch.ones(1, 1008, D, device=dev)
        for q in VP + [slice(k, k + 1) for v in VC for k in range(v.start, v.stop)]: mu[:, q], sd[:, q] = S[:, q].mean((0, 1)), S[:, q].std((0, 1))
        del S; runs = {n: Runs(lambda: CAND[n](D, C), hps, a.epochs * bpe, dev) for n in names}; t0 = time.time()
        def get(idx, flip): idx = np.sort(idx); f = flip[:len(idx)]; z = np.empty((len(idx), 1008, D), np.float16); list(map(lambda j: z.__setitem__(j, X[f[j]][idx[j]]), range(len(idx)))); return torch.from_numpy(z).pin_memory(), torch.from_numpy(Y[idx])
        jobs = [(p[b * 128:(b + 1) * 128], r.integers(0, 2, 128)) for _ in range(a.epochs) for p in [r.permutation(tr)] for b in range(bpe)]; fut = [pool.submit(get, *j) for j in jobs[:12]]
        for i in range(len(jobs)):
            z, y = fut[i % 12].result() if i < 12 else fut[i % 12].result(); 
            if i + 12 < len(jobs): fut[i % 12] = pool.submit(get, *jobs[i + 12])
            z = (z.to(dev, non_blocking=True).float() - mu) / sd; y = y.to(dev)
            for q in runs.values(): q.step(z, y)
            if i in (30, len(jobs) // 2): print(f"  split {sp} step {i}/{len(jobs)} {time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        out = {n: [] for n in names}; yv = torch.from_numpy(Y[va]).to(dev)
        with torch.no_grad():
            for q in runs.values(): q.base.eval()
            for b in range(0, len(va), 128):
                z = (get(va[b:b + 128], np.zeros(128, int))[0].to(dev).float() - mu) / sd
                for n, q in runs.items(): o = q.E(q.P, z); l = o.log_softmax(-1); out[n].append((o.argmax(-1) == yv[b:b + 128].view(1, -1, 1), -(l.exp() * l).sum(-1)))
        for n in names: tot.setdefault(n, []).append((torch.cat([o[0] for o in out[n]], 1), torch.cat([o[1] for o in out[n]], 1), runs[n].n))
        del runs, out; torch.cuda.empty_cache()
    res, keep = {}, {}
    for n, v in tot.items():
        ok, H = torch.cat([q[0] for q in v], 1), torch.cat([q[1] for q in v], 1); f = ok[:, :, -1].float().mean(1); j = int(f.argmax()); e = {"full": round(f[j].item() * 100, 2), "lr": hps[j][0], "wd": hps[j][1], "params": v[0][2], "per_split": [round(q[0][j, :, -1].float().mean().item() * 100, 2) for q in v]}
        if ok.shape[-1] == 3: cs, ac = policy(ok[j], H[j], COST, [0, 1, 2]); e["stages"] = [round(ok[j, :, k].float().mean().item() * 100, 2) for k in range(3)]; e["budget"] = {b: round(at(cs, ac, b), 2) for b in (1.25, 1.5, 1.86, 2.5)}
        res[n] = e; keep[n] = ok[j].cpu().numpy(); keep[n + " | H"] = H[j].float().cpu().numpy().astype(np.float16); print(f"{a.dataset:12s} {n:20s} {e}", flush=True)
    np.savez_compressed(a.out.replace(".json", ".npz"), **keep); json.dump(res, open(a.out, "w"), indent=1)

if __name__ == "__main__": main()
