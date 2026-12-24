"""Fair comparison: every method gets the same hyper-parameter grid, chosen on a validation split carved out of the
training set. The test set is evaluated once, with the selected setting, over 5 seeds.

All (learning rate, weight decay, seed) runs of a method are trained simultaneously with torch.func.vmap.
"""
import argparse, copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad, stack_module_state, vmap

CLASSES = {"oxford_pets": 37, "cifar100": 100, "tiny_imagenet_200": 200, "flowers102": 102, "aircraft": 100}
LRS, WDS, SEEDS = (5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2), (0.03, 0.3), (42, 100, 2026, 7, 1234)
ce = lambda o, y: F.cross_entropy(o, y, label_smoothing=0.05)

# Token layout per view: [CLS, 16 pooled patches, CLS of blocks -4, -3, -2]


def summ(v):
    return torch.cat([v[:, 0], v[:, 1:17].mean(1)], -1)


def multi(v):
    return torch.cat([v[:, 0], v[:, 1:17].mean(1), v[:, 17], v[:, 18], v[:, 19]], -1)


class RMS(nn.Module):
    def __init__(s, d): super().__init__(); s.weight = nn.Parameter(torch.ones(d))
    def forward(s, x): return x * (x.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt() * s.weight


class Hybrid(nn.Module):
    """The paper's cosine + linear classifier."""
    def __init__(s, d, C):
        super().__init__()
        s.w = nn.Parameter(torch.randn(C, d) * 0.02); s.scale = nn.Parameter(torch.tensor(14.0))
        s.lin = nn.Linear(d, C); s.mix = nn.Parameter(torch.tensor(0.5))
    def forward(s, x):
        m = torch.sigmoid(s.mix)
        return m * s.scale.clamp(1, 30) * F.linear(F.normalize(x, dim=-1), F.normalize(s.w, dim=-1)) + (1 - m) * s.lin(x)


class Probe(nn.Module):
    """Linear (or hybrid) probe on the concatenation of the given views."""
    def __init__(s, D, C, V, feat="summ", head="linear"):
        super().__init__()
        s.f = {"summ": summ, "multi": multi}[feat]; d = V * D * (2 if feat == "summ" else 5)
        s.drop = nn.Dropout(0.2); s.h = nn.Linear(d, C) if head == "linear" else Hybrid(d, C)
    def forward(s, x): return s.h(s.drop(torch.cat([s.f(x[:, i]) for i in range(x.shape[1])], -1)))
    def loss(s, x, y): return ce(s(x), y)


class LateEnsemble(nn.Module):
    """One probe per view, trained independently, probabilities averaged."""
    def __init__(s, D, C, V, feat="summ"):
        super().__init__(); s.p = nn.ModuleList(Probe(D, C, 1, feat) for _ in range(V))
    def each(s, x): return [p(x[:, i:i + 1]) for i, p in enumerate(s.p)]
    def forward(s, x): return (sum(o.softmax(-1) for o in s.each(x)) / len(s.p)).clamp_min(1e-9).log()
    def loss(s, x, y): return sum(ce(o, y) for o in s.each(x))


class Transformer2(nn.Module):
    """Two-layer attention head over the tokens of all views. tokens=17: last-block CLS and patches (first study); tokens=20: also the three intermediate-layer CLS tokens."""
    def __init__(s, D, C, V, d=192, h=4, tokens=17):
        super().__init__(); s.tokens = tokens
        s.inp = nn.Linear(D, d); s.pos = nn.Parameter(torch.randn(1, V * tokens + 1, d) * 0.02); s.h = h
        s.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(2)); s.o = nn.ModuleList(nn.Linear(d, d) for _ in range(2))
        s.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)) for _ in range(2))
        s.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(5)); s.drop = nn.Dropout(0.2); s.fc = nn.Linear(d, C)
    def forward(s, x):
        x = s.inp(s.drop(x[:, :, :s.tokens].flatten(1, 2)))
        x = torch.cat([x.mean(1, keepdim=True), x], 1) + s.pos
        B, N, d = x.shape
        for i in range(2):
            q, k, v = s.qkv[i](s.n[2 * i](x)).reshape(B, N, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4)
            a = (q @ k.transpose(-2, -1) * (d // s.h) ** -0.5).softmax(-1)
            x = x + s.o[i]((a @ v).transpose(1, 2).reshape(B, N, d))
            x = x + s.mlp[i](s.n[2 * i + 1](x))
        return s.fc(s.n[4](x[:, 0]))
    def loss(s, x, y): return ce(s(x), y)


class PaperCortex(nn.Module):
    """Functional re-implementation of CompactFoveationCortex (token centring is applied outside, from training data)."""
    def __init__(s, D, C, V, a=16, r=16):
        super().__init__(); d = 2 * D; s.D, s.V = D, V
        s.drop = nn.Dropout(0.2); s.q, s.k = nn.Linear(D, a, bias=False), nn.Linear(D, a, bias=False)
        s.alpha = nn.Parameter(torch.tensor(0.25))
        s.gate = nn.Sequential(RMS(d), nn.Linear(d, a), nn.GELU(), nn.Linear(a, 1)); nn.init.constant_(s.gate[-1].bias, -1.2)
        s.rn, s.down, s.up = RMS(d), nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False); nn.init.zeros_(s.up.weight)
        s.rs = nn.Parameter(torch.full((d,), 0.1)); s.h = Hybrid(d, C); s.ens = nn.Parameter(torch.tensor([0.7, 0.2, 0.1]))
    def g(s, t):
        c, p = t[:, 0], t[:, 1:17]
        w = (s.q(c).unsqueeze(1) @ s.k(p).transpose(-2, -1) / 4.0).softmax(-1)
        a = torch.sigmoid(s.alpha)
        return torch.cat([c, (1 - a) * p.mean(1) + a * (w @ p).squeeze(1)], -1)
    def res(s, f): return f + s.rs * s.up(F.gelu(s.down(s.rn(f))))
    def parts(s, x):
        x = s.drop(x); g0 = s.g(x[:, 0])
        if s.V == 1: return s.h(s.res(g0)), None, None
        g1 = s.g(x[:, 1]); b = torch.sigmoid(s.gate(torch.cat([g0[:, :s.D], g1[:, :s.D]], -1)))
        l0, l1 = s.h(g0), s.h(g1); e = s.ens.softmax(0)
        return e[0] * s.h(s.res((1 - b) * g0 + b * g1)) + e[1] * l0 + e[2] * l1, l0, l1
    def forward(s, x): return s.parts(x)[0]
    def loss(s, x, y):
        o, l0, l1 = s.parts(x)
        if l0 is None: return ce(o, y)
        t = (o.detach() / 2).softmax(-1); kl = lambda l: F.kl_div((l / 2).log_softmax(-1), t, reduction="sum") / len(y) * 4
        return ce(o, y) + 0.2 * (0.6 * ce(l0, y) + 0.4 * ce(l1, y)) + 0.05 * (kl(l0) + kl(l1))


class SharedEvidence(nn.Module):
    """Improved head. One hybrid classifier is shared by all views (so it sees every view as extra training data);
    views are fused log-linearly, optionally with a confidence-dependent weight."""
    def __init__(s, D, C, V, feat="summ", sal=False, gate=False, joint=False, kd=0.0, head="hybrid", drop=0.2, r=0):
        super().__init__(); s.V, s.feat, s.sal, s.kd = V, feat, sal, kd; d = D * (2 if feat == "summ" else 5)
        s.drop = nn.Dropout(drop); s.h = Hybrid(d, C) if head == "hybrid" else nn.Linear(d, C)
        if sal: s.q, s.k, s.alpha = nn.Linear(D, 16, bias=False), nn.Linear(D, 16, bias=False), nn.Parameter(torch.tensor(0.25))
        s.bias = nn.Parameter(torch.tensor([0.5] + [0.0] * (V - 1))); s.temp = nn.Parameter(torch.tensor(1.0))
        s.g = nn.Linear(3, 1) if gate else None
        if gate: nn.init.zeros_(s.g.weight); nn.init.zeros_(s.g.bias)
        s.j = nn.Linear(V * d, C) if joint else None
        s.r = nn.Sequential(RMS(d), nn.Linear(d, r, bias=False), nn.GELU(), nn.Linear(r, d, bias=False)) if r else None
        if r: nn.init.zeros_(s.r[-1].weight)
    def u(s, v):
        c, p = v[:, 0], v[:, 1:17]; m = p.mean(1)
        if s.sal:
            w = (s.q(c).unsqueeze(1) @ s.k(p).transpose(-2, -1) / 4.0).softmax(-1); a = torch.sigmoid(s.alpha)
            m = (1 - a) * m + a * (w @ p).squeeze(1)
        f = s.drop(torch.cat([c, m] + ([v[:, 17], v[:, 18], v[:, 19]] if s.feat == "multi" else []), -1))
        return f + s.r(f) if s.r is not None else f
    def parts(s, x):
        us = [s.u(x[:, i]) for i in range(s.V)]; ls = torch.stack([s.h(u) for u in us], 1)
        w = s.bias.unsqueeze(0).expand(len(x), -1)
        if s.g is not None:
            lp = ls.detach().log_softmax(-1); q = lp.exp(); t2 = q.topk(2, -1).values
            w = w + s.g(torch.stack([-(q * lp).sum(-1), t2[..., 0], t2[..., 0] - t2[..., 1]], -1)).squeeze(-1)
        o = s.temp * (w.softmax(-1).unsqueeze(-1) * ls).sum(1)
        return (o + s.j(torch.cat(us, -1)) if s.j is not None else o), ls
    def forward(s, x): return s.parts(x)[0]
    def loss(s, x, y):
        o, ls = s.parts(x); L = ce(o, y) + 0.5 * sum(ce(ls[:, i], y) for i in range(s.V)) / s.V
        if s.kd: t = (o.detach() / 2).softmax(-1); L = L + s.kd * 4 * sum(F.kl_div((ls[:, i] / 2).log_softmax(-1), t, reduction="sum") for i in range(s.V)) / (s.V * len(y))
        return L


def OURS(V, r=16):
    return lambda D, C: SharedEvidence(D, C, V, feat="multi", sal=True, r=r, kd=0.1 if V > 1 else 0.0)


# name: (constructor, views)
def methods(fovea):
    P = lambda V, **k: (lambda D, C: Probe(D, C, V, **k))
    return {
        "LP 1-view": (P(1), ["g224"]),
        "LP 1-view, multi-layer": (P(1, feat="multi"), ["g224"]),
        "Hybrid head 1-view": (P(1, head="hybrid"), ["g224"]),
        "Paper head, 1 view only": (lambda D, C: PaperCortex(D, C, 1), ["g224"]),
        "Concat LP 2-view": (P(2), ["g224", fovea]),
        "Concat LP 2-view, multi-layer": (P(2, feat="multi"), ["g224", fovea]),
        "Late ensemble 2-view": (lambda D, C: LateEnsemble(D, C, 2), ["g224", fovea]),
        "Late ensemble 2-view, multi-layer": (lambda D, C: LateEnsemble(D, C, 2, "multi"), ["g224", fovea]),
        "Transformer 2-view": (lambda D, C: Transformer2(D, C, 2), ["g224", fovea]),
        "Paper cortex 2-view": (lambda D, C: PaperCortex(D, C, 2), ["g224", fovea]),
        "LP 308px 1-view": (P(1), ["g308"]),
        "LP 308px 1-view, multi-layer": (P(1, feat="multi"), ["g308"]),
        "Concat LP 3-view, multi-layer": (P(3, feat="multi"), ["g224", fovea, "g308"]),
        "Late ensemble 3-view, multi-layer": (lambda D, C: LateEnsemble(D, C, 3, "multi"), ["g224", fovea, "g308"]),
        "Transformer 3-view": (lambda D, C: Transformer2(D, C, 3), ["g224", fovea, "g308"]),
        "Ours (cascade)": (OURS(3, 64), ["g224", fovea, "g308"]),
        "Ours (2-view)": (OURS(2, 64), ["g224", fovea]),
        "Ours head, 1 view only": (OURS(1, 64), ["g224"]),
        "Ours head, 308px 1-view": (OURS(1, 64), ["g308"]),
    }


SHORTLIST = ["1view hybrid", "1view hybrid multi", "308 hybrid", "308 hybrid multi", "paper|c224", "late|c224", "shared|c224", "shared+multi|c224",
             "shared+multi|s224", "shared+multi|n224", "shared+multi+kd|c224", "shared+multi+sal+gate+kd|c224", "shared+multi|g308", "shared+multi|c224+g308",
             "1view sal+res", "1view multi+sal+res", "308 multi+sal+res", "shared+sal+res|c224", "shared+multi+sal+res|c224", "shared+multi+sal+res+kd|c224", "shared+multi+sal+res|g308"]


WIDTHS = [f"{n} r{q}{x}" for q in (64, 192) for n, x in (("v2", "|c224"), ("1view", ""), ("308", ""))]


def candidates():
    S = lambda **k: (lambda D, C: SharedEvidence(D, C, 2, **k)); out = {}
    for fv in ("c224", "n224", "s224"):
        g = ["g224", fv]
        out[f"paper|{fv}"] = (lambda D, C: PaperCortex(D, C, 2), g)
        out[f"late|{fv}"] = (lambda D, C: LateEnsemble(D, C, 2), g)
        out[f"shared|{fv}"] = (S(), g)
        out[f"shared+multi|{fv}"] = (S(feat="multi"), g)
        out[f"shared+multi+sal+gate+kd|{fv}"] = (S(feat="multi", sal=True, gate=True, kd=0.1), g)
    g = ["g224", "s224"]
    out["shared+sal|s224"] = (S(sal=True), g); out["shared+gate|s224"] = (S(gate=True), g); out["shared+kd|s224"] = (S(kd=0.1), g)
    out["shared+joint|s224"] = (S(joint=True), g); out["shared+drop.4|s224"] = (S(drop=0.4), g); out["shared+res16|s224"] = (S(r=16), g)
    out["1view hybrid"] = (lambda D, C: Probe(D, C, 1, head="hybrid"), ["g224"]); out["308 hybrid"] = (lambda D, C: Probe(D, C, 1, head="hybrid"), ["g308"])
    H = lambda f: (lambda D, C: Probe(D, C, 1, feat=f, head="hybrid"))  # controls: same features and head, one view
    out["1view hybrid multi"] = (H("multi"), ["g224"]); out["308 hybrid multi"] = (H("multi"), ["g308"])
    out["shared+multi|g308"] = (S(feat="multi"), ["g224", "g308"]); out["shared|g308"] = (S(), ["g224", "g308"])
    out["shared+multi+kd|c224"] = (S(feat="multi", kd=0.1), ["g224", "c224"])
    R = lambda V, **k: (lambda D, C: SharedEvidence(D, C, V, sal=True, r=16, **k))  # keeps the paper's salience pooling + rank-16 residual
    out["1view sal+res"] = (R(1), ["g224"]); out["1view multi+sal+res"] = (R(1, feat="multi"), ["g224"]); out["308 multi+sal+res"] = (R(1, feat="multi"), ["g308"])
    out["shared+sal+res|c224"] = (R(2), ["g224", "c224"]); out["shared+multi+sal+res|c224"] = (R(2, feat="multi"), ["g224", "c224"])
    out["shared+multi+sal+res+kd|c224"] = (R(2, feat="multi", kd=0.1), ["g224", "c224"]); out["shared+multi+sal+res|g308"] = (R(2, feat="multi"), ["g224", "g308"])
    for q in (64, 192):  # residual width sweep, with one-view and compute-matched controls at the same width
        W = lambda V, q=q: (lambda D, C: SharedEvidence(D, C, V, feat="multi", sal=True, r=q, kd=0.1 if V > 1 else 0.0))
        out[f"v2 r{q}|c224"] = (W(2), ["g224", "c224"]); out[f"1view r{q}"] = (W(1), ["g224"]); out[f"308 r{q}"] = (W(1), ["g308"])
    T3 = ["g224", "c224", "g308"]  # baselines given exactly the same three views as the cascade
    out["transformer 2view"] = (lambda D, C: Transformer2(D, C, 2), T3[:2]); out["transformer 3view"] = (lambda D, C: Transformer2(D, C, 3), T3)
    out["late multi 3view"] = (lambda D, C: LateEnsemble(D, C, 3, "multi"), T3); out["concat multi 3view"] = (lambda D, C: Probe(D, C, 3, feat="multi"), T3)
    out["v3 r64|c224+g308"] = (OURS(3, 64), ["g224", "c224", "g308"]); out["v2 r64|g308"] = (OURS(2, 64), ["g224", "g308"])
    out["shared+multi|c224+g308"] = (lambda D, C: SharedEvidence(D, C, 3, feat="multi"), ["g224", "c224", "g308"])
    return out


def explore(a, ytr, C, dev):
    """Design search on training data only: k-fold validation accuracy. Never opens the test split."""
    n = len(ytr); g = torch.Generator().manual_seed(1); fold = torch.empty(n, dtype=torch.long); K = 5; use = K if n < 20000 else 1
    for c in range(C):
        i = (ytr.cpu() == c).nonzero().flatten(); fold[i[torch.randperm(len(i), generator=g)]] = torch.arange(len(i)) % K
    fold = fold.to(dev); lrs = (5e-4, 1e-3, 2.5e-3, 5e-3); m = min(int((fold != k).sum()) for k in range(use)); G = torch.Generator(dev).manual_seed(2)
    pools = torch.stack([t[torch.randperm(len(t), device=dev, generator=G)[:m]] for k in range(use) for t in [(fold != k).nonzero().flatten()] for _ in lrs])
    hps = [(lr, 0.03, 0) for _ in range(use) for lr in lrs]  # folds x learning rates, trained in one pass
    if a.only and "shortlist" in a.only: a.only = SHORTLIST
    if a.only and "widths" in a.only: a.only = WIDTHS
    has = lambda k: all(os.path.exists(os.path.join(a.features, f"{a.dataset}__{a.backbone}__{a.norm}__train__{v}.npy")) for v in candidates()[k][1])
    names = [k for k in candidates() if (not a.only or k in a.only) and has(k)]; res = {}
    for name in names[a.shard::a.shards]:
        make, views = candidates()[name]; t0 = time.time(); best = None; D = None
        for mode in ("none", "centre", "zscore"):  # label-free feature statistics from the training split
            X = load(a, "train", views, dev); D = X.shape[-1]; X = standardise(X, torch.arange(n, device=dev), mode)(X); base, P = fit(lambda: make(D, C), X, ytr, hps, a.epochs, pools=pools)
            acc = 0
            for k in range(use):
                iv = (fold == k).nonzero().flatten(); Pk = {q: v[k * len(lrs):(k + 1) * len(lrs)] for q, v in P.items()}
                acc = acc + (logits(base, Pk, X[iv]).argmax(-1) == ytr[iv]).float().mean(1) / use
            j = int(acc.argmax()); del X, P
            if best is None or acc[j].item() > best[0]: best = (acc[j].item(), mode, lrs[j])
        torch.cuda.empty_cache(); res[name] = [round(best[0] * 100, 2), best[1], best[2]]
        print(f"{a.dataset:18s} {name:36s} CV {best[0] * 100:.2f}  {best[1:]}  {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=2)  # saved after every candidate


def fit(make, X, y, hps, epochs, bs=128, pools=None, chunk=0):
    """Train all runs; `chunk` > 0 trains them in groups of that size to save GPU memory (same procedure per run)."""
    if not chunk or len(hps) <= chunk: return fit_group(make, X, y, hps, epochs, bs, pools)
    parts = [fit_group(make, X, y, hps[i:i + chunk], epochs, bs, None if pools is None else pools[i:i + chunk]) for i in range(0, len(hps), chunk)]
    return parts[0][0], {k: torch.cat([p[1][k] for p in parts]) for k in parts[0][1]}


def fit_group(make, X, y, hps, epochs, bs=128, pools=None):
    """hps: list of (lr, wd, seed); pools: optional [K, n] training-row indices per run. Returns (base module, stacked params)."""
    dev, K = X.device, len(hps); ms = []
    for _, _, s in hps:
        torch.manual_seed(s); ms.append(make().to(dev))
    P, B = stack_module_state(ms); base = copy.deepcopy(ms[0]).to("meta").train()
    P = {k: v.detach() for k, v in P.items()}

    class L(nn.Module):
        def __init__(s): super().__init__(); s.m = base
        def forward(s, x, y): return s.m.loss(x, y)
    wrap = L(); fn = lambda p, x, yy: functional_call(wrap, {f"m.{k}": v for k, v in p.items()}, (x, yy))
    G = vmap(grad(fn), randomness="different")
    lr0 = torch.tensor([h[0] for h in hps], device=dev); wd = torch.tensor([h[1] for h in hps], device=dev)
    gens = [torch.Generator(dev).manual_seed(h[2]) for h in hps]
    M = {k: torch.zeros_like(v) for k, v in P.items()}; S = {k: torch.zeros_like(v) for k, v in P.items()}
    n = len(y) if pools is None else pools.shape[1]; bpe, t = n // bs, 0; total = epochs * bpe; warm = max(1, total // 10)
    view = lambda a, v: a.view(-1, *([1] * (v.dim() - 1)))
    for _ in range(epochs):
        perm = torch.stack([torch.randperm(n, device=dev, generator=g) for g in gens])
        for b in range(bpe):
            t += 1; sched = t / warm if t <= warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm)))
            idx = perm[:, b * bs:(b + 1) * bs]; idx = idx if pools is None else pools.gather(1, idx); g = G(P, X[idx].float(), y[idx])
            nrm = torch.stack([v.reshape(K, -1).pow(2).sum(1) for v in g.values()]).sum(0).sqrt(); c = (1.0 / (nrm + 1e-6)).clamp(max=1)
            lr = lr0 * sched
            for k, p in P.items():
                gk = g[k] * view(c, p); M[k].mul_(0.9).add_(gk, alpha=0.1); S[k].mul_(0.999).addcmul_(gk, gk, value=0.001)
                p.mul_(1 - view(lr * wd, p)).sub_(view(lr, p) * (M[k] / (1 - 0.9 ** t)) / ((S[k] / (1 - 0.999 ** t)).sqrt() + 1e-8))
    return base.eval(), P


@torch.no_grad()
def logits(base, P, X, bs=1000):
    f = vmap(lambda p, x: functional_call(base, p, (x,)), in_dims=(0, None))
    return torch.cat([f(P, X[i:i + bs].float()) for i in range(0, len(X), bs)], 1)


@torch.no_grad()
def exits(base, P, X, bs=1000):
    """Two-view models: predictions of the full model, of the first-view branch, and the first-view entropy. Each [K, N].
    For the original head this answers exited images with its auxiliary logits. The released code uses its one-view forward pass instead; confirm.py does the same (difference: at most 0.03 points)."""
    class Parts(nn.Module):
        def __init__(s): super().__init__(); s.m = base
        def forward(s, x):
            q = s.m.parts(x); l0 = q[1][:, 0] if len(q) == 2 else q[1]; p = l0.log_softmax(-1)
            return q[0].argmax(-1), l0.argmax(-1), -(p.exp() * p).sum(-1)
    w = Parts(); f = vmap(lambda p, x: functional_call(w, {f"m.{k}": v for k, v in p.items()}, (x,)), in_dims=(0, None))
    out = [f(P, X[i:i + bs].float()) for i in range(0, len(X), bs)]
    return [torch.cat([o[j] for o in out], 1) for j in range(3)]


def pick_threshold(full, first, H, y, tol=0.001):
    """Largest entropy threshold whose validation accuracy stays within `tol` of always using both views."""
    order = H.argsort(); gain = (first[order] == y[order]).float() - (full[order] == y[order]).float()
    ok = (gain.cumsum(0) / len(y) >= -tol).nonzero().flatten()
    return H[order[ok[-1]]].item() if len(ok) else -1.0


def load(a, split, views, dev):
    """Stream cached features from disk to the device in chunks (main memory use stays small)."""
    tag = f"{a.dataset}__{a.backbone}__{a.norm}__{split}__"; X = None
    for i, v in enumerate(views):
        t = np.load(os.path.join(a.features, tag + v + ".npy"), mmap_mode="r"); c = np.load(os.path.join(a.features, tag + v + "_cls4.npy"), mmap_mode="r")
        if X is None: X = torch.empty(len(t), len(views), 20, t.shape[-1], dtype=torch.half, device=dev)
        for k in range(0, len(t), 5000):
            X[k:k + 5000, i, :17] = torch.from_numpy(np.array(t[k:k + 5000])).to(dev); X[k:k + 5000, i, 17:] = torch.from_numpy(np.array(c[k:k + 5000, :3])).to(dev)
    return X


def standardise(X, idx, mode):
    """none: raw | centre: one mean over all tokens (paper) | zscore: per token type. Statistics from training rows only."""
    if mode == "none": return lambda Z: Z
    S = X[idx[torch.randperm(len(idx), device=idx.device)[:10000]]].float()
    grp = [slice(0, 1), slice(1, 17), slice(17, 18), slice(18, 19), slice(19, 20)]
    mu, sd = torch.zeros(1, *S.shape[1:], device=S.device), torch.ones(1, *S.shape[1:], device=S.device)
    if mode == "centre": mu, grp = S[:, :, :17].mean((0, 1, 2), keepdim=True), []
    for g in grp:
        mu[:, :, g] = S[:, :, g].mean((0, 2), keepdim=True); sd[:, :, g] = S[:, :, g].std((0, 2), keepdim=True)
    def f(Z):
        for i in range(0, len(Z), 4000): Z[i:i + 4000] = ((Z[i:i + 4000].float() - mu) / sd).half()
        return Z
    return f


def main():
    try: open("/proc/self/oom_score_adj", "w").write("1000")  # if memory runs out, this job goes first, never the user's programs
    except OSError: pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--backbone", default="dinov2_vits14"); ap.add_argument("--norm", default="imagenet")
    ap.add_argument("--features", default="data/features"); ap.add_argument("--fovea", default="c224"); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--chunk", type=int, default=5); ap.add_argument("--explore", action="store_true"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1); ap.add_argument("--out", required=True)
    a = ap.parse_args(); dev = torch.device("cuda"); C = CLASSES[a.dataset]
    lab = lambda s: torch.from_numpy(np.load(os.path.join(a.features, f"{a.dataset}__{a.backbone}__{a.norm}__{s}__labels.npy"))).to(dev)
    if a.explore: return explore(a, lab("train"), C, dev)
    ytr, yte = lab("train"), lab("test"); g = torch.Generator().manual_seed(0); val = torch.zeros(len(ytr), dtype=torch.bool)
    for c in range(C):  # stratified 10% validation split
        i = (ytr.cpu() == c).nonzero().flatten(); val[i[torch.randperm(len(i), generator=g)[:max(1, len(i) // 10)]]] = True
    iv, it = val.nonzero().flatten().to(dev), (~val).nonzero().flatten().to(dev); allidx = torch.arange(len(ytr), device=dev)
    res, corr, npz = {}, {}, a.out.replace(".json", ".npz")
    if os.path.exists(a.out) and os.path.exists(npz):  # resume: finished methods are kept
        old = json.load(open(a.out)); res, corr = old["results"], dict(np.load(npz)); bad = [k for k in ("dataset", "backbone", "norm", "epochs", "fovea") if old["args"].get(k) != getattr(a, k)]
        if bad: raise SystemExit(f"{a.out} was made with other settings: {bad}")
    todo = methods(a.fovea)
    if a.only: todo = {k: v for k, v in todo.items() if k in a.only or ("ours" in a.only and "Ours" in k) or ("baselines" in a.only and "Ours" not in k and "3-view" not in k) or ("baselines3" in a.only and "3-view" in k)}
    for name, (make, views) in todo.items():
        if name in res: continue
        ck = a.chunk if "Transformer" in name else 0; torch.cuda.empty_cache()
        t0 = time.time(); best = None; mk = None
        for mode in ("none", "centre", "zscore"):
            X = load(a, "train", views, dev); D = X.shape[-1]; mk = lambda: make(D, C); X = standardise(X, it, mode)(X)
            hps = [(lr, wd, 0) for lr in LRS for wd in WDS]
            base, P = fit(mk, X, ytr, hps, a.epochs, pools=it.expand(len(hps), -1), chunk=ck); acc = (logits(base, P, X[iv]).argmax(-1) == ytr[iv]).float().mean(1)
            j = int(acc.argmax())
            if best is None or acc[j].item() > best[0]:
                best = (acc[j].item(), mode, *hps[j][:2])
                if len(views) >= 2 and hasattr(base, "parts"):
                    e = exits(base, {q: v[j:j + 1] for q, v in P.items()}, X[iv]); theta = pick_threshold(e[0][0], e[1][0], e[2][0], ytr[iv])
            del X
        X = load(a, "train", views, dev); f = standardise(X, allidx, best[1]); X = f(X)
        base, P = fit(mk, X, ytr, [(best[2], best[3], s) for s in SEEDS], a.epochs, chunk=ck); del X
        Z = f(load(a, "test", views, dev)); corr[name] = (logits(base, P, Z).argmax(-1) == yte).cpu().numpy().astype(np.uint8); acc = corr[name].mean(1) * 100
        res[name] = {"views": views, "val": round(best[0] * 100, 2), "norm": best[1], "lr": best[2], "wd": best[3], "params": sum(p.numel() for p in mk().parameters()),
                     "test": [round(float(acc.mean()), 2), round(float(acc.std(ddof=1)), 2)]}
        if len(views) >= 2 and hasattr(base, "parts"):
            full, first, H = exits(base, P, Z); skip = H <= theta; cond = torch.where(skip, first, full) == yte; ca = cond.float().mean(1) * 100
            res[name]["exit"] = {"theta": round(theta, 4), "skipped_pct": round(skip.float().mean().item() * 100, 1), "test": [round(ca.mean().item(), 2), round(ca.std().item(), 2)],
                                 "first_view_only": round((first == yte).float().mean().item() * 100, 2),
                                 "curve": [[round(q, 2), round((torch.where(H <= H.quantile(q, dim=1, keepdim=True), first, full) == yte).float().mean().item() * 100, 2)] for q in [i / 20 for i in range(21)]]}
            corr[name + " | exit"] = cond.cpu().numpy().astype(np.uint8); print(f"    early exit: {res[name]['exit']['skipped_pct']}% skipped, test {res[name]['exit']['test']}", flush=True)
        del Z; torch.cuda.empty_cache()
        print(f"{a.dataset:18s} {name:36s} val {best[0] * 100:.2f}  test {acc.mean():.2f} +/- {acc.std(ddof=1):.2f}  {best[1:]}  {time.time() - t0:.0f}s", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); np.savez_compressed(npz, **corr)
        json.dump({"args": vars(a), "results": res}, open(a.out + ".tmp", "w"), indent=2); os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()
