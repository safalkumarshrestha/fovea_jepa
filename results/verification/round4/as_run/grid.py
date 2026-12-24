"""Round 4b candidates: every expert reads every view. An expert is a pooling module with its own classifier. The late ensemble gives expert v only view v (three opinions from three views);
here each of the J experts also reads the other views, so three backbone passes give 3 x J opinions, and already the first view is judged by all experts.
other: weight of an expert's loss on the views that are not its own (1 = no specialisation). parts: "light" = exactly the probes of the late ensemble (same parameters), "full" = the expert of the current head, "heads" = one pooling shared by J classifiers."""
import torch, torch.nn as nn, torch.nn.functional as F
import attend as A
from fair_compare import RMS, Hybrid, ce

class Full(nn.Module):
    def __init__(s, D, C, m=32, r=64, drop=0.2):
        super().__init__(); d = 3 * D; s.p = A.Pool(D, m); s.d = nn.Dropout(drop); s.r = nn.Sequential(RMS(d), nn.Linear(d, r, bias=False), nn.GELU(), nn.Linear(r, d, bias=False)); nn.init.zeros_(s.r[-1].weight); s.h = Hybrid(d, C)
    def feat(s, x, v): p = x[:, A.VP[v]]; return torch.cat([x[:, A.VC[v]][:, 3], p.mean(1), s.p([(p, v)])], -1)
    def read(s, x, v): u = s.d(s.feat(x, v)); return s.h(u + s.r(u))

class Light(A.Probe):  # the late ensemble's probe, unchanged; only the view it reads is free
    def __init__(s, D, C, m=64): super().__init__(D, C, [0], m)
    def read(s, x, v): return s.f(s.d(A.ln(s.p([(torch.cat([x[:, A.VP[v]], x[:, A.VC[v]][:, 3:]], 1), v)]))))

class Grid(nn.Module):
    def __init__(s, D, C, J=3, parts="light", other=0.3, kd=0.0, m=None):
        super().__init__(); s.J, s.kd, s.parts = J, kd, parts; s.m = nn.ModuleList([Light(D, C, m or 64) if parts == "light" else Full(D, C, m or 32) for _ in range(1 if parts == "heads" else J)])
        s.hs = nn.ModuleList([Hybrid(3 * D, C) for _ in range(J - 1)]) if parts == "heads" else None; s.w = nn.Parameter(torch.zeros(3, J)); s.t = nn.Parameter(torch.ones(3)); s.o = [[1. if v == j % 3 else other for j in range(J)] for v in range(3)]
    def cells(s, x):  # batch, view, expert, class
        out = []
        for v in range(3):
            if s.hs is None: out.append(torch.stack([e.read(x, v) for e in s.m], 1)); continue
            e = s.m[0]; f = e.feat(x, v); l = []
            for h in (e.h, *s.hs): u = e.d(f); l.append(h(u + e.r(u)))
            out.append(torch.stack(l, 1))
        return torch.stack(out, 1)
    def fuse(s, l): return torch.stack([s.t[k] * (s.w[:k + 1].flatten().softmax(0).view(1, k + 1, s.J, 1) * l[:, :k + 1]).sum((1, 2)) for k in range(3)], 1)
    def stages(s, x): return s.fuse(s.cells(x))
    def loss(s, x, y):
        l = s.cells(x); st = s.fuse(l); B, V, J, C = l.shape; w = l.new_tensor(s.o); w = w / w.sum(); per = F.cross_entropy(l.flatten(0, 2), y.view(-1, 1, 1).expand(B, V, J).flatten(), reduction="none", label_smoothing=SMOOTH).view(B, V, J).mean(0); out = ce(st[:, -1], y) + 0.5 * (per * w).sum() + 0.25 * sum(ce(st[:, k], y) for k in range(2))
        if s.kd: t = (st[:, -1].detach() / 2).softmax(-1); out = out + s.kd * sum((F.kl_div((l[:, v, j] / 2).log_softmax(-1), t, reduction="sum") * 4 / B) * w[v, j] for v in range(V) for j in range(J))
        return out

class LateMany(nn.Module):
    """Control: n late ensembles side by side (n probes per view, no expert reads a second view), averaged. As many opinions as the grid, n times the parameters of the late ensemble."""
    def __init__(s, D, C, m=64, n=3): super().__init__(); s.m = nn.ModuleList([A.LateAttn(D, C, m) for _ in range(n)])
    def cells(s, x): return torch.stack([q.ls(x) for q in s.m], 2)
    def stages(s, x): l = s.cells(x).mean(2); return torch.stack([l[:, :k].mean(1) for k in (1, 2, 3)], 1)
    def loss(s, x, y): return sum(q.loss(x, y) for q in s.m)

SMOOTH = 0.05  # as fair_compare.ce
NEW4B = {"grid light": lambda D, C: Grid(D, C), "grid light equal": lambda D, C: Grid(D, C, other=1.0), "grid full": lambda D, C: Grid(D, C, parts="full", kd=0.1), "grid full equal": lambda D, C: Grid(D, C, parts="full", other=1.0, kd=0.1),
         "grid heads": lambda D, C: Grid(D, C, parts="heads", kd=0.1), "late x3": lambda D, C: LateMany(D, C)}
