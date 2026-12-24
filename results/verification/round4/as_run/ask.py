"""Round 4 candidates: later looks are told what to look for. Same token layout, losses and exits as attend.py.
classifier: "shared" (one for all views), "separate" (one per view), "private" (shared plus a low-rank correction per view).
ask: None; "mix" (the queries of a later view are shifted by the expected class embedding of the answer so far); "verify" (each of the top-k classes of the answer so far sends its own query to the
next view and only these k scores are corrected); "own" (control: as verify, but the candidates come from the answer that already contains the new view)."""
import torch, torch.nn as nn, torch.nn.functional as F
import attend as A
from fair_compare import RMS, Hybrid

class Verify(nn.Module):
    def __init__(s, D, C, k=5, e=64): super().__init__(); s.k = min(k, C); s.q = nn.Parameter(torch.randn(C, e) * 0.02); s.w = nn.Parameter(torch.randn(C, e) * 0.02); s.a = nn.Linear(e, D, bias=False); s.b = nn.Linear(D, e, bias=False); s.t = nn.Parameter(torch.tensor(1.0)); s.g = nn.Parameter(torch.tensor(1.0))
    def forward(s, before, p):  # before: scores that name the candidates; p: patches of the new view
        i = before.detach().topk(s.k, -1).indices; att = (s.a(A.ln(s.q[i])) @ A.ln(p).transpose(1, 2) * s.t * 0.25).softmax(-1); z = A.ln(s.b(att @ p)); d = (z * s.w[i]).sum(-1) * s.g
        return torch.zeros_like(before).scatter(1, i, (d - d.mean(-1, keepdim=True)).to(before.dtype))  # evidence is compared between the candidates, all other classes stay as they are

class Mix(nn.Module):
    def __init__(s, D, C, m, e=64): super().__init__(); s.c = nn.Parameter(torch.randn(C, e) * 0.02); s.a = nn.Linear(e, D, bias=False); s.g = nn.Parameter(torch.zeros(m, D))
    def forward(s, before): return A.ln(s.a((before.detach().softmax(-1)) @ s.c)).unsqueeze(1) * s.g  # (batch, m, D), zero at the start

class Ask(nn.Module):
    def __init__(s, D, C, m=32, r=64, kd=0.1, drop=0.2, classifier="private", ask=None, k=5, rank=16):
        super().__init__(); d = 3 * D; s.kd, s.c, s.ask = kd, classifier, ask; s.p = A.Pool(D, m); s.d = nn.Dropout(drop); s.r = nn.Sequential(RMS(d), nn.Linear(d, r, bias=False), nn.GELU(), nn.Linear(r, d, bias=False)); nn.init.zeros_(s.r[-1].weight)
        s.h = nn.ModuleList([Hybrid(d, C) for _ in range(3 if classifier == "separate" else 1)]); s.b = nn.Parameter(torch.tensor([0.5, 0., 0.])); s.t = nn.Parameter(torch.ones(3))
        if classifier == "private": s.u = nn.ParameterList([nn.Parameter(torch.randn(d, rank) * d ** -0.5) for _ in range(3)]); s.v = nn.ParameterList([nn.Parameter(torch.zeros(rank, C)) for _ in range(3)])
        s.ver = nn.ModuleList([Verify(D, C, k) for _ in range(2)]) if ask in ("verify", "own") else None; s.mix = Mix(D, C, m) if ask == "mix" else None
    def pool(s, p, v, shift):
        if shift is None: return s.p([(p, v)])
        q = s.p; a = (A.ln(p) @ (q.q + q.e[v] + shift).transpose(1, 2) * q.t + q.b[v]).softmax(1); return torch.einsum("bmd,mde->bme", a.transpose(1, 2) @ p, q.o).flatten(1)
    def view(s, x, v, shift=None):
        p = x[:, A.VP[v]]; u = s.d(torch.cat([x[:, A.VC[v]][:, 3], p.mean(1), s.pool(p, v, shift)], -1)); u = u + s.r(u); l = s.h[v if s.c == "separate" else 0](u)
        return l + (u @ s.u[v]) @ s.v[v] if s.c == "private" else l
    def both(s, x):
        ls = [s.view(x, 0)]; st = [ls[0]]; fix = 0
        for n in (2, 3):
            v = n - 1; ls.append(s.view(x, v, s.mix(st[-1]) if s.mix is not None else None)); w = s.b[:n].softmax(0); o = s.t[v] * sum(w[i] * ls[i] for i in range(n))
            if s.ver is not None: fix = fix + s.ver[v - 1](st[-1] if s.ask == "verify" else o, x[:, A.VP[v]]); o = o + fix
            st.append(o)
        return torch.stack(st, 1), torch.stack(ls, 1)
    def stages(s, x): return s.both(x)[0]
    def loss(s, x, y): st, ls = s.both(x); return A.staged_loss(st, ls, y, s.kd)

NEW4 = {"separate": dict(classifier="separate"), "private": dict(), "private + mix": dict(ask="mix"), "private + verify": dict(ask="verify"), "private + own": dict(ask="own"), "separate + verify": dict(classifier="separate", ask="verify"), "shared + verify": dict(classifier="shared", ask="verify")}
