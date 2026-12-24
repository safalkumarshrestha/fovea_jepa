"""Tests for FoveaCascade, including parity with the implementation that produced the published numbers."""
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "benchmarks", "verification")]
from fovea_jepa import FoveaCascade

NAMES = {"w": "cos_weight", "scale": "cos_scale", "mix": "head_mix"}


def test_shapes_loss_and_gradients():
    torch.manual_seed(0)
    m = FoveaCascade(32, 5); x = torch.randn(8, 3, 20, 32); y = torch.randint(0, 5, (8,))
    out, views = m(x, return_views=True)
    assert out.shape == (8, 5) and views.shape == (8, 3, 5)
    m.loss(x, y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_cascade_limits_and_only_requests_uncertain_images():
    torch.manual_seed(0)
    m = FoveaCascade(32, 5).eval(); x = torch.randn(16, 3, 20, 32) * 3; asked = []
    more = lambda idx: (asked.append(len(idx)), x[idx, 1:])[1]
    full, views = m(x, return_views=True)
    pred, exited = m.predict_cascade(x[:, 0], more, threshold=-1.0)
    assert not exited.any() and asked == [16] and torch.equal(pred, full.argmax(-1))
    pred, exited = m.predict_cascade(x[:, 0], more, threshold=1e9)
    assert exited.all() and asked == [16] and torch.equal(pred, views[:, 0].argmax(-1))
    p = views[:, 0].softmax(-1); H = -(p * p.log()).sum(-1); t = H.median().item()
    pred, exited = m.predict_cascade(x[:, 0], more, threshold=t)
    assert asked[-1] == int((~exited).sum()) and torch.equal(exited, H <= t)


@pytest.mark.parametrize("mode", ["none", "centre", "zscore"])
def test_matches_benchmark_implementation(mode):
    """Same weights must give the same logits and loss as benchmarks/verification/fair_compare.py."""
    fc = pytest.importorskip("fair_compare"); torch.manual_seed(0)
    ref = fc.OURS(3, 64)(32, 5); m = FoveaCascade(32, 5); torch.nn.init.normal_(ref.r[-1].weight, std=0.02)
    with torch.no_grad():
        for a, b in ((m.cos_weight, ref.h.w), (m.cos_scale, ref.h.scale), (m.linear.weight, ref.h.lin.weight), (m.linear.bias, ref.h.lin.bias), (m.head_mix, ref.h.mix),
                     (m.query.weight, ref.q.weight), (m.key.weight, ref.k.weight), (m.alpha, ref.alpha), (m.res_norm.weight, ref.r[0].weight),
                     (m.res_down.weight, ref.r[1].weight), (m.res_up.weight, ref.r[3].weight), (m.view_logits, ref.bias), (m.temperature, ref.temp)):
            a.copy_(b)
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in ref.parameters())
    m.eval(); ref.eval(); x = torch.randn(64, 3, 20, 32) * 2 + 1; y = torch.randint(0, 5, (64,))
    m.fit_normalisation(x, mode); z = fc.standardise(x, torch.arange(64), mode)(x.clone().half()).float()
    assert torch.allclose(m(x), ref(z), atol=2e-2) and torch.allclose(m.loss(x, y), ref.loss(z, y), atol=2e-2)


def test_learns_a_simple_problem():
    torch.manual_seed(0); y = torch.arange(200) % 4; centres = torch.randn(4, 1, 20, 32)
    x = centres[y] + 0.5 * torch.randn(200, 3, 20, 32); m = FoveaCascade(32, 4); opt = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(40): opt.zero_grad(); m.loss(x, y).backward(); opt.step()
    assert (m.eval()(x).argmax(-1) == y).float().mean() > 0.95


def copy_weights(m, ref):
    with torch.no_grad():
        for a, b in ((m.cos_weight, ref.h.w), (m.cos_scale, ref.h.scale), (m.linear.weight, ref.h.lin.weight), (m.linear.bias, ref.h.lin.bias), (m.head_mix, ref.h.mix),
                     (m.query.weight, ref.q.weight), (m.key.weight, ref.k.weight), (m.alpha, ref.alpha), (m.res_norm.weight, ref.r[0].weight), (m.res_down.weight, ref.r[1].weight),
                     (m.res_up.weight, ref.r[3].weight), (m.view_logits, ref.bias), (m.temperature, ref.temp), (m.stage_temperature, ref.pt), (m.layer_scale, ref.lg)):
            a.copy_(b)


def test_s_variant_matches_benchmark_implementation():
    """FoveaCascade-S must equal the design that was locked before the confirmation tests."""
    im = pytest.importorskip("improve"); torch.manual_seed(0)
    ref = im.candidates()["prefix+flip+lg.2"][0](32, 5).m; m = FoveaCascade.s_variant(32, 5)
    assert torch.allclose(ref.lg, torch.full((3, 1), 0.2)) and torch.equal(ref.lg, m.layer_scale)
    torch.nn.init.normal_(ref.r[-1].weight, std=0.02); torch.nn.init.uniform_(ref.pt, 0.5, 2); torch.nn.init.normal_(ref.bias); torch.nn.init.uniform_(ref.lg); torch.nn.init.uniform_(ref.temp, 0.5, 2)
    copy_weights(m, ref); assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in ref.parameters())
    m.eval(); ref.eval(); x = torch.randn(64, 3, 20, 32) * 2; y = torch.randint(0, 5, (64,)); stages = ref.stages(x)[0]; _, views = m(x, return_views=True)
    mine = torch.stack([views[:, 0], m.fuse(views[:, :2]), m.fuse(views)], 1)
    assert torch.allclose(mine, stages, atol=1e-4) and torch.allclose(m.loss(x, y), ref.loss(x, y), atol=1e-4)


def test_staged_prediction():
    torch.manual_seed(0); m = FoveaCascade.s_variant(32, 5).eval(); x = torch.randn(64, 3, 20, 32) * 3; asked = []
    nxt = lambda idx, v: (asked.append((v, len(idx))), x[idx, v])[1]
    full, views = m(x, return_views=True); stages = [views[:, 0], m.fuse(views[:, :2]), full]
    pred, used = m.predict_staged(x[:, 0], nxt, -1.0); assert (used == 3).all() and torch.equal(pred, full.argmax(-1)) and asked == [(1, 64), (2, 64)]
    pred, used = m.predict_staged(x[:, 0], nxt, 1e9); assert (used == 1).all() and torch.equal(pred, views[:, 0].argmax(-1)) and len(asked) == 2
    H = torch.stack([-(s.softmax(-1) * s.log_softmax(-1)).sum(-1) for s in stages[:2]], 1); t = H.median().item(); pred, used = m.predict_staged(x[:, 0], nxt, t)
    want = torch.where(H[:, 0] <= t, 1, torch.where(H[:, 1] <= t, 2, 3)); assert torch.equal(used, want) and len(set(want.tolist())) == 3
    assert torch.equal(pred, torch.stack([s.argmax(-1) for s in stages], 1).gather(1, (want - 1).unsqueeze(1)).squeeze(1))


def test_s_variant_gradients_and_mirroring():
    from fovea_jepa import mirror_batch
    torch.manual_seed(0); m = FoveaCascade.s_variant(32, 5); x = torch.randn(200, 3, 20, 32); f = x + 100; z = mirror_batch(x, f); hit = (z > 50).flatten(1)
    assert (hit.all(1) | ~hit.any(1)).all() and 60 < int(hit.all(1).sum()) < 140
    m.loss(x, torch.randint(0, 5, (200,))).backward(); unused = {n for n, p in m.named_parameters() if p.grad is None}
    assert not unused and all(torch.isfinite(p.grad).all() for p in m.parameters())
