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
