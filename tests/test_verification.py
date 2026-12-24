"""Tests for mistakes that were found in the verification scripts after the first release."""
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "verification"))
pytest.importorskip("matplotlib")
from confirm import OriginalExit
from fair_compare import Transformer2
from make_paper_assets import boot


def test_transformer_sees_the_tokens_it_is_given():
    torch.manual_seed(0); x = torch.randn(4, 3, 20, 32); y = x.clone(); y[:, :, 17:] += 1  # change only the intermediate-layer CLS tokens
    old, new = Transformer2(32, 5, 3).eval(), Transformer2(32, 5, 3, tokens=20).eval()
    assert torch.equal(old(x), old(y)) and not torch.allclose(new(x), new(y))


def test_original_head_exits_with_its_one_view_answer():
    torch.manual_seed(0); m = OriginalExit(32, 5, 2).eval(); x = torch.randn(4, 2, 20, 32)
    with torch.no_grad():  # some layers start at zero, which makes both kinds of logits equal before training
        for p in m.parameters(): p.add_(0.1 * torch.randn_like(p))
    answer, confidence = m.stages(x); y = x.clone(); y[:, 1] = 0
    assert torch.allclose(answer[:, 0], m.stages(y)[0][:, 0]) and torch.allclose(answer[:, 1], m(x))  # the exit never uses the second view
    assert torch.allclose(confidence[:, 0], m.parts(x)[1]) and not torch.allclose(answer[:, 0], confidence[:, 0])


def test_intervals_include_the_variation_between_seeds():
    r = np.random.default_rng(0); base = r.random(4000) < 0.8
    calm = np.stack([base] * 5); noisy = np.stack([r.random(4000) < p for p in (0.70, 0.75, 0.80, 0.85, 0.90)])
    width = lambda a, b: np.subtract(*boot(a, b, B=4000)[2:0:-1])
    alone = noisy.mean(0, keepdims=True)  # the same seed-averaged correctness, without information about seeds
    assert width(noisy, calm) > 1.5 * width(alone, calm)
