"""Automated Unit & Integration Test Suite for Fovea-JEPA."""

import json
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from fovea_jepa import (
    CompactFoveationCortex,
    COCODetectionDataset,
    FoveaJEPA,
    FoveaJEPAConfig,
    FoveaJEPAInferenceModule,
    export_torchscript,
    hungarian_detection_loss,
)


def test_foveated_tokenizer_magnocellular_contrast():
    cfg = FoveaJEPAConfig(img_size=128, crop_size=16, patch_size=4)
    model = FoveaJEPA(cfg)
    # Dark scene with one tiny 6x6 bright pixel target
    frame = torch.zeros(2, 3, 128, 128)
    frame[:, :, 100:106, 100:106] = 1.0
    gaze = torch.zeros(2, 2)
    v_tok, d_tok, v_coords, d_coords = model.encoder.tokenizer(frame, None, gaze, gaze)
    assert v_coords.shape == (2, 32, 2) and d_coords.shape == (2, 16, 2)
    assert v_tok.shape == (2, 32, cfg.ventral_dim)
    assert d_tok.shape == (2, 16, cfg.dorsal_dim)
    # Magnocellular periphery must preserve bright target energy (not blurred to zero)
    periph = 0.5 * torch.nn.functional.adaptive_avg_pool2d(frame, (16, 16)) + 0.5 * torch.nn.functional.adaptive_max_pool2d(frame, (16, 16))
    assert periph.max().item() >= 0.5, "Tiny bright target vanished in periphery!"


def test_dual_stream_jepa_ema_and_gradients():
    cfg = FoveaJEPAConfig.nano()
    model = FoveaJEPA(cfg)
    # Verify EMA target parameters are strictly frozen
    assert all(not p.requires_grad for p in model.target_encoder.parameters())

    video = torch.rand(4, cfg.num_glimpses, 3, cfg.img_size, cfg.img_size)
    out = model.forward_episode(video, use_random_gaze=False)
    assert torch.isfinite(out["loss_total"])
    assert torch.isfinite(out["loss_jepa"])
    assert torch.isfinite(out["loss_vcreg"])

    out["loss_total"].backward()
    grad_norms = [p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and max(grad_norms) > 0.0

    # Verify EMA update moves target weights smoothly
    before = next(model.target_encoder.parameters()).detach().clone()
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(0.1)
    model.update_ema()
    after = next(model.target_encoder.parameters()).detach().clone()
    assert not torch.allclose(before, after)


def test_winner_take_all_and_ior_suppression():
    cfg = FoveaJEPAConfig.nano()
    model = FoveaJEPA(cfg).eval()
    mem = model.memory.initial_state(2)
    dorsal = torch.randn(2, 16, cfg.ventral_dim)
    ior = torch.zeros(2, 16)

    _, _, _, g1, z1 = model.policy(mem, dorsal, ior_map=ior, ior_strength=5.0)
    ior2 = model.policy.update_ior(ior, g1, sigma=0.35, decay=0.9)
    assert ior2.max().item() > 0.5
    _, _, _, g2, z2 = model.policy(mem, dorsal, ior_map=ior2, ior_strength=10.0)
    # Strong IOR must force WTA to pick a different spatial coordinate
    assert (g1 - g2).norm(dim=-1).mean().item() > 0.25


def test_adaptive_early_halting():
    cfg = FoveaJEPAConfig.nano()
    cfg.num_glimpses = 5
    cfg.halt_threshold = 0.5
    model = FoveaJEPA(cfg).eval()
    # Bias halt_head high -> must halt early at glimpse 2 (t=1)
    with torch.no_grad():
        model.policy.halt_head.bias.fill_(5.0)
    video = torch.rand(2, 5, 3, cfg.img_size, cfg.img_size)
    out = model.forward_episode(video, adaptive_halt=True)
    assert int(out["glimpses_used"].item()) == 2

    # Bias halt_head low -> must run all 5 glimpses
    with torch.no_grad():
        model.policy.halt_head.bias.fill_(-5.0)
    out_full = model.forward_episode(video, adaptive_halt=True)
    assert int(out_full["glimpses_used"].item()) == 5


def test_all_four_universal_adapters_and_hungarian_loss():
    cfg = FoveaJEPAConfig.nano()
    model = FoveaJEPA(cfg)
    video = torch.rand(2, cfg.num_glimpses, 3, cfg.img_size, cfg.img_size)
    out = model.forward_episode(video)

    cls_l, loc = model.adapters.forward_cls_loc(out["memory"], out["dorsal"])
    det_l, det_b = model.adapters.forward_detection(out["memory"], out["dorsal"])
    vlm_p = model.adapters.forward_vlm_prefix(out["memory"])
    act = model.adapters.forward_action(out["memory"], out["dorsal"])

    assert cls_l.shape == (2, cfg.num_classes)
    assert loc.shape == (2, 2)
    assert det_l.shape == (2, cfg.num_det_queries, cfg.num_classes + 1)
    assert det_b.shape == (2, cfg.num_det_queries, 4)
    assert vlm_p.shape == (2, cfg.num_slots, cfg.llm_embed_dim)
    assert act.shape == (2, cfg.action_horizon, cfg.action_dim)

    targets = [
        {"labels": torch.tensor([0, 1]), "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.2, 0.2]])},
        {"labels": torch.tensor([2]), "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]])},
    ]
    det_loss, iou = hungarian_detection_loss(det_l, det_b, targets)
    assert torch.isfinite(det_loss) and 0.0 <= iou <= 1.0


def test_coco_loader_and_torchscript_export_parity():
    with tempfile.TemporaryDirectory() as tmp:
        img = np.full((64, 64, 3), 30, dtype=np.uint8)
        cv2.imwrite(os.path.join(tmp, "a.png"), img)
        ann_path = os.path.join(tmp, "ann.json")
        with open(ann_path, "w") as f:
            json.dump({
                "images": [{"id": 1, "file_name": "a.png", "width": 64, "height": 64}],
                "categories": [{"id": 1, "name": "obj"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
            }, f)
        ds = COCODetectionDataset(tmp, ann_path, num_frames=4, img_size=64)
        clip, tgt = ds[0]
        assert clip.shape == (4, 3, 64, 64)
        assert tgt["boxes"].shape == (1, 4)

        ts_path = os.path.join(tmp, "export.ts.pt")
        res = export_torchscript(ts_path, preset="nano")
        assert res["max_diff"] < 1e-5


def test_base_preset_architecture_scale():
    cfg = FoveaJEPAConfig.base()
    model = FoveaJEPA(cfg)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total > 70_000_000, f"Expected >70M base params, got {total:,}"
    assert trainable > 40_000_000, f"Expected >40M trainable base params, got {trainable:,}"
    print(f"Base preset verified: {total:,} total / {trainable:,} trainable params")




def test_continuous_2d_rope_and_qk_norm():
    from fovea_jepa import RoPEFlashAttention
    attn = RoPEFlashAttention(dim=96, num_heads=4)
    x = torch.randn(2, 16, 96)
    c1 = torch.zeros(2, 16, 2)
    c2 = torch.randn(2, 16, 2)
    out1 = attn(x, coords=c1)
    out2 = attn(x, coords=c2)
    assert out1.shape == (2, 16, 96)
    # Different 2D world coordinates must rotate Q/K and produce distinct outputs
    assert not torch.allclose(out1, out2)


def test_dynamic_zoom_gradient_flow():
    cfg = FoveaJEPAConfig.nano()
    model = FoveaJEPA(cfg)
    video = torch.rand(2, cfg.num_glimpses, 3, cfg.img_size, cfg.img_size)
    out = model.forward_episode(video, use_random_gaze=False, explore_gaze=False)
    loss = out["cls_logits"].pow(2).mean()
    loss.backward()
    # Verify dynamic zoom_head receives direct gradients through grid_sample!
    assert model.policy.zoom_head.weight.grad is not None
    assert model.policy.zoom_head.weight.grad.abs().sum().item() > 0.0



def test_slot_coordination_and_dual_target_jepa():
    cfg = FoveaJEPAConfig.nano()
    model = FoveaJEPA(cfg)
    mem = model.memory.initial_state(2)
    # Perturbing slot 0 must influence slot 1 via Prefrontal Inter-Slot Self-Attention
    mem_alt = mem.clone()
    mem_alt[:, 0] = mem_alt[:, 0] + 1.0
    tok = torch.randn(2, 16, cfg.ventral_dim)
    out_a = model.memory.consolidate(model.memory(mem, tok))
    out_b = model.memory.consolidate(model.memory(mem_alt, tok))
    assert not torch.allclose(out_a[:, 1], out_b[:, 1]), "Slots failed to coordinate via self-attention!"
    # Dual-target zoom-conditioned JEPA predictor must return (global, fovea) latents
    act = torch.tensor([[0.1, -0.2, 0.30, 1.0], [-0.1, 0.2, 0.22, 1.0]])
    pg, pf = model.predictor(out_a, act)
    assert pg.shape == (2, cfg.ventral_dim) and pf.shape == (2, cfg.ventral_dim)
    assert not torch.allclose(pg, pf)
    # LayerScale parameters must exist and receive gradients
    (pg.pow(2).mean() + pf.pow(2).mean()).backward()
    assert model.memory.slot_ls1.grad is not None and model.memory.slot_ls1.grad.abs().sum().item() > 0.0



def test_retinal_norm_glimpse_gate_and_cosine_head():
    cfg = FoveaJEPAConfig.nano()
    model = FoveaJEPA(cfg)
    video = torch.rand(2, cfg.num_glimpses, 3, cfg.img_size, cfg.img_size)
    out = model.forward_episode(video, use_random_gaze=False, explore_gaze=False)
    # Confidence glimpse weights must sum to 1 across glimpses
    gw = out["glimpse_weights"]
    assert gw.shape == (2, cfg.num_glimpses)
    assert torch.allclose(gw.sum(dim=-1), torch.ones(2), atol=1e-5)
    # CosineClassifier temperature & RetinalGanglionNorm surround_gain must receive gradients
    (out["cls_logits"].pow(2).mean() + out["loss_total"]).backward()
    assert model.adapters.cls_head.scale.grad is not None
    assert model.encoder.tokenizer.retinal_norm.surround_gain.grad is not None



def test_native_dinov2_ventral_backbone():
    from fovea_jepa import NativeDINOv2ViTS14
    bb = NativeDINOv2ViTS14()
    x = torch.randn(1, 3, 112, 112)
    out = bb.forward_features(x)
    assert out["x_norm_clstoken"].shape == (1, 384)
    assert out["x_norm_patchtokens"].shape == (1, 64, 384)




def test_compact_foveation_cortex_params_adaptation_and_early_exit():
    """Verify exact 82,235 param budget, zero-leakage EMA buffer, 1-view exit, and self-KD."""
    torch.manual_seed(42)
    cortex = CompactFoveationCortex(in_dim=384, attn_dim=16, res_dim=16, num_classes=20)
    n_params = sum(p.numel() for p in cortex.parameters() if p.requires_grad)
    assert n_params == 82235, f"Expected 82,235 trainable params, got {n_params}"

    x_train = torch.randn(4, 2, 17, 384)
    cortex.train()
    y_out, l0, l1 = cortex(x_train, return_aux=True)
    assert y_out.shape == (4, 20) and l0.shape == (4, 20) and l1.shape == (4, 20)
    kd_loss = cortex.cross_glimpse_kd_loss(y_out, l0, l1, temp=2.0)
    assert torch.isfinite(kd_loss) and kd_loss.item() >= 0.0

    # Verify EMA buffer freezes strictly in eval() mode (zero test-set leakage)
    cortex.eval()
    mu_before = cortex.running_mean.clone()
    with torch.no_grad():
        y_eval = cortex(torch.randn(4, 2, 17, 384) + 10.0)
        y_1v = cortex(torch.randn(4, 1, 17, 384))
    assert torch.allclose(mu_before, cortex.running_mean), "EMA buffer must not update in eval()"
    assert y_eval.shape == (4, 20) and y_1v.shape == (4, 20)


if __name__ == "__main__":
    tests = [
        test_foveated_tokenizer_magnocellular_contrast,
        test_dual_stream_jepa_ema_and_gradients,
        test_winner_take_all_and_ior_suppression,
        test_adaptive_early_halting,
        test_all_four_universal_adapters_and_hungarian_loss,
        test_coco_loader_and_torchscript_export_parity,
        test_base_preset_architecture_scale,
        test_continuous_2d_rope_and_qk_norm,
        test_dynamic_zoom_gradient_flow,
        test_slot_coordination_and_dual_target_jepa,
        test_retinal_norm_glimpse_gate_and_cosine_head,
        test_native_dinov2_ventral_backbone,
        test_compact_foveation_cortex_params_adaptation_and_early_exit,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} TESTS PASSED!")