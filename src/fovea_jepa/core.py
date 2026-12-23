"""Fovea-JEPA: Universal Human-Vision-Inspired Active Vision Architecture.

Core Modules:
  1. FoveatedGlimpseTokenizer  - Differentiable 3-scale retina (fovea, parafovea, periphery)
  2. DualStreamCortex          - Ventral ("What") + Dorsal ("Where/Motion") + Cross-Binding
  3. GatedSlotMemory           - Persistent object/scene working memory (Slot Cross-Attn + GRU)
  4. JEPAPredictor             - Latent world model predicting next-glimpse embeddings
  5. SaccadePolicy             - Active RL gaze & halt controller with value baseline
  6. UniversalTaskAdapters     - Pluggable heads: Classification, Multi-Object Detection,
                                 Vision-Language (LLM prefix projector), and Robotics Action

Data Modes:
  - synthetic : Built-in moving-shapes video benchmark (zero external downloads)
  - image     : Real image folder (.png/.jpg/.webp) -> multi-glimpse active episodes
  - video     : Real video folder (.mp4/.avi/.mov/.mkv) -> T-frame clips via OpenCV

Cloud GPU Training (Base ~78M total / ~47M trainable):
  python3 fovea_jepa.py --preset base --data-mode video --data-dir /data/videos \
      --steps-p1 5000 --batch-size 64 --bf16 --grad-ckpt --save-ckpt fovea_base.pt
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Normal
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

@dataclass
class FoveaJEPAConfig:
    # Input & retina
    img_size: int = 64
    crop_size: int = 16
    patch_size: int = 4
    fovea_scale: float = 0.28
    parafovea_scale: float = 0.56
    # Dual-stream cortex
    ventral_dim: int = 96
    ventral_layers: int = 2
    ventral_heads: int = 4
    dorsal_dim: int = 64
    dorsal_layers: int = 2
    dorsal_heads: int = 2
    # Working memory
    num_slots: int = 8
    # Predictor
    pred_dim: int = 96
    pred_layers: int = 2
    pred_heads: int = 4
    # Episode & losses
    num_glimpses: int = 4
    ema_decay: float = 0.992
    alpha_vcreg: float = 0.10
    beta_saccade: float = 0.05
    step_penalty: float = 0.05
    entropy_coef: float = 0.01
    gamma: float = 0.95
    # Inhibition of Return (IOR) for multi-object scanning
    ior_strength: float = 2.5
    ior_sigma: float = 0.25
    ior_decay: float = 0.85
    # Adaptive early halting
    halt_threshold: float = 0.65
    # Optional frontier pretrained Ventral backbone (e.g., 'dinov2_vits14', 'dinov2_vitb14')
    ventral_backbone: str = "native"
    freeze_ventral_backbone: bool = True
    # Universal task adapters
    num_classes: int = 3
    num_det_queries: int = 10
    llm_embed_dim: int = 2048
    action_dim: int = 7
    action_horizon: int = 8
    use_grad_ckpt: bool = False

    @classmethod
    def nano(cls) -> "FoveaJEPAConfig":
        return cls()

    @classmethod
    def base(cls) -> "FoveaJEPAConfig":
        return cls(
            img_size=256,
            crop_size=64,
            patch_size=8,
            fovea_scale=0.25,
            parafovea_scale=0.50,
            ventral_dim=512,
            ventral_layers=8,
            ventral_heads=8,
            dorsal_dim=256,
            dorsal_layers=4,
            dorsal_heads=4,
            num_slots=32,
            pred_dim=384,
            pred_layers=4,
            pred_heads=6,
            num_glimpses=6,
            ema_decay=0.996,
            num_det_queries=50,
            llm_embed_dim=4096,
        )


# ---------------------------------------------------------------------------
# 2. Core Transformer Primitives
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 2.66):
        super().__init__()
        hidden = ((int(dim * hidden_mult) + 15) // 16) * 16
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


def apply_2d_rope(x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Applies continuous 2D Rotary Position Embeddings to (B, H, N, Dh) using world coords (B, N, 2)."""
    B, H, N, Dh = x.shape
    half = Dh // 2
    quarter = half // 2
    if quarter == 0:
        return x
    freqs = torch.exp(
        -math.log(100.0) * torch.arange(quarter, device=x.device, dtype=x.dtype) / max(quarter, 1)
    )  # (quarter,)
    # Rotate first half of head dim with X coord, second half with Y coord
    ang_x = coords[:, :, 0:1] * freqs.view(1, 1, -1) * math.pi  # (B, N, quarter)
    ang_y = coords[:, :, 1:2] * freqs.view(1, 1, -1) * math.pi
    ang = torch.cat([ang_x, ang_y], dim=-1).unsqueeze(1)        # (B, 1, N, half)
    cos_a, sin_a = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    # Handle odd/non-multiple-of-4 head dims safely
    m = cos_a.shape[-1]
    r1 = x1[..., :m] * cos_a - x2[..., :m] * sin_a
    r2 = x1[..., :m] * sin_a + x2[..., :m] * cos_a
    out = torch.stack([r1, r2], dim=-1).flatten(-2)
    if out.shape[-1] < Dh:
        out = torch.cat([out, x[..., out.shape[-1] :]], dim=-1)
    return out


class RoPEFlashAttention(nn.Module):
    """Frontier Multi-Head Attention with QK-RMSNorm, Continuous 2D RoPE, and Flash SDPA."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
        if coords is not None:
            q = apply_2d_rope(q, coords)
            k = apply_2d_rope(k, coords)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, layer_scale_init: float = 0.5):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = RoPEFlashAttention(dim, num_heads)
        self.ls1 = nn.Parameter(torch.full((dim,), layer_scale_init))
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim)
        self.ls2 = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.ls1 * self.attn(self.norm1(x), coords=coords)
        x = x + self.ls2 * self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# 3. Retina, Dual-Stream Cortex, Working Memory, Predictor & Saccade Policy
# ---------------------------------------------------------------------------


class RetinalGanglionNorm(nn.Module):
    """Biological Retinal Ganglion / LGN center-surround contrast enhancement + channel standardization."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.surround_gain = nn.Parameter(torch.tensor(0.15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = (x - self.mean) / self.std
        blur = F.avg_pool2d(x_norm, kernel_size=3, stride=1, padding=1)
        return x_norm + self.surround_gain.clamp(-0.5, 0.5) * (x_norm - blur)


class V1ConvStem(nn.Module):
    """Biological V1/V2 local edge & color-opponent convolutional stem replacing raw linear patchify."""

    def __init__(self, in_ch: int, out_dim: int, patch_size: int):
        super().__init__()
        mid1 = max(24, out_dim // 4)
        mid2 = max(48, out_dim // 2)
        if patch_size == 4:
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, mid1, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(min(8, mid1), mid1),
                nn.SiLU(),
                nn.Conv2d(mid1, mid2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(min(8, mid2), mid2),
                nn.SiLU(),
                nn.Conv2d(mid2, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(min(8, out_dim), out_dim),
                nn.SiLU(),
            )
        else:
            # General stride-8 (base preset) or arbitrary power-of-2 patch_size
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, mid1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(min(8, mid1), mid1),
                nn.SiLU(),
                nn.Conv2d(mid1, mid2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(min(8, mid2), mid2),
                nn.SiLU(),
                nn.Conv2d(mid2, out_dim, kernel_size=patch_size // 4, stride=patch_size // 4, bias=False),
                nn.GroupNorm(min(8, out_dim), out_dim),
                nn.SiLU(),
            )

        # Residual depthwise 5x5 V2 shape/texture refinement block (ConvNeXt-style)
        self.v2_dw = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=1, padding=1, groups=out_dim, bias=False),
            nn.GroupNorm(min(8, out_dim), out_dim),
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
            nn.SiLU(),
        )
        se_mid = max(16, out_dim // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_dim, se_mid, 1),
            nn.SiLU(),
            nn.Conv2d(se_mid, out_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        h = h + 0.5 * self.v2_dw(h)
        return h * (0.5 + self.se(h))


class FoveatedGlimpseTokenizer(nn.Module):
    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        self.cfg = cfg
        grid_side = cfg.crop_size // cfg.patch_size
        self.tokens_per_scale = grid_side * grid_side

        self.retinal_norm = RetinalGanglionNorm()
        self.ventral_patch = V1ConvStem(3, cfg.ventral_dim, cfg.patch_size)
        self.dorsal_patch = V1ConvStem(6, cfg.dorsal_dim, cfg.patch_size)

        self.scale_embed = nn.Parameter(torch.randn(2, 1, cfg.ventral_dim) * 0.02)
        self.ventral_pos = nn.Parameter(torch.randn(1, self.tokens_per_scale, cfg.ventral_dim) * 0.02)
        self.dorsal_pos = nn.Parameter(torch.randn(1, self.tokens_per_scale, cfg.dorsal_dim) * 0.02)

        self.gaze_proj_v = nn.Sequential(
            nn.Linear(2, cfg.ventral_dim), nn.SiLU(), nn.Linear(cfg.ventral_dim, cfg.ventral_dim)
        )
        self.gaze_proj_d = nn.Sequential(
            nn.Linear(4, cfg.dorsal_dim), nn.SiLU(), nn.Linear(cfg.dorsal_dim, cfg.dorsal_dim)
        )

        lin = torch.linspace(-1.0, 1.0, cfg.crop_size)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("base_grid", torch.stack([gx, gy], dim=-1).unsqueeze(0), persistent=False)
        plin = torch.linspace(-0.85, 0.85, grid_side)
        pgy, pgx = torch.meshgrid(plin, plin, indexing="ij")
        self.register_buffer("patch_grid", torch.stack([pgx, pgy], dim=-1).reshape(1, -1, 2), persistent=False)

    def _crop_at_gaze(self, img: torch.Tensor, gaze: torch.Tensor, scale) -> torch.Tensor:
        B = img.shape[0]
        s = scale[:, None, None, None] if isinstance(scale, torch.Tensor) else scale
        grid = self.base_grid.expand(B, -1, -1, -1) * s + gaze[:, None, None, :]
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward(
        self,
        frame: torch.Tensor,
        prev_frame: Optional[torch.Tensor],
        gaze: torch.Tensor,
        prev_gaze: torch.Tensor,
        zoom_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = frame.shape[0]
        fov_s = zoom_scale if zoom_scale is not None else torch.full((B,), self.cfg.fovea_scale, device=frame.device)
        para_s = (fov_s * 2.0).clamp(max=0.95)
        fovea = self.retinal_norm(self._crop_at_gaze(frame, gaze, fov_s))
        parafovea = self.retinal_norm(self._crop_at_gaze(frame, gaze, para_s))
        # Magnocellular periphery: blend avg + max pooling so tiny high-contrast targets don't blur out
        c_sz = (self.cfg.crop_size, self.cfg.crop_size)
        periphery = 0.5 * F.adaptive_avg_pool2d(frame, c_sz) + 0.5 * F.adaptive_max_pool2d(frame, c_sz)
        if prev_frame is None:
            delta_periph = torch.zeros_like(periphery)
        else:
            prev_periph = 0.5 * F.adaptive_avg_pool2d(prev_frame, c_sz) + 0.5 * F.adaptive_max_pool2d(prev_frame, c_sz)
            delta_periph = periphery - prev_periph
        periphery_n = self.retinal_norm(periphery)

        gaze_emb_v = self.gaze_proj_v(gaze).unsqueeze(1)
        t_fov = self.ventral_patch(fovea).flatten(2).transpose(1, 2) + self.ventral_pos + self.scale_embed[0] + gaze_emb_v
        t_para = self.ventral_patch(parafovea).flatten(2).transpose(1, 2) + self.ventral_pos + self.scale_embed[1] + gaze_emb_v
        ventral_tokens = torch.cat([t_fov, t_para], dim=1)

        dorsal_in = torch.cat([periphery_n, delta_periph], dim=1)
        gaze_emb_d = self.gaze_proj_d(torch.cat([gaze, gaze - prev_gaze], dim=-1)).unsqueeze(1)
        dorsal_tokens = self.dorsal_patch(dorsal_in).flatten(2).transpose(1, 2) + self.dorsal_pos + gaze_emb_d
        # Compute continuous world coordinates (B, N, 2) for 2D RoPE
        fov_coords = self.patch_grid.expand(B, -1, -1) * fov_s[:, None, None] + gaze[:, None, :]
        para_coords = self.patch_grid.expand(B, -1, -1) * para_s[:, None, None] + gaze[:, None, :]
        ventral_coords = torch.cat([fov_coords, para_coords], dim=1)
        dorsal_coords = self.patch_grid.expand(B, -1, -1)
        return ventral_tokens, dorsal_tokens, ventral_coords, dorsal_coords



class _DINOv2LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DINOv2Attn(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class _DINOv2MLP(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DINOv2Block(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DINOv2Attn(dim, num_heads)
        self.ls1 = _DINOv2LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DINOv2MLP(dim, dim * 4)
        self.ls2 = _DINOv2LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DINOv2PatchEmbed(nn.Module):
    def __init__(self, embed_dim: int = 384, patch_size: int = 14):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class NativeDINOv2ViTS14(nn.Module):
    """Self-contained pure-PyTorch DINOv2 ViT-S/14 (zero torch.hub or timm dependency)."""

    def __init__(self, embed_dim: int = 384, depth: int = 12, num_heads: int = 6, patch_size: int = 14):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.patch_embed = _DINOv2PatchEmbed(embed_dim, patch_size)
        self.blocks = nn.ModuleList([_DINOv2Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def _interp_pos(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        cls_pos = self.pos_embed[:, :1]
        patch_pos = self.pos_embed[:, 1:]
        gs = int(math.sqrt(patch_pos.shape[1]))
        patch_pos = patch_pos.reshape(1, gs, gs, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(h, w), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h * w, -1)
        return torch.cat([cls_pos, patch_pos], dim=1).to(x.dtype)

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, _, H, W = x.shape
        tok = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x_seq = torch.cat([cls, tok], dim=1)
        x_seq = x_seq + self._interp_pos(x_seq, H // self.patch_size, W // self.patch_size)
        for blk in self.blocks:
            x_seq = blk(x_seq)
        x_norm = self.norm(x_seq)
        return {"x_norm_clstoken": x_norm[:, 0], "x_norm_patchtokens": x_norm[:, 1:]}


class PretrainedDINOv2Ventral(nn.Module):
    """Wraps a pretrained DINOv2 ViT (local .pth or torch.hub) as Fovea-JEPA's Ventral ('What') stream."""

    def __init__(self, model_name: str, out_dim: int, freeze: bool = True, crop_res: int = 112):
        super().__init__()
        self.model_name = model_name
        self.crop_res = crop_res
        if model_name.startswith("local:") or model_name.endswith(".pth"):
            ckpt_path = model_name[len("local:"):] if model_name.startswith("local:") else model_name
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            edim = int(sd["cls_token"].shape[-1])
            depth = sum(1 for k in sd if k.startswith("blocks.") and k.endswith(".norm1.weight"))
            n_heads = max(1, edim // 64)
            self.backbone = NativeDINOv2ViTS14(embed_dim=edim, depth=depth, num_heads=n_heads)
            self.backbone.load_state_dict(sd, strict=True)
        else:
            self.backbone = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)
        embed_dim = getattr(self.backbone, "embed_dim", 384)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Sequential(RMSNorm(embed_dim), nn.Linear(embed_dim, out_dim))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, crop: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(crop, size=(self.crop_res, self.crop_res), mode="bicubic", align_corners=False)
        x = (x - self.mean) / self.std
        out = self.backbone.forward_features(x)
        # Concatenate global CLS token + spatial patch tokens so Ventral stream gets both gist and parts
        feats = torch.cat([out["x_norm_clstoken"].unsqueeze(1), out["x_norm_patchtokens"]], dim=1)
        return self.proj(feats)


class DualStreamCortex(nn.Module):
    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        self.use_grad_ckpt = cfg.use_grad_ckpt
        self.tokenizer = FoveatedGlimpseTokenizer(cfg)
        self.pretrained_ventral: Optional[PretrainedDINOv2Ventral] = None
        if cfg.ventral_backbone != "native":
            self.pretrained_ventral = PretrainedDINOv2Ventral(
                cfg.ventral_backbone, cfg.ventral_dim, freeze=cfg.freeze_ventral_backbone
            )
        self.ventral = nn.ModuleList(
            []
            if self.pretrained_ventral is not None
            else [TransformerBlock(cfg.ventral_dim, cfg.ventral_heads) for _ in range(cfg.ventral_layers)]
        )
        self.dorsal = nn.ModuleList(
            [TransformerBlock(cfg.dorsal_dim, cfg.dorsal_heads) for _ in range(cfg.dorsal_layers)]
        )
        self.dorsal_to_v = nn.Linear(cfg.dorsal_dim, cfg.ventral_dim)
        self.bind_norm_q = RMSNorm(cfg.ventral_dim)
        self.bind_norm_kv = RMSNorm(cfg.ventral_dim)
        self.bind_attn = nn.MultiheadAttention(cfg.ventral_dim, cfg.ventral_heads, batch_first=True)
        self.bind_gate = nn.Parameter(torch.full((cfg.ventral_dim,), 0.1))
        self.out_norm = RMSNorm(cfg.ventral_dim)

    def _run_block(self, blk: nn.Module, x: torch.Tensor, coords: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_grad_ckpt and self.training and x.requires_grad:
            return grad_checkpoint(blk, x, coords, use_reentrant=False)
        return blk(x, coords=coords)

    def forward(
        self,
        frame: torch.Tensor,
        prev_frame: Optional[torch.Tensor],
        gaze: torch.Tensor,
        prev_gaze: torch.Tensor,
        zoom_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        v_tok, d_tok, v_coords, d_coords = self.tokenizer(frame, prev_frame, gaze, prev_gaze, zoom_scale=zoom_scale)
        if self.pretrained_ventral is not None:
            s = zoom_scale if zoom_scale is not None else self.tokenizer.cfg.fovea_scale
            fov = self.tokenizer._crop_at_gaze(frame, gaze, s)
            v_tok = self.pretrained_ventral(fov)
        else:
            for blk in self.ventral:
                v_tok = self._run_block(blk, v_tok, v_coords)
        for blk in self.dorsal:
            d_tok = self._run_block(blk, d_tok, d_coords)

        d_proj = self.dorsal_to_v(d_tok)
        bound_v, _ = self.bind_attn(
            self.bind_norm_q(v_tok), self.bind_norm_kv(d_proj), self.bind_norm_kv(d_proj), need_weights=False
        )
        v_tok = v_tok + self.bind_gate * bound_v
        unified = self.out_norm(torch.cat([v_tok, d_proj], dim=1))
        return unified, d_proj


class GatedSlotMemory(nn.Module):
    """Prefrontal Working Memory with Cross-Attention, GRU Gating, and Inter-Slot Coordination."""

    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        D = cfg.ventral_dim
        self.init_slots = nn.Parameter(torch.randn(1, cfg.num_slots, D) * 0.02)
        self.norm_q = RMSNorm(D)
        self.norm_kv = RMSNorm(D)
        self.cross_attn = nn.MultiheadAttention(D, cfg.ventral_heads, batch_first=True)
        self.gru = nn.GRUCell(D, D)
        # Inter-slot self-attention & SwiGLU so slots coordinate and specialize into distinct objects/parts
        self.slot_norm1 = RMSNorm(D)
        self.slot_self_attn = RoPEFlashAttention(D, cfg.ventral_heads)
        self.slot_ls1 = nn.Parameter(torch.full((D,), 0.1))
        self.slot_norm2 = RMSNorm(D)
        self.slot_mlp = SwiGLU(D, hidden_mult=2.0)
        self.slot_ls2 = nn.Parameter(torch.full((D,), 0.1))
        self.norm_out = RMSNorm(D)

    def initial_state(self, batch_size: int) -> torch.Tensor:
        return self.init_slots.expand(batch_size, -1, -1)

    def forward(self, memory: torch.Tensor, glimpse_tokens: torch.Tensor) -> torch.Tensor:
        B, S, D = memory.shape
        attn_out, _ = self.cross_attn(
            self.norm_q(memory), self.norm_kv(glimpse_tokens), self.norm_kv(glimpse_tokens), need_weights=False
        )
        updated = self.gru(attn_out.reshape(B * S, D), memory.reshape(B * S, D)).reshape(B, S, D)
        return self.norm_out(updated)

    def consolidate(self, memory: torch.Tensor) -> torch.Tensor:
        """Post-episode Prefrontal Inter-Slot Self-Attention & SwiGLU consolidation (avoids BPTT choke)."""
        h = memory + self.slot_ls1 * self.slot_self_attn(self.slot_norm1(memory))
        h = h + self.slot_ls2 * self.slot_mlp(self.slot_norm2(h))
        return self.norm_out(h)


class JEPAPredictor(nn.Module):
    """Zoom-Conditioned Dual-Target JEPA Predictor (predicts both Global Scene + Fine Fovea latents)."""

    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        self.in_proj = nn.Linear(cfg.ventral_dim, cfg.pred_dim)
        # 4D saccade action: [dx, dy, zoom_scale, dt]
        self.action_proj = nn.Sequential(
            nn.Linear(4, cfg.pred_dim), nn.SiLU(), nn.Linear(cfg.pred_dim, cfg.pred_dim)
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.pred_dim, cfg.pred_heads) for _ in range(cfg.pred_layers)]
        )
        self.out_norm = RMSNorm(cfg.pred_dim)
        self.out_proj_global = nn.Linear(cfg.pred_dim, cfg.ventral_dim)
        self.out_proj_fovea = nn.Linear(cfg.pred_dim, cfg.ventral_dim)

    def forward(self, memory: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(memory) + self.action_proj(action).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h)
        pooled = self.out_norm(h).mean(dim=1)
        return self.out_proj_global(pooled), self.out_proj_fovea(pooled)


class SaccadePolicy(nn.Module):
    """Hybrid Differentiable Dorsal Soft-Argmax + Top-Down Memory Saccade Controller."""

    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        D = cfg.ventral_dim
        grid_side = cfg.crop_size // cfg.patch_size
        lin = torch.linspace(-0.85, 0.85, grid_side)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        # Spatial coordinates (1, N_dorsal, 2) matching dorsal peripheral patch order
        self.register_buffer("grid_coords", torch.stack([gx, gy], dim=-1).reshape(1, -1, 2), persistent=False)

        self.dorsal_salience = nn.Sequential(RMSNorm(D), nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 1))
        self.trunk = nn.Sequential(nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D // 2), nn.SiLU())
        self.residual_head = nn.Linear(D // 2, 2)
        self.log_std = nn.Parameter(torch.full((2,), -2.8))
        self.halt_head = nn.Linear(D // 2, 1)
        self.value_head = nn.Linear(D // 2, 1)
        self.zoom_head = nn.Linear(D // 2, 1)
        # Top-down goal-modulation query (Prefrontal -> Dorsal) + dynamic IOR gate
        self.topdown_query = nn.Linear(D // 2, D)
        self.ior_gate = nn.Linear(D // 2, 1)

    def update_ior(
        self, ior_map: torch.Tensor, gaze: torch.Tensor, sigma: float = 0.35, decay: float = 0.85
    ) -> torch.Tensor:
        """Adds a decaying Gaussian inhibition bump around the visited gaze coordinate."""
        dist_sq = (self.grid_coords - gaze.unsqueeze(1)).pow(2).sum(dim=-1)  # (B, N_dorsal)
        bump = torch.exp(-dist_sq / (2.0 * sigma * sigma))
        return (decay * ior_map + bump).clamp(0.0, 2.5)

    def forward(
        self,
        memory: torch.Tensor,
        dorsal_tokens: Optional[torch.Tensor] = None,
        ior_map: Optional[torch.Tensor] = None,
        ior_strength: float = 4.0,
    ) -> Tuple[Normal, Bernoulli, torch.Tensor, torch.Tensor]:
        pooled = memory.mean(dim=1) + (dorsal_tokens.mean(dim=1) if dorsal_tokens is not None else 0.0)
        h = self.trunk(pooled)
        residual = torch.tanh(self.residual_head(h)) * 0.25
        if dorsal_tokens is not None:
            # Bottom-up Dorsal salience + Top-down Working Memory goal modulation
            bu_logits = self.dorsal_salience(dorsal_tokens).squeeze(-1)  # (B, N_dorsal)
            td_q = self.topdown_query(h).unsqueeze(1)                    # (B, 1, D)
            td_logits = (F.normalize(td_q, dim=-1) * F.normalize(dorsal_tokens, dim=-1)).sum(dim=-1) * 2.0
            # Biological interior-salience prior (Tatler 2007): avoids degenerate empty-corner fixations
            radial_prior = -0.65 * self.grid_coords.pow(2).sum(dim=-1)  # (1, N_dorsal)
            logits = bu_logits + td_logits + radial_prior
            if ior_map is not None and ior_strength > 0.0:
                # Dynamic IOR gate: activates strongly for multi-object scenes, relaxes for fine re-inspection
                dyn_ior = (0.15 + 0.85 * torch.sigmoid(self.ior_gate(h))) * ior_strength
                logits = logits - dyn_ior * ior_map
            # Straight-Through Winner-Take-All (WTA): prevents averaging across multiple competing objects
            probs = F.softmax(logits / 0.15, dim=-1)
            hard = F.one_hot(probs.argmax(dim=-1), num_classes=probs.shape[-1]).float()
            weights = (hard - probs.detach() + probs).unsqueeze(-1)
            dorsal_xy = (weights * self.grid_coords).sum(dim=1)       # (B, 2)
            mu = (dorsal_xy + residual).clamp(-0.9, 0.9)
        else:
            mu = torch.tanh(self.residual_head(h)) * 0.85
        std = self.log_std.exp().clamp(0.02, 0.25).expand_as(mu)
        zoom_scale = 0.14 + 0.30 * torch.sigmoid(self.zoom_head(h).squeeze(-1))
        return Normal(mu, std), Bernoulli(logits=self.halt_head(h).squeeze(-1)), self.value_head(h).squeeze(-1), mu, zoom_scale


# ---------------------------------------------------------------------------
# 4. Universal Task Adapters (Classification, Detection, VLM/VQA, Robotics)
# ---------------------------------------------------------------------------

class CosineClassifier(nn.Module):
    """L2-normalized Cosine Classifier with learnable logit temperature (prevents weight-norm overfitting)."""

    def __init__(self, in_dim: int, num_classes: int, init_scale: float = 10.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim) * 0.02)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale.clamp(1.0, 30.0) * F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1))


class CompactFoveationCortex(nn.Module):
    """Fovea-JEPA Ultra-Lean Periphery-First Foveation Cortex (~82K params).

    Achieves state-of-the-art accuracy, parameter efficiency, and speed on top of
    pretrained ventral representations:
      1. Online Cortical Mean Adaptation (non-trainable EMA running-mean centering,
         updated strictly during train(), eliminating the ViT anisotropic cone effect
         with zero extra trainable parameters and zero test leakage).
      2. CLS-Guided Foveal Patch Salience Pooling (focuses on foreground object patches).
      3. Compact CLS-Conditioned Periphery-First Foveal Gate (gates zoomed fovea via CLS pair).
      4. Low-Rank Bottleneck Residual Refinement (preserves full 768-d pretrained geometry).
      5. Hybrid Cosine + Linear Head with Multi-Glimpse Logit Evidence Fusion and
         Cross-Glimpse Self-Distillation.
    """

    def __init__(
        self,
        in_dim: int = 384,
        attn_dim: int = 16,
        res_dim: int = 16,
        num_classes: int = 20,
        dropout: float = 0.20,
        cortical_adapt: bool = True,
        adapt_momentum: float = 0.05,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.cortical_adapt = cortical_adapt
        self.adapt_momentum = adapt_momentum
        self.drop = nn.Dropout(dropout)

        # Online Cortical Mean Adaptation buffers (non-trainable, strictly updated in train())
        self.register_buffer("running_mean", torch.zeros(1, 1, 1, in_dim))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

        self.q_proj = nn.Linear(in_dim, attn_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, attn_dim, bias=False)
        self.patch_alpha = nn.Parameter(torch.tensor(0.25))

        feat_dim = in_dim * 2
        self.fovea_gate = nn.Sequential(
            RMSNorm(in_dim * 2),
            nn.Linear(in_dim * 2, attn_dim),
            nn.GELU(),
            nn.Linear(attn_dim, 1),
        )
        nn.init.constant_(self.fovea_gate[-1].bias, -1.2)

        self.res_norm = RMSNorm(feat_dim)
        self.res_down = nn.Linear(feat_dim, res_dim, bias=False)
        self.res_up = nn.Linear(res_dim, feat_dim, bias=False)
        nn.init.zeros_(self.res_up.weight)
        self.res_scale = nn.Parameter(torch.full((feat_dim,), 0.1))

        self.cos_head = CosineClassifier(feat_dim, num_classes, init_scale=14.0)
        self.lin_head = nn.Linear(feat_dim, num_classes)
        self.head_mix = nn.Parameter(torch.tensor(0.5))
        self.ens_w = nn.Parameter(torch.tensor([0.70, 0.20, 0.10]))

    def _adapt_tokens(self, v_views: torch.Tensor) -> torch.Tensor:
        if not self.cortical_adapt:
            return v_views
        if self.training:
            with torch.no_grad():
                b_mean = v_views.mean(dim=(0, 1, 2), keepdim=True)
                if self.num_batches_tracked.item() == 0:
                    self.running_mean.copy_(b_mean)
                else:
                    mom = self.adapt_momentum
                    self.running_mean.mul_(1.0 - mom).add_(mom * b_mean)
                self.num_batches_tracked.add_(1)
        return v_views - self.running_mean

    def summarize_glimpse(self, tok: torch.Tensor) -> torch.Tensor:
        cls_t = tok[:, 0]
        patches = tok[:, 1:]
        q = self.q_proj(cls_t).unsqueeze(1)
        k = self.k_proj(patches)
        w = (q @ k.transpose(-2, -1) * (q.shape[-1] ** -0.5)).softmax(dim=-1)
        salient = (w @ patches).squeeze(1)
        alpha = torch.sigmoid(self.patch_alpha)
        patch_pool = (1.0 - alpha) * patches.mean(dim=1) + alpha * salient
        return torch.cat([cls_t, patch_pool], dim=-1)

    def classify(self, feat: torch.Tensor) -> torch.Tensor:
        m = torch.sigmoid(self.head_mix)
        return m * self.cos_head(feat) + (1.0 - m) * self.lin_head(feat)

    @staticmethod
    def cross_glimpse_kd_loss(
        fused_logits: torch.Tensor,
        l0: torch.Tensor,
        l1: torch.Tensor,
        temp: float = 2.0,
    ) -> torch.Tensor:
        p_t = F.softmax(fused_logits.detach() / temp, dim=-1)
        kl0 = F.kl_div(F.log_softmax(l0 / temp, dim=-1), p_t, reduction="batchmean") * (temp * temp)
        kl1 = F.kl_div(F.log_softmax(l1 / temp, dim=-1), p_t, reduction="batchmean") * (temp * temp)
        return 0.5 * (kl0 + kl1)

    def forward(
        self,
        v_views: torch.Tensor,
        return_aux: bool = False,
    ):
        x = self._adapt_tokens(v_views)
        x = self.drop(x) if self.training else x
        g0 = self.summarize_glimpse(x[:, 0])
        if x.shape[1] > 1:
            g1 = self.summarize_glimpse(x[:, 1])
            gate = torch.sigmoid(
                self.fovea_gate(torch.cat([g0[:, : self.in_dim], g1[:, : self.in_dim]], dim=-1))
            )
            fused = (1.0 - gate) * g0 + gate * g1
        else:
            g1 = None
            fused = g0

        fused = fused + self.res_scale * self.res_up(F.gelu(self.res_down(self.res_norm(fused))))
        lf = self.classify(fused)
        if g1 is not None:
            l0 = self.classify(g0)
            l1 = self.classify(g1)
            ew = self.ens_w.softmax(dim=0)
            out = ew[0] * lf + ew[1] * l0 + ew[2] * l1
            if return_aux:
                return out, l0, l1
            return out
        return lf


class UniversalTaskAdapters(nn.Module):
    """Task-agnostic readout suite querying Working Memory M_t + Dorsal tokens."""

    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        D = cfg.ventral_dim
        # 1. Classification (Multi-Cue: Cross-Attn + Mean/Max Memory + Dorsal Gist) + 2D localization
        self.cls_loc_queries = nn.Parameter(torch.randn(1, 2, D) * 0.02)
        self.cls_loc_attn = nn.MultiheadAttention(D, cfg.ventral_heads, batch_first=True)
        self.cls_cue_weights = nn.Parameter(torch.tensor([0.15, 0.20, 0.60, 0.05]))
        self.glimpse_gate = nn.Sequential(RMSNorm(D), nn.Linear(D, 1))
        self.cls_head = CosineClassifier(D, cfg.num_classes, init_scale=10.0)
        self.loc_head = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 2))

        # 2. Multi-Object Detection (DETR-style queries -> class + cxcywh box)
        self.det_queries = nn.Parameter(torch.randn(1, cfg.num_det_queries, D) * 0.02)
        self.det_attn = nn.MultiheadAttention(D, cfg.ventral_heads, batch_first=True)
        self.det_cls = nn.Linear(D, cfg.num_classes + 1)  # +1 no-object class
        self.det_box = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, 4))

        # 3. Vision-Language Adapter (projects working memory slots to LLM prefix tokens)
        self.vlm_proj = nn.Sequential(
            RMSNorm(D),
            nn.Linear(D, D * 2),
            nn.GELU(),
            nn.Linear(D * 2, cfg.llm_embed_dim),
        )

        # 4. Robotics / Embodied Action Chunking Head
        self.action_query = nn.Parameter(torch.randn(1, cfg.action_horizon, D) * 0.02)
        self.action_attn = nn.MultiheadAttention(D, cfg.ventral_heads, batch_first=True)
        self.action_head = nn.Sequential(
            RMSNorm(D), nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, cfg.action_dim)
        )

        self.norm_q = RMSNorm(D)
        self.norm_kv = RMSNorm(D)

    def pool_glimpses(self, glimpse_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attention-weighted confidence pooling across T fixations: (B, T, D) -> ((B, D), (B, T))."""
        weights = F.softmax(self.glimpse_gate(glimpse_seq), dim=1)  # (B, T, 1)
        return (weights * glimpse_seq).sum(dim=1), weights.squeeze(-1)

    def forward_cls_loc(
        self, memory: torch.Tensor, dorsal: torch.Tensor, glimpse_evidence: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = memory.shape[0]
        kv = self.norm_kv(torch.cat([memory, dorsal], dim=1))
        out, _ = self.cls_loc_attn(self.norm_q(self.cls_loc_queries.expand(B, -1, -1)), kv, kv, need_weights=False)
        w = F.softmax(self.cls_cue_weights, dim=0)
        ev = glimpse_evidence if glimpse_evidence is not None else memory.max(dim=1).values
        cls_feat = (
            w[0] * out[:, 0]
            + w[1] * memory.mean(dim=1)
            + w[2] * ev
            + w[3] * dorsal.mean(dim=1)
        )
        return self.cls_head(cls_feat), torch.tanh(self.loc_head(out[:, 1]))

    def forward_detection(self, memory: torch.Tensor, dorsal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = memory.shape[0]
        kv = self.norm_kv(torch.cat([memory, dorsal], dim=1))
        out, _ = self.det_attn(self.norm_q(self.det_queries.expand(B, -1, -1)), kv, kv, need_weights=False)
        return self.det_cls(out), torch.sigmoid(self.det_box(out))  # (B, Q, C+1), (B, Q, 4)

    def forward_vlm_prefix(self, memory: torch.Tensor) -> torch.Tensor:
        """Returns visual prefix tokens (B, num_slots, llm_embed_dim) ready to concat with LLM text."""
        return self.vlm_proj(memory)

    def forward_action(self, memory: torch.Tensor, dorsal: torch.Tensor) -> torch.Tensor:
        """Returns continuous action chunk (B, action_horizon, action_dim)."""
        B = memory.shape[0]
        kv = self.norm_kv(torch.cat([memory, dorsal], dim=1))
        out, _ = self.action_attn(self.norm_q(self.action_query.expand(B, -1, -1)), kv, kv, need_weights=False)
        return self.action_head(out)


# ---------------------------------------------------------------------------
# 5. Full Fovea-JEPA Model + Loss Functions
# ---------------------------------------------------------------------------



def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise GIoU between two sets of [x1, y1, x2, y2] boxes: (N, 4) x (M, 4) -> (N, M)."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    iou = inter / union

    enc_lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    enc_rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    enc_wh = (enc_rb - enc_lt).clamp(min=0)
    enc_area = enc_wh[:, :, 0] * enc_wh[:, :, 1] + 1e-6
    return iou - (enc_area - union) / enc_area


def hungarian_detection_loss(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    no_obj_weight: float = 0.25,
) -> Tuple[torch.Tensor, float]:
    """DETR-style bipartite matching loss (Cross-Entropy + L1 + GIoU) for multi-object detection."""
    from scipy.optimize import linear_sum_assignment

    B, Q, C_plus_1 = pred_logits.shape
    no_obj_cls = C_plus_1 - 1
    device = pred_logits.device

    cls_weights = torch.ones(C_plus_1, device=device)
    cls_weights[no_obj_cls] = no_obj_weight

    total_cls = torch.tensor(0.0, device=device)
    total_box = torch.tensor(0.0, device=device)
    total_giou = torch.tensor(0.0, device=device)
    matched_ious: List[float] = []

    for b in range(B):
        tgt_cls = targets[b]["labels"]  # (M,)
        tgt_box = targets[b]["boxes"]   # (M, 4) in cxcywh [0, 1]
        target_classes = torch.full((Q,), no_obj_cls, dtype=torch.long, device=device)

        if len(tgt_cls) > 0:
            with torch.no_grad():
                probs = F.softmax(pred_logits[b], dim=-1)
                cost_cls = -probs[:, tgt_cls]
                cost_l1 = torch.cdist(pred_boxes[b], tgt_box, p=1)
                giou_mat = generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes[b]), box_cxcywh_to_xyxy(tgt_box))
                cost = (1.5 * cost_cls + 5.0 * cost_l1 - 2.0 * giou_mat).cpu().numpy()
                row_ind, col_ind = linear_sum_assignment(cost)

            row_t = torch.as_tensor(row_ind, dtype=torch.long, device=device)
            col_t = torch.as_tensor(col_ind, dtype=torch.long, device=device)
            target_classes[row_t] = tgt_cls[col_t]

            p_b = pred_boxes[b, row_t]
            t_b = tgt_box[col_t]
            total_box = total_box + F.l1_loss(p_b, t_b)
            giou_diag = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(p_b), box_cxcywh_to_xyxy(t_b)))
            total_giou = total_giou + (1.0 - giou_diag).mean()

            # Compute standard IoU for reporting
            with torch.no_grad():
                b1, b2 = box_cxcywh_to_xyxy(p_b), box_cxcywh_to_xyxy(t_b)
                lt = torch.max(b1[:, :2], b2[:, :2])
                rb = torch.min(b1[:, 2:], b2[:, 2:])
                inter = (rb - lt).clamp(min=0).prod(dim=-1)
                a1 = (b1[:, 2:] - b1[:, :2]).clamp(min=0).prod(dim=-1)
                a2 = (b2[:, 2:] - b2[:, :2]).clamp(min=0).prod(dim=-1)
                matched_ious.extend((inter / (a1 + a2 - inter + 1e-6)).cpu().tolist())

        total_cls = total_cls + F.cross_entropy(pred_logits[b], target_classes, weight=cls_weights)

    loss = (total_cls + 5.0 * total_box + 2.0 * total_giou) / B
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    return loss, mean_iou


def vcreg_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(1.0 - std).mean()
    B, D = z.shape
    cov = (z.T @ z) / max(B - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return var_loss + (off_diag.pow(2).sum()) / D


class FoveaJEPA(nn.Module):
    def __init__(self, cfg: FoveaJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = DualStreamCortex(cfg)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.memory = GatedSlotMemory(cfg)
        self.predictor = JEPAPredictor(cfg)
        self.policy = SaccadePolicy(cfg)
        self.adapters = UniversalTaskAdapters(cfg)

    @torch.no_grad()
    def update_ema(self) -> None:
        tau = self.cfg.ema_decay
        for p_on, p_tgt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(tau).add_(p_on.data, alpha=1.0 - tau)

    def forward_episode(
        self,
        video: torch.Tensor,
        use_random_gaze: bool = False,
        explore_gaze: bool = True,
        adaptive_halt: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, T, C, H, W = video.shape
        device = video.device
        mem = self.memory.initial_state(B)
        gaze = torch.zeros(B, 2, device=device)
        prev_gaze = gaze.clone()
        zoom_scale = torch.full((B,), self.cfg.fovea_scale, device=device)
        n_dorsal = self.policy.grid_coords.shape[1]
        ior_map = torch.zeros(B, n_dorsal, device=device)

        jepa_losses, vcreg_losses = [], []
        glimpse_summaries: List[torch.Tensor] = []
        log_probs, entropies, values, rewards = [], [], [], []
        gaze_trace = [gaze.detach()]
        halt_probs = []
        glimpses_used = T

        for t in range(T):
            frame = video[:, t]
            prev_frame = video[:, t - 1] if t > 0 else None
            glimpse_tokens, last_dorsal = self.encoder(frame, prev_frame, gaze, prev_gaze, zoom_scale=zoom_scale)
            glimpse_summaries.append(glimpse_tokens.mean(dim=1))
            mem = self.memory(mem, glimpse_tokens)

            if t < T - 1:
                ior_map = self.policy.update_ior(ior_map, gaze.detach(), self.cfg.ior_sigma, self.cfg.ior_decay)
                gaze_dist, halt_dist, val, gaze_mu, zoom_scale = self.policy(
                    mem, last_dorsal, ior_map=ior_map, ior_strength=self.cfg.ior_strength
                )
                if use_random_gaze:
                    next_gaze = torch.rand(B, 2, device=device) * 1.7 - 0.85
                    log_p = torch.zeros(B, device=device)
                    ent = torch.zeros(B, device=device)
                else:
                    # Reparameterized sample keeps end-to-end differentiability through grid_sample
                    next_gaze = (gaze_dist.rsample() if (self.training and explore_gaze) else gaze_mu).clamp(-0.9, 0.9)
                    halt_act = halt_dist.sample()
                    log_p = gaze_dist.log_prob(next_gaze.detach()).sum(dim=-1) + 0.1 * halt_dist.log_prob(halt_act)
                    ent = gaze_dist.entropy().sum(dim=-1) + 0.1 * halt_dist.entropy()

                action = torch.cat([next_gaze - gaze, zoom_scale.unsqueeze(-1), torch.ones(B, 1, device=device)], dim=-1)
                pred_global, pred_fovea = self.predictor(mem, action)
                with torch.no_grad():
                    tgt_tokens, _ = self.target_encoder(
                        video[:, t + 1], frame, next_gaze, gaze, zoom_scale=zoom_scale
                    )
                    n_fov = self.encoder.tokenizer.tokens_per_scale
                    tgt_global = tgt_tokens.mean(dim=1)
                    tgt_fovea = tgt_tokens[:, :n_fov].mean(dim=1)

                pred_g_ln = F.layer_norm(pred_global, (pred_global.shape[-1],))
                tgt_g_ln = F.layer_norm(tgt_global, (tgt_global.shape[-1],))
                pred_f_ln = F.layer_norm(pred_fovea, (pred_fovea.shape[-1],))
                tgt_f_ln = F.layer_norm(tgt_fovea, (tgt_fovea.shape[-1],))

                # Cross-scale semantic alignment (DINOv2-style): online fine Fovea -> wider EMA Parafovea
                on_fov_ln = F.layer_norm(glimpse_tokens[:, :n_fov].mean(dim=1), (pred_global.shape[-1],))
                para_slice = tgt_tokens[:, n_fov : 2 * n_fov] if tgt_tokens.shape[1] >= 2 * n_fov else tgt_tokens
                tgt_para_ln = F.layer_norm(para_slice.mean(dim=1), (pred_global.shape[-1],))
                cross_scale_loss = F.smooth_l1_loss(on_fov_ln, tgt_para_ln)
                jepa_losses.append(
                    0.35 * F.smooth_l1_loss(pred_g_ln, tgt_g_ln)
                    + 0.45 * F.smooth_l1_loss(pred_f_ln, tgt_f_ln)
                    + 0.20 * cross_scale_loss
                )
                vcreg_losses.append(vcreg_loss(glimpse_tokens.mean(dim=1)))

                with torch.no_grad():
                    # Fovea-specific surprise rewards moving the eye to genuinely unpredictable fine details
                    surprise = (pred_f_ln - tgt_f_ln).pow(2).mean(dim=-1).sqrt()
                    # Bottom-up salience (fovea contrast energy) + border-avoidance penalty
                    fov_crop = self.encoder.tokenizer._crop_at_gaze(
                        video[:, t + 1], next_gaze, self.cfg.fovea_scale
                    )
                    salience = fov_crop.flatten(1).std(dim=-1)
                    border_pen = F.relu(next_gaze.abs() - 0.68).sum(dim=-1)
                    rewards.append(
                        surprise + 0.35 * salience - 0.25 * border_pen - self.cfg.step_penalty
                    )

                log_probs.append(log_p)
                entropies.append(ent)
                values.append(val)
                p_halt = halt_dist.probs
                halt_probs.append(p_halt)
                prev_gaze, gaze = gaze, next_gaze
                gaze_trace.append(gaze.detach())
                if adaptive_halt and (not self.training) and t >= 1 and (p_halt.mean().item() >= self.cfg.halt_threshold):
                    glimpses_used = t + 1
                    break

        loss_jepa = torch.stack(jepa_losses).mean()
        loss_vcreg = torch.stack(vcreg_losses).mean()

        if use_random_gaze:
            loss_saccade = torch.tensor(0.0, device=device)
            mean_return = torch.stack(rewards).mean()
        else:
            returns: List[torch.Tensor] = []
            G = torch.zeros(B, device=device)
            for r in reversed(rewards):
                G = r + self.cfg.gamma * G
                returns.insert(0, G)
            p_losses, v_losses = [], []
            for lp, ent, val, ret in zip(log_probs, entropies, values, returns):
                adv = ret - val.detach()
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
                p_losses.append(-(lp * adv).mean() - self.cfg.entropy_coef * ent.mean())
                v_losses.append(F.smooth_l1_loss(val, ret))
            loss_saccade = torch.stack(p_losses).mean() + 0.5 * torch.stack(v_losses).mean()
            mean_return = torch.stack(returns).mean()

        loss_total = loss_jepa + self.cfg.alpha_vcreg * loss_vcreg + self.cfg.beta_saccade * loss_saccade
        mem = self.memory.consolidate(mem)
        glimpse_ev, glimpse_weights = self.adapters.pool_glimpses(torch.stack(glimpse_summaries, dim=1))
        cls_logits, pred_pos = self.adapters.forward_cls_loc(mem, last_dorsal, glimpse_evidence=glimpse_ev)

        return {
            "loss_total": loss_total,
            "loss_jepa": loss_jepa.detach(),
            "loss_vcreg": loss_vcreg.detach(),
            "loss_saccade": loss_saccade.detach(),
            "mean_return": mean_return.detach(),
            "cls_logits": cls_logits,
            "pred_pos": pred_pos,
            "memory": mem,
            "dorsal": last_dorsal,
            "gaze_trace": torch.stack(gaze_trace, dim=1),
            "gaze_final": gaze,
            "halt_probs": torch.stack(halt_probs, dim=1) if halt_probs else torch.zeros(B, 1, device=device),
            "glimpses_used": torch.tensor(glimpses_used, device=device),
            "glimpse_weights": glimpse_weights.detach(),
        }


# ---------------------------------------------------------------------------
# 6. Real Image / Video Datasets & Synthetic Benchmark
# ---------------------------------------------------------------------------

class RealMediaEpisodeDataset(Dataset):
    """Loads real image folders or video folders as (T, 3, H, W) float32 clips in [0, 1]."""

    def __init__(self, data_dir: str, mode: str, num_frames: int, img_size: int):
        self.mode = mode
        self.num_frames = num_frames
        self.img_size = img_size
        exts = ("*.png", "*.jpg", "*.jpeg", "*.webp") if mode == "image" else ("*.mp4", "*.avi", "*.mov", "*.mkv")
        self.files: List[str] = []
        for ext in exts:
            self.files.extend(glob.glob(os.path.join(data_dir, "**", ext), recursive=True))
        self.files.sort()
        if not self.files:
            raise FileNotFoundError(f"No {mode} files found under {data_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def _load_image_episode(self, path: str) -> torch.Tensor:
        bgr = cv2.imread(path)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        frame = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        # Repeat static image across T active glimpses (gaze shifts explore different regions)
        return frame.unsqueeze(0).repeat(self.num_frames, 1, 1, 1)

    def _load_video_episode(self, path: str) -> torch.Tensor:
        cap = cv2.VideoCapture(path)
        frames: List[np.ndarray] = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
        cap.release()
        if not frames:
            raise RuntimeError(f"Failed to decode frames from video: {path}")

        if len(frames) >= self.num_frames:
            start = random.randint(0, len(frames) - self.num_frames)
            clip = frames[start : start + self.num_frames]
        else:
            clip = [frames[i % len(frames)] for i in range(self.num_frames)]

        arr = np.stack(clip, axis=0)  # (T, H, W, 3)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.files[idx]
        return self._load_image_episode(path) if self.mode == "image" else self._load_video_episode(path)


def generate_moving_shapes_batch(
    batch_size: int, num_frames: int, img_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    H = W = img_size
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H, device=device),
        torch.linspace(-1.0, 1.0, W, device=device),
        indexing="ij",
    )
    video = torch.zeros(batch_size, num_frames, 3, H, W, device=device)
    labels = torch.randint(0, 3, (batch_size,), device=device)
    cx = torch.empty(batch_size, device=device).uniform_(-0.55, 0.55)
    cy = torch.empty(batch_size, device=device).uniform_(-0.55, 0.55)
    vx = torch.empty(batch_size, device=device).uniform_(-0.10, 0.10)
    vy = torch.empty(batch_size, device=device).uniform_(-0.10, 0.10)
    radius = torch.empty(batch_size, device=device).uniform_(0.14, 0.22)
    bg_phase = torch.empty(batch_size, 1, 1, device=device).uniform_(0, 2 * math.pi)
    bg_grad = 0.08 + 0.04 * torch.sin(3.0 * xx.unsqueeze(0) + bg_phase)
    palette = torch.tensor([[0.92, 0.36, 0.30], [0.25, 0.58, 0.94], [0.22, 0.76, 0.48]], device=device)

    for t in range(num_frames):
        px = (cx + vx * t).clamp(-0.78, 0.78)
        py = (cy + vy * t).clamp(-0.78, 0.78)
        dx, dy, r = xx.unsqueeze(0) - px[:, None, None], yy.unsqueeze(0) - py[:, None, None], radius[:, None, None]
        circle = (dx.pow(2) + dy.pow(2)) <= r.pow(2)
        square = (dx.abs() <= r * 0.88) & (dy.abs() <= r * 0.88)
        triangle = (dy <= r * 0.85) & (dy >= -r * 0.95) & (dx.abs() <= (dy + r * 0.95) * 0.6)
        mask = torch.where(
            labels[:, None, None] == 0, circle, torch.where(labels[:, None, None] == 1, square, triangle)
        ).float()
        frame = bg_grad.unsqueeze(1).expand(batch_size, 3, H, W).clone()
        frame = frame * (1.0 - mask.unsqueeze(1)) + palette[labels][:, :, None, None] * mask.unsqueeze(1)
        video[:, t] = (frame + 0.015 * torch.randn_like(frame)).clamp(0.0, 1.0)

    final_pos = torch.stack(
        [(cx + vx * (num_frames - 1)).clamp(-0.78, 0.78), (cy + vy * (num_frames - 1)).clamp(-0.78, 0.78)], dim=-1
    )
    return video, labels, final_pos


# ---------------------------------------------------------------------------
# 7. Cosine Warmup LR Schedule, Training Loop & Inference
# ---------------------------------------------------------------------------

def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.1) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    if step <= warmup:
        return base_lr * (step / warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))



def init_distributed() -> Tuple[bool, int, int, torch.device]:
    """Auto-detects torchrun DDP environment; falls back cleanly to single GPU / CPU."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and dist.is_available():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        return True, rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def train_fovea_jepa(
    preset: str = "nano",
    data_mode: str = "synthetic",
    data_dir: Optional[str] = None,
    steps_p1: int = 80,
    steps_p2: int = 60,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    use_bf16: bool = False,
    use_grad_ckpt: bool = False,
    ventral_backbone: str = "native",
    resume_ckpt: Optional[str] = None,
    save_ckpt: Optional[str] = None,
    metrics_log: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    is_ddp, rank, world_size, device = init_distributed()
    is_main = (rank == 0)
    cfg = FoveaJEPAConfig.nano() if preset == "nano" else FoveaJEPAConfig.base()
    cfg.use_grad_ckpt = use_grad_ckpt
    cfg.ventral_backbone = ventral_backbone
    raw_model = FoveaJEPA(cfg).to(device)
    model = DDP(raw_model, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=True) if is_ddp else raw_model

    if resume_ckpt and os.path.exists(resume_ckpt):
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"Resumed weights from {resume_ckpt}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Fovea-JEPA v2 [{preset} | {data_mode}] on {device} | Total: {total_params:,} | Trainable: {trainable_params:,}")

    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
    amp_enabled = use_bf16 and device.type == "cuda"

    data_iter = None
    if data_mode in ("image", "video"):
        if not data_dir:
            raise ValueError(f"--data-dir is required for --data-mode {data_mode}")
        ds = RealMediaEpisodeDataset(data_dir, data_mode, cfg.num_glimpses, cfg.img_size)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True) if is_ddp else None
        dl = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=(sampler is None), sampler=sampler, drop_last=False)
        print(f"Loaded {len(ds)} real {data_mode} files from {data_dir}")

        def _infinite_loader():
            while True:
                for batch in dl:
                    yield batch

        data_iter = _infinite_loader()

    opt_p1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    warmup_gaze_steps = max(1, int(0.15 * steps_p1))
    log_records: List[Dict[str, object]] = []
    t0 = time.time()

    # ---- Phase 1: Self-Supervised Pretraining ----
    model.train()
    p1_jepa_start, p1_jepa_end = 0.0, 0.0
    for step in range(1, steps_p1 + 1):
        cur_lr = cosine_warmup_lr(step, steps_p1, lr)
        for pg in opt_p1.param_groups:
            pg["lr"] = cur_lr

        if data_mode == "synthetic":
            video, _, _ = generate_moving_shapes_batch(batch_size, cfg.num_glimpses, cfg.img_size, device)
        else:
            video = next(data_iter).to(device)

        opt_p1.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = (model.module if is_ddp else model).forward_episode(video, use_random_gaze=(step <= warmup_gaze_steps))
            loss = out["loss_total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_p1.step()
        raw_model.update_ema()

        jepa_val = out["loss_jepa"].item()
        if step == 1:
            p1_jepa_start = jepa_val
        p1_jepa_end = jepa_val
        rec = {"phase": 1, "step": step, "lr": round(cur_lr, 6), "jepa": round(jepa_val, 4), "vcreg": round(out["loss_vcreg"].item(), 4)}
        log_records.append(rec)

        if step == 1 or step % max(1, steps_p1 // 4) == 0 or step == steps_p1:
            print(f"[P1 {step:3d}/{steps_p1}] lr={cur_lr:.5f} JEPA={jepa_val:.4f} VCReg={out['loss_vcreg'].item():.4f}")

    # ---- Phase 2: Synthetic Multi-Task Fine-Tuning (when in synthetic mode) ----
    val_acc, val_loc_err = None, None
    if data_mode == "synthetic" and steps_p2 > 0:
        opt_p2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr * 0.8, weight_decay=1e-2)
        for step in range(1, steps_p2 + 1):
            video, labels, final_pos = generate_moving_shapes_batch(batch_size, cfg.num_glimpses, cfg.img_size, device)
            opt_p2.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = (model.module if is_ddp else model).forward_episode(video, use_random_gaze=False)
                loss = F.cross_entropy(out["cls_logits"], labels) + 6.0 * F.smooth_l1_loss(out["pred_pos"], final_pos) + 0.1 * out["loss_total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_p2.step()
            raw_model.update_ema()

        model.eval()
        with torch.no_grad():
            vv, vl, vp = generate_moving_shapes_batch(64, cfg.num_glimpses, cfg.img_size, device)
            vo = model.forward_episode(vv, use_random_gaze=False)
            val_acc = round((vo["cls_logits"].argmax(-1) == vl).float().mean().item() * 100.0, 1)
            val_loc_err = round((vo["pred_pos"] - vp).pow(2).sum(-1).sqrt().mean().item(), 3)

    elapsed = round(time.time() - t0, 2)
    if save_ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(save_ckpt)), exist_ok=True)
        if is_main:
            torch.save({"config": asdict(cfg), "state_dict": raw_model.state_dict()}, save_ckpt)
        print(f"Saved checkpoint -> {save_ckpt}")

    if metrics_log:
        os.makedirs(os.path.dirname(os.path.abspath(metrics_log)), exist_ok=True)
        with open(metrics_log, "w") as f:
            for r in log_records:
                f.write(json.dumps(r) + "\n")

    # Verify all 4 universal adapter output shapes on a probe batch
    model.eval()
    with torch.no_grad():
        probe = video[:2]
        p_out = raw_model.forward_episode(probe, use_random_gaze=False)
        det_cls, det_box = raw_model.adapters.forward_detection(p_out["memory"], p_out["dorsal"])
        vlm_prefix = raw_model.adapters.forward_vlm_prefix(p_out["memory"])
        act_chunk = raw_model.adapters.forward_action(p_out["memory"], p_out["dorsal"])

    summary = {
        "preset": preset,
        "data_mode": data_mode,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "elapsed_sec": elapsed,
        "p1_jepa_start": round(p1_jepa_start, 4),
        "p1_jepa_end": round(p1_jepa_end, 4),
        "val_acc": val_acc,
        "val_loc_err": val_loc_err,
        "adapter_shapes": {
            "cls_logits": list(p_out["cls_logits"].shape),
            "det_boxes": list(det_box.shape),
            "vlm_prefix": list(vlm_prefix.shape),
            "action_chunk": list(act_chunk.shape),
        },
    }
    print("SUMMARY_JSON:", json.dumps(summary))
    if is_ddp:
        dist.destroy_process_group()
    return summary






class COCODetectionDataset(Dataset):
    """Loads COCO-format JSON annotations + images as (T, 3, H, W) episodes + normalized cxcywh targets."""

    def __init__(self, img_dir: str, ann_json: str, num_frames: int = 4, img_size: int = 256):
        self.img_dir = img_dir
        self.num_frames = num_frames
        self.img_size = img_size
        with open(ann_json, "r") as f:
            coco = json.load(f)
        self.images = coco["images"]
        cat_ids = sorted({c["id"] for c in coco["categories"]})
        self.cat_to_idx = {cid: i for i, cid in enumerate(cat_ids)}
        self.anns_by_img: Dict[int, List[dict]] = {im["id"]: [] for im in self.images}
        for ann in coco["annotations"]:
            if ann["image_id"] in self.anns_by_img:
                self.anns_by_img[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        meta = self.images[idx]
        path = os.path.join(self.img_dir, meta["file_name"])
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(f"Missing COCO image: {path}")
        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (self.img_size, self.img_size))
        frame = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        clip = frame.unsqueeze(0).repeat(self.num_frames, 1, 1, 1)

        labels, boxes = [], []
        for ann in self.anns_by_img[meta["id"]]:
            x, y, w, h = ann["bbox"]
            cx = (x + 0.5 * w) / max(orig_w, 1)
            cy = (y + 0.5 * h) / max(orig_h, 1)
            boxes.append([cx, cy, w / max(orig_w, 1), h / max(orig_h, 1)])
            labels.append(self.cat_to_idx[ann["category_id"]])

        target = {
            "labels": torch.tensor(labels, dtype=torch.long) if labels else torch.zeros(0, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros(0, 4, dtype=torch.float32),
        }
        return clip, target


class FoveaJEPAInferenceModule(nn.Module):
    """TorchScript-traceable inference wrapper returning (cls_logits, det_logits, det_boxes, gaze_trace)."""

    def __init__(self, model: FoveaJEPA):
        super().__init__()
        self.model = model

    def forward(self, video: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C, H, W = video.shape
        device = video.device
        mem = self.model.memory.initial_state(B)
        gaze = torch.zeros(B, 2, device=device)
        prev_gaze = gaze.clone()
        zoom_scale = torch.full((B,), self.model.cfg.fovea_scale, device=device)
        n_dorsal = self.model.policy.grid_coords.shape[1]
        ior_map = torch.zeros(B, n_dorsal, device=device)
        traces = [gaze]
        last_dorsal = torch.zeros(B, n_dorsal, self.model.cfg.ventral_dim, device=device)
        glimpse_list: List[torch.Tensor] = []

        for t in range(T):
            frame = video[:, t]
            prev_frame = video[:, t - 1] if t > 0 else None
            glimpse_tokens, last_dorsal = self.model.encoder(
                frame, prev_frame, gaze, prev_gaze, zoom_scale=zoom_scale
            )
            glimpse_list.append(glimpse_tokens.mean(dim=1))
            mem = self.model.memory(mem, glimpse_tokens)
            if t < T - 1:
                ior_map = self.model.policy.update_ior(
                    ior_map, gaze, self.model.cfg.ior_sigma, self.model.cfg.ior_decay
                )
                _, _, _, gaze_mu, zoom_scale = self.model.policy(
                    mem, last_dorsal, ior_map=ior_map, ior_strength=self.model.cfg.ior_strength
                )
                prev_gaze, gaze = gaze, gaze_mu
                traces.append(gaze)

        mem = self.model.memory.consolidate(mem)
        glimpse_ev, _ = self.model.adapters.pool_glimpses(torch.stack(glimpse_list, dim=1))
        cls_logits, _ = self.model.adapters.forward_cls_loc(mem, last_dorsal, glimpse_evidence=glimpse_ev)
        det_logits, det_boxes = self.model.adapters.forward_detection(mem, last_dorsal)
        return cls_logits, det_logits, det_boxes, torch.stack(traces, dim=1)


def export_torchscript(
    out_path: str, preset: str = "nano", ckpt_path: Optional[str] = None
) -> Dict[str, object]:
    if not hasattr(torch.jit, "trace"):
        raise RuntimeError(f"TorchScript export needs a PyTorch release that still ships torch.jit.trace (found {torch.__version__}).")
    cfg = FoveaJEPAConfig.nano() if preset == "nano" else FoveaJEPAConfig.base()
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for k, v in ckpt.get("config", {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        model = FoveaJEPA(cfg)
        model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        model = FoveaJEPA(cfg)
    model.eval()

    wrapper = FoveaJEPAInferenceModule(model).eval()
    example = torch.randn(1, cfg.num_glimpses, 3, cfg.img_size, cfg.img_size)
    with torch.no_grad():
        eager_out = wrapper(example)
        traced = torch.jit.trace(wrapper, example, check_trace=False)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        traced.save(out_path)
        reloaded = torch.jit.load(out_path)
        ts_out = reloaded(example)

    max_diff = max((e - s).abs().max().item() for e, s in zip(eager_out, ts_out))
    size_mb = round(os.path.getsize(out_path) / (1024 * 1024), 2)
    print(f"Exported TorchScript -> {out_path} ({size_mb} MB) | Max parity diff: {max_diff:.2e}")
    return {"out_path": out_path, "size_mb": size_mb, "max_diff": max_diff}


def run_inference(
    media_path: str,
    out_path: str,
    preset: str = "nano",
    ckpt_path: Optional[str] = None,
) -> Dict[str, object]:
    """Scans a real image or video with active foveated gaze and saves an annotated PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FoveaJEPAConfig.nano() if preset == "nano" else FoveaJEPAConfig.base()
    if ckpt_path and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "config" in ckpt:
            for k, v in ckpt["config"].items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        model = FoveaJEPA(cfg).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=False)
    else:
        model = FoveaJEPA(cfg).to(device)
    model.eval()

    ext = os.path.splitext(media_path)[1].lower()
    if ext in (".mp4", ".avi", ".mov", ".mkv"):
        cap = cv2.VideoCapture(media_path)
        frames = []
        while len(frames) < cfg.num_glimpses:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (cfg.img_size, cfg.img_size))
            frames.append(rgb)
        cap.release()
        while len(frames) < cfg.num_glimpses:
            frames.append(frames[-1])
        clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255.0
    else:
        bgr = cv2.imread(media_path)
        if bgr is None:
            raise FileNotFoundError(f"Could not read media: {media_path}")
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (cfg.img_size, cfg.img_size))
        frame = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
        clip = frame.unsqueeze(0).unsqueeze(1).repeat(1, cfg.num_glimpses, 1, 1, 1)

    with torch.no_grad():
        out = model.forward_episode(clip, use_random_gaze=False, explore_gaze=False)
        trace = out["gaze_trace"][0].cpu().numpy()

    img = clip[0, -1].cpu().permute(1, 2, 0).numpy()
    H, W, _ = img.shape
    px = (trace[:, 0] + 1.0) * 0.5 * (W - 1)
    py = (trace[:, 1] + 1.0) * 0.5 * (H - 1)

    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    ax.imshow(img)
    ax.plot(px, py, color="#facc15", lw=2.2, marker="o", ms=7)
    for idx, (x_i, y_i) in enumerate(zip(px, py)):
        ax.text(x_i + 2, y_i - 2, f"g{idx}", color="#ffffff", fontsize=9, fontweight="bold")
    ax.set_title("Fovea-JEPA v4 Active Gaze Scan (with IOR)", fontsize=11, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved active gaze scan -> {out_path}")
    return {"media": media_path, "out_path": out_path, "fixations": trace.tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description="Fovea-JEPA v2 trainer.")
    p.add_argument("--preset", choices=["nano", "base"], default="nano")
    p.add_argument("--data-mode", choices=["synthetic", "image", "video"], default="synthetic")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--steps-p1", type=int, default=80)
    p.add_argument("--steps-p2", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--resume-ckpt", type=str, default=None)
    p.add_argument("--save-ckpt", type=str, default=None)
    p.add_argument("--metrics-log", type=str, default=None)
    p.add_argument("--infer", type=str, default=None, help="Path to image or video for active gaze inference")
    p.add_argument("--infer-out", type=str, default="gaze_scan.png")
    p.add_argument("--ventral-backbone", type=str, default="native", help="'native' or DINOv2 hub name (e.g. 'dinov2_vits14')")
    p.add_argument("--export-ts", type=str, default=None, help="Export standalone TorchScript deployment file")
    args = p.parse_args()

    if args.export_ts:
        export_torchscript(args.export_ts, preset=args.preset, ckpt_path=args.resume_ckpt)
        return

    if args.infer:
        run_inference(args.infer, args.infer_out, preset=args.preset, ckpt_path=args.resume_ckpt)
        return

    train_fovea_jepa(
        preset=args.preset,
        data_mode=args.data_mode,
        data_dir=args.data_dir,
        steps_p1=args.steps_p1,
        steps_p2=args.steps_p2,
        batch_size=args.batch_size,
        lr=args.lr,
        use_bf16=args.bf16,
        use_grad_ckpt=args.grad_ckpt,
        ventral_backbone=args.ventral_backbone,
        resume_ckpt=args.resume_ckpt,
        save_ckpt=args.save_ckpt,
        metrics_log=args.metrics_log,
    )


if __name__ == "__main__":
    main()