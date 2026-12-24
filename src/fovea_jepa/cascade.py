"""FoveaCascade: one shared classifier over a cheap global look, a foveal crop and a higher-resolution look.

Token layout per view (20 tokens): [CLS, 16 pooled patches (4x4), CLS of blocks -4, -3, -2] from a frozen ViT.
View order: 0 = global 224px (always computed), 1 = central 0.72x crop at 224px, 2 = global at 308px.
Views 1 and 2 are only needed for images whose first-view prediction is uncertain (see `predict_cascade`).

FoveaCascade-S (`FoveaCascade.s_variant`) is trained so that it can stop after any view (see `predict_staged`), and learns how much
to use the intermediate-layer tokens. The paper trains it with `mirror_batch`.
"""
import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import RMSNorm

NUM_TOKENS = 20


@torch.no_grad()
def encode_view(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Run a frozen DINOv2 (torch.hub) or timm ViT on normalised images and return [B, 20, D] tokens."""
    if hasattr(backbone, "interpolate_pos_encoding"):  # DINOv2 hub model
        outs = [(p, c) for p, c in backbone.get_intermediate_layers(images, n=4, return_class_token=True, norm=True)]
    else:
        outs = [(p, c[:, 0]) for p, c in backbone.forward_intermediates(
            images, indices=4, norm=True, return_prefix_tokens=True, output_fmt="NLC", intermediates_only=True)]
    patches, cls = outs[-1]
    b, n, d = patches.shape
    g = math.isqrt(n)
    pooled = F.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(b, d, g, g), 4).flatten(2).transpose(1, 2)
    return torch.cat([cls.unsqueeze(1), pooled] + [c.unsqueeze(1) for _, c in outs[:3]], dim=1)


class FoveaCascade(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, num_views: int = 3, attn_dim: int = 16, res_dim: int = 64,
                 dropout: float = 0.2, kd_weight: float = 0.1, staged: bool = False, layer_scale: Optional[float] = None):
        super().__init__()
        feat = 5 * in_dim
        self.num_views, self.attn_dim, self.kd_weight = num_views, attn_dim, kd_weight
        self.drop = nn.Dropout(dropout)
        # hybrid cosine + linear classifier, shared by every view
        self.cos_weight = nn.Parameter(torch.randn(num_classes, feat) * 0.02)
        self.cos_scale = nn.Parameter(torch.tensor(14.0))
        self.linear = nn.Linear(feat, num_classes)
        self.head_mix = nn.Parameter(torch.tensor(0.5))
        # CLS-guided patch pooling
        self.query = nn.Linear(in_dim, attn_dim, bias=False)
        self.key = nn.Linear(in_dim, attn_dim, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        # zero-initialised low-rank residual
        self.res_norm = RMSNorm(feat)
        self.res_down = nn.Linear(feat, res_dim, bias=False)
        self.res_up = nn.Linear(res_dim, feat, bias=False)
        nn.init.zeros_(self.res_up.weight)
        # learned view weights
        self.view_logits = nn.Parameter(torch.tensor([0.5] + [0.0] * (num_views - 1)))
        self.temperature = nn.Parameter(torch.tensor(1.0))
        # FoveaCascade-S: supervised intermediate fusions and a learned scale for the three intermediate-layer CLS tokens
        self.stage_temperature = nn.Parameter(torch.ones(num_views)) if staged else None
        self.layer_scale = nn.Parameter(torch.full((3, 1), float(layer_scale))) if layer_scale is not None else None
        self.register_buffer("mean", torch.zeros(1, num_views, NUM_TOKENS, in_dim))
        self.register_buffer("std", torch.ones(1, num_views, NUM_TOKENS, in_dim))

    @classmethod
    def s_variant(cls, in_dim: int, num_classes: int, **kwargs) -> "FoveaCascade":
        """FoveaCascade-S with the settings used in the paper."""
        return cls(in_dim, num_classes, **{"staged": True, "layer_scale": 0.2, **kwargs})

    @torch.no_grad()
    def fit_normalisation(self, tokens: torch.Tensor, mode: str = "zscore") -> None:
        """Set feature statistics from TRAINING tokens [N, V, 20, D]. mode: none | centre | zscore."""
        self.mean.zero_(); self.std.fill_(1.0)
        if mode == "centre":
            self.mean.copy_(tokens[:, :, :17].mean((0, 1, 2), keepdim=True).expand_as(self.mean))
        elif mode == "zscore":
            for g in (slice(0, 1), slice(1, 17), slice(17, 18), slice(18, 19), slice(19, 20)):
                self.mean[:, :, g] = tokens[:, :, g].mean((0, 2), keepdim=True)
                self.std[:, :, g] = tokens[:, :, g].std((0, 2), keepdim=True)
        elif mode != "none":
            raise ValueError(mode)

    def classify_view(self, tokens: torch.Tensor, view: int) -> torch.Tensor:
        """Logits [B, C] from the tokens [B, 20, D] of a single view."""
        t = (tokens - self.mean[:, view]) / self.std[:, view]
        if self.layer_scale is not None:
            t = torch.cat([t[:, :17], t[:, 17:] * self.layer_scale], 1)
        cls, patches = t[:, 0], t[:, 1:17]
        w = (self.query(cls).unsqueeze(1) @ self.key(patches).transpose(-2, -1) / math.sqrt(self.attn_dim)).softmax(-1)
        a = torch.sigmoid(self.alpha)
        pooled = (1 - a) * patches.mean(1) + a * (w @ patches).squeeze(1)
        f = self.drop(torch.cat([cls, pooled, t[:, 17], t[:, 18], t[:, 19]], -1))
        f = f + self.res_up(F.gelu(self.res_down(self.res_norm(f))))
        m = torch.sigmoid(self.head_mix)
        cos = self.cos_scale.clamp(1, 30) * F.linear(F.normalize(f, dim=-1), F.normalize(self.cos_weight, dim=-1))
        return m * cos + (1 - m) * self.linear(f)

    def fuse(self, view_logits: torch.Tensor) -> torch.Tensor:
        """Combine the logits [B, k, C] of the first k views."""
        k = view_logits.shape[1]
        t = self.temperature if k == self.num_views or self.stage_temperature is None else self.stage_temperature[k - 1]
        return t * (self.view_logits[:k].softmax(0).view(1, -1, 1) * view_logits).sum(1)

    def forward(self, tokens: torch.Tensor, return_views: bool = False):
        per_view = torch.stack([self.classify_view(tokens[:, v], v) for v in range(self.num_views)], 1)
        fused = self.fuse(per_view)
        return (fused, per_view) if return_views else fused

    def loss(self, tokens: torch.Tensor, y: torch.Tensor, label_smoothing: float = 0.05) -> torch.Tensor:
        fused, per_view = self.forward(tokens, return_views=True)
        ce = lambda o: F.cross_entropy(o, y, label_smoothing=label_smoothing)
        teacher = (fused.detach() / 2).softmax(-1)
        kl = lambda o: 4 * F.kl_div((o / 2).log_softmax(-1), teacher, reduction="batchmean")
        views = per_view.unbind(1)
        total = ce(fused) + 0.5 * sum(map(ce, views)) / len(views) + self.kd_weight * sum(map(kl, views)) / len(views)
        if self.stage_temperature is not None:
            middle = [self.fuse(per_view[:, :k]) for k in range(2, self.num_views)]
            total = total + sum(0.5 * ce(m) + self.kd_weight * kl(m) for m in middle)
        return total

    @torch.no_grad()
    def predict_cascade(self, first: torch.Tensor, more_views: Callable[[torch.Tensor], torch.Tensor],
                        threshold: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Early-exit inference.

        first: tokens of view 0, [B, 20, D]. more_views(idx) must return tokens [len(idx), V - 1, 20, D] of the remaining
        views for the uncertain images only. Returns (predicted class, mask of images that exited after view 0).
        """
        l0 = self.classify_view(first, 0)
        logp = l0.log_softmax(-1)
        exited = -(logp.exp() * logp).sum(-1) <= threshold
        pred = l0.argmax(-1)
        idx = (~exited).nonzero().flatten()
        if len(idx):
            rest = more_views(idx)
            per_view = torch.stack([l0[idx]] + [self.classify_view(rest[:, v - 1], v) for v in range(1, self.num_views)], 1)
            pred[idx] = self.fuse(per_view).argmax(-1)
        return pred, exited

    @torch.no_grad()
    def predict_staged(self, first: torch.Tensor, next_view: Callable[[torch.Tensor, int], torch.Tensor],
                       threshold: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add one view at a time and stop as soon as the fused prediction is certain enough.

        first: tokens of view 0, [B, 20, D]. next_view(idx, v) must return tokens [len(idx), 20, D] of view v for those images.
        Returns (predicted class, number of views used per image).
        """
        logits = self.classify_view(first, 0).unsqueeze(1)
        pred = first.new_zeros(len(first), dtype=torch.long)
        used = torch.ones_like(pred)
        idx = torch.arange(len(first), device=first.device)
        for k in range(1, self.num_views + 1):
            fused = logits[:, 0] if k == 1 else self.fuse(logits)
            pred[idx], used[idx] = fused.argmax(-1), k
            if k == self.num_views:
                break
            logp = fused.log_softmax(-1)
            go = -(logp.exp() * logp).sum(-1) > threshold
            idx, logits = idx[go], logits[go]
            if len(idx) == 0:
                break
            logits = torch.cat([logits, self.classify_view(next_view(idx, k), k).unsqueeze(1)], 1)
        return pred, used


def mirror_batch(tokens: torch.Tensor, mirrored: torch.Tensor) -> torch.Tensor:
    """Training-time augmentation: replace each image by its mirrored copy (all views together) with probability 1/2."""
    keep = torch.rand(len(tokens), 1, 1, 1, device=tokens.device) >= 0.5
    return torch.where(keep, tokens, mirrored)


__all__ = ["FoveaCascade", "encode_view", "mirror_batch", "NUM_TOKENS"]
