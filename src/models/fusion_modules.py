"""Custom modules for YOLOv9s-Fusion.

The paper (Khan et al., IEEE IoT-J 2025) describes four architectural ingredients on top of
YOLOv9s.  Each one is implemented here as a self-contained ``nn.Module`` so that it can be
switched on/off in the ablation study:

1. ``TransformerFusion`` — "Transformer-based auxiliary module ... to capture long-range
   dependencies and refine contextual relationships" (Sec. III-D).  A pre-norm transformer
   encoder (multi-head self-attention + GELU FFN, residual) applied to the deepest feature
   map.  The branch is gated by a zero-initialised 1x1 convolution, so the module is an
   exact identity at initialisation and cannot destroy warm-started features.
2. ``MultiScaleContext`` — Eq. (4):  F_fusion = sum_i lambda_i * F_i with *learnable*
   softmax-normalised lambda.  Produces one context map at the P4 stride.
3. ``LevelRefine`` — Eq. (5):  F_refined = Conv(F_fusion, W_adapt).  Projects one detection
   level concatenated with the context map back to the level's channels and refines it with
   a light "adaptive convolution" (depth-wise 3x3 + point-wise 1x1).
4. ``SelectiveMask`` — Eq. (3):  F_aug = M ⊙ F_orig, a *selective* mask that erases image
   regions while avoiding the ground-truth boxes (so it regularises background/texture
   instead of destroying the damage pattern).

``ResizeConcat`` replaces ``Concat`` in the fusion models: it aligns every input to the
*largest* spatial size before concatenation.  (Aligning to the first input is a classic FPN
bug: the up-sampled deep feature must grow to the skip-connection resolution, not the other
way round, otherwise the whole neck silently runs at half resolution.)

Channel bookkeeping is deliberately explicit (no width/depth scaling) because
``yolov9s.yaml`` in ultralytics defines a single fixed scale.
"""
from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import Conv

__all__ = ["TransformerFusion", "MultiScaleContext", "LevelRefine", "SelectiveMask",
           "ResizeConcat", "ZeroGate", "DropPath"]


class ResizeConcat(nn.Module):
    """Concatenation that first aligns all inputs to the largest spatial size."""

    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, xs):
        th = max(x.shape[-2] for x in xs)
        tw = max(x.shape[-1] for x in xs)
        out = []
        for x in xs:
            if x.shape[-2:] != (th, tw):
                x = F.interpolate(x, size=(th, tw), mode="nearest")
            out.append(x)
        return torch.cat(out, self.dim)


class ZeroGate(nn.Module):
    """Per-channel learnable gate initialised to zero (used for new aux branches)."""

    def __init__(self, c1: int):
        super().__init__()
        self.g = nn.Parameter(torch.zeros(1, c1, 1, 1))

    def forward(self, x):
        return x * self.g


class DropPath(nn.Module):
    """Stochastic depth (per-sample residual dropout)."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class MHSA(nn.Module):
    """Multi-head self-attention over flattened spatial tokens (pre-norm)."""

    def __init__(self, dim: int, heads: int = 4, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} not divisible by heads {heads}"
        self.heads = heads
        self.dim = dim
        self.scale = (dim // heads) ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):  # x: (B, N, C)
        B, N, C = x.shape
        h = self.heads
        y = self.norm(x)
        qkv = self.qkv(y).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return x + self.proj_drop(self.proj(out))


class FFN(nn.Module):
    """Transformer feed-forward network with GELU and residual connection."""

    def __init__(self, dim: int, ratio: float = 2.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.drop(self.fc2(self.act(self.fc1(self.norm(x)))))


class TransformerFusion(nn.Module):
    """Transformer-based auxiliary module (paper Sec. III-D / Fig. 3).

    The branch output is produced by a zero-initialised 1x1 convolution, so the module is an
    exact identity at initialisation: warm-started YOLOv9s features are preserved and the
    transformer only learns a *correction*.
    """

    def __init__(self, c1: int, heads: int = 4, depth: int = 2, mlp_ratio: float = 2.0,
                 drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.embed = Conv(c1, c1, 1, 1)                 # token embedding
        self.local = Conv(c1, c1, 3, 1, g=c1)           # depth-wise locality prior
        self.blocks = nn.ModuleList([
            nn.Sequential(MHSA(c1, heads, drop, drop), FFN(c1, mlp_ratio, drop))
            for _ in range(depth)
        ])
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm = nn.LayerNorm(c1)
        self.out = Conv(c1, c1, 1, 1)                   # residual gate (zero-init)
        nn.init.zeros_(self.out.conv.weight)
        if self.out.conv.bias is not None:
            nn.init.zeros_(self.out.conv.bias)

    def forward(self, x):
        z = self.local(self.embed(x))
        B, C, H, W = z.shape
        t = z.flatten(2).transpose(1, 2)                # B, H*W, C
        for blk in self.blocks:
            t = t + self.drop_path(blk(t) - t)          # residual bookkeeping
        t = self.norm(t)
        out = t.transpose(1, 2).reshape(B, C, H, W)
        return x + self.out(out)                        # identity at init


class MultiScaleContext(nn.Module):
    """Learnable lambda-weighted multi-scale fusion, Eq. (4) of the paper.

    Fuses N feature maps (P3/P4/P5/P6) into one context map at the P4 stride so that every
    detection level can be refined with information from all scales.
    """

    def __init__(self, chs=(128, 192, 256), c_mid: int = 128, heads: int = 4, depth: int = 1):
        super().__init__()
        self.chs = tuple(chs)
        self.proj = nn.ModuleList([Conv(c, c_mid, 1, 1) for c in self.chs])
        self.lam = nn.Parameter(torch.ones(len(self.chs)))   # lambda_1..N, softmax-normalised
        self.ctx = TransformerFusion(c_mid, heads, depth) if depth > 0 else nn.Identity()
        self.fuse = Conv(c_mid, c_mid, 3, 1)

    def forward(self, feats):
        proj = [p(f) for p, f in zip(self.proj, feats)]
        target = proj[1].shape[-2:]                       # align everything to the P4 stride
        aligned = [f if f.shape[-2:] == target else
                   F.interpolate(f, size=target, mode="nearest") for f in proj]
        lam = torch.softmax(self.lam, dim=0)
        self.last_lam = lam.detach()
        fused = sum(w * f for w, f in zip(lam, aligned))
        fused = self.fuse(fused)
        fused = self.ctx(fused)
        return fused


class LevelRefine(nn.Module):
    """Eq. (5): refine one detection level with the multi-scale context map.

    The level and the context map are concatenated by the YAML ``ResizeConcat`` layer, so this
    module only projects the concatenation back to the level's channel count and applies the
    "adaptive convolution" refinement (depth-wise 3x3 + point-wise 1x1, zero-init residual).
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.reduce = Conv(c1, c2, 1, 1)
        self.dw = Conv(c2, c2, 3, 1, g=c2)
        self.pw = Conv(c2, c2, 1, 1)
        self.act = nn.SiLU()
        nn.init.zeros_(self.pw.conv.weight)
        if self.pw.conv.bias is not None:
            nn.init.zeros_(self.pw.conv.bias)

    def forward(self, x):
        y = self.reduce(x)
        return self.act(y + self.pw(self.dw(y)))


# --------------------------------------------------------------------------------------
# Eq. (3): selective masking augmentation
# --------------------------------------------------------------------------------------
class SelectiveMask:
    """Erase random rectangles that do not (mostly) overlap ground-truth boxes.

    Implements F_aug = M * F_orig (Eq. 3).  A candidate mask is rejected if it covers more
    than ``max_box_overlap`` of any annotated box, i.e. the mask is *selective*: it removes
    background texture / lighting artefacts and keeps the damage itself intact.
    """

    def __init__(self, p: float = 0.25, n_masks: int = 3, scale=(0.02, 0.10),
                 ratio=(0.3, 3.3), fill: int = 114, max_box_overlap: float = 0.30, seed: int = 0):
        self.p = p
        self.n_masks = n_masks
        self.scale = scale
        self.ratio = ratio
        self.fill = fill
        self.max_box_overlap = max_box_overlap
        self.rng = random.Random(seed)

    def __call__(self, labels):
        img = labels.get("img")
        if img is None or self.rng.random() > self.p:
            return labels
        h, w = img.shape[:2]
        boxes = labels["instances"].bboxes if labels.get("instances") is not None else np.zeros((0, 4))
        area = h * w
        for _ in range(self.n_masks):
            for _try in range(10):
                target = self.rng.uniform(*self.scale) * area
                ar = math.exp(self.rng.uniform(math.log(self.ratio[0]), math.log(self.ratio[1])))
                bw = int(round(math.sqrt(target * ar)))
                bh = int(round(math.sqrt(target / ar)))
                if bw < 4 or bh < 4 or bw >= w or bh >= h:
                    continue
                x0 = self.rng.randint(0, w - bw - 1)
                y0 = self.rng.randint(0, h - bh - 1)
                if len(boxes) and self._too_much_overlap(boxes, x0, y0, bw, bh):
                    continue
                img[y0:y0 + bh, x0:x0 + bw] = self.fill
                break
        labels["img"] = img
        return labels

    def _too_much_overlap(self, boxes, x0, y0, bw, bh) -> bool:
        bx1, by1 = boxes[:, 0], boxes[:, 1]
        bx2, by2 = boxes[:, 2], boxes[:, 3]
        iw = np.clip(np.minimum(bx2, x0 + bw) - np.maximum(bx1, x0), 0, None)
        ih = np.clip(np.minimum(by2, y0 + bh) - np.maximum(by1, y0), 0, None)
        inter = iw * ih
        box_area = np.clip((bx2 - bx1) * (by2 - by1), 1e-6, None)
        return bool((inter / box_area).max() > self.max_box_overlap)
