"""Patch depth input for the unified model, built on GPU from WildDet3D depth maps.

WildDet3D's transforms resize the dataset depth with nearest interpolation, flip it
with the image and centre-pad it (invalid = 0) to 1008x1008, i.e. the same geometry
as the V2 video cache. Pooling uses `patch_depth`, the function behind the cache
(`pool_original_depth`): valid-pixel mean per 14x14 cell, -1 where no pixel is valid.
"""
from __future__ import annotations

import torch

from wilddet3d.depth.optional_depth import patch_depth

GRID = 72


def pool_depth(depth_full):
    """depth_full [B,1,H,W] metres (<=0 or non-finite = invalid) -> (depth [B,1,72,72], coverage)."""
    depth_full = depth_full.float()
    valid = torch.isfinite(depth_full) & (depth_full > 0)
    aligned = torch.where(valid, depth_full, torch.zeros_like(depth_full))
    reference = depth_full.new_empty(len(depth_full), 1, GRID, GRID)
    return patch_depth(aligned, valid, reference, tuple(depth_full.shape[-2:]))


def missing_depth(batch_size, device):
    return torch.full((batch_size, 1, GRID, GRID), -1., device=device)


def depth_input_dropout(depth, coverage, generator, *, p_none=0.7, p_masked=0.2, mask_ratio=(0.6, 0.9)):
    """WildDet3D's training input policy per image: 70% no depth, 20% 60-90% of patches
    removed, 10% full. Returns the dropped depth and the per-image mode (0 none, 1 masked, 2 full)."""
    B = len(depth)
    u = torch.rand(B, generator=generator)
    mode = torch.where(u < p_none, 0, torch.where(u < p_none + p_masked, 1, 2))
    out = depth.clone()
    keep = coverage > 0
    for b in range(B):
        if mode[b] == 0:
            out[b] = -1
        elif mode[b] == 1:
            ratio = mask_ratio[0] + (mask_ratio[1] - mask_ratio[0]) * float(torch.rand(1, generator=generator))
            drop = torch.rand(GRID, GRID, generator=generator).to(depth.device) < ratio
            out[b, 0][drop] = -1
    out[~keep] = -1
    return out, mode


def jitter_focal(intrinsics, generator, *, probability=0.3, scale=0.15):
    """Ray-input intrinsics with fx, fy jointly scaled by U(1-scale, 1+scale) on a random subset."""
    K = intrinsics.clone().float()
    B = len(K)
    apply = torch.rand(B, generator=generator) < probability
    factor = 1 + (2 * torch.rand(B, generator=generator) - 1) * scale
    factor = torch.where(apply, factor, torch.ones_like(factor)).to(K.device)
    K[:, 0, 0] *= factor
    K[:, 1, 1] *= factor
    return K
