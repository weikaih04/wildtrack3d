"""Clip-consistent horizontal flip for V2 samples (WildDet3D-style, all targets together).

The flip mirrors the *content* in place about its own centre, ``x' = c - x`` with
``c = 2*left + resized_w`` (``c == 1008`` when the left/right center padding is
symmetric). The padding layout and the preprocessing fingerprint are therefore unchanged.

Exact: RGB, masks, 2D boxes, intrinsics (``cx' = c - cx``, continuous pixel-edge
convention as in vis4d ``FlipIntrinsics``), 3D boxes (``x -> -x``, ``R' = F R F`` with
``F = diag(-1, 1, 1)``, dims unchanged). Depth patches: the 72×72 grid is reversed
column-wise, exact when padding is symmetric; with a 1-pixel padding asymmetry the
patch grid is offset by one source pixel (1/14 patch) and coverage is clipped to the
padding support. Afterwards the clip-start rotation fold is re-applied.
"""
from __future__ import annotations

import numpy as np
import torch

F = np.diag([-1.0, 1.0, 1.0])


def mirror_center(spec):
    left = spec['padding'][0]
    return float(2 * left + spec['resized_hw'][1])


def _mirror_columns(x, left, width):
    """Mirror the last dim inside [left, left+width); padding columns untouched."""
    out = x.clone()
    out[..., left:left + width] = torch.flip(x[..., left:left + width], dims=[-1])
    return out


def flip_boxes3d(boxes3d, valid_rotation):
    from .rotation_continuity import matrix_to_quat, quat_to_matrix
    out = boxes3d.clone()
    out[..., 0] = -boxes3d[..., 0]
    flat, mask = out.reshape(-1, 10), valid_rotation.reshape(-1)
    for i in torch.nonzero(mask).flatten().tolist():
        R = quat_to_matrix(flat[i, 6:].double().numpy())
        flat[i, 6:] = torch.from_numpy(matrix_to_quat(F @ R @ F)).to(out.dtype)
    return flat.reshape(boxes3d.shape)


def hflip_sample(sample):
    """Return a new sample flipped horizontally; ``sample`` is not modified."""
    from .native_preprocessing import padding_patch_coverage
    inputs, targets, meta = dict(sample['inputs']), dict(sample['targets']), dict(sample['meta'])
    spec = inputs['preprocessing']
    left, width = spec['padding'][0], spec['resized_hw'][1]
    c = mirror_center(spec)
    inputs['images'] = _mirror_columns(inputs['images'], left, width)
    targets['masks'] = _mirror_columns(targets['masks'], left, width)
    boxes = targets['boxes2d_xyxy_px'].clone()
    valid = targets['box2d_valid'] if 'box2d_valid' in targets else torch.ones(boxes.shape[:-1], dtype=torch.bool)
    flipped = torch.stack([c - boxes[..., 2], boxes[..., 1], c - boxes[..., 0], boxes[..., 3]], -1)
    targets['boxes2d_xyxy_px'] = torch.where(valid[..., None], flipped, boxes)
    initial = inputs['initial_boxes'].clone() * spec['image_size']
    inputs['initial_boxes'] = torch.stack([c - initial[:, 2], initial[:, 1], c - initial[:, 0], initial[:, 3]], -1) / spec['image_size']
    k = inputs['intrinsics'].clone()
    k[..., 0, 2] = c - k[..., 0, 2]
    inputs['intrinsics'] = k
    depth, coverage = torch.flip(inputs['depth_patches'], dims=[-1]), torch.flip(inputs['depth_coverage'], dims=[-1])
    support = torch.as_tensor(padding_patch_coverage(spec), dtype=coverage.dtype)
    coverage = torch.minimum(coverage, support)
    depth = torch.where(coverage > 0, depth, depth.new_full((), -1.))
    inputs['depth_patches'], inputs['depth_coverage'] = depth, coverage
    if 'depth_full' in inputs:
        inputs['depth_full'] = _mirror_columns(inputs['depth_full'], left, width)
    targets['boxes3d_cam'] = flip_boxes3d(targets['boxes3d_cam'], targets['valid3d_components'][..., 3])
    if meta.get('rotation_policy', '').startswith('clip_start'):
        targets = refold_clip_start(targets)
    meta['hflip'] = dict(applied=True, mirror_center_px=c, depth_exact=(spec['padding'][0] == spec['padding'][1]))
    return dict(sample, inputs=inputs, targets=targets, meta=meta)


def refold_clip_start(targets):
    """Re-apply the clip-start WildDet3D fold after flipping (one k·90° per object)."""
    from .rotation_continuity import apply_equivalence, clip_start_equivalence
    boxes, comp = targets['boxes3d_cam'].clone(), targets['valid3d_components']
    for j in range(boxes.shape[1]):
        anchors = [t for t in range(boxes.shape[0]) if comp[t, j, 2] and comp[t, j, 3]]
        if not anchors:
            continue
        first = boxes[anchors[0], j].double().numpy()
        k = clip_start_equivalence(first[6:], first[3:6])
        if k == 0:
            continue
        for t in range(boxes.shape[0]):
            quat, dims = apply_equivalence(boxes[t, j, 6:].double().numpy(), boxes[t, j, 3:6].double().numpy(), k)
            if comp[t, j, 3]:
                boxes[t, j, 6:] = torch.from_numpy(quat).to(boxes.dtype)
            if comp[t, j, 2]:
                boxes[t, j, 3:6] = torch.from_numpy(dims).to(boxes.dtype)
    return dict(targets, boxes3d_cam=boxes)
