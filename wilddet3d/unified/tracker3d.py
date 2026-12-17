"""3D inside the SAM3.1 tracker (v5, UNIFIED_TRACKER3D).

The v3/v4 3D memories sit after the tracker: they only refine the 3D box of an object the 2D tracker already found,
start as a zero-init side path, and were left unused in training (s2_v4geo: memory on/off 0.489 / 0.488). Here the
3D state goes into the tracker's own memory instead, so it can matter for what the tracker follows:

- 'pe': every top-level patch of a frame's tracker necks gets a learned encoding of its camera-frame 3D point
  (LingBot's full-resolution depth, valid-mean pooled to the patch grid, back-projected with K). The native step
  stores these features in the frame's memory, so the memory attention can relate current and past patches by 3D
  position and depth, not only appearance; the mask decoder sees them too.
- 'ptr': each frame's predicted 3D box (detached) and 3D quality become a residual on the object's SAM object pointer
  before it is stored, so later frames' memory attention read where the object is in 3D and how large it is.

Both end in zero-initialised layers: a model with the switch starts as the unchanged tracker. The inputs are detached
(LingBot depth, 3D boxes), so the tracker's 2D losses train only these layers and the tracker, not the 3D head.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .memory3d import fourier, quat_to_matrix

MODES = ('pe', 'ptr')
PE_FREQS = 6
PE_IN = 3 + 3 * 2 * PE_FREQS + 1          # log z, x/z, y/z | fourier(xyz / 8) | valid
PTR_IN = 1 + 3 + 3 + 6 + 2                # log distance, direction, log size, rotation 6D | quality, presence
MIN_COVERAGE = 0.25                       # a patch needs a quarter of its pixels with depth


def parse_modes(spec):
    """'off' | 'pe' | 'ptr' | 'pe,ptr' -> frozenset."""
    modes = frozenset(x for x in str(spec).split(',') if x and x != 'off')
    if not modes <= set(MODES):
        raise ValueError(f'UNIFIED_TRACKER3D takes off or a comma list of {MODES}, not {spec!r}')
    return modes


def _zero(linear):
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    return linear


def patch_points(depth_map, K, grid, image_hw):
    """Camera-frame point of every patch. depth_map [1,H,W] metres (<=0 none) on the image's pixels, K [3,3] of
    image_hw, grid (h, w) -> xyz [h*w,3], valid [h*w]."""
    h, w = grid
    d = depth_map.float()[None]
    ok = (d > 0).float()
    cover = F.adaptive_avg_pool2d(ok, (h, w))[0, 0]
    z = (F.adaptive_avg_pool2d(d * ok, (h, w))[0, 0] / cover.clamp_min(1e-6))
    H, W = image_hw
    K = K.float()
    v = (torch.arange(h, device=d.device, dtype=torch.float32) + 0.5) * H / h
    u = (torch.arange(w, device=d.device, dtype=torch.float32) + 0.5) * W / w
    x = (u[None] - K[0, 2]) / K[0, 0] * z
    y = (v[:, None] - K[1, 2]) / K[1, 1] * z
    valid = (cover >= MIN_COVERAGE) & (z > 0)
    return torch.stack([x, y, z], -1).reshape(-1, 3), valid.reshape(-1)


def point_features(xyz, valid):
    """[P,3] metres + [P] -> [P, PE_IN]; invalid patches are all zero."""
    z = xyz[:, 2:].clamp_min(1e-3)
    f = torch.cat([z.log(), xyz[:, :2] / z, fourier(xyz / 8, PE_FREQS), torch.ones_like(z)], -1)
    return f * valid[:, None].float()


def box_features(boxes, quality, presence):
    """boxes [O,10] (centre, W L H, wxyz; camera metres), quality / presence [O] in [0, 1] -> [O, PTR_IN]."""
    boxes = boxes.float()
    c = boxes[:, :3]
    dist = c.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    R = quat_to_matrix(boxes[:, 6:10])
    return torch.cat([dist.log(), c / dist, boxes[:, 3:6].clamp_min(1e-3).log(), R[..., :2].transpose(-1, -2).flatten(1),
                      quality.float()[:, None], presence.float()[:, None]], -1)


class Tracker3D(nn.Module):
    def __init__(self, modes, dim=256, hidden=256):
        super().__init__()
        self.modes = parse_modes(modes) if isinstance(modes, str) else frozenset(modes)
        if not self.modes:
            raise ValueError('Tracker3D needs at least one mode')
        if 'pe' in self.modes:
            self.pe = nn.Sequential(nn.Linear(PE_IN, hidden), nn.GELU(), _zero(nn.Linear(hidden, dim)))
        if 'ptr' in self.modes:
            self.ptr = nn.Sequential(nn.Linear(PTR_IN, hidden), nn.GELU(), _zero(nn.Linear(hidden, dim)))

    def add_point_encoding(self, features, depth_map, K, image_hw):
        """Tracker features (``_prepare_backbone_features`` output of one frame: neck -> dict with vision_feats
        [(HW,1,C)...], feat_sizes) -> a new dict whose top-level features of every neck carry the patch 3D encoding.
        depth_map [1,H,W] metres, K [3,3]."""
        out, cache = dict(features), {}
        for neck, branch in features.items():
            if branch is None or not isinstance(branch, dict) or 'vision_feats' not in branch:
                continue
            grid = tuple(branch['feat_sizes'][-1])
            if grid not in cache:
                xyz, valid = patch_points(depth_map, K, grid, image_hw)
                cache[grid] = self.pe(point_features(xyz, valid))           # [h*w, C]
            feats = list(branch['vision_feats'])
            top = feats[-1]
            if top.shape[0] != grid[0] * grid[1]:
                raise ValueError(f'{neck}: top-level features {tuple(top.shape)} do not match the grid {grid}')
            feats[-1] = top + cache[grid].to(top.dtype)[:, None]
            out[neck] = dict(branch, vision_feats=feats)
        return out

    def pointer_residual(self, boxes, quality, presence):
        """[O, C] residual of the objects' SAM object pointers (data space), scaled by the presence probability."""
        return self.ptr(box_features(boxes, quality, presence)) * presence.float()[:, None]
