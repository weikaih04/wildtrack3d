"""Synthetic partial occlusion of training clips (UNIFIED_S2_OCCLUDE).

The 3D memory goes unused because in 8-frame training clips the current frame alone almost always shows the whole
object. Here a later frame of a clip may get an occluder over one side of one object: a rectangle of the same image
pasted from elsewhere, covering a fraction of the object's 2D box from one side. 2D targets follow the visible part
(masks cut, boxes recomputed); the 3D target stays the full (amodal) box, so the missing extent can only come from
earlier frames. Depth under the occluder becomes invalid. The prompt frame (0) is never occluded.
"""
from __future__ import annotations

import numpy as np
import torch

SIDES = ('left', 'right', 'top', 'bottom')


def parse_spec(spec):
    """'off' | 'p_clip,p_frame[,min_cover,max_cover]' -> None or tuple of floats."""
    if spec in (None, '', 'off', '0'):
        return None
    vals = [float(x) for x in str(spec).split(',')]
    if len(vals) == 2:
        vals += [0.3, 0.7]
    if len(vals) != 4 or not all(0 <= v <= 1 for v in vals) or vals[2] > vals[3]:
        raise ValueError(f'UNIFIED_S2_OCCLUDE takes off or p_clip,p_frame[,min_cover,max_cover], not {spec!r}')
    return tuple(vals)


def _rect(box, side, cover, size):
    """Occluder rectangle [x0,y0,x1,y1] (ints) covering ``cover`` of ``box`` from ``side``, with a margin outside."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = x1 - x0, y1 - y0
    mx, my = 0.15 * w, 0.15 * h
    if side == 'left':
        r = [x0 - mx, y0 - my, x0 + cover * w, y1 + my]
    elif side == 'right':
        r = [x1 - cover * w, y0 - my, x1 + mx, y1 + my]
    elif side == 'top':
        r = [x0 - mx, y0 - my, x1 + mx, y0 + cover * h]
    else:
        r = [x0 - mx, y1 - cover * h, x1 + mx, y1 + my]
    r = np.clip(np.round(r), 0, size).astype(int)
    return r if r[2] > r[0] and r[3] > r[1] else None


def _visible_box(box, side, rect):
    """2D box left over after ``rect`` covers ``box`` from ``side`` (None if nothing is left)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    if side == 'left':
        x0 = max(x0, rect[2])
    elif side == 'right':
        x1 = min(x1, rect[0])
    elif side == 'top':
        y0 = max(y0, rect[3])
    else:
        y1 = min(y1, rect[1])
    return [x0, y0, x1, y1] if x1 - x0 >= 1 and y1 - y0 >= 1 else None


def occlude_clip(sample_inputs, targets, rng, spec, masks_stored):
    """In place. sample_inputs: images [T,3,S,S], depth_patches / depth_coverage [T,1,g,g], optional depth_full
    [T,1,S,S] (or [T,S,S]); targets: boxes2d_xyxy_px [T,O,4], visible / visibility_known [T,O], masks [T,O,S,S].
    Returns a list of (frame, object, side, cover) applied."""
    if spec is None or rng.random() >= spec[0]:
        return []
    p_frame, lo, hi = spec[1:]
    images = sample_inputs['images']
    T, _, S, _ = images.shape
    box2d, visible, known, masks = (targets[k] for k in ('boxes2d_xyxy_px', 'visible', 'visibility_known', 'masks'))
    applied = []
    for t in range(1, T):
        if rng.random() >= p_frame:
            continue
        candidates = [j for j in range(box2d.shape[1]) if visible[t, j] and known[t, j]
                      and (box2d[t, j, 2] - box2d[t, j, 0]) >= 8 and (box2d[t, j, 3] - box2d[t, j, 1]) >= 8]
        if not candidates:
            continue
        j = int(candidates[int(rng.integers(len(candidates)))])
        side, cover = SIDES[int(rng.integers(4))], float(rng.uniform(lo, hi))
        rect = _rect(box2d[t, j].tolist(), side, cover, S)
        if rect is None:
            continue
        x0, y0, x1, y1 = rect.tolist()
        w, h = x1 - x0, y1 - y0
        if w >= S or h >= S:
            continue
        sx, sy = int(rng.integers(0, S - w + 1)), int(rng.integers(0, S - h + 1))
        images[t, :, y0:y1, x0:x1] = images[t, :, sy:sy + h, sx:sx + w].clone()
        full = sample_inputs.get('depth_full')
        if full is not None:
            full[t, ..., y0:y1, x0:x1] = 0.
        g = sample_inputs['depth_patches'].shape[-1]
        c = S / g
        gx0, gy0, gx1, gy1 = int(x0 // c), int(y0 // c), int(np.ceil(x1 / c)), int(np.ceil(y1 / c))
        sample_inputs['depth_patches'][t, ..., gy0:gy1, gx0:gx1] = -1.
        sample_inputs['depth_coverage'][t, ..., gy0:gy1, gx0:gx1] = 0.
        # 2D targets: the occluder is in front of every object
        for k in range(box2d.shape[1]):
            if not known[t, k]:
                continue
            b = box2d[t, k]
            overlap = max(0., min(b[2], x1) - max(b[0], x0)) * max(0., min(b[3], y1) - max(b[1], y0))
            if overlap <= 0:
                continue
            if masks_stored:
                masks[t, k, y0:y1, x0:x1] = False
                ys, xs = torch.nonzero(masks[t, k], as_tuple=True)
                if len(ys) == 0:
                    visible[t, k], box2d[t, k] = False, 0.
                else:
                    box2d[t, k] = torch.tensor([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=box2d.dtype)
            elif k == j:
                left = _visible_box(b.tolist(), side, rect)
                if left is None:
                    visible[t, k], box2d[t, k] = False, 0.
                else:
                    box2d[t, k] = torch.tensor(left, dtype=box2d.dtype)
            else:
                known[t, k] = visible[t, k] = False   # no mask: the visible 2D box of another covered object is unknown
        applied.append((t, j, side, round(cover, 3)))
    return applied
