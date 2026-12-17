"""Jumps in pseudo-label tracks (SA-V) -> components that stop being supervised. Box values are unchanged.

Audit (2026-10-26, 300 SA-V train videos, 44,016 boxes, world frame; hub report pseudo-label-jumps):

* one-frame centre spikes in the camera frame (0.81%) are camera shake: in the world frame 0.04% remain,
  mostly ~3% depth noise on distant people. No rule.
* a box that snaps by > ``TURN_DEG`` between neighbouring stored frames (world frame, modulo the box's
  180 deg symmetries) ends a wrongly turned stretch: e.g. the first 1.5 s of a car face sideways with W and
  L swapped. ``turned_segments``: cut the track at such snaps, keep the longest stretch, every other
  stretch -> rotation and dimensions unsupervised (0.88% of rotation-valid boxes).
* WildDet3D sizes the visible part: cut by the image edge or partly hidden, a car shrinks to 0.2 m.
  ``size_outliers``: the track's full-view size = median dimensions over frames whose mask box is off the
  image border and whose depth-scaled area (box area x z^2) is >= ``FULL_AREA`` x the track's p90; frames
  with any dimension more than ``SIZE_TOL`` off it -> no 3D supervision (11.7% of boxes; 87% of them
  are cut or hidden frames, the rest viewpoint-dependent size errors).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

METHOD = 'pseudo_jump_repair_v1'
TURN_DEG, MAX_GAP_STEPS, SIZE_TOL, FULL_AREA, BORDER_PX, MIN_FULL = 45.0, 2, 0.5, 0.5, 3, 3
SYMMETRIES = np.stack([np.eye(3), np.diag([1., -1, -1]), np.diag([-1., 1, -1]), np.diag([-1., -1, 1])])


def turn_deg(A, B):
    """Smallest rotation angle (deg) from box A to box B over the box's own 180 deg symmetries."""
    return float(min(np.degrees(Rotation.from_matrix((A @ S).T @ B).magnitude()) for S in SYMMETRIES))


def turned_segments(world_R, frame_index, step):
    """world_R [n,3,3] of one track's rotation-valid frames (time order) -> bool [n], True = wrongly turned."""
    n = len(world_R)
    cuts = [i + 1 for i in range(n - 1)
            if frame_index[i + 1] - frame_index[i] <= MAX_GAP_STEPS*step and turn_deg(world_R[i], world_R[i + 1]) > TURN_DEG]
    bounds = [0] + cuts + [n]
    segments = list(zip(bounds[:-1], bounds[1:]))
    keep = max(segments, key=lambda s: s[1] - s[0])
    bad = np.zeros(n, bool)
    for a, b in segments:
        if (a, b) != keep:
            bad[a:b] = True
    return bad


def size_outliers(dims, box2d, depth, present, width, height):
    """One track's 3D-valid frames -> bool [n], True = dimensions more than SIZE_TOL off the full-view size."""
    area = np.clip(box2d[:, 2] - box2d[:, 0], 0, None)*np.clip(box2d[:, 3] - box2d[:, 1], 0, None)*depth**2
    inside = ((box2d[:, 0] >= BORDER_PX) & (box2d[:, 1] >= BORDER_PX)
              & (box2d[:, 2] <= width - BORDER_PX) & (box2d[:, 3] <= height - BORDER_PX))
    full = inside & present & (area >= FULL_AREA*np.quantile(area, .9))
    ref = np.median(dims[full] if full.sum() >= MIN_FULL else dims, 0)
    return (np.abs(dims/ref - 1) > SIZE_TOL).any(1)


def repair(arrays, width, height):
    """Mark jumps on a WT3D-Video arrays dict in place; returns per-rule frame counts."""
    valid, comps, rot_ok = arrays['valid3D'], arrays['valid3D_components'], arrays['rotation_valid']
    T = arrays['world_from_camera']
    fi = arrays['frame_index']
    step = int(np.median(np.diff(fi))) if len(fi) > 1 else 1
    counts = dict(turned_frames=0, size_frames=0, tracks_turned=0, tracks_size=0)
    for j in range(valid.shape[1]):
        ok = np.flatnonzero(valid[:, j])
        turned = np.zeros(len(ok), bool)
        rv = rot_ok[ok, j]
        if rv.sum() >= 2:
            idx = np.flatnonzero(rv)
            world_R = T[ok[idx], :3, :3].astype(np.float64) @ arrays['R_cam'][ok[idx], j].astype(np.float64)
            turned[idx] = turned_segments(world_R, fi[ok[idx]], step)
        size = np.zeros(len(ok), bool)
        rest = ~turned          # swapped-extent stretches do not vote for the full-view size
        if rest.any():
            k = ok[rest]
            size[rest] = size_outliers(arrays['dimensions'][k, j].astype(np.float64), arrays['bbox2D_tight'][k, j],
                                       arrays['center_cam'][k, j, 2].astype(np.float64),
                                       arrays['presence'][k, j] == 1, width, height)
        t = ok[turned]
        rot_ok[t, j] = False
        comps[t, j, 2] = False
        comps[ok[size], j] = False
        counts['turned_frames'] += int(turned.sum()); counts['tracks_turned'] += int(turned.any())
        counts['size_frames'] += int((size & ~turned).sum()); counts['tracks_size'] += int(size.any())
    changed = valid & ~comps.all(-1)
    valid &= comps.all(-1)
    for name in ('bbox2D_proj', 'bbox2D_trunc'):
        arrays[name][changed] = -1
    arrays['truncation'][changed] = -1
    arrays['behind_camera'][changed & ~comps[..., 1]] = False
    counts['boxes_3d_before'] = int((valid | changed).sum())
    return counts
