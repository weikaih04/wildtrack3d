"""Exact CPU geometry for prompted 3D tracking metrics (numpy/scipy, no CUDA extension).

Boxes are (center [3], dimensions [W, H, L], R [3, 3]) in the WildDet3D convention (``boxes``).
``iou3d`` is the exact volume IoU of two oriented boxes: the intersection polytope's vertices are
the corners of either box lying inside the other plus every edge/face crossing, and its volume is
their convex hull's. Orientation errors use exact geodesic angles. ``wilddet3d_canonical`` and
``wilddet3d_aoe_deg`` reproduce WildDet3D's Detect3DEvaluator for comparability (the latter keeps
its ``acos_linear_extrapolation`` with cos_bound=1e-2, which reads a perfect match as ~4.05 deg).
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from wilddet3d.wt3d import boxes as box_ops

EPS = 1e-9
INSIDE_TOL = 1e-7  # relative tolerance for points on a face (float32 inputs, re-orthonormalised)


def orthonormalize(R):
    """Nearest proper rotations [..., 3, 3] (stored float32 matrices are only ~1e-7 orthonormal)."""
    R = np.asarray(R, np.float64)
    flat = R.reshape(-1, 3, 3)
    if not len(flat):
        return R.copy()
    return Rotation.from_matrix(flat).as_matrix().reshape(R.shape)


def _proper_signed_permutations():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1., -1.), repeat=3):
            P = np.zeros((3, 3))
            P[perm, range(3)] = signs
            if np.linalg.det(P) > 0:
                mats.append(P)
    return np.stack(mats)


# All 24 rotations of the cube: (R @ G, local extents permuted by |G|^T) describes the same box.
CUBE_GROUP = _proper_signed_permutations()
# The 4 rotations that keep every local axis on itself (identity and 180 deg about x, y, z):
# the symmetries of a box with three distinct extents.
BOX_GROUP = np.stack([np.diag(d) for d in ([1., 1, 1], [1., -1, -1], [-1., 1, -1], [-1., -1, 1])])


def geodesic_deg(R1, R2):
    """Exact rotation angle of R1^T R2 in degrees, [...]."""
    R1, R2 = np.asarray(R1, np.float64), np.asarray(R2, np.float64)
    rel = np.einsum('...ji,...jk->...ik', R1, R2)
    flat = rel.reshape(-1, 3, 3)
    if not len(flat):
        return np.zeros(rel.shape[:-2])
    return np.degrees(Rotation.from_matrix(flat).magnitude()).reshape(rel.shape[:-2])


def min_angle_deg(R1, R2, group):
    """min_g angle(R1 g, R2) over a symmetry group [G, 3, 3]."""
    R1 = np.asarray(R1, np.float64)
    candidates = np.einsum('...ij,gjk->...gik', R1, group)
    return geodesic_deg(candidates, np.asarray(R2, np.float64)[..., None, :, :]).min(-1)


def symmetric_aoe_deg(R_pred, dims_pred, R_gt, dims_gt):
    """Orientation error of the box solid, invariant to how either box labels its axes.

    The 24 cube rotations relabel the predicted axes; among relabelings whose permuted extents
    best match the GT extents (smallest relative size mismatch, ties within 5 %), the smallest
    geodesic angle is returned. For three distinct, well-predicted extents this is the 4-element
    box symmetry group; for near-cubes it allows every axis permutation.
    """
    R_pred, R_gt = np.asarray(R_pred, np.float64), np.asarray(R_gt, np.float64)
    local_pred = np.asarray(dims_pred, np.float64)[..., ::-1]  # (L, H, W)
    local_gt = np.asarray(dims_gt, np.float64)[..., ::-1]
    absG = np.abs(CUBE_GROUP)  # [24, 3, 3]: permuted extents = |G|^T @ extents
    permuted = np.einsum('gji,...j->...gi', absG, local_pred)
    mismatch = np.abs(np.log(np.maximum(permuted, EPS)/np.maximum(local_gt[..., None, :], EPS))).max(-1)
    allowed = mismatch <= mismatch.min(-1, keepdims=True) + np.log(1.05)
    angles = geodesic_deg(np.einsum('...ij,gjk->...gik', R_pred, CUBE_GROUP), R_gt[..., None, :, :])
    return np.where(allowed, angles, np.inf).min(-1)


def wilddet3d_canonical(R_cam, dims_whl):
    """Exact copy of ``_canonicalize_rotation_np`` in wilddet3d/eval/detect3d.py (W<=L, yaw in [0, pi))."""
    R_out = np.array(R_cam, dtype=np.float64).copy()
    w, h, l = float(dims_whl[0]), float(dims_whl[1]), float(dims_whl[2])
    if w > l:
        w, l = l, w
        col0 = R_out[:, 0].copy()
        R_out[:, 0] = -R_out[:, 2]
        R_out[:, 2] = col0
    yaw = np.arctan2(-R_out[2, 0], R_out[0, 0])
    if yaw < 0 or yaw > np.pi - 1e-4:
        R_out[:, 0] = -R_out[:, 0]
        R_out[:, 2] = -R_out[:, 2]
    return R_out


def canonical_aoe_deg(R_pred, dims_pred, R_gt, dims_gt):
    """Exact geodesic angle after WildDet3D canonicalisation of both boxes, [...]."""
    R_pred, R_gt = np.asarray(R_pred, np.float64), np.asarray(R_gt, np.float64)
    shape = R_pred.shape[:-2]
    a = np.stack([wilddet3d_canonical(r, d) for r, d in zip(R_pred.reshape(-1, 3, 3), np.reshape(dims_pred, (-1, 3)))]) \
        if R_pred.size else np.zeros((0, 3, 3))
    b = np.stack([wilddet3d_canonical(r, d) for r, d in zip(R_gt.reshape(-1, 3, 3), np.reshape(dims_gt, (-1, 3)))]) \
        if R_gt.size else np.zeros((0, 3, 3))
    return geodesic_deg(a, b).reshape(shape)


def wilddet3d_aoe_deg(R_pred, R_gt):
    """WildDet3D's reported AOE angle (so3_relative_angle, cos_bound=1e-2) in degrees, [...]."""
    R_pred, R_gt = np.asarray(R_pred, np.float64), np.asarray(R_gt, np.float64)
    rel = np.einsum('...ij,...kj->...ik', R_pred, R_gt)
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.)*0.5
    bound = 1. - 1e-2
    inside = np.arccos(np.clip(cos, -bound, bound))
    # torch acos_linear_extrapolation: first-order Taylor expansion beyond the bounds.
    upper = np.arccos(bound) - (cos - bound)/np.sqrt(1 - bound**2)
    lower = np.arccos(-bound) - (cos + bound)/np.sqrt(1 - bound**2)
    angle = np.where(cos > bound, upper, np.where(cos < -bound, lower, inside))
    return np.degrees(angle)


def wilddet3d_scale_error(dims_pred, dims_gt):
    """WildDet3D ASE term: 1 - IoU of the two boxes aligned at the same centre and rotation."""
    dims_pred, dims_gt = np.asarray(dims_pred, np.float64), np.asarray(dims_gt, np.float64)
    inter = np.prod(np.minimum(dims_pred, dims_gt), -1)
    union = np.prod(dims_pred, -1) + np.prod(dims_gt, -1) - inter
    return 1. - inter/np.maximum(union, EPS)


def canonical_scale_error(dims_pred, dims_gt):
    """ASE after WildDet3D's W<=L canonicalisation of both boxes (swaps W and L when W > L)."""
    def canon(d):
        d = np.asarray(d, np.float64)
        return np.stack([np.minimum(d[..., 0], d[..., 2]), d[..., 1], np.maximum(d[..., 0], d[..., 2])], -1)
    return wilddet3d_scale_error(canon(dims_pred), canon(dims_gt))


def _edge_face_points(P0, P1, half):
    """Crossings of segments [P, E, 3] with the faces of the axis-aligned boxes |x| <= half [P, 3]."""
    points, masks = [], []
    delta = P1 - P0
    for axis in range(3):
        others = [k for k in range(3) if k != axis]
        for sign in (-1., 1.):
            plane = sign*half[:, None, axis]
            denom = delta[..., axis]
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (plane - P0[..., axis])/denom
                point = P0 + t[..., None]*delta  # rows with denom == 0 are masked out below
            tol = INSIDE_TOL*(1 + np.abs(half[:, None, :]))
            with np.errstate(invalid='ignore'):
                ok = (np.abs(denom) > 1e-12) & (t >= -1e-12) & (t <= 1 + 1e-12)
                for k in others:
                    ok &= np.abs(point[..., k]) <= half[:, None, k] + tol[..., k]
            points.append(point)
            masks.append(ok)
    return np.concatenate(points, 1), np.concatenate(masks, 1)


EDGE_A = np.array([a for a, _ in box_ops.EDGES])
EDGE_B = np.array([b for _, b in box_ops.EDGES])


def intersection_volume(c1, d1, R1, c2, d2, R2):
    """Exact intersection volumes of paired oriented boxes [P, ...] -> [P]."""
    c1, d1, c2, d2 = (np.asarray(x, np.float64) for x in (c1, d1, c2, d2))
    P = len(c1)
    if not P:
        return np.zeros(0)
    R1, R2 = orthonormalize(R1), orthonormalize(R2)
    k1, k2 = box_ops.corners(c1, d1, R1), box_ops.corners(c2, d2, R2)   # [P, 8, 3] camera frame
    h1, h2 = d1[:, ::-1]/2, d2[:, ::-1]/2                                  # local half extents (L, H, W)/2
    # Everything in box 2's local frame.
    a_in_2 = np.einsum('pji,pkj->pki', R2, k1 - c2[:, None])
    b_in_2 = np.einsum('pji,pkj->pki', R2, k2 - c2[:, None])
    b_in_1 = np.einsum('pji,pkj->pki', R1, k2 - c1[:, None])
    a_in_1 = np.einsum('pji,pkj->pki', R1, k1 - c1[:, None])
    tol2, tol1 = INSIDE_TOL*(1 + h2), INSIDE_TOL*(1 + h1)
    a_inside = np.all(np.abs(a_in_2) <= h2[:, None] + tol2[:, None], -1)
    b_inside = np.all(np.abs(b_in_1) <= h1[:, None] + tol1[:, None], -1)
    ab_points, ab_ok = _edge_face_points(a_in_2[:, EDGE_A], a_in_2[:, EDGE_B], h2)      # A edges x B faces
    ba_points1, ba_ok = _edge_face_points(b_in_1[:, EDGE_A], b_in_1[:, EDGE_B], h1)     # B edges x A faces
    # Bring the B-edge crossings (box 1 frame) into box 2's frame.
    to_cam = np.einsum('pij,pkj->pki', R1, ba_points1) + c1[:, None]
    ba_points = np.einsum('pji,pkj->pki', R2, to_cam - c2[:, None])
    candidates = np.concatenate([a_in_2, b_in_2, ab_points, ba_points], 1)
    masks = np.concatenate([a_inside, b_inside, ab_ok, ba_ok], 1)
    volume = np.zeros(P)
    for p in range(P):
        pts = candidates[p, masks[p]]
        if len(pts) < 4:
            continue
        try:
            volume[p] = ConvexHull(pts).volume
        except QhullError:  # coplanar or degenerate: zero-volume contact
            volume[p] = 0.
    return np.minimum(volume, np.minimum(np.prod(d1, -1), np.prod(d2, -1)))


def iou3d(c1, d1, R1, c2, d2, R2):
    """Exact 3D IoU of paired oriented boxes [P, ...] -> [P]."""
    inter = intersection_volume(c1, d1, R1, c2, d2, R2)
    v1, v2 = np.prod(np.asarray(d1, np.float64), -1), np.prod(np.asarray(d2, np.float64), -1)
    return inter/np.maximum(v1 + v2 - inter, EPS) if len(inter) else inter


def iou2d(a, b):
    """IoU of paired xyxy boxes [P, 4]; missing boxes (-1) give 0."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ix = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    iy = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = ix*iy
    area = lambda x: np.clip(x[..., 2]-x[..., 0], 0, None)*np.clip(x[..., 3]-x[..., 1], 0, None)
    union = area(a) + area(b) - inter
    valid = box_ops.box_present(a) & box_ops.box_present(b) & (union > 0)
    return np.where(valid, inter/np.maximum(union, EPS), 0.)


def ray_decomposition(center_pred, center_gt):
    """(signed error along the GT viewing ray, lateral error) [..., ]: Δc split by ĉ_gt."""
    center_pred, center_gt = np.asarray(center_pred, np.float64), np.asarray(center_gt, np.float64)
    delta = center_pred - center_gt
    ray = center_gt/np.maximum(np.linalg.norm(center_gt, axis=-1, keepdims=True), EPS)
    along = (delta*ray).sum(-1)
    lateral = np.linalg.norm(delta - along[..., None]*ray, axis=-1)
    return along, lateral
