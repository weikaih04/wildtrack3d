"""WildDet3D / Omni3D 3D boxes: the only 3D box format of WT3D-Video.

A box is ``center_cam`` [3], ``dimensions`` = [W, H, L] and ``R_cam`` [3, 3] in OpenCV camera
coordinates (x right, y down, z forward, meters). ``R_cam`` maps box-local coordinates into the
camera; local x spans L (the heading axis), local y spans H and local z spans W, while the
``dimensions`` field keeps the order [W, H, L]. This is the Omni3D/WildDet3D convention
(cubercnn ``util/math_util.py`` puts l on local x and w on local z; Vis4D's ``boxes3d_to_corners``
does the same) and reproduces the released ``bbox3D_cam`` corners, in order, for every one of
20,000 WildDet3D boxes with W != L. In memory, Vis4D uses ``[cx, cy, cz, W, L, H, qw, qx, qy, qz]``
exactly as ``COCO3DDataset`` builds it.

2D boxes are ``[x1, y1, x2, y2]`` in original image pixels with continuous coordinates (pixel
edges at integers); a mask's visible box is half-open ``[xmin, ymin, xmax + 1, ymax + 1]``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

CORNER_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float64)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7))
MISSING_BOX = np.full(4, -1., np.float32)
NEAR_PLANE = 0.1


def corners(center, dimensions, R):
    """[..., 3], [..., 3] (W, H, L), [..., 3, 3] -> [..., 8, 3] in ``bbox3D_cam`` order."""
    center, dimensions, R = (np.asarray(x, np.float64) for x in (center, dimensions, R))
    local = dimensions[..., None, ::-1]*CORNER_SIGNS/2  # local extents (x, y, z) = (L, H, W)
    return center[..., None, :] + np.einsum('...ij,...kj->...ki', R, local)


def to_vis4d(center, dimensions, R):
    """Omni3D fields -> Vis4D ``boxes3d`` [..., 10]; identical to ``COCO3DDataset``."""
    center, dimensions, R = (np.asarray(x, np.float64) for x in (center, dimensions, R))
    shape = center.shape[:-1]
    flat = R.reshape(-1, 3, 3)
    xyzw = Rotation.from_matrix(flat).as_quat() if len(flat) else np.zeros((0, 4))
    xyzw = xyzw.reshape(*shape, 4)
    W, H, L = dimensions[..., 0], dimensions[..., 1], dimensions[..., 2]
    return np.concatenate([center, np.stack([W, L, H], -1), xyzw[..., 3:], xyzw[..., :3]], -1)


def from_vis4d(boxes):
    """Vis4D ``boxes3d`` [..., 10] -> (center_cam, dimensions [W, H, L], R_cam)."""
    boxes = np.asarray(boxes, np.float64)
    if boxes.shape[-1] != 10:
        raise ValueError('Vis4D boxes3d must have 10 values per box')
    quat = boxes[..., 6:10]
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm < 1e-8):
        raise ValueError('Vis4D box quaternions must be finite and nonzero')
    quat = quat/norm
    xyzw = np.concatenate([quat[..., 1:], quat[..., :1]], -1).reshape(-1, 4)
    R = Rotation.from_quat(xyzw).as_matrix() if len(xyzw) else np.zeros((0, 3, 3))
    W, L, H = boxes[..., 3], boxes[..., 4], boxes[..., 5]
    return boxes[..., :3].copy(), np.stack([W, H, L], -1), R.reshape(*boxes.shape[:-1], 3, 3)


def project(K, points):
    """Pinhole projection of camera points [..., 3] -> pixels [..., 2] (requires z > 0)."""
    points = np.asarray(points, np.float64)
    image = points @ np.asarray(K, np.float64).T
    return image[..., :2]/image[..., 2:3]


def _clipped_edge_points(box_corners, near):
    """Points of the 12 edges restricted to z >= near (the visible part of the solid)."""
    points = []
    for a, b in EDGES:
        pa, pb = box_corners[a], box_corners[b]
        za, zb = pa[2]-near, pb[2]-near
        if za >= 0:
            points.append(pa)
        if zb >= 0:
            points.append(pb)
        if za*zb < 0:
            points.append(pa + (pb-pa)*(za/(za-zb)))
    return np.array(points).reshape(-1, 3)


def box2d_from_3d(center, dimensions, R, K, width, height, near=NEAR_PLANE):
    """Projected 2D boxes of 3D boxes [..., 3] -> (bbox2D_proj, bbox2D_trunc, truncation).

    ``K`` is [3, 3] or broadcastable to [..., 3, 3] (e.g. per-frame intrinsics [F, 1, 3, 3]).

    ``bbox2D_proj`` bounds the projection of the part of the box in front of the near plane
    (unclipped by the image); ``bbox2D_trunc`` is that box clipped to the image;
    ``truncation`` = 1 - area(trunc) / area(proj). Missing entries are -1.
    """
    box_corners = corners(center, dimensions, R)
    shape = box_corners.shape[:-2]
    flat = box_corners.reshape(-1, 8, 3)
    proj = np.full((len(flat), 4), -1., np.float64)
    valid = np.zeros(len(flat), bool)
    # One K for all boxes, or K [..., 3, 3] broadcastable to the boxes' leading dimensions.
    Ks = np.broadcast_to(np.asarray(K, np.float64), (*shape, 3, 3)).reshape(-1, 3, 3)
    front = np.all(flat[..., 2] >= near, axis=-1) & np.all(np.isfinite(flat), axis=(-1, -2))
    if front.any():
        image = np.einsum('pij,pkj->pki', Ks[front], flat[front])
        uv = image[..., :2]/image[..., 2:3]
        proj[front] = np.concatenate([uv.min(1), uv.max(1)], -1)
        valid[front] = True
    for i in np.flatnonzero(~front):
        if not np.all(np.isfinite(flat[i])):
            continue
        points = _clipped_edge_points(flat[i], near)
        if len(points):
            uv = project(Ks[i], points)
            proj[i] = np.concatenate([uv.min(0), uv.max(0)])
            valid[i] = True
    valid &= np.isfinite(proj).all(1) & (proj[:, 2] > proj[:, 0]) & (proj[:, 3] > proj[:, 1])
    proj[~valid] = -1
    trunc = proj.copy()
    trunc[:, [0, 2]] = np.clip(proj[:, [0, 2]], 0, width)
    trunc[:, [1, 3]] = np.clip(proj[:, [1, 3]], 0, height)
    inside = valid & (trunc[:, 2] > trunc[:, 0]) & (trunc[:, 3] > trunc[:, 1])
    trunc[~inside] = -1
    truncation = np.full(len(flat), -1., np.float64)
    area = (proj[:, 2]-proj[:, 0])*(proj[:, 3]-proj[:, 1])
    kept = (trunc[:, 2]-trunc[:, 0])*(trunc[:, 3]-trunc[:, 1])
    truncation[valid] = 1-np.where(inside[valid], kept[valid], 0.)/area[valid]
    # Boxes are stored as float32: a sliver that is positive in float64 can round to zero width.
    proj, trunc = proj.astype(np.float32), trunc.astype(np.float32)
    proj[~((proj[:, 2] > proj[:, 0]) & (proj[:, 3] > proj[:, 1]))] = -1
    trunc[~((trunc[:, 2] > trunc[:, 0]) & (trunc[:, 3] > trunc[:, 1]))] = -1
    truncation[(trunc[:, 0] == -1) & (proj[:, 0] != -1)] = 1.
    truncation[proj[:, 0] == -1] = -1.
    return proj.reshape(*shape, 4), trunc.reshape(*shape, 4), truncation.reshape(shape).astype(np.float32)


def mask_box(mask):
    """Half-open visible box of a boolean mask, or the missing box when it is empty."""
    ys, xs = np.nonzero(np.asarray(mask))
    if not len(xs):
        return MISSING_BOX.copy()
    return np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1], np.float32)


def box_present(box):
    """Boolean [...] marking non-missing xyxy boxes."""
    box = np.asarray(box)
    return ~np.all(box == -1, axis=-1)


def rotation_is_proper(R, tol=1e-3):
    """[..., 3, 3] -> bool [...]: orthonormal with determinant +1."""
    R = np.asarray(R, np.float64)
    gram = np.einsum('...ji,...jk->...ik', R, R)
    eye = np.eye(3)
    finite = np.all(np.isfinite(R), axis=(-1, -2))
    with np.errstate(invalid='ignore'):
        ortho = np.max(np.abs(gram-eye), axis=(-1, -2)) <= tol
        det = np.linalg.det(np.where(finite[..., None, None], R, eye)) > 0
    return finite & ortho & det
