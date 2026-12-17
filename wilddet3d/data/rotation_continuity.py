"""Temporally continuous 3D box rotation labels for video (V2 ``clip_start`` policy).

Storage rule (2026-10-23): WT3D files store each track with its axes named ONCE (object-fixed: a cup
poured over keeps its height axis on the cup). Gravity is applied in the loader, per sampled clip:

* ``clip_start_gravity_v1`` (default when the video has ``camera.gravity_world`` and a camera pose at
  the anchor frame): at the object's first frame of the clip, pick the one of the 24 axis namings of the
  box that WildDet3D would output for that single image -- local y = the box axis closest to gravity,
  pointing down, then the coder's canonical fold (W <= L, yaw in [0, 180)) -- and apply that same
  signed permutation G to every frame of the clip. Later frames are not constrained: the box turns with
  the object, also upside down. Any frame can start a clip; its gravity in the camera comes from
  ``world_from_camera`` and the video's world gravity.
* ``clip_start_fold_v1`` (fallback without gravity/pose): only the coder fold k*90 deg about the stored
  height axis (W/L swapped for odd k), as before.

A cuboid is unchanged by any of the 24 proper signed permutations of its local axes (extents permuted
with it). ``dense_rotation_validity`` is the SA-V package continuity check (>45 deg step between 24 fps
neighbours = noise); the height-axis test there assumes object-fixed rows (true for the raw packages).
"""
import math

import numpy as np
import torch

POLICY = 'clip_start_fold_v1'
GRAVITY_POLICY = 'clip_start_gravity_v1'
MAX_STEP_DEG = 45.0


def _ry(k):
    t = math.radians(90*k); c, s = round(math.cos(t)), round(math.sin(t))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


EQUIVALENCES = tuple(_ry(k) for k in range(4))   # right-multiplied: local frame, independent of camera tilt


def quat_to_matrix(q):
    w, x, y, z = (np.asarray(q, np.float64)/np.linalg.norm(q))
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def matrix_to_quat(R):
    """Unit wxyz, w >= 0 (sign is irrelevant to the encoded rotation matrix)."""
    m = np.asarray(R, np.float64); t = np.trace(m)
    if t > 0:
        s = math.sqrt(t+1)*2; q = [s/4, (m[2, 1]-m[1, 2])/s, (m[0, 2]-m[2, 0])/s, (m[1, 0]-m[0, 1])/s]
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(1+m[0, 0]-m[1, 1]-m[2, 2])*2; q = [(m[2, 1]-m[1, 2])/s, s/4, (m[0, 1]+m[1, 0])/s, (m[0, 2]+m[2, 0])/s]
        elif i == 1:
            s = math.sqrt(1+m[1, 1]-m[0, 0]-m[2, 2])*2; q = [(m[0, 2]-m[2, 0])/s, (m[0, 1]+m[1, 0])/s, s/4, (m[1, 2]+m[2, 1])/s]
        else:
            s = math.sqrt(1+m[2, 2]-m[0, 0]-m[1, 1])*2; q = [(m[1, 0]-m[0, 1])/s, (m[0, 2]+m[2, 0])/s, (m[1, 2]+m[2, 1])/s, s/4]
    q = np.asarray(q); q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def apply_equivalence(quat, wlh, k):
    """Same physical box, k-th representative: R·Ry(k·90°), W/L swapped for odd k."""
    R = quat_to_matrix(quat) @ EQUIVALENCES[k % 4]
    wlh = np.asarray(wlh, np.float64)
    return matrix_to_quat(R), (wlh[[1, 0, 2]] if k % 2 else wlh.copy())


def clip_start_equivalence(quat, wlh):
    """Index k such that the coder's canonical fold of this frame equals R·Ry(k·90°)."""
    from wilddet3d.head.coder_3d import _normalize_canonical
    R = quat_to_matrix(quat)
    folded, dims = _normalize_canonical(torch.tensor(R[None]), torch.tensor(np.asarray(wlh, np.float64)[None]))
    S = R.T @ folded[0].numpy()
    errors = [np.abs(S-E).max() for E in EQUIVALENCES]
    k = int(np.argmin(errors))
    if errors[k] > 1e-5:
        raise ValueError('coder canonical fold is not a k·90° height-axis rotation')
    expected = np.asarray(wlh, np.float64)[[1, 0, 2]] if k % 2 else np.asarray(wlh, np.float64)
    if not np.allclose(dims[0].numpy(), expected):
        raise ValueError('coder W/L swap disagrees with the recovered equivalence')
    return k


def geodesic_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb)-1)/2
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


def dense_rotation_validity(frames, quats, *, max_step_deg=MAX_STEP_DEG):
    """frame -> bool over one object's dense (24 fps) smoothed rows.

    Only true neighbours (frame difference 1) are compared; the first row after
    a gap is accepted. A frame fails if its height axis flipped or swapped with
    W/L, or the box turned more than ``max_step_deg`` since the previous frame.
    """
    order = np.argsort(frames)
    frames = [int(frames[i]) for i in order]
    Rs = [quat_to_matrix(quats[i]) for i in order]
    result, cos_limit = {}, math.cos(math.radians(max_step_deg))
    for i, f in enumerate(frames):
        ok = True
        if i and frames[i-1] == f-1:
            h_dot = float(Rs[i][:, 1] @ Rs[i-1][:, 1])
            ok = h_dot >= cos_limit and geodesic_deg(Rs[i-1], Rs[i]) <= max_step_deg
        result[f] = ok
    return result


def equivalent_boxes(boxes3d, k):
    """Torch [N,10] (center, WLH, wxyz) -> k-th equivalent representative of the same boxes."""
    if k % 4 == 0:
        return boxes3d
    from vis4d.op.geometry.rotation import matrix_to_quaternion, quaternion_to_matrix
    out = boxes3d.clone()
    ry = torch.as_tensor(EQUIVALENCES[k % 4], dtype=boxes3d.dtype, device=boxes3d.device)
    q = torch.nn.functional.normalize(boxes3d[:, 6:], dim=-1)
    out[:, 6:] = matrix_to_quaternion(quaternion_to_matrix(q) @ ry)
    if k % 2:
        out[:, 3:5] = boxes3d[:, [4, 3]]
    return out


def apply_axes(quat, wlh, G):
    """Same physical box with local axes renamed by the proper signed permutation ``G`` [3,3]:
    R' = R G; extents along local (x, y, z) = (L, H, W) permuted as |G|^T (L, H, W). -> (quat, [W, L, H])."""
    G = np.asarray(G, np.float64)
    R = quat_to_matrix(quat) @ G
    w, l, h = np.asarray(wlh, np.float64)
    L, H, W = np.abs(G).T @ np.array([l, h, w])
    return matrix_to_quat(R), np.array([W, L, H])


def gravity_anchor(quat, wlh, down_cam):
    """G [3,3] such that ``apply_axes(quat, wlh, G)`` is the WildDet3D label of this single frame:
    local y = the box axis closest to ``down_cam`` (gravity in this camera), pointing down; then the
    coder's canonical fold (W <= L, yaw in [0, 180)). ``quat``/``wlh`` = [W, L, H] in the camera."""
    from wilddet3d.wt3d.gravity import relabel_to_gravity
    Q, _ = relabel_to_gravity(quat_to_matrix(quat), np.asarray(down_cam, np.float64))
    q1, wlh1 = apply_axes(quat, wlh, Q)
    k = clip_start_equivalence(q1, wlh1)
    return Q @ EQUIVALENCES[k]
