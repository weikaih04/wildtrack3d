"""Clip-start rotation policy: equivalences, coder parity, dense validity and loss."""
import math

import numpy as np
import pytest
import torch

from wilddet3d.data.rotation_continuity import (
    EQUIVALENCES, apply_equivalence, clip_start_equivalence, dense_rotation_validity,
    equivalent_boxes, matrix_to_quat, quat_to_matrix)
from wilddet3d.head.coder_3d import Det3DCoder, _normalize_canonical
from test_video_3d_loss import fixture_clip, only, pack


def rot(yaw=0., pitch=0., roll=0.):
    def axis(a, i):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); m = np.eye(3)
        j, k = [x for x in range(3) if x != i]
        m[j, j], m[j, k], m[k, j], m[k, k] = c, -s, s, c
        return m
    return axis(roll, 2) @ axis(pitch, 0) @ axis(yaw, 1)


def corners(R, wlh):
    w, l, h = wlh
    s = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return s * np.array([l, h, w]) / 2 @ R.T          # local X=L, Y=H, Z=W


def same_box(Ra, da, Rb, db):
    a, b = corners(Ra, da), corners(Rb, db)
    return np.abs(np.sort(a, 0) - np.sort(b, 0)).max() < 1e-9


@pytest.mark.parametrize('yaw,pitch,roll', [(10, 0, 0), (200, 5, -3), (91, -12, 8), (359, 0, 20)])
@pytest.mark.parametrize('k', range(4))
def test_equivalence_is_same_physical_box(yaw, pitch, roll, k):
    R, wlh = rot(yaw, pitch, roll), np.array([0.6, 1.1, 0.8])
    q, d = apply_equivalence(matrix_to_quat(R), wlh, k)
    assert same_box(R, wlh, quat_to_matrix(q), d)
    assert np.allclose(quat_to_matrix(q), R @ EQUIVALENCES[k])


@pytest.mark.parametrize('yaw', [0, 30, 95, 179, 181, 260, 359])
@pytest.mark.parametrize('wlh', [(0.6, 1.1, 0.8), (1.1, 0.6, 0.8), (0.9, 0.9001, 0.5)])
def test_clip_start_equals_coder_fold(yaw, wlh):
    R, wlh = rot(yaw, 4, -2), np.array(wlh)
    k = clip_start_equivalence(matrix_to_quat(R), wlh)
    q, d = apply_equivalence(matrix_to_quat(R), wlh, k)
    folded, dims = _normalize_canonical(torch.tensor(R[None]), torch.tensor(wlh[None]))
    assert np.allclose(quat_to_matrix(q), folded[0].numpy(), atol=1e-9)
    assert np.allclose(d, dims[0].numpy())


def test_propagated_clip_stays_continuous_where_per_frame_fold_jumps():
    yaws = np.linspace(150, 230, 41)                    # crosses the 180° fold boundary
    wlh = np.array([0.6, 1.0, 0.7])
    quats = [matrix_to_quat(rot(y)) for y in yaws]
    k = clip_start_equivalence(quats[0], wlh)
    clip = [quat_to_matrix(apply_equivalence(q, wlh, k)[0]) for q in quats]
    fold = [_normalize_canonical(torch.tensor(quat_to_matrix(q)[None]), torch.tensor(wlh[None]))[0][0].numpy() for q in quats]
    step = lambda Rs: max(math.degrees(math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))) for a, b in zip(Rs, Rs[1:]))
    assert step(clip) < 3 and step(fold) > 170


def test_dense_validity_flags_jumps_flips_and_skips_gaps():
    frames = list(range(10)) + [20, 21]
    yaws = [0, 2, 4, 6, 96, 98, 100, 102, 104, 106, 300, 301]   # 90° jump at frame 4; gap before 20
    quats = [matrix_to_quat(rot(y)) for y in yaws]
    quats[8] = matrix_to_quat(rot(104, 0, 180))                  # height axis flips at frame 8
    valid = dense_rotation_validity(frames, quats)
    assert [f for f in frames if not valid[f]] == [4, 8, 9]       # 9 compares against the flipped 8
    assert valid[20] and valid[21]                                 # no comparison across the gap


@pytest.mark.parametrize('k', range(4))
def test_torch_equivalence_matches_numpy(k):
    R, wlh = rot(123, 7, -4), np.array([0.5, 1.2, 0.9])
    box = torch.tensor(np.r_[[1., 2., 9.], wlh, matrix_to_quat(R)], dtype=torch.float64)[None]
    out = equivalent_boxes(box, k)[0].numpy()
    q, d = apply_equivalence(matrix_to_quat(R), wlh, k)
    assert np.allclose(quat_to_matrix(out[6:]), quat_to_matrix(q), atol=1e-9) and np.allclose(out[3:6], d)
    assert np.allclose(out[:3], [1, 2, 9])


def test_coder_keeps_representative_when_not_canonicalizing():
    coder = Det3DCoder(canonical_rotation=True)
    k = torch.tensor([[500., 0., 500.], [0., 500., 500.], [0., 0., 1.]], dtype=torch.float64)
    wlh = np.array([0.6, 1.0, 0.7])
    # Pick a pose the per-frame fold actually changes (coder's own yaw convention).
    R = next(r for r in (rot(y, 3, 0) for y in (200, -20, 300, 20))
             if not np.allclose(_normalize_canonical(torch.tensor(r[None]), torch.tensor(wlh[None]))[0][0].numpy(), r))
    raw = torch.tensor(np.r_[[0., 0., 10.], wlh, matrix_to_quat(R)])[None]
    box2d = torch.tensor([[450., 450., 550., 550.]], dtype=torch.float64)
    enc, _ = coder.encode(box2d, raw, k, canonicalize=False)
    dec = coder.decode(box2d, enc, k, canonicalize=False)
    assert np.allclose(quat_to_matrix(dec[0, 6:].numpy()), R, atol=1e-6)
    folded = coder.decode(box2d, enc, k)                          # default still folds (image path)
    assert not np.allclose(quat_to_matrix(folded[0, 6:].numpy()), R, atol=1e-3)
    assert same_box(R, wlh, quat_to_matrix(folded[0, 6:].numpy()), folded[0, 3:6].numpy())


def _clip_with_rotation(t=3, yaw=200.):
    frames, clip = fixture_clip(t=t)
    R = rot(yaw)
    target = torch.tensor(np.r_[[0., 0., 10.], [0.6, 1.0, 0.7], matrix_to_quat(R)], dtype=torch.float32)
    clip['targets']['boxes3d_cam'] = target.repeat(t, 1, 1)
    clip['targets']['rotation_valid'] = torch.ones(t, 1, dtype=torch.bool)
    return frames, clip


def _predict(loss, frames, clip, reps):
    k = clip['inputs']['intrinsics'][0]
    for step, j in enumerate(reps):
        raw = equivalent_boxes(clip['targets']['boxes3d_cam'][step], j)
        enc, _ = loss.box_coder.encode(clip['targets']['boxes2d_xyxy_px'][step], raw, k, canonicalize=False)
        frames[step]['regression3d'] = enc.detach().clone().requires_grad_()


@pytest.mark.parametrize('j', range(4))
def test_clip_level_min_accepts_any_single_representative(j):
    loss = only(dim_weight=1., rot_weight=1., rotation_policy='clip_start')
    frames, clip = _clip_with_rotation()
    _predict(loss, frames, clip, [j, j, j])
    _, metrics = loss(*pack((frames, clip)))
    assert metrics['loss_dim'] < 1e-5 and metrics['loss_rot'] < 1e-5


def test_switching_representative_inside_a_clip_is_penalized_and_gated():
    loss = only(dim_weight=1., rot_weight=1., rotation_policy='clip_start')
    frames, clip = _clip_with_rotation()
    _predict(loss, frames, clip, [0, 0, 2])                       # 180° switch at the last frame
    _, metrics = loss(*pack((frames, clip)))
    assert metrics['loss_rot'] > 0.1
    clip['targets']['rotation_valid'][2] = False                  # a gated frame cannot contribute
    _, gated = loss(*pack((frames, clip)))
    assert gated['loss_rot'] < 1e-5


def test_clip_start_requires_rotation_valid_targets():
    loss = only(rot_weight=1., rotation_policy='clip_start')
    frames, clip = fixture_clip(t=2)
    with pytest.raises(ValueError, match='rotation_valid'):
        loss(*pack((frames, clip)))
