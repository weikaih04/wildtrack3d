"""Relative-motion loss (Video3DLoss rel_motion_weight): frame-pair change of projected center,
log depth and camera-frame rotation must match the GT change (camera frame, no ego pose)."""
from __future__ import annotations

import math

import pytest
import torch
from vis4d.op.geometry.rotation import matrix_to_quaternion, quaternion_to_matrix

from wilddet3d.data.rotation_continuity import equivalent_boxes
from wilddet3d.loss.video_3d_loss import Video3DLoss
from wilddet3d.ops.rotation import matrix_to_rotation_6d

T, O = 5, 2
STRIDE_PAIRS = 8          # (t, t-k) pairs in 5 frames for k in (1, 2, 4): 4 + 3 + 1


def _axis_angle(axis, angle):
    axis = torch.tensor(axis, dtype=torch.float32)
    axis = axis / axis.norm()
    x, y, z = axis
    K = torch.tensor([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return torch.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def moving_clip():
    """Two objects moving and rotating over 5 frames; regression = exact encoding of GT."""
    h = w = 1000
    k = torch.tensor([[500., 0., 500.], [0., 500., 500.], [0., 0., 1.]])
    boxes = torch.zeros(T, O, 4)
    raw = torch.zeros(T, O, 10)
    for t in range(T):
        for o in range(O):
            center = torch.tensor([0.3 * t - 0.5 + o, 0.1 * t, 6. + 0.7 * t + 2 * o])
            R = _axis_angle((0.2, 1., 0.1 * o), 0.25 * t + o) @ _axis_angle((1., 0., 0.), 0.05 * t)
            raw[t, o, :3] = center
            raw[t, o, 3:6] = torch.tensor([1.0 + o, 1.5, 2.5])
            raw[t, o, 6:] = matrix_to_quaternion(R[None])[0]
            u = k[0, 0] * center[0] / center[2] + k[0, 2]
            v = k[1, 1] * center[1] / center[2] + k[1, 2]
            # predicted 2D box deliberately off-center: the 3D head regresses the offset
            boxes[t, o] = torch.tensor([u - 40 + 7 * t, v - 30, u + 50, v + 30 - 3 * o]) / 1000
    inputs = dict(images=torch.empty(T, 3, h, w, device="meta"), initial_boxes=boxes[0].clone(),
                  object_ids=torch.arange(O), intrinsics=k.repeat(T, 1, 1), camera_valid=torch.ones(T, dtype=torch.bool))
    ones = torch.ones(T, O, dtype=torch.bool)
    targets = dict(boxes2d_xyxy_px=boxes * 1000, box2d_valid=ones.clone(), visibility_known=ones.clone(),
                   visible=ones.clone(), boxes3d_cam=raw, valid3d_components=torch.ones(T, O, 4, dtype=torch.bool),
                   has_measurement=ones.clone(), rotation_valid=ones.clone(),
                   segment_id=torch.zeros(T, O, dtype=torch.int64))
    coder = criterion().box_coder
    frames = []
    for t in range(T):
        reg, _ = coder.encode(boxes[t] * 1000, raw[t], k, canonicalize=False)
        frames.append(dict(boxes2d=boxes[t].clone().requires_grad_(),
                           object_score_logits=torch.zeros(O, 1, requires_grad=True), head_executed=True,
                           regression3d=reg.detach().clone().requires_grad_(), boxes3d=raw[t].clone(),
                           quality3d_logits=torch.zeros(O, 1, requires_grad=True)))
    return frames, dict(inputs=inputs, targets=targets, meta={"video_id": "moving"})


def pack(frames, clip):
    return (dict(task="video_3d", clips=[frames], zero_anchor=torch.tensor(0., requires_grad=True)),
            dict(task="video_3d", clips=[clip]))


def criterion(**weights):
    kw = dict(bbox_weight=0., giou_weight=0., presence_weight=0., delta_2d_weight=0., depth_weight=0.,
              dim_weight=0., rot_weight=0., quality_weight=0., anchor_gt_probability=0.,
              rotation_policy='clip_start', rel_motion_weight=1.)
    kw.update(weights)
    return Video3DLoss(**kw)


def test_exact_prediction_has_zero_relative_motion_loss():
    total, m = criterion()(*pack(*moving_clip()))
    assert total.item() == pytest.approx(0., abs=1e-5)
    assert m["object_frames/loss_rel_motion"] == O * STRIDE_PAIRS


def test_constant_bias_is_free_but_per_frame_loss_sees_it():
    frames, clip = moving_clip()
    with torch.no_grad():
        for f in frames:
            f["regression3d"][:, 2] += 0.3          # same log-depth bias on every frame
            f["regression3d"][:, 0] -= 0.2          # same projected-center bias
    total, _ = criterion()(*pack(frames, clip))
    assert total.item() == pytest.approx(0., abs=1e-5)
    per_frame, _ = criterion(rel_motion_weight=0., depth_weight=1.)(*pack(frames, clip))
    assert per_frame.item() == pytest.approx(0.3, abs=1e-5)


@pytest.mark.parametrize("column", [0, 2])
def test_single_frame_error_matches_hand_count(column):
    frames, clip = moving_clip()
    delta = 0.4
    with torch.no_grad():
        frames[2]["regression3d"][:, column] += delta
    total, m = criterion()(*pack(frames, clip))
    # pairs containing frame 2: (2,1) (3,2) (2,0) (4,2) -> 4 of 8 pairs per object, |delta| each
    assert total.item() == pytest.approx(4 * delta / STRIDE_PAIRS, abs=1e-5)
    assert m["loss_rel_motion"].item() == pytest.approx(4 * delta / STRIDE_PAIRS, abs=1e-5)


def test_equivalent_representative_is_free_but_a_flip_is_penalized():
    frames, clip = moving_clip()
    coder = criterion().box_coder
    k = clip["inputs"]["intrinsics"][0]
    raw = clip["targets"]["boxes3d_cam"]
    def encode_as(t, j):
        reg, _ = coder.encode(frames[t]["boxes2d"].detach() * 1000, equivalent_boxes(raw[t], j), k, canonicalize=False)
        return reg
    with torch.no_grad():
        for t in range(T):                                  # the whole clip in representative 1
            frames[t]["regression3d"].copy_(encode_as(t, 1))
    total, _ = criterion()(*pack(frames, clip))
    assert total.item() == pytest.approx(0., abs=1e-5)
    with torch.no_grad():
        frames[3]["regression3d"].copy_(encode_as(3, 2))    # frame 3 flips to another representative
    total, _ = criterion()(*pack(frames, clip))
    assert total.item() > 0.1


def test_masks_remove_pairs_and_masked_targets_cannot_change_loss():
    frames, clip = moving_clip()
    with torch.no_grad():
        frames[2]["regression3d"][:, 6:] = matrix_to_rotation_6d(torch.eye(3)[None].repeat(O, 1, 1))
    base, _ = criterion()(*pack(frames, clip))
    assert base.item() > 0
    clip["targets"]["rotation_valid"][2] = False             # rotation pairs with frame 2 dropped
    masked, m = criterion()(*pack(frames, clip))
    assert masked.item() == pytest.approx(0., abs=1e-5)
    clip["targets"]["boxes3d_cam"][2, :, 6:] = torch.tensor([0., 1., 0., 0.])   # masked GT change
    again, _ = criterion()(*pack(frames, clip))
    assert again.item() == pytest.approx(masked.item(), abs=1e-7)
    clip["targets"]["valid3d_components"][1] = False         # frame 1 has no 3D target at all
    _, m = criterion()(*pack(frames, clip))
    assert m["object_frames/loss_rel_motion"] == O * (STRIDE_PAIRS - 3)   # pairs with frame 1: (1,0) (2,1) (3,1)


def test_gradient_reaches_regression_only_and_is_finite():
    frames, clip = moving_clip()
    with torch.no_grad():
        frames[1]["regression3d"] += 0.05
    output, batch = pack(frames, clip)
    total, _ = criterion()(output, batch)
    total.backward()
    for f in frames:
        assert f["boxes2d"].grad is None
        assert torch.isfinite(f["regression3d"].grad).all()
    assert frames[1]["regression3d"].grad.abs().sum() > 0
    assert frames[1]["regression3d"].grad[:, 3:6].abs().sum() == 0      # dimensions are not involved


def test_zero_weight_is_identical_to_the_previous_loss():
    frames, clip = moving_clip()
    with torch.no_grad():
        for t, f in enumerate(frames):
            f["regression3d"] += 0.03 * (t + 1)
    weights = dict(delta_2d_weight=1., depth_weight=5., dim_weight=1., rot_weight=1.)
    off, m_off = criterion(rel_motion_weight=0., **weights)(*pack(frames, clip))
    on, m_on = criterion(rel_motion_weight=1., **weights)(*pack(frames, clip))
    assert m_off["loss_rel_motion"] == 0 and m_off["object_frames/loss_rel_motion"] == 0
    assert on.item() == pytest.approx(off.item() + m_on["loss_rel_motion"].item(), abs=1e-5)
    for name in ("loss_delta_2d", "loss_depth", "loss_dim", "loss_rot"):
        assert m_on[name].item() == pytest.approx(m_off[name].item(), abs=1e-7)


def test_relative_motion_requires_clip_start_rotations():
    with pytest.raises(ValueError):
        criterion(rotation_policy='per_frame')
    with pytest.raises(ValueError):
        criterion(rel_motion_strides=())
