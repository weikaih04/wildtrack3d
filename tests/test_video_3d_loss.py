"""Geometry/loss contracts independent of the full SAM training environment."""
from __future__ import annotations

import json
import math

import pytest
import torch

from wilddet3d.loss.video_3d_loss import Video3DLoss, export_coder_spec, LOSS_NAMES


def fixture_clip(t=2, objects=1, *, head=True):
    """Targets deliberately encoded with a hand-written pinhole oracle."""
    h = w = 1000
    k = torch.tensor([[500., 0., 500.], [0., 500., 500.], [0., 0., 1.]])
    boxes = torch.tensor([.40, .40, .60, .60]).repeat(t, objects, 1)
    target = torch.tensor([0., 0., 10., 2., 4., 6., 1., 0., 0., 0.]).repeat(t, objects, 1)
    inputs = dict(images=torch.empty(t, 3, h, w, device="meta"),
                  initial_boxes=boxes[0].clone(), object_ids=torch.arange(objects),
                  intrinsics=k.repeat(t, 1, 1), camera_valid=torch.ones(t, dtype=torch.bool))
    targets = dict(boxes2d_xyxy_px=boxes * 1000, box2d_valid=torch.ones(t, objects, dtype=torch.bool),
                   visibility_known=torch.ones(t, objects, dtype=torch.bool),
                   visible=torch.ones(t, objects, dtype=torch.bool), boxes3d_cam=target,
                   valid3d_components=torch.ones(t, objects, 4, dtype=torch.bool),
                   has_measurement=torch.ones(t, objects, dtype=torch.bool),
                   segment_id=torch.zeros(t, objects, dtype=torch.int64))
    frames = []
    for step in range(t):
        reg = oracle_encoding(boxes[step] * 1000, target[step], k).requires_grad_()
        frames.append(dict(boxes2d=boxes[step].clone().requires_grad_(),
                           object_score_logits=torch.zeros(objects, 1, requires_grad=True),
                           head_executed=head, regression3d=reg,
                           boxes3d=target[step].clone(),
                           quality3d_logits=torch.zeros(objects, 1, requires_grad=True)))
    clip = dict(inputs=inputs, targets=targets, meta={"video_id": "tiny"})
    return frames, clip


def oracle_encoding(boxes_px, raw, k):
    """Independent closed form for identity-rotation fixtures, no coder calls."""
    xyz = raw[:, :3]
    projected = torch.stack((k[0, 0] * xyz[:, 0] / xyz[:, 2] + k[0, 2],
                             k[1, 1] * xyz[:, 1] / xyz[:, 2] + k[1, 2]), dim=-1)
    center = (boxes_px[:, :2] + boxes_px[:, 2:]) / 2
    result = torch.cat(((projected - center) / 10., raw[:, 2:3].log() * 2.,
                        raw[:, 3:6].log() * 2.,
                        raw.new_tensor([1., 0., 0., 0., 1., 0.]).expand(len(raw), -1)), dim=-1)
    return result.detach()


def pack(*pairs):
    return (dict(task="video_3d", clips=[p[0] for p in pairs], zero_anchor=torch.tensor(0., requires_grad=True)),
            dict(task="video_3d", clips=[p[1] for p in pairs]))


def only(**weights):
    defaults = dict(bbox_weight=0., giou_weight=0., presence_weight=0., delta_2d_weight=0.,
                    depth_weight=0., dim_weight=0., rot_weight=0., quality_weight=0.,
                    anchor_gt_probability=0.)
    defaults.update(weights)
    return Video3DLoss(**defaults)


def test_predicted_anchor_restores_physical_center_and_has_no_target_gradient():
    frames, clip = fixture_clip(t=1)
    box = frames[0]["boxes2d"]
    with torch.no_grad():
        box.add_(torch.tensor([.01, -.005, .01, -.005]))
    raw = clip["targets"]["boxes3d_cam"][0]
    k = clip["inputs"]["intrinsics"][0]
    reg = oracle_encoding(box.detach() * 1000, raw, k).requires_grad_()
    frames[0]["regression3d"] = reg
    output, batch = pack((frames, clip))
    criterion = only(delta_2d_weight=1.)
    total, _ = criterion(output, batch)
    assert total.item() == pytest.approx(0., abs=1e-6)
    assert torch.autograd.grad(total, box, allow_unused=True, retain_graph=True)[0] is None
    decoded = criterion.box_coder.decode(box.detach() * 1000, reg, k)
    torch.testing.assert_close(decoded[:, :3], raw[:, :3], atol=2e-6, rtol=1e-6)
    with torch.no_grad():
        reg[:, 0] += 1
    total, _ = criterion(output, batch)
    total.backward()
    assert reg.grad[0, 0].item() == 1.
    assert box.grad is None


def test_first_frame_excludes_box_but_keeps_object_score_and_3d():
    frames, clip = fixture_clip(t=1)
    with torch.no_grad():
        frames[0]["regression3d"][:, 2] += 1
    total, m = only(depth_weight=1.)(*pack((frames, clip)))
    assert total.item() == pytest.approx(1.)
    assert m["contributing_clips/loss_bbox"] == 0
    assert m["contributing_clips/loss_presence"] == 1
    assert m["object_frames/loss_depth"] == 1


def test_groups_sum_dimensions_not_scalar_mean():
    frames, clip = fixture_clip(t=1, objects=3)
    with torch.no_grad():
        frames[0]["regression3d"].add_(1.)
    _, m = Video3DLoss()(*pack((frames, clip)))
    for name, expected in zip(LOSS_NAMES[3:7], (2., 1., 3., 6.)):
        assert m[name].item() == pytest.approx(expected, abs=1e-6)


def test_legacy_global_target_count_not_equal_clip_mean():
    a, b = fixture_clip(t=1, objects=1), fixture_clip(t=1, objects=9)
    with torch.no_grad():
        a[0][0]["regression3d"][:, 2] += 1.
        b[0][0]["regression3d"][:, 2] += 3.
    total, m = only(depth_weight=1.)(*pack(a, b))
    assert total.item() == pytest.approx(2.8)  # (1+9*3)/10; same num_boxes as WildDet.
    assert m["contributing_clips/loss_depth"] == 2
    assert m["object_frames/loss_depth"] == 10


@pytest.mark.parametrize("missing", ["nan_dimensions", "zero_quaternion", "missing_center", "bad_z"])
def test_partial_components_are_sanitized_before_geometry(missing):
    frames, clip = fixture_clip(t=1)
    raw = clip["targets"]["boxes3d_cam"]
    if missing == "nan_dimensions":
        raw[..., 3:6] = float("nan")
    elif missing == "zero_quaternion":
        raw[..., 6:] = 0.
    elif missing == "missing_center":
        raw[..., :2] = float("nan")
    else:
        raw[..., 2] = 0.
    total, m = Video3DLoss()(*pack((frames, clip)))
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(frames[0]["regression3d"].grad).all()
    if missing == "nan_dimensions":
        assert m["object_frames/loss_dim"] == 0
        assert m["object_frames/loss_rot"] == 0  # canonicalization depends on W/L
        assert m["object_frames/loss_depth"] == 1
    if missing == "missing_center":
        assert m["object_frames/loss_delta_2d"] == 0
        assert m["object_frames/loss_depth"] == 1
    if missing == "bad_z":
        assert m["object_frames/loss_delta_2d"] == 0
        assert m["object_frames/loss_depth"] == 0
        assert m["object_frames/loss_dim"] == 1


def test_missing_requested_size_still_allows_valid_orientation_when_size_known():
    frames, clip = fixture_clip(t=1)
    clip["targets"]["valid3d_components"][..., 2] = False
    _, m = Video3DLoss()(*pack((frames, clip)))
    assert m["object_frames/loss_dim"] == 0
    assert m["object_frames/loss_rot"] == 1


def test_canonical_orientation_requires_dimensions_unless_canonical_disabled():
    frames, clip = fixture_clip(t=1)
    clip["targets"]["boxes3d_cam"][..., 3:6] = float("nan")
    _, m = Video3DLoss(coder_spec={"canonical_rotation": False})(*pack((frames, clip)))
    assert m["object_frames/loss_rot"] == 1


def test_masked_target_changes_cannot_change_loss():
    frames, clip = fixture_clip(t=1, objects=2)
    clip["targets"]["valid3d_components"][:, 1] = False
    criterion = Video3DLoss()
    args = pack((frames, clip))
    a, _ = criterion(*args)
    clip["targets"]["boxes3d_cam"][:, 1] = float("nan")
    b, _ = criterion(*args)
    torch.testing.assert_close(a, b)


def test_measurement_and_visibility_masks_do_not_create_negatives():
    frames, clip = fixture_clip(t=2, objects=3)
    clip["targets"]["has_measurement"][:, 0] = False
    clip["targets"]["visibility_known"][:, 1] = False
    clip["targets"]["visible"][:, 2] = False
    total, m = Video3DLoss()(*pack((frames, clip)))
    assert m["object_frames/loss_depth"] == 0
    assert m["object_frames/loss_3d_quality"] == 0
    assert m["object_frames/loss_presence"] == 4
    assert m["object_frames/loss_bbox"] == 1
    assert torch.isfinite(total)


def test_independent_legacy_quality_shapes_and_detached_regression():
    frames, clip = fixture_clip(t=1, objects=3)
    reg, logits = frames[0]["regression3d"], frames[0]["quality3d_logits"]
    with torch.no_grad():
        reg[:, 2] += torch.tensor([0., 2*math.log(2), 2*math.log(4)])
        logits[:, 0] = torch.tensor([-1., 0., 2.])
    criterion = only(quality_weight=1.)
    total, m = criterion(*pack((frames, clip)))
    prob = logits.detach().sigmoid()
    # Identity boxes: Z shifts of 10m/30m have no overlap, so legacy IoU
    # is [1,0,0]. Quality is .7*depth+.3*IoU, positive BCE is weighted 5.
    q = torch.tensor([[1.], [.35], [.175]])
    target = (prob**.25 * q**.75).clamp_min(.01)
    expected = 5 * torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    torch.testing.assert_close(total, expected)
    assert m["object_frames/loss_3d_quality"] == 3
    total.backward()
    # Disabled regression groups may yield structural zero gradients, never a
    # quality-target gradient into depth regression.
    assert reg.grad is None or torch.count_nonzero(reg.grad) == 0
    torch.testing.assert_close(logits.grad, 5*(prob - target)/3)


def test_quality_unknown_object_does_not_change_mean_or_gradients():
    frames, clip = fixture_clip(t=1, objects=2)
    clip["targets"]["valid3d_components"][:, 1, 1] = False
    criterion = only(quality_weight=1.)
    args = pack((frames, clip))
    a, _ = criterion(*args)
    with torch.no_grad():
        frames[0]["quality3d_logits"][1] = 100.
    b, m = criterion(*args)
    torch.testing.assert_close(a, b)
    assert m["object_frames/loss_3d_quality"] == 1


def test_all_empty_fails_or_returns_graph_connected_zero():
    frames, clip = fixture_clip(t=1, head=False)
    clip['targets']['visibility_known'][:] = False
    args = pack((frames, clip))
    with pytest.raises(RuntimeError, match="globally valid supervision"):
        Video3DLoss()(*args)
    total, _ = Video3DLoss(fail_on_empty=False)(*args)
    assert total.item() == 0.
    total.backward()
    assert args[0]["zero_anchor"].grad.item() == 0.


@pytest.mark.parametrize("field", ["boxes2d", "object_score_logits", "regression3d", "quality3d_logits", "boxes3d"])
def test_nonfinite_predictions_fail_even_without_valid_targets(field):
    frames, clip = fixture_clip(t=1)
    clip["targets"]["valid3d_components"][:] = False
    with torch.no_grad():
        frames[0][field].reshape(-1)[0] = float("nan")
    with pytest.raises(FloatingPointError, match="non-finite"):
        Video3DLoss()(*pack((frames, clip)))


def test_quality_shape_rejects_broadcast():
    frames, clip = fixture_clip(t=1, objects=3)
    frames[0]["quality3d_logits"] = torch.zeros(3, requires_grad=True)
    with pytest.raises(ValueError, match="quality3d_logits"):
        Video3DLoss()(*pack((frames, clip)))


def test_missing_camera_can_skip_head_and_keep_2d():
    frames, clip = fixture_clip(t=2, head=False)
    clip["inputs"]["camera_valid"][:] = False
    clip["inputs"]["intrinsics"][:] = float("nan")
    total, m = Video3DLoss()(*pack((frames, clip)))
    assert torch.isfinite(total)
    assert m["object_frames/loss_presence"] == 2
    assert m["object_frames/loss_depth"] == 0


def test_executed_head_rejects_missing_or_unsupported_camera():
    frames, clip = fixture_clip(t=1)
    clip["inputs"]["intrinsics"][0, 0, 1] = 1.
    with pytest.raises(ValueError, match="zero-skew"):
        Video3DLoss()(*pack((frames, clip)))
    clip["inputs"]["camera_valid"][:] = False
    with pytest.raises(ValueError, match="camera_valid=False"):
        Video3DLoss()(*pack((frames, clip)))


def test_fp32_geometry_inside_bfloat16_autocast():
    frames, clip = fixture_clip(t=1)
    with torch.no_grad():
        frames[0]["regression3d"].add_(.1)
    criterion = only(depth_weight=1., delta_2d_weight=1., dim_weight=1., rot_weight=1.)
    args = pack((frames, clip))
    reference, _ = criterion(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, _ = criterion(*args)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)


def test_coder_spec_export_is_complete_and_cannot_alias_defaults():
    spec = export_coder_spec()
    assert spec["canonical_rotation"] is True
    spec["center_scale"] = 123
    assert export_coder_spec()["center_scale"] == 10
    criterion = Video3DLoss(coder_spec={"center_scale": 17., "canonical_rotation": False})
    assert criterion.export_coder_spec()["center_scale"] == 17
    with pytest.raises(ValueError, match="12D"):
        Video3DLoss(coder_spec={"orientation": "yaw"})


@pytest.mark.parametrize("remote_targets", [1, 7])
def test_ddp_one_collective_corrects_empty_local_rank(monkeypatch, remote_targets):
    frames, clip = fixture_clip(t=1, head=False)
    args = pack((frames, clip))
    calls = []
    monkeypatch.setattr("wilddet3d.loss.video_3d_loss.dist.is_initialized", lambda: True)
    monkeypatch.setattr("wilddet3d.loss.video_3d_loss.dist.get_world_size", lambda: 2)
    def reduce(stats, op):
        calls.append(stats.clone())
        # Other rank contributes visible targets, each with depth error 3.
        stats[4] += remote_targets
        stats[len(LOSS_NAMES)+4] += 3 * remote_targets
        stats[2*len(LOSS_NAMES)+4] += remote_targets
    monkeypatch.setattr("wilddet3d.loss.video_3d_loss.dist.all_reduce", reduce)
    total, m = only(depth_weight=1.)(*args)
    assert len(calls) == 1
    assert total.item() == 0
    # WildDet clamps rank-averaged count to one; the equivalent global
    # denominator is max(global target count, world size).
    assert m["loss_depth"] == pytest.approx(3 * remote_targets / max(remote_targets, 2))
    assert m["normalizer/loss_depth"] == max(remote_targets, 2)
    assert m["object_frames/loss_depth"] == remote_targets
    total.backward()
    assert args[0]["zero_anchor"].grad == 0


def test_ddp_world_size_factor_and_global_target_denominator(monkeypatch):
    frames, clip = fixture_clip(t=1)
    with torch.no_grad():
        frames[0]["regression3d"][:, 2] += 1
    monkeypatch.setattr("wilddet3d.loss.video_3d_loss.dist.is_initialized", lambda: True)
    monkeypatch.setattr("wilddet3d.loss.video_3d_loss.dist.get_world_size", lambda: 2)
    def reduce(stats, op):
        stats[4] += 2  # Other rank has two visible targets, errors 3 and 5.
        stats[len(LOSS_NAMES)+4] += 8
        stats[2*len(LOSS_NAMES)+4] += 2
    monkeypatch.setattr("wilddet3d.loss.video_3d_loss.dist.all_reduce", reduce)
    total, m = only(depth_weight=1.)(*pack((frames, clip)))
    assert total.item() == pytest.approx(2/3)
    assert m["loss_depth"] == 3
    total.backward()
    assert frames[0]["regression3d"].grad[0, 2].item() == pytest.approx(2/3)


def test_tiny_boxes_giou_is_not_biased_by_machine_epsilon():
    from wilddet3d.loss.video_3d_loss import _aligned_giou
    boxes = torch.tensor([[0., 0., 1e-5, 1e-5]])
    torch.testing.assert_close(_aligned_giou(boxes, boxes), torch.ones(1))


def test_nonfinite_or_negative_weights_rejected():
    with pytest.raises(ValueError, match="weights"):
        Video3DLoss(depth_weight=-1)
    with pytest.raises(ValueError, match="weights"):
        Video3DLoss(quality_weight=float("nan"))


@pytest.mark.parametrize("disabled", ["weight", "labels"])
def test_unused_quality_has_no_gradient_and_adamw_does_not_update(disabled):
    frames, clip = fixture_clip(t=1)
    quality = torch.nn.Parameter(torch.tensor([[.7]]))
    frames[0]["quality3d_logits"] = quality
    criterion = only(dim_weight=1., quality_weight=0. if disabled == "weight" else 1.)
    if disabled == "labels":
        clip["targets"]["valid3d_components"][..., 1] = False
    # A pre-existing momentum buffer must also remain untouched, not just decay.
    optimizer = torch.optim.AdamW([quality], lr=.1, weight_decay=.1)
    quality.sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before = quality.detach().clone()
    total, _ = criterion(*pack((frames, clip)))
    total.backward()
    assert quality.grad is None
    optimizer.step()
    torch.testing.assert_close(quality, before, rtol=0, atol=0)


def test_unrequested_finite_extreme_components_cannot_poison_geometry():
    frames, clip = fixture_clip(t=1)
    requested = clip["targets"]["valid3d_components"]
    requested[:] = False
    requested[..., 2] = True
    raw = clip["targets"]["boxes3d_cam"]
    raw[..., 0] = 1e38
    raw[..., 2] = 1e-38  # x/z would overflow, but center/depth are not requested.
    total, m = only(dim_weight=1.)(*pack((frames, clip)))
    assert total == 0
    assert m["object_frames/loss_dim"] == 1


def test_finite_out_of_image_and_zero_area_predicted_anchors_are_supported():
    for predicted in ([1.2, -.5, 1.5, -.2], [1., 1., 1., 1.]):
        frames, clip = fixture_clip(t=1)
        frames[0]["boxes2d"] = torch.tensor([predicted], requires_grad=True)
        reg = oracle_encoding(frames[0]["boxes2d"].detach() * 1000,
                              clip["targets"]["boxes3d_cam"][0], clip["inputs"]["intrinsics"][0])
        frames[0]["regression3d"] = reg.requires_grad_()
        total, _ = only(delta_2d_weight=1.)(*pack((frames, clip)))
        assert total.item() == pytest.approx(0., abs=1e-6)


def test_quaternion_sign_and_partial_canonical_dependency():
    criterion = Video3DLoss()
    frames, clip = fixture_clip(t=1)
    raw = clip["targets"]["boxes3d_cam"][0]
    raw[:, 3:6] = torch.tensor([4., 2., 3.])  # canonicalization must swap W/L.
    k = clip["inputs"]["intrinsics"][0]
    request = torch.ones(1, 4, dtype=torch.bool)
    a, ma = criterion._encoded_targets(frames[0]["boxes2d"] * 1000, raw, request, k)
    signed = raw.clone()
    signed[:, 6:] *= -1
    b, mb = criterion._encoded_targets(frames[0]["boxes2d"] * 1000, signed, request, k)
    torch.testing.assert_close(a, b)
    assert torch.equal(ma, mb)
    raw[:, 3:6] = float("nan")
    _, valid = criterion._encoded_targets(frames[0]["boxes2d"] * 1000, raw, request, k)
    assert not valid[0, 3]


def _gloo_normalization_worker(rank, init_path, result_path):
    import torch.distributed as distributed
    torch.set_num_threads(1)
    distributed.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank, world_size=2)
    try:
        parameter = torch.tensor(1., requires_grad=True)
        frames, clip = fixture_clip(t=1, objects=3 if rank == 0 else 1, head=(rank == 0))
        if rank == 0:
            base = frames[0]["regression3d"].detach()
            direction = torch.zeros_like(base)
            direction[:, 2] = 1
            frames[0]["regression3d"] = base + parameter * direction
        output, batch = pack((frames, clip))
        output["zero_anchor"] = parameter * 0
        calls = []
        original = distributed.all_reduce
        def tracked_reduce(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)
        distributed.all_reduce = tracked_reduce
        total, metrics = only(depth_weight=1.)(output, batch)
        distributed.all_reduce = original
        total.backward()
        gradient = parameter.grad.clone()
        distributed.all_reduce(gradient)
        gradient /= 2  # DDP-equivalent averaging of local objective gradients.
        with open(f"{result_path}.{rank}.json", "w") as stream:
            json.dump(dict(local_loss=float(total), global_loss=float(metrics["loss_depth"]),
                           gradient=float(gradient), criterion_collectives=len(calls)), stream)
    finally:
        distributed.destroy_process_group()


def test_real_gloo_empty_rank_and_global_denominator(tmp_path):
    """Real two-process collective; full model DDP is a separate integration test."""
    import torch.multiprocessing as mp
    mp.spawn(_gloo_normalization_worker, args=(str(tmp_path / "init"), str(tmp_path / "result")),
             nprocs=2, join=True)
    results = [json.loads((tmp_path / f"result.{rank}.json").read_text()) for rank in range(2)]
    assert [x["local_loss"] for x in results] == pytest.approx([2., 0.])
    for result in results:
        assert result["global_loss"] == pytest.approx(1.)
        assert result["gradient"] == pytest.approx(1.)
        assert result["criterion_collectives"] == 1
