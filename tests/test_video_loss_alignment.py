"""Direct legacy criterion oracles for the explicitly selected video recipe.

These tests call the unchanged WildDet implementations, including their legacy
IoU helper. Passing means recipe parity, not correctness of that IoU geometry.
"""
from copy import deepcopy

import pytest
import torch

from wilddet3d.head.coder_3d import Det3DCoder
from wilddet3d.loss.video_3d_loss import Video3DLoss, export_coder_spec
from wilddet3d.loss.wilddet3d_loss import WildDet3DLoss, WildDet3DLossConfig


REG_NAMES = ("loss_delta_2d", "loss_depth", "loss_dim", "loss_rot")


def sample(frames=1, objects=4):
    coder = Det3DCoder(**export_coder_spec())
    k = torch.tensor([[500., 0., 500.], [0., 500., 500.], [0., 0., 1.]])
    gt_boxes = torch.tensor([.4, .4, .6, .6]).repeat(frames, objects, 1)
    raw = torch.tensor([.2, .1, 10., 2., 4., 3., 1., 0., 0., 0.]).repeat(frames, objects, 1)
    raw[..., 0] += torch.arange(objects) * .15
    initial = gt_boxes[0].clone()
    inputs = dict(images=torch.empty(frames, 3, 1000, 1000, device="meta"),
                  initial_boxes=initial, object_ids=torch.arange(objects),
                  intrinsics=k.repeat(frames, 1, 1), camera_valid=torch.ones(frames, dtype=torch.bool))
    targets = dict(boxes2d_xyxy_px=gt_boxes * 1000,
                   box2d_valid=torch.ones(frames, objects, dtype=torch.bool),
                   visibility_known=torch.ones(frames, objects, dtype=torch.bool),
                   visible=torch.ones(frames, objects, dtype=torch.bool), boxes3d_cam=raw,
                   valid3d_components=torch.ones(frames, objects, 4, dtype=torch.bool),
                   has_measurement=torch.ones(frames, objects, dtype=torch.bool),
                   segment_id=torch.zeros(frames, objects, dtype=torch.long))
    outputs = []
    error = torch.tensor([.13, -.17, .4, .2, -.3, .5, .12, .07, -.11, -.13, .08, .2])
    for t in range(frames):
        shift = torch.tensor([.025, -.012, .025, -.012]) * (t + 1)
        predicted = (gt_boxes[t] + shift).detach().requires_grad_()
        encoded, _ = coder.encode(gt_boxes[t] * 1000, raw[t], k)
        reg = (encoded + error).detach().requires_grad_()
        decoded = coder.decode(predicted.detach() * 1000, reg, k)
        logits = torch.linspace(-1.2, 1.1, objects).unsqueeze(-1).requires_grad_()
        outputs.append(dict(boxes2d=predicted, object_score_logits=torch.zeros(objects, 1, requires_grad=True),
                            head_executed=True, regression3d=reg, boxes3d=decoded,
                            quality3d_logits=logits))
    clip = dict(inputs=inputs, targets=targets, meta={})
    return (dict(task="video_3d", clips=[outputs], zero_anchor=torch.tensor(0., requires_grad=True)),
            dict(task="video_3d", clips=[clip]))


def criterion(**overrides):
    options = dict(bbox_weight=0., giou_weight=0., presence_weight=0.,
                   delta_2d_weight=1., depth_weight=1., dim_weight=1., rot_weight=1.,
                   quality_weight=0., anchor_gt_probability=1.)
    options.update(overrides)
    return Video3DLoss(**options)


def legacy():
    return WildDet3DLoss(WildDet3DLossConfig(use_o2m=False, use_3d_conf=True),
                        box_coder=Det3DCoder(**export_coder_spec()))


def reg_reference(output, batch, anchors_px=None, raw_override=None, regressions=None):
    """Treat video frames as the legacy image batch; use its actual reducer."""
    frames, clip = output["clips"][0], batch["clips"][0]
    target = clip["targets"]
    visible = target["visible"] & target["visibility_known"] & target["box2d_valid"]
    frame_ids, object_ids = visible.nonzero(as_tuple=True)
    anchors = target["boxes2d_xyxy_px"] if anchors_px is None else anchors_px
    raw = target["boxes3d_cam"] if raw_override is None else raw_override
    reg = torch.stack([frame["regression3d"] for frame in frames]) if regressions is None else regressions
    return legacy()._loss_boxes_3d(
        pred_boxes_2d=torch.stack([frame["boxes2d"] for frame in frames]),
        pred_boxes_3d=reg,
        indices=(frame_ids, object_ids, torch.arange(len(frame_ids))),
        targets={"boxes_xyxy": anchors[visible].detach() / 1000,
                 "boxes_3d": raw[visible].detach()},
        intrinsics=clip["inputs"]["intrinsics"],
        num_boxes=torch.tensor(float(len(frame_ids))), image_size=(1000, 1000))


def quality_reference(frame, clip, t, eligible=None, positives=None):
    """Return original unweighted per-query mean and eligible query count."""
    target = clip["targets"]
    if eligible is None:
        eligible = torch.arange(len(frame["boxes2d"]))
    if positives is None:
        positives = torch.ones(len(eligible), dtype=torch.bool)
    src = positives.nonzero(as_tuple=True)[0]
    raw = target["boxes3d_cam"][t, eligible[src]]
    value = legacy()._loss_3d_classification(
        pred_conf_3d=frame["quality3d_logits"][eligible].unsqueeze(0),
        pred_boxes_2d=frame["boxes2d"][eligible].unsqueeze(0),
        pred_boxes_3d=frame["regression3d"][eligible].unsqueeze(0),
        indices=(torch.zeros(len(src), dtype=torch.long), src, torch.arange(len(src))),
        targets={"boxes_3d": raw, "num_boxes": torch.tensor([len(src)])},
        intrinsics=clip["inputs"]["intrinsics"][t:t+1],
        num_boxes=torch.tensor(float(len(src))), image_size=(1000, 1000))
    return value, len(eligible)


def compare_gradients(actual, expected, leaves):
    actual_grads = torch.autograd.grad(actual, leaves, retain_graph=True, allow_unused=True)
    expected_grads = torch.autograd.grad(expected, leaves, retain_graph=True, allow_unused=True)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        if expected_grad is None:
            assert actual_grad is None or not torch.count_nonzero(actual_grad)
        else:
            torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("probability", [0., 1.])
def test_four_regression_groups_match_actual_legacy_values_and_gradients(probability):
    output, batch = sample()
    frames = output["clips"][0]
    anchors = (batch["clips"][0]["targets"]["boxes2d_xyxy_px"] if probability else
               torch.stack([f["boxes2d"].detach() * 1000 for f in frames]))
    expected = reg_reference(output, batch, anchors)
    objective = criterion(anchor_gt_probability=probability)
    rng_before = torch.get_rng_state()
    actual, metrics = objective(output, batch)
    assert torch.equal(torch.get_rng_state(), rng_before), "deterministic endpoint must not consume sampling RNG"
    for name in REG_NAMES:
        torch.testing.assert_close(metrics[name], expected[name].detach(), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual, sum(expected.values()), rtol=2e-6, atol=2e-6)
    compare_gradients(actual, sum(expected.values()), [frames[0]["regression3d"]])


def test_half_anchor_selects_whole_detached_boxes_per_object(monkeypatch):
    output, batch = sample(objects=4)
    calls = []
    def draw(*size, **kwargs):
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, torch.Size)) else size
        count = 1
        for dim in shape:
            count *= dim
        calls.append(shape)
        return ((torch.arange(count, device=kwargs.get("device")) % 2) * .8 + .1).reshape(shape)
    monkeypatch.setattr(torch, "rand", draw)
    monkeypatch.setattr(torch, "rand_like", lambda x, **kwargs: draw(x.shape, device=x.device))
    frame, target = output["clips"][0][0], batch["clips"][0]["targets"]
    target["boxes2d_xyxy_px"].requires_grad_()
    original_predictions = {name: value.detach().clone() for name, value in frame.items() if isinstance(value, torch.Tensor)}
    anchors = torch.where(torch.tensor([True, False, True, False])[:, None],
                          target["boxes2d_xyxy_px"][0].detach(), frame["boxes2d"].detach()*1000)
    expected = reg_reference(output, batch, anchors.unsqueeze(0))
    actual, _ = criterion(anchor_gt_probability=.5)(output, batch)
    assert calls, "50/50 mixing must sample, not average anchor coordinates or losses"
    torch.testing.assert_close(actual, sum(expected.values()), rtol=2e-6, atol=2e-6)
    compare_gradients(actual, sum(expected.values()), [frame["regression3d"]])
    assert torch.autograd.grad(actual, frame["boxes2d"], retain_graph=True, allow_unused=True)[0] is None
    assert torch.autograd.grad(actual, target["boxes2d_xyxy_px"], retain_graph=True, allow_unused=True)[0] is None
    for name, original in original_predictions.items():
        torch.testing.assert_close(frame[name], original, rtol=0, atol=0)


def test_missing_3d_still_counts_in_visible_2d_legacy_denominator():
    output, batch = sample(frames=2, objects=3)
    gt = batch["clips"][0]["targets"]
    gt["valid3d_components"][0, 2] = False
    gt["boxes3d_cam"][0, 2] = float("nan")
    # A later frame has fewer visible objects. Flattening frames must not
    # reweight this frame by 1/its local number of objects.
    gt["visible"][1, 1:] = False
    raw = gt["boxes3d_cam"].clone()
    raw[0, 2] = 0  # Actual legacy representation for a 2D-only positive.
    expected = reg_reference(output, batch, raw_override=raw)
    actual, metrics = criterion()(output, batch)
    for name in REG_NAMES:
        torch.testing.assert_close(metrics[name], expected[name].detach(), rtol=2e-6, atol=2e-6)
    compare_gradients(actual, sum(expected.values()), [f["regression3d"] for f in output["clips"][0]])


def test_partial_component_masks_preserve_legacy_group_scale():
    output, batch = sample(objects=3)
    gt, frame = batch["clips"][0]["targets"], output["clips"][0][0]
    gt["valid3d_components"][0, 0, 1] = False  # depth absent
    gt["valid3d_components"][0, 1, 2] = False  # dimensions not supervised, but known for canonicalization
    gt["valid3d_components"][0, 2, 3] = False  # rotation absent
    # Ask the actual legacy criterion to evaluate zero residual for masked
    # components. torch.where also detaches those prediction coordinates.
    coder = legacy().box_coder
    encoded, _ = coder.encode(gt["boxes2d_xyxy_px"][0], gt["boxes3d_cam"][0], batch["clips"][0]["inputs"]["intrinsics"][0])
    coordinate_mask = torch.cat([gt["valid3d_components"][0, :, index:index+1].expand(-1, width)
                                 for index, width in enumerate((2, 1, 3, 6))], dim=1)
    masked_regression = torch.where(coordinate_mask, frame["regression3d"], encoded.detach()).unsqueeze(0)
    expected = reg_reference(output, batch, regressions=masked_regression)
    actual, metrics = criterion()(output, batch)
    for name in REG_NAMES:
        torch.testing.assert_close(metrics[name], expected[name].detach(), rtol=2e-6, atol=2e-6)
    compare_gradients(actual, sum(expected.values()), [frame["regression3d"]])


@pytest.mark.parametrize("probability", [0., 1.])
def test_quality_matches_actual_legacy_positive_negative_values_and_gradients(probability):
    output, batch = sample(objects=3)
    clip, frame = batch["clips"][0], output["clips"][0][0]
    clip["targets"]["visible"][0, 2] = False
    expected, _ = quality_reference(frame, clip, 0, positives=torch.tensor([True, True, False]))
    actual, metrics = criterion(delta_2d_weight=0., depth_weight=0., dim_weight=0., rot_weight=0.,
                                 quality_weight=20., anchor_gt_probability=probability)(output, batch)
    torch.testing.assert_close(metrics["loss_3d_quality"], expected.detach(), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual, expected*20, rtol=2e-6, atol=2e-6)
    compare_gradients(actual, expected*20, [frame["quality3d_logits"]])
    for leaf in (frame["regression3d"], frame["boxes2d"]):
        assert torch.autograd.grad(actual, leaf, retain_graph=True, allow_unused=True)[0] is None


def test_unknown_partial_and_unmeasured_are_ignored_not_quality_negatives():
    output, batch = sample(objects=6)
    clip, frame = batch["clips"][0], output["clips"][0][0]
    gt = clip["targets"]
    gt["visible"][0, 1] = False                  # explicit tracked negative
    gt["visibility_known"][0, 2] = False         # unknown visibility
    gt["valid3d_components"][0, 3] = False       # visible, no 3D
    gt["valid3d_components"][0, 4, 2] = False    # visible, partial 3D
    gt["has_measurement"][0, 5] = False          # interpolation only
    # Keep the other ignored boxes numerically valid: their metadata alone
    # must suppress them, independently of malformed-geometry sanitization.
    gt["boxes3d_cam"][0, 3] = float("nan")
    expected, _ = quality_reference(frame, clip, 0, eligible=torch.tensor([0, 1]),
                                     positives=torch.tensor([True, False]))
    actual, _ = criterion(delta_2d_weight=0., depth_weight=0., dim_weight=0., rot_weight=0.,
                          quality_weight=20.)(output, batch)
    torch.testing.assert_close(actual, expected*20, rtol=2e-6, atol=2e-6)
    compare_gradients(actual, expected*20, [frame["quality3d_logits"]])
    gradient = torch.autograd.grad(actual, frame["quality3d_logits"], retain_graph=True)[0]
    assert not torch.count_nonzero(gradient[2:])


def test_frame_without_positive_keeps_negative_denominator_but_zero_loss():
    output, batch = sample(frames=2, objects=2)
    clip, frames = batch["clips"][0], output["clips"][0]
    clip["targets"]["visible"][1] = False
    first, count0 = quality_reference(frames[0], clip, 0)
    second, count1 = quality_reference(frames[1], clip, 1, positives=torch.zeros(2, dtype=torch.bool))
    assert second.item() == 0
    expected = (first*count0 + second*count1) / (count0+count1)
    actual, _ = criterion(delta_2d_weight=0., depth_weight=0., dim_weight=0., rot_weight=0.,
                          quality_weight=20.)(output, batch)
    torch.testing.assert_close(actual, expected*20, rtol=2e-6, atol=2e-6)
    compare_gradients(actual, expected*20, [frames[0]["quality3d_logits"]])
    # The original M==0 branch constructs logits.sum()*0. The video path
    # intentionally omits this edge to avoid AdamW momentum/decay on a wholly
    # inactive quality branch. The numerical derivative is zero in both cases.
    original_empty_grad = torch.autograd.grad(expected, frames[1]["quality3d_logits"], retain_graph=True)[0]
    assert not torch.count_nonzero(original_empty_grad)
    assert torch.autograd.grad(actual, frames[1]["quality3d_logits"], retain_graph=True, allow_unused=True)[0] is None


def test_negative_only_quality_has_no_supervised_objective_or_quality_gradient():
    output, batch = sample(frames=2, objects=2)
    batch["clips"][0]["targets"]["visible"].fill_(False)
    options = dict(delta_2d_weight=0., depth_weight=0., dim_weight=0., rot_weight=0., quality_weight=20.)
    with pytest.raises(RuntimeError, match="globally valid supervision"):
        criterion(**options)(output, batch)
    total, _ = criterion(**options, fail_on_empty=False)(output, batch)
    assert total.item() == 0
    total.backward()
    assert all(frame["quality3d_logits"].grad is None for frame in output["clips"][0])


def test_future_gt_boxes_never_enter_real_tracker_forward():
    from test_video_shared_gradient import fixture
    from wilddet3d.training.connectors import TaskDataConnector
    router, _, _, batch, _, _ = fixture()
    router.eval()
    connector = TaskDataConnector()
    changed = deepcopy(batch)
    changed["clips"][0]["targets"]["boxes2d_xyxy_px"][1] += 20
    changed["clips"][0]["targets"]["boxes3d_cam"][1, :, :3] += 100
    with torch.no_grad():
        a, b = router(**connector(batch)), router(**connector(changed))
    for first, second in zip(a["clips"][0], b["clips"][0]):
        for key in ("boxes2d", "regression3d", "quality3d_logits", "memory", "obj_ptr"):
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
