"""Actual SAM box and community tracker-loss oracles for the video recipe.

The tracker loss is the pinned community adapter, not Meta's unpublished
pretraining recipe. Ragged multi-video pooling is tested as an explicit
extension; it is not mislabelled as the adapter's per-video average.
"""
from __future__ import annotations

import pytest
import torch

from sam3.model.box_ops import box_xyxy_to_cxcywh
from sam3.train.loss.loss_fns import Boxes as SAM3Boxes
from training.loss_fns import MultiStepMultiMasksAndIous
from wilddet3d.loss.video_3d_loss import Video3DLoss
from wilddet3d.training.callbacks import capture_rng_state, restore_rng_state


def fixture(t=3, objects=3, offset=0.):
    h, w = 80, 120
    target = torch.tensor([.22, .26, .66, .73]).repeat(t, objects, 1)
    target += torch.arange(objects)[None, :, None] * .012
    prediction = target + torch.tensor([.035, -.023, .014, -.017])
    prediction[0] = torch.tensor([.02, .05, .18, .19])  # t0 must not enter box loss.
    prediction = prediction.requires_grad_()
    logits = (torch.linspace(-1.2, 1.3, t*objects).reshape(t, objects, 1) + offset).requires_grad_()
    visible = torch.ones(t, objects, dtype=torch.bool)
    visible[1::2, ::2] = False
    known = torch.ones_like(visible)
    k = torch.tensor([[90., 0., 60.], [0., 90., 40.], [0., 0., 1.]])
    raw = torch.tensor([.2, -.1, 8., 2., 4., 3., 1., 0., 0., 0.]).repeat(t, objects, 1)
    inputs = dict(images=torch.empty(t, 3, h, w, device="meta"),
                  initial_boxes=target[0].clone(), intrinsics=k.repeat(t, 1, 1),
                  camera_valid=torch.ones(t, dtype=torch.bool))
    targets = dict(boxes2d_xyxy_px=target * torch.tensor([w, h, w, h]),
                   box2d_valid=visible.clone(), visibility_known=known, visible=visible,
                   boxes3d_cam=raw, valid3d_components=torch.ones(t, objects, 4, dtype=torch.bool),
                   has_measurement=torch.ones(t, objects, dtype=torch.bool))
    frames = [dict(boxes2d=prediction[i], object_score_logits=logits[i], head_executed=False)
              for i in range(t)]
    return frames, dict(inputs=inputs, targets=targets, meta={}), prediction, logits


def packed(fixtures):
    return (dict(task="video_3d", clips=[f[0] for f in fixtures],
                 zero_anchor=torch.tensor(0., requires_grad=True)),
            dict(task="video_3d", clips=[f[1] for f in fixtures]))


def criterion(**weights):
    options = dict(bbox_weight=0., giou_weight=0., presence_weight=0., delta_2d_weight=0.,
                   depth_weight=0., dim_weight=0., rot_weight=0., quality_weight=0.)
    options.update(weights)
    return Video3DLoss(**options)


def sam_box_reference(fixtures, reference_predictions):
    predictions, targets = [], []
    for (_, clip, _, _), prediction in zip(fixtures, reference_predictions):
        gt = clip["targets"]
        mask = gt["box2d_valid"] & gt["visible"] & gt["visibility_known"]
        mask = mask.clone(); mask[0] = False
        h, w = clip["inputs"]["images"].shape[-2:]
        predictions.append(prediction[mask])
        targets.append(gt["boxes2d_xyxy_px"][mask] / torch.tensor([w, h, w, h]))
    prediction, target = torch.cat(predictions), torch.cat(targets)
    indices = (torch.zeros(len(target), dtype=torch.long), torch.arange(len(target)), None)
    losses = SAM3Boxes().get_loss(
        {"pred_boxes": box_xyxy_to_cxcywh(prediction)[None], "pred_boxes_xyxy": prediction[None]},
        {"boxes": box_xyxy_to_cxcywh(target), "boxes_xyxy": target}, indices,
        torch.tensor(float(len(target))).clamp_min(1))
    return losses, len(target)


@pytest.mark.parametrize("bbox_weight,giou_weight", [(1., 0.), (0., 1.), (5., 2.)])
@pytest.mark.parametrize("layout", [((3, 2),), ((2, 3), (4, 1))])
def test_box_loss_matches_actual_sam_values_and_gradients(bbox_weight, giou_weight, layout):
    samples = [fixture(t, objects) for t, objects in layout]
    if layout[0][1] > 1:
        samples[0][1]["targets"]["visibility_known"][-1, -1] = False
    loss, metrics = criterion(bbox_weight=bbox_weight, giou_weight=giou_weight)(*packed(samples))
    actual_grads = torch.autograd.grad(loss, [s[2] for s in samples])
    reference_predictions = [s[2].detach().clone().requires_grad_() for s in samples]
    ref, count = sam_box_reference(samples, reference_predictions)
    expected = bbox_weight*ref["loss_bbox"] + giou_weight*ref["loss_giou"]
    expected_grads = torch.autograd.grad(expected, reference_predictions)
    torch.testing.assert_close(loss, expected, atol=2e-6, rtol=2e-6)
    for actual, oracle in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual, oracle, atol=3e-6, rtol=3e-6)
        assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    assert metrics["normalizer/loss_bbox"] == count
    assert metrics["normalizer/loss_giou"] == count


def tracker_presence_reference(sample, logits):
    """Physically remove unknown slots before invoking the actual adapter loss."""
    _, clip, _, _ = sample
    targets, outputs = [], []
    for t in range(len(logits)):
        known = clip["targets"]["visibility_known"][t]
        visible = clip["targets"]["visible"][t, known]
        mask = torch.zeros(int(known.sum()), 2, 2)
        mask[:, 0, 0] = visible.float()
        targets.append(mask)
        outputs.append(dict(multistep_pred_multimasks_high_res=[torch.zeros(len(mask), 1, 2, 2)],
                            multistep_pred_ious=[torch.zeros(len(mask), 1)],
                            multistep_object_score_logits=[logits[t, known]]))
    legacy = MultiStepMultiMasksAndIous(
        weight_dict={"loss_mask": 0., "loss_dice": 0., "loss_iou": 0., "loss_class": 1.},
        pred_obj_scores=True, focal_gamma_obj_score=0., focal_alpha_obj_score=-1.,
        supervise_all_iou=True, iou_use_l1_loss=True)
    return legacy(outputs, targets)["loss_class"]


@pytest.mark.parametrize("t,objects", [(1, 1), (3, 2), (5, 4)])
def test_presence_all_frames_matches_actual_community_tracker(t, objects):
    sample = fixture(t, objects)
    actual, metrics = criterion(presence_weight=1.)(*packed([sample]))
    grad = torch.autograd.grad(actual, sample[3])[0]
    logits = sample[3].detach().clone().requires_grad_()
    expected = tracker_presence_reference(sample, logits)
    reference_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(grad, reference_grad)
    assert torch.count_nonzero(grad[0]) == objects  # first-frame presence is supervised.
    assert metrics["normalizer/loss_presence"] == objects
    assert metrics["object_frames/loss_presence"] == t*objects


@pytest.mark.parametrize("known_counts", [(3, 1, 2, 0), (1, 0, 0, 0)])
def test_unknown_padding_is_excluded_from_presence_and_known_count_normalization(known_counts):
    sample = fixture(len(known_counts), 3)
    known = sample[1]["targets"]["visibility_known"]
    known[:] = False
    for t, count in enumerate(known_counts):
        known[t, :count] = True
    actual, metrics = criterion(presence_weight=1.)(*packed([sample]))
    actual_grad = torch.autograd.grad(actual, sample[3])[0]
    logits = sample[3].detach().clone().requires_grad_()
    expected = tracker_presence_reference(sample, logits)
    expected_grad = torch.autograd.grad(expected, logits)[0]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.count_nonzero(actual_grad[~known]) == 0
    assert metrics["normalizer/loss_presence"] == max(sum(known_counts)/len(known_counts), 1.)
    with torch.no_grad():
        sample[3][~known] = 1000.
    changed, _ = criterion(presence_weight=1.)(*packed([sample]))
    torch.testing.assert_close(changed, actual, atol=0, rtol=0)


def test_ragged_multi_clip_presence_has_explicit_pooled_object_weighting():
    samples = [fixture(2, 1, offset=-.7), fixture(4, 3, offset=.4)]
    actual, metrics = criterion(presence_weight=1.)(*packed(samples))
    actual_grads = torch.autograd.grad(actual, [s[3] for s in samples])
    logits = [s[3].detach().clone().requires_grad_() for s in samples]
    references = [tracker_presence_reference(s, logit) for s, logit in zip(samples, logits)]
    # This explicit extension is object-weighted; the adapter trainer instead
    # averages independent videos. Equal O reduces this to that same average.
    counts = [s[1]["targets"]["visibility_known"].sum()/len(s[0]) for s in samples]
    expected = sum(value*count.clamp_min(1) for value, count in zip(references, counts)) / sum(counts).clamp_min(1)
    expected_grads = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(actual, expected)
    for grad, oracle in zip(actual_grads, expected_grads):
        torch.testing.assert_close(grad, oracle)
    assert metrics["normalizer/loss_presence"] == 4.
    assert not torch.isclose(expected, torch.stack(references).mean())


def test_random_half_anchor_replays_loss_and_gradients_with_saved_torch_rng(monkeypatch):
    sample = fixture(3, 8)
    frames, clip, _, _ = sample
    clip["targets"]["visible"][:] = True
    clip["targets"]["box2d_valid"][:] = True
    loss_fn = criterion(delta_2d_weight=1., anchor_gt_probability=.5).train()
    for t, frame in enumerate(frames):
        raw = clip["targets"]["boxes3d_cam"][t]
        encoded, _ = loss_fn.box_coder.encode(clip["targets"]["boxes2d_xyxy_px"][t], raw,
                                             clip["inputs"]["intrinsics"][t])
        frame.update(head_executed=True, regression3d=(encoded+.27).detach().requires_grad_(),
                     quality3d_logits=torch.zeros(8, 1, requires_grad=True), boxes3d=raw.clone())
    selected = []
    select = loss_fn._select_anchors
    def record(*args):
        anchors, mask = select(*args)
        selected.append(mask.clone())
        return anchors, mask
    monkeypatch.setattr(loss_fn, "_select_anchors", record)
    previous_rng = capture_rng_state()
    try:
        torch.manual_seed(802)
        checkpoint_rng = capture_rng_state()
        args = packed([sample])
        first, first_metrics = loss_fn(*args)
        first_masks = torch.stack(selected); selected.clear()
        params = [f["regression3d"] for f in frames]
        first_grads = torch.autograd.grad(first, params)
        after_first = torch.get_rng_state()
        assert first_masks.any() and (~first_masks).any()
        torch.rand(113)  # setup/other execution after restart must not leak in.
        restore_rng_state(checkpoint_rng)
        resumed, resumed_metrics = loss_fn(*args)
        resumed_grads = torch.autograd.grad(resumed, params)
        assert torch.equal(torch.stack(selected), first_masks)
        assert torch.equal(torch.get_rng_state(), after_first)
        torch.testing.assert_close(resumed, first, atol=0, rtol=0)
        for got, expected in zip(resumed_grads, first_grads):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
        for key in ("anchor_teacher_count", "anchor_self_count", "anchor_teacher_fraction"):
            torch.testing.assert_close(resumed_metrics[key], first_metrics[key], atol=0, rtol=0)
    finally:
        restore_rng_state(previous_rng)
