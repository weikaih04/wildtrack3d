"""Exercise alternating task gradients through the common 3D code with independent branch parameters.

The image backbone is omitted deliberately. ImageOwner takes real query/ray
features through Det3DHead, and its adapter uses the active image criterion's
3D regression implementation. Video uses the real SAM tracker and Video3DLoss.
This is a branch/optimizer contract test, not full WildDet image parity.
"""
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta

import pytest
import torch
from torch import nn

from test_box_aligned_v3 import make_aligned
from test_optional_depth_pipeline import model_and_inputs
from test_video_router import clip
from wilddet3d.loss.video_3d_loss import Video3DLoss
from wilddet3d.loss.wilddet3d_loss import WildDet3DLoss, WildDet3DLossConfig
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker
from wilddet3d.training.build import coder_spec
from wilddet3d.training.task_loss import TaskLossAdapter, assert_unique_optimizer_parameters
from wilddet3d.training.task_router import WildTrackTaskRouter, configure_training_phase


class ImageOwner(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.bbox3d_head = head

    def forward(self, queries, intrinsics, boxes2d):
        rays = self.bbox3d_head.get_camera_embeddings(intrinsics, (56, 56), 14)
        reg, quality = self.bbox3d_head.single_forward(0, queries, rays, None)
        return {"regression3d": reg, "quality": quality, "boxes2d": boxes2d,
                "intrinsics": intrinsics}


class ImageRegressionAdapter(nn.Module):
    """Use the active image loss with its unchanged GT-anchor convention."""
    def __init__(self, coder):
        super().__init__()
        self.legacy = WildDet3DLoss(WildDet3DLossConfig(use_o2m=False), box_coder=coder)

    def forward(self, output, batch):
        count = output["regression3d"].shape[1]
        indices = (torch.zeros(count, dtype=torch.long), torch.arange(count), torch.arange(count))
        with torch.autocast("cpu", enabled=False):
            losses = self.legacy._loss_boxes_3d(
                pred_boxes_2d=output["boxes2d"].float(),
                pred_boxes_3d=output["regression3d"].float(), indices=indices,
                targets=batch, intrinsics=output["intrinsics"].float(),
                num_boxes=torch.tensor(float(count)), image_size=(56, 56))
        total = sum(losses.values())
        return total, {name: value.detach() for name, value in losses.items()}


def fixture():
    original, images, boxes, _ = model_and_inputs(True)
    image_owner = ImageOwner(original.bbox3d_head)
    student, _ = make_aligned()
    student.backbone = original.tracker.backbone
    video = OptionalDepthBoxTracker(
        student,
        coder_spec=coder_spec(image_owner.bbox3d_head.box_coder),
        detach_box_anchor=True, depth_dropout=0)
    router = configure_training_phase(WildTrackTaskRouter(video, image_owner), "head").train()
    inputs = clip(images[:2], boxes[:2])
    objects, frames = 2, 2
    raw = torch.tensor([0., 0., 6., 2., 4., 3., 1., 0., 0., 0.]).repeat(frames, objects, 1)
    raw[:, 1, 0] = .3
    targets = dict(
        boxes2d_xyxy_px=boxes[:objects].unsqueeze(0).repeat(frames, 1, 1)*56,
        box2d_valid=torch.ones(frames, objects, dtype=torch.bool),
        visibility_known=torch.ones(frames, objects, dtype=torch.bool),
        visible=torch.ones(frames, objects, dtype=torch.bool), boxes3d_cam=raw,
        valid3d_components=torch.ones(frames, objects, 4, dtype=torch.bool),
        has_measurement=torch.ones(frames, objects, dtype=torch.bool),
        segment_id=torch.zeros(frames, objects, dtype=torch.long))
    video_batch = {"task": "video_3d", "clips": [{"inputs": inputs, "targets": targets, "meta": {}}]}
    image_inputs = {"queries": torch.randn(1, objects, 256),
                    "intrinsics": inputs["intrinsics"][:1].clone(), "boxes2d": boxes[:objects].unsqueeze(0)}
    image_batch = {"task": "image_detection", "image_batch": {
        "boxes_xyxy": boxes[:objects], "boxes_3d": raw[0]}}
    criterion = TaskLossAdapter(
        video_loss=Video3DLoss(coder_spec=coder_spec(video.box_coder), auxiliary_layers=1),
        image_loss=ImageRegressionAdapter(image_owner.bbox3d_head.box_coder))
    return router, criterion, inputs, video_batch, image_inputs, image_batch


@pytest.mark.parametrize('amp', [False, True])
def test_alternating_tasks_keep_independent_head_weights_and_gradients(amp):
    router, criterion, vin, vb, iin, ib = fixture()
    image = router.image_model.bbox3d_head
    video = router.video_model.bbox3d_head
    assert type(image) is type(video)
    assert not ({id(p) for p in image.parameters()} & {id(p) for p in video.parameters()})
    optimizer = torch.optim.AdamW([p for p in router.parameters() if p.requires_grad], lr=1e-4, weight_decay=.1)
    assert_unique_optimizer_parameters(optimizer)
    for task in ('image_detection', 'video_3d', 'image_detection', 'video_3d'):
        optimizer.zero_grad(set_to_none=True)
        active, inactive = (image, video) if task == 'image_detection' else (video, image)
        before = {n: p.detach().clone() for n, p in inactive.named_parameters()}
        context = torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext()
        with context:
            output = router(task, image_inputs=iin) if task == 'image_detection' else router(task, inputs=[vin])
            total, metrics = criterion(output, ib if task == 'image_detection' else vb)
        total.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in active.reg_branches.parameters())
        assert all(p.grad is None for p in inactive.parameters())
        if task == 'video_3d':
            for branches in (video.reg_branches, video.conf_branches, video.project_rays, video.prompt_camera):
                for branch in branches:
                    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())
            assert 'd0.total_loss' in metrics
        optimizer.step()
        for n, p in inactive.named_parameters():
            torch.testing.assert_close(p, before[n], rtol=0, atol=0)


def test_shared_parameter_alias_is_rejected():
    router, *_ = fixture()
    router.video_model.bbox3d_head = router.image_model.bbox3d_head
    with pytest.raises(ValueError, match='independent'):
        WildTrackTaskRouter(router.video_model, router.image_model)


def test_global_missing_video_quality_does_not_decay_existing_quality_momentum():
    router, criterion, inputs, batch, _, _ = fixture()
    optimizer = torch.optim.AdamW([p for p in router.parameters() if p.requires_grad],
                                  lr=1e-4, weight_decay=.1)
    total, _ = criterion(router("video_3d", inputs=[inputs]), batch)
    total.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before = deepcopy(router.video_model.bbox3d_head.conf_branches.state_dict())
    # Targets lose only depth and center, retaining valid dimension/rotation.
    batch["clips"][0]["targets"]["valid3d_components"][..., :2] = False
    total, metrics = criterion(router("video_3d", inputs=[inputs]), batch)
    assert metrics["contributing_clips/loss_3d_quality"] == 0
    total.backward()
    assert all(p.grad is None for p in router.video_model.bbox3d_head.conf_branches.parameters())
    assert router.video_head.reg_branches[-1][-1].weight.grad.abs().sum() > 0
    optimizer.step()
    for name, value in router.video_model.bbox3d_head.conf_branches.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_2d_only_video_leaves_all_3d_adapters_unchanged_with_adamw_momentum():
    """An empty-rank anchor must not manufacture a gradient for a 3D-only branch."""
    router, criterion, inputs, batch, _, _ = fixture()
    optimizer = torch.optim.AdamW([p for p in router.parameters() if p.requires_grad],
                                  lr=1e-4, weight_decay=.1)
    # Seed nonzero Adam moments on all normally supervised 3D branches first.
    total, _ = criterion(router("video_3d", inputs=[inputs]), batch)
    total.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    names = ("video_model.bbox3d_head.", "image_model.bbox3d_head.")
    inactive = {name: p for name, p in router.named_parameters() if name.startswith(names)}
    before = {name: p.detach().clone() for name, p in inactive.items()}
    batch["clips"][0]["targets"]["valid3d_components"].fill_(False)
    total, metrics = criterion(router("video_3d", inputs=[inputs]), batch)
    assert metrics["object_frames/loss_bbox"] > 0
    for name in ("loss_delta_2d", "loss_depth", "loss_dim", "loss_rot", "loss_3d_quality"):
        assert metrics["contributing_clips/" + name] == 0
    total.backward()
    fusion = router.video_model.depth_fusion.depth_proj.weight
    assert fusion.grad is not None and fusion.grad.abs().sum() > 0
    optimizer.step()
    unexpected = {
        name: {"grad_nonzero": int(torch.count_nonzero(p.grad)) if p.grad is not None else None,
               "max_weight_change": float((p.detach() - before[name]).abs().max())}
        for name, p in inactive.items()
        if p.grad is not None or not torch.equal(p.detach(), before[name])}
    assert not unexpected, f"2D-only supervision changed inactive 3D branches: {unexpected}"


def _ddp_worker(rank, store_path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method="file://" + store_path, timeout=timedelta(seconds=45))
    try:
        router, criterion, inputs, batch, image_inputs, image_batch = fixture()
        if rank == 1:
            # The other rank executes the 3D head, while this rank has only 2D.
            inputs["camera_valid"].fill_(False)
            inputs["intrinsics"].fill_(float("nan"))
        wrapped = DistributedDataParallel(router, find_unused_parameters=True)
        optimizer = torch.optim.AdamW([p for p in router.parameters() if p.requires_grad],
                                      lr=1e-4, weight_decay=.1)
        for task in ("image_detection", "video_3d", "video_no_quality", "image_detection", "video_3d"):
            optimizer.zero_grad(set_to_none=True)
            if task == "image_detection":
                output = wrapped(task, image_inputs=image_inputs)
                total, _ = criterion(output, image_batch)
            else:
                batch["clips"][0]["targets"]["valid3d_components"][..., :2] = task != "video_no_quality"
                output = wrapped("video_3d", inputs=[inputs])
                total, _ = criterion(output, batch)
            total.backward()
            active = router.image_model.bbox3d_head if task == "image_detection" else router.video_head
            reg_grad = active.reg_branches[0][-1].weight.grad
            assert reg_grad is not None and torch.isfinite(reg_grad).all() and reg_grad.abs().sum() > 0
            quality = list(router.video_model.bbox3d_head.conf_branches.parameters())
            if task in ("image_detection", "video_no_quality"):
                assert all(p.grad is None for p in quality)
            else:
                assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in quality)
            optimizer.step()
        checksum = router.video_head.reg_branches[-1][-1].weight.detach().sum()
        both = [torch.empty_like(checksum) for _ in range(2)]
        dist.all_gather(both, checksum)
        torch.testing.assert_close(both[0], both[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_available(), reason="distributed support unavailable")
def test_real_ddp_alternates_tasks_with_missing_camera_rank_and_quality(tmp_path):
    """Actual reducer graph traversal; leaf-gradient averaging alone cannot test it."""
    torch.multiprocessing.spawn(_ddp_worker, args=(str(tmp_path / "gloo_store"),), nprocs=2, join=True)
