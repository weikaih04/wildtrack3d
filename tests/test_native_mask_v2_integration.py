"""Native SAM recurrence, shared 3D losses, and original-frame data conversion."""
from copy import deepcopy
from types import MethodType

import numpy as np
import pytest
import torch
from torch import nn

from wilddet3d.tracking.native_mask_tracker import NativeMask3DTracker
from wilddet3d.training.native_mask_build import NativeMaskTaskRouter, configure_native_mask_phase
from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
from wilddet3d.loss.video_3d_loss import Video3DLoss
from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset, _OriginalFrameReader
from wilddet3d.data.clip_contract import centerpad_preprocessing
from wilddet3d.data.sav_patch_video import SavPatchVideo
from test_sav_patch_contract import write_cache
from test_video_dataset import make_dataset
from test_video_3d_loss import fixture_clip, pack


def native_model(monkeypatch):
    """Keep the actual native decoders, memory encoder, attention, and readout.

    Replace only ViT feature extraction; use the official 256-channel components
    at a 4x4 feature grid and exercise their native causal track_step.
    """
    from contextlib import nullcontext
    import sam3.model.decoder as decoder
    import training.model.sam3_multiplex_train as builders
    from training.model.mask_memory_v2 import V2HeadMaskMemoryTrain
    monkeypatch.setattr(decoder, 'sdpa_kernel', lambda *_: nullcontext())
    monkeypatch.setattr(builders, '_build_multiplex_tri_backbone', lambda **kw: nn.Identity())
    monkeypatch.setattr(builders, 'TriHeadVisionOnly', lambda **kw: nn.Identity())
    torch.manual_seed(410)
    native = V2HeadMaskMemoryTrain(image_size=56, num_maskmem=3, reference_policy='previous_mask',
        use_rope_real=True, freeze_image_encoder=True, rand_init_cond_frames_for_train=False,
        num_frames_to_correct_for_train=1, num_frames_to_correct_for_eval=1)
    def prepare(self, image, ids, *, need_interactive_out, need_propagation_out):
        value = image.tensors.mean()
        sizes = [(16, 16), (8, 8), (4, 4)]
        channels = [32, 64, 256]
        feats = [torch.linspace(-1, 1, h*w*c, device=value.device).reshape(h*w, 1, c)+value
                 for (h, w), c in zip(sizes, channels)]
        out = dict(vision_feats=feats, vision_pos_embeds=[torch.zeros_like(f) for f in feats],
                   feat_sizes=sizes, vision_masks=[None]*3)
        return image, dict(interactive=out, sam2_backbone_out=out)
    native._prepare_backbone_features_per_frame = MethodType(prepare, native)
    return native


def model_inputs(objects=2):
    images = torch.linspace(-1, 1, 3*3*56*56).reshape(3, 3, 56, 56)
    boxes = torch.tensor([[.1, .2, .55, .7]]).repeat(objects, 1)
    k = torch.tensor([[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]).repeat(3, 1, 1)
    return images, boxes, k


@pytest.mark.parametrize('objects', [1, 17])
@pytest.mark.parametrize('amp', [False, True])
def test_native_auxiliary_export_preserves_masks_memory_and_final_token(monkeypatch, objects, amp):
    # Deep supervision is an opt-in ablation; exporting tokens must not change native outputs.
    tracker = NativeMask3DTracker(native_model(monkeypatch), auxiliary_outputs=True).eval()
    baseline = deepcopy(tracker)
    baseline.auxiliary_outputs = False
    baseline.tracker.export_auxiliary_object_tokens = False
    images, boxes, k = model_inputs(objects)
    states = [m.new_state(objects, 'cpu', num_frames=3) for m in (tracker, baseline)]
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        for t in range(3):
            a, b = [m.step(images[t:t+1], state, initial_boxes=boxes if t == 0 else None,
                          intrinsics=k[t:t+1]) for m, state in zip((tracker, baseline), states)]
            assert len(a['aux_outputs']) == 1
            assert a['memory'].shape == ((objects+15)//16, 256, 4, 4)
            for name in ('mask_logits', 'memory', 'obj_ptr', 'queries', 'boxes', 'object_score_logits', 'boxes3d'):
                torch.testing.assert_close(a[name], b[name], atol=0, rtol=0)


def test_3d_head_update_preserves_native_2d_outputs_and_state(monkeypatch):
    model = NativeMask3DTracker(native_model(monkeypatch))
    router = configure_native_mask_phase(NativeMaskTaskRouter(model), 'head')
    images, boxes, k = model_inputs()
    before = deepcopy(model)
    out = model(images, boxes, intrinsics=k)
    optimizer = torch.optim.AdamW([p for p in router.parameters() if p.requires_grad], lr=1e-3)
    # Default V2 matches native SAM3.1 tracker training: final decoder output only.
    assert not model.auxiliary_outputs and not model.tracker.export_auxiliary_object_tokens
    assert len(model.bbox3d_head.reg_branches) == 1 and all('aux_outputs' not in frame for frame in out)
    loss = sum(frame['regression3d'].square().mean()+frame['quality3d_logits'].square().mean() for frame in out)
    loss.backward()
    assert all(p.grad is None for name, p in model.tracker.named_parameters() if '.depth_proj.' not in name)
    assert all(branch[-1].weight.grad is not None for branch in model.bbox3d_head.reg_branches)
    optimizer.step()
    after = model(images, boxes, intrinsics=k)
    original = before(images, boxes, intrinsics=k)
    for a, b in zip(after, original):
        for name in ('mask_logits', 'memory', 'obj_ptr', 'boxes', 'object_score_logits'):
            torch.testing.assert_close(a[name], b[name], atol=0, rtol=0)
    assert not torch.equal(after[-1]['regression3d'], original[-1]['regression3d'])


def test_temporal_box_loss_reaches_native_memory_and_preserves_mask_head(monkeypatch):
    model = NativeMask3DTracker(native_model(monkeypatch))
    configure_native_mask_phase(NativeMaskTaskRouter(model), 'temporal')
    images, boxes, k = model_inputs()
    result = model(images, boxes, intrinsics=k)
    result[-1]['boxes'].square().sum().backward()
    assert model.tracker.box_head.layers[-1].weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.tracker.maskmem_backbone.parameters())
    assert all(p.grad is None for p in model.tracker.backbone.parameters())
    assert result[-1]['mask_logits'].shape == (2, 1, 56, 56)


def test_stream_isolation_prompt_guards_and_missing_camera(monkeypatch):
    model = NativeMask3DTracker(native_model(monkeypatch)).eval()
    images, boxes, k = model_inputs()
    a, b = [model.new_state(2, 'cpu', [7, 42], num_frames=3) for _ in range(2)]
    first = model.step(images[:1], a, initial_boxes=boxes)
    assert not first['head_executed'] and 'boxes3d' not in first
    assert b.frame_idx == 0 and not b.outputs['cond_frame_outputs']
    with pytest.raises(ValueError, match='initial frame'):
        model.step(images[1:2], a, initial_boxes=boxes)
    second = model.step(images[:1], b, initial_boxes=boxes)
    torch.testing.assert_close(first['mask_logits'], second['mask_logits'], atol=0, rtol=0)
    with pytest.raises(ValueError, match='unique'):
        model.new_state(2, 'cpu', [7, 7], num_frames=3)


def test_head_only_missing_camera_does_not_decay_3d_parameters(monkeypatch):
    router = configure_native_mask_phase(NativeMaskTaskRouter(NativeMask3DTracker(native_model(monkeypatch))), 'head')
    images, boxes, _ = model_inputs()
    before = deepcopy(router.video_head.state_dict())
    output = router('video_3d', inputs=[dict(images=images, initial_boxes=boxes)])
    output['zero_anchor'].backward()
    torch.optim.AdamW([p for p in router.parameters() if p.requires_grad], lr=.1).step()
    for name, value in before.items():
        torch.testing.assert_close(router.video_head.state_dict()[name], value, atol=0, rtol=0)


def test_bounded_history_matches_untrimmed_native_stream(monkeypatch):
    model = NativeMask3DTracker(native_model(monkeypatch)).eval()
    baseline = deepcopy(model); baseline.bounded_history = False
    images, boxes, _ = model_inputs(1)
    states = [m.new_state(1, 'cpu', num_frames=24) for m in (model, baseline)]
    with torch.no_grad():
        for t in range(24):
            a, b = [m.step(images[t%3:t%3+1], state, initial_boxes=boxes if t == 0 else None)
                    for m, state in zip((model, baseline), states)]
            for key in ('mask_logits', 'memory', 'boxes', 'obj_ptr'):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    assert list(states[0].outputs['cond_frame_outputs']) == [0]
    assert len(states[0].outputs['non_cond_frame_outputs']) <= 16
    assert len(states[1].outputs['non_cond_frame_outputs']) == 23


def test_native_reader_restores_original_camera_before_wilddet_centerpad(tmp_path):
    reader = SavPatchVideo(write_cache(tmp_path/'cache.tar', source_hw=(848, 480), saved_hw=(688, 384)))
    original = _OriginalFrameReader(reader)
    k = original.observation(0)['intrinsics']
    affine = np.array(reader.rgb_spec['source_to_saved_affine'])
    spec = centerpad_preprocessing([848, 480])
    sx, sy = spec['scale_xy']
    left, _, top, _ = spec['padding']
    transform = np.array([[sx, 0, left], [0, sy, top], [0, 0, 1.]])
    expected = transform @ np.linalg.inv(affine) @ reader.arrays['intrinsics_saved'][0]
    np.testing.assert_allclose(k, expected, atol=1e-4, rtol=1e-6)
    assert np.all(original.observation(0)['depth_patch'] == -1)
    assert not np.array_equal(k, reader.observation(0)['intrinsics'])


def test_native_dataset_keeps_manual_masks_unknowns_and_3d_geometry(tmp_path):
    legacy = make_dataset(tmp_path)
    native = NativeMaskVideoDataset(legacy.records, tmp_path, tmp_path, clip_length=3,
        depth_dropout=False, decoder=legacy.decoder, random_start=False)
    sample = native[0]
    assert sample['meta']['schema_version'] == 'wildtrack_native_mask_clip_v2'
    assert sample['targets']['masks'].shape == (3, 2, 1008, 1008)
    assert sample['targets']['mask_valid'][1].tolist() == [False, True]
    assert sample['targets']['mask_source'][1].tolist() == [0, 1]
    assert sample['inputs']['preprocessing'] == centerpad_preprocessing([32, 32])
    assert not sample['inputs']['depth_coverage'].any()
    torch.testing.assert_close(sample['targets']['boxes3d_cam'], legacy[0]['targets']['boxes3d_cam'])


def test_v2_loss_reuses_every_existing_3d_term_and_gradient():
    a, b = fixture_clip(), fixture_clip()
    a[1]['targets']['rotation_valid'] = torch.ones(2, 1, dtype=torch.bool)  # emitted by the V2 loader
    current = NativeMaskVideoLoss(mask_weight=0, anchor_gt_probability=1)
    legacy = Video3DLoss(anchor_gt_probability=1)
    loss_a, metrics_a = current(*pack(a))
    loss_b, metrics_b = legacy(*pack(b))
    torch.testing.assert_close(loss_a, loss_b, atol=0, rtol=0)
    assert metrics_a.keys() == metrics_b.keys()
    loss_a.backward(); loss_b.backward()
    for left, right in zip(a[0], b[0]):
        for key in ('boxes2d', 'regression3d', 'quality3d_logits', 'object_score_logits'):
            assert (left[key].grad is None) == (right[key].grad is None)
            if left[key].grad is not None:
                torch.testing.assert_close(left[key].grad, right[key].grad, atol=0, rtol=0)


def test_native_sparse_mask_loss_matches_official_kernels_and_ignores_unknown_targets():
    frames, sample = fixture_clip(t=2)
    masks = torch.zeros(2, 1, 8, 8, dtype=torch.bool); masks[:, :, 1:5, 2:6] = True
    sample['targets'].update(masks=masks, mask_valid=torch.tensor([[True], [False]]),
                             rotation_valid=torch.ones(2, 1, dtype=torch.bool))
    for frame in frames:
        logits = torch.randn(1, 3, 8, 8, requires_grad=True)
        frame['native_output'] = dict(multistep_pred_multimasks_high_res=[logits],
            multistep_pred_ious=[torch.ones(1, 3, requires_grad=True)],
            multistep_object_score_logits=[torch.ones(1, 1, requires_grad=True)])
    criterion = NativeMaskVideoLoss(mask_weight=1, anchor_gt_probability=1)
    out, batch = pack((frames, sample))
    actual, _ = criterion(out, batch)
    base, _ = Video3DLoss(anchor_gt_probability=1)(out, batch)
    expected = criterion.native_mask_loss._forward(frames[0]['native_output'], masks[0], 1.)['core_loss']
    torch.testing.assert_close(actual, base+expected)
    actual.backward()
    assert frames[0]['native_output']['multistep_pred_multimasks_high_res'][0].grad.abs().sum() > 0
    assert frames[1]['native_output']['multistep_pred_multimasks_high_res'][0].grad is None


def training_sample(objects=2):
    images, boxes, cameras = model_inputs(objects)
    _, sample = fixture_clip(t=3, objects=objects)
    sample['inputs'].update(images=images, initial_boxes=boxes, intrinsics=cameras,
                            object_ids=list(range(objects)))
    sample['targets']['boxes2d_xyxy_px'] = boxes[None].repeat(3, 1, 1)*56
    masks = torch.zeros(3, objects, 56, 56, dtype=torch.bool)
    masks[:, :, 11:40, 5:31] = True
    sample['targets'].update(masks=masks, mask_valid=torch.ones(3, objects, dtype=torch.bool),
                             rotation_valid=torch.ones(3, objects, dtype=torch.bool))  # V2 loader always emits it
    return sample


def test_native_v2_config_selects_real_factory_loss_and_data(tmp_path, monkeypatch):
    import configs.training.video_3d as legacy
    from configs.training.video_3d import get_config
    from vis4d.config import instantiate_classes
    for key in list(__import__('os').environ):
        if key.startswith('WILDTRACK_'):
            monkeypatch.delenv(key)
    monkeypatch.setattr(legacy, 'source_digest', lambda: 'test-source')
    manifest, checkpoint = tmp_path/'manifest.jsonl', tmp_path/'joint.pt'
    manifest.write_text('{}\n'); checkpoint.write_text('not-loaded-by-config')
    monkeypatch.setenv('WILDTRACK_MANIFEST', str(manifest))
    monkeypatch.setenv('WILDTRACK_STUDENT', str(checkpoint))
    monkeypatch.setenv('WILDTRACK_CHECKPOINT_STEPS', '10')
    cfg = get_config()
    assert cfg.model.class_path.endswith('build_native_mask_router')
    assert cfg.data.train_dataloader.init_args.native_mask_v2
    assert cfg.data.train_dataloader.init_args.depth_dropout
    loss = instantiate_classes(cfg.loss)
    assert isinstance(loss.video_loss, NativeMaskVideoLoss) and loss.video_loss.mask_weight == 0
    assert cfg.pl_trainer.exp_name == cfg.experiment_name == 'wildtrack_native_mask_v2'
    assert cfg.pl_trainer.checkpoint_callback.init_args.dirpath == cfg.output_dir+'/checkpoints'
    monkeypatch.setenv('WILDTRACK_PHASE', 'temporal')
    assert instantiate_classes(get_config().loss).video_loss.mask_weight == 1
    monkeypatch.setenv('WILDTRACK_PHASE', 'head')
    monkeypatch.setenv('WILDTRACK_NATIVE_DEPTH_ROOT', str(tmp_path))
    depth_cfg = get_config()
    assert depth_cfg.data.train_dataloader.init_args.native_depth_root == str(tmp_path)
    assert instantiate_classes(depth_cfg.loss).video_loss.mask_weight == 1


def test_real_vis4d_trainer_updates_v2_head_with_native_masks_frozen(tmp_path, monkeypatch):
    from ml_collections import ConfigDict
    from vis4d.config import class_config
    from vis4d.engine.training_module import TrainingModule
    from vis4d.engine.trainer import PLTrainer
    from lightning.pytorch.loggers import CSVLogger
    from torch.utils.data import DataLoader
    from wilddet3d.training.callbacks import TrainingStateCallback
    from wilddet3d.training.connectors import TaskDataConnector
    from wilddet3d.training.mixed_loader import MixedTaskLoader
    from wilddet3d.training.task_loss import TaskLossAdapter
    router = configure_native_mask_phase(NativeMaskTaskRouter(NativeMask3DTracker(native_model(monkeypatch))), 'head')
    class Module(TrainingModule):
        def setup(self, stage):
            self.model = router
    loss = TaskLossAdapter(video_loss=NativeMaskVideoLoss(auxiliary_layers=0))
    module = Module(class_config(nn.Identity), [ConfigDict(dict(
        optimizer=class_config(torch.optim.AdamW, lr=1e-3), lr_schedulers=[], param_groups=[]))],
        loss, TaskDataConnector(), TaskDataConnector(), seed=410)
    before = deepcopy(router.video_head.state_dict())
    native_before = deepcopy(router.video_model.tracker.state_dict())
    loader = DataLoader([training_sample()]*2, batch_size=1,
                        collate_fn=lambda samples: dict(task='video_3d', clips=samples))
    mixed = MixedTaskLoader({'video_3d': loader}, {'video_3d': 2}, seed=410)
    trainer = PLTrainer(work_dir=str(tmp_path), exp_name='native-v2-smoke', version='test',
        accelerator='cpu', devices=1, precision='32-true', max_steps=2, max_epochs=1,
        limit_val_batches=0, num_sanity_val_steps=0, enable_progress_bar=False,
        callbacks=[TrainingStateCallback()],
        logger=CSVLogger(str(tmp_path), name='native-v2-smoke'), log_every_n_steps=1,
        use_distributed_sampler=False)
    trainer.fit(module, train_dataloaders=mixed)
    assert trainer.global_step == 2
    assert not torch.equal(before['reg_branches.0.4.weight'], router.video_head.state_dict()['reg_branches.0.4.weight'])
    for name, value in native_before.items():
        torch.testing.assert_close(router.video_model.tracker.state_dict()[name], value, atol=0, rtol=0)


def _native_ddp_worker(rank, path):
    from datetime import timedelta
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2,
                            init_method='file://'+path, timeout=timedelta(seconds=90))
    try:
        with pytest.MonkeyPatch.context() as patch:
            router = configure_native_mask_phase(NativeMaskTaskRouter(NativeMask3DTracker(native_model(patch))), 'temporal')
            wrapped = DistributedDataParallel(router, find_unused_parameters=True)
            criterion = NativeMaskVideoLoss(mask_weight=1, auxiliary_layers=0)
            sample = training_sample()
            if rank == 0:
                depth = torch.full((3, 1, 4, 4), 3., dtype=torch.float32)
                sample['inputs'].update(depth_patches=depth, depth_coverage=torch.ones_like(depth),
                    preprocessing=centerpad_preprocessing([56, 56], image_size=56, grid=4))
            if rank == 1:
                sample['targets']['mask_valid'].fill_(False)
                sample['inputs']['camera_valid'].fill_(False)
            optimizer = torch.optim.AdamW([p for p in router.parameters() if p.requires_grad], lr=1e-4)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                output = wrapped('video_3d', inputs=[sample['inputs']])
                total, _ = criterion(output, dict(task='video_3d', clips=[sample]))
                total.backward(); optimizer.step()
            checksum = router.video_head.reg_branches[-1][-1].weight.detach().sum()
            all_values = [torch.empty_like(checksum) for _ in range(2)]
            dist.all_gather(all_values, checksum)
            torch.testing.assert_close(all_values[0], all_values[1], rtol=0, atol=0)
            depth_weights = torch.cat([p.detach().flatten() for name, p in router.named_parameters()
                                       if 'depth_proj.' in name])
            synced = [torch.empty_like(depth_weights) for _ in range(2)]
            dist.all_gather(synced, depth_weights)
            torch.testing.assert_close(synced[0], synced[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_native_v2_real_ddp_with_missing_mask_and_camera_rank(tmp_path):
    torch.multiprocessing.spawn(_native_ddp_worker, args=(str(tmp_path/'native-gloo'),), nprocs=2, join=True)
