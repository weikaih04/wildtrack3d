"""V1 depth components retained in native V2, with causal and data checks."""
from copy import deepcopy
import json
import hashlib

import numpy as np
import pytest
import torch

from test_native_mask_v2_integration import native_model, model_inputs, training_sample
from test_video_dataset import make_dataset
from tools.prepare_native_depth import build_cache
from wilddet3d.data.native_depth_cache import read_native_depth
from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset
from wilddet3d.data.clip_contract import centerpad_preprocessing
from wilddet3d.data.patch_depth_cache import preprocessing_spec
from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
from wilddet3d.tracking.fusion_monitor import FusionMonitor
from wilddet3d.tracking.native_mask_tracker import NativeMask3DTracker
from wilddet3d.training.native_mask_build import NativeMaskTaskRouter, configure_native_mask_phase


def pair(monkeypatch):
    native = native_model(monkeypatch)
    plain = NativeMask3DTracker(deepcopy(native), optional_depth=False).eval()
    depth = NativeMask3DTracker(deepcopy(native), optional_depth=True).eval()
    depth.bbox3d_head.load_state_dict(plain.bbox3d_head.state_dict())
    return plain, depth


def observation(objects=1):
    images, boxes, cameras = model_inputs(objects)
    d = torch.linspace(.5, 8., 16).reshape(1, 1, 4, 4)
    return images, boxes, cameras, d, torch.ones_like(d), centerpad_preprocessing([56, 56], image_size=56, grid=4)


@pytest.mark.parametrize('objects', [1, 17])
@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('missing', [False, True])
def test_zero_init_and_missing_depth_match_native_rgb(monkeypatch, objects, amp, missing):
    plain, depth = pair(monkeypatch)
    images, boxes, k, d, coverage, spec = observation(objects)
    if missing:
        # A trained adapter must also be an identity when the observation is absent.
        with torch.no_grad():
            depth.depth_fusion.depth_proj.weight.normal_(0, .05)
            for layer in depth.tracker.transformer.encoder.layers:
                layer.cross_attn_k_proj.depth_proj.weight.normal_(0, .05)
                layer.cross_attn_v_proj.depth_proj.weight.normal_(0, .05)
        d.fill_(-1); coverage.zero_()
    states = [m.new_state(objects, 'cpu', num_frames=3) for m in (plain, depth)]
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        for t in range(3):
            a = plain.step(images[t:t+1], states[0], initial_boxes=boxes if t == 0 else None, intrinsics=k[t:t+1])
            b = depth.step(images[t:t+1], states[1], initial_boxes=boxes if t == 0 else None, intrinsics=k[t:t+1],
                           depth_patch=d, depth_coverage=coverage, preprocessing=spec)
            for key in ('boxes', 'mask_logits', 'memory', 'obj_ptr', 'queries', 'boxes3d'):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            assert b['memory'].shape[1] == 256
            assert b['native_output']['depth_patch'].shape == (1, 1, 4, 4)
            assert b['native_output']['depth_patch'].dtype == torch.float32


def test_history_depth_shared_across_buckets_pointer_depth_zero_and_causal(monkeypatch):
    plain, depth = pair(monkeypatch)
    images, boxes, _, d, c, spec = observation(17)
    seen = []
    for layer in depth.tracker.transformer.encoder.layers:
        with torch.no_grad():
            layer.cross_attn_v_proj.depth_proj.weight.normal_(0, .08)
        layer.cross_attn_v_proj.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
    states = [m.new_state(17, 'cpu', num_frames=3) for m in (plain, depth)]
    with torch.no_grad():
        a0 = plain.step(images[:1], states[0], initial_boxes=boxes)
        b0 = depth.step(images[:1], states[1], initial_boxes=boxes, depth_patch=d, depth_coverage=c, preprocessing=spec)
        torch.testing.assert_close(a0['memory'], b0['memory'], atol=0, rtol=0)
        # Only historical depth differs; current-frame observation is missing.
        a = plain.step(images[1:2], states[0])
        b = depth.step(images[1:2], states[1])
    assert not torch.allclose(a['mask_logits'], b['mask_logits'], atol=1e-6, rtol=1e-6)
    assert seen and seen[-1].shape == (2, 32, 257)
    expected = torch.log1p(d).flatten()
    torch.testing.assert_close(seen[-1][:, :16, -1], expected.expand(2, -1))
    assert not seen[-1][:, 16:, -1].any()
    saved = states[1].outputs['cond_frame_outputs'][0]['depth_patch']
    torch.testing.assert_close(saved, d, atol=0, rtol=0)
    d.zero_()
    assert saved.min() > 0  # Persistent observations do not alias caller input.


def test_depth_adapters_train_through_frozen_native_path_and_monitor(monkeypatch):
    router = configure_native_mask_phase(NativeMaskTaskRouter(NativeMask3DTracker(native_model(monkeypatch))), 'head')
    sample = training_sample()
    _, _, _, d, c, spec = observation(2)
    sample['inputs'].update(depth_patches=d.repeat(3, 1, 1, 1), depth_coverage=c.repeat(3, 1, 1, 1), preprocessing=spec)
    monitor = FusionMonitor(router, every=1)
    output = router('video_3d', inputs=[sample['inputs']])
    loss, _ = NativeMaskVideoLoss(mask_weight=1, auxiliary_layers=0)(output, dict(task='video_3d', clips=[sample]))
    loss.backward()
    assert router.video_model.depth_fusion.depth_proj.weight.grad.abs().sum() > 0
    layers = list(router.video_model.tracker.transformer.encoder.layers)
    assert any(layer.cross_attn_v_proj.depth_proj.weight.grad.abs().sum() > 0 for layer in layers)
    assert all(p.grad is None for name, p in router.video_model.tracker.named_parameters() if '.depth_proj.' not in name)
    metrics = monitor.collect()
    assert any(k.endswith('/grad_rms') and v > 0 for k, v in metrics.items())
    assert any(k.endswith('/nonzero_depth_input_fraction') and v > 0 for k, v in metrics.items())
    monitor.close()


def test_depth_fingerprint_rejected_without_advancing_state(monkeypatch):
    model = NativeMask3DTracker(native_model(monkeypatch)).eval()
    images, boxes, _, d, c, _ = observation()
    state = model.new_state(1, 'cpu', num_frames=3)
    old = preprocessing_spec([56, 56], image_size=56, grid=4)
    with pytest.raises(ValueError, match='center-pad fingerprint'):
        model.step(images[:1], state, initial_boxes=boxes, depth_patch=d, depth_coverage=c, preprocessing=old)
    assert state.frame_idx == 0 and not state.outputs['cond_frame_outputs']
    with pytest.raises(ValueError, match='fingerprint'):
        model.step(images[:1], state, initial_boxes=boxes, depth_patch=d, depth_coverage=c)


def test_padding_depth_rejected_without_advancing_native_memory(monkeypatch):
    model = NativeMask3DTracker(native_model(monkeypatch)).eval()
    images, boxes, _, d, c, _ = observation()
    state = model.new_state(1, 'cpu', num_frames=3)
    spec = centerpad_preprocessing([56, 28], image_size=56, grid=4)
    with pytest.raises(ValueError, match='includes RGB padding'):
        model.step(images[:1], state, initial_boxes=boxes, depth_patch=d, depth_coverage=c, preprocessing=spec)
    assert state.frame_idx == 0 and not state.outputs['cond_frame_outputs']


def cache(tmp_path, source_hw=(32, 32)):
    for i, value in enumerate((2., 4.)):
        depth = np.full(source_hw, value, np.float32); depth[:, :8] = np.nan
        np.save(tmp_path/f'{i}.npy', depth)
    record = dict(video_id='v', source_hw=list(source_hw), units='camera_z_meters',
                  coordinate_space='original_display_pixels', frames=[dict(source_frame_index=i*4, depth_path=f'{i}.npy') for i in range(2)])
    return build_cache(record, tmp_path, tmp_path/'pooled')


def test_dense_cache_metric_pooling_exact_join_and_missing_frames(tmp_path):
    path = cache(tmp_path)
    depth, coverage = read_native_depth(path, video_id='v', preprocessing=centerpad_preprocessing([32, 32]), frames=[0, 2, 4])
    assert not coverage[1].any() and (depth[1] == -1).all()
    assert not coverage[:, :, :, :18].any()
    torch.testing.assert_close(depth[0, 0, :, 18:], torch.full((72, 54), 2.))
    torch.testing.assert_close(depth[2, 0, :, 18:], torch.full((72, 54), 4.))
    with pytest.raises(ValueError, match='fingerprint'):
        read_native_depth(path, video_id='other', preprocessing=centerpad_preprocessing([32, 32]), frames=[0])
    with pytest.raises(ValueError, match='fingerprint'):
        read_native_depth(path, video_id='v', preprocessing=centerpad_preprocessing([64, 32]), frames=[0])


def test_native_dataset_loads_optional_depth_separate_from_geometry_cache(tmp_path):
    legacy = make_dataset(tmp_path)
    path = cache(tmp_path)
    records = deepcopy(legacy.records)
    # Cache identity is an explicit contract, not a inferred filename match.
    with np.load(path, allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    meta = json.loads(values['meta_json'].item()); meta['video_id'] = records[0]['video_id']
    values['meta_json'] = np.array(json.dumps(meta))
    np.savez(path, **values)
    records[0]['native_depth'] = path.name
    records[0]['native_depth_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = NativeMaskVideoDataset(records, tmp_path, tmp_path, native_depth_root=path.parent,
        clip_length=3, random_start=False, depth_dropout=False, decoder=legacy.decoder)
    sample = data[0]
    assert sample['meta']['depth_input_policy'] == 'optional_original_frame_centerpad_cache'
    assert sample['inputs']['depth_coverage'][0].any()
    assert sample['inputs']['source_frame_indices'].tolist() == [0, 4, 12]
    assert sample['inputs']['depth_coverage'][1].any()
    assert not sample['inputs']['depth_coverage'][2].any()
    torch.testing.assert_close(sample['targets']['boxes3d_cam'], legacy[0]['targets']['boxes3d_cam'])
    assert isinstance(data, NativeMaskVideoDataset)
