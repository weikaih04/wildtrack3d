"""Independent WildDet parity and RGB/mask/box/K/depth spatial checks."""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch
from PIL import Image
from pycocotools import mask as mask_utils

from wilddet3d.data.native_preprocessing import (centerpad_preprocessing, validate_centerpad_preprocessing,
    align_original_plane, padding_patch_coverage)
from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset, _OriginalFrameReader
from wilddet3d.data.clip_contract import original_mask
from wilddet3d.data.native_depth_cache import pool_original_depth, read_native_depth
from wilddet3d.data.patch_depth_cache import transform_intrinsics
from wilddet3d.data.clip_ops import prepare_clip_images, _mask_box
from tools.prepare_native_depth import build_cache
from test_video_dataset import make_dataset


def reader(hw):
    return _OriginalFrameReader(SimpleNamespace(contract={'source_hw': list(hw)},
        rgb_spec={'source_to_saved_affine': np.eye(3).tolist()}))


@pytest.mark.parametrize('hw,resized,padding', [
    ([960, 544], [1008, 571], [218, 219, 0, 0]),
    ([720, 1280], [567, 1008], [0, 0, 220, 221]),
    ([848, 480], [1008, 571], [218, 219, 0, 0]),
    ([32, 32], [1008, 1008], [0, 0, 0, 0]),
])
def test_geometry_has_independently_known_dimensions(hw, resized, padding):
    spec = centerpad_preprocessing(hw)
    assert spec['resized_hw'] == resized
    assert spec['padding'] == padding
    assert spec['mode'] == 'wilddet_centerpad'


@pytest.mark.parametrize('hw', [[960, 544], [720, 1280], [383, 271], [32, 32], [501, 2000]])
def test_rgb_matches_actual_wilddet_resize_normalize_centerpad(hw):
    # Use the unchanged detector transform classes, including its padding fill.
    from wilddet3d.data.transforms.resize import GenResizeParameters
    from wilddet3d.data.transforms.pad import CenterPadImages
    from vis4d.data.transforms.resize import ResizeImages
    from vis4d.data.transforms.normalize import NormalizeImages
    raw = np.random.default_rng(42).integers(0, 256, (*hw, 3), dtype=np.uint8)
    r = reader(hw)
    actual = prepare_clip_images([Image.fromarray(raw)], r)[0]
    _, shapes = GenResizeParameters((1008, 1008))([raw[None].astype(np.float32)])
    normalized = NormalizeImages()(ResizeImages()([raw[None].astype(np.float32)], shapes))
    padded, _, _, offsets = CenterPadImages(stride=1, shape=(1008, 1008), update_input_hw=True)(normalized, shapes)
    imagenet = torch.from_numpy(padded[0][0]).permute(2, 0, 1)
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    expected = (imagenet*std+mean-.5)/.5
    torch.testing.assert_close(actual, expected, rtol=0, atol=6e-7)
    assert list(shapes[0]) == r.contract['preprocessing']['resized_hw']
    assert offsets[0] == r.contract['preprocessing']['padding']


@pytest.mark.parametrize('hw', [[32, 64], [64, 32], [383, 271]])
def test_depth_matches_wilddet_nearest_resize_centerpad_without_scaling(hw):
    from wilddet3d.data.transforms.resize import GenResizeParameters
    from wilddet3d.data.transforms.pad import CenterPadDepthMaps, CenterPadImages
    from vis4d.data.transforms.resize import ResizeDepthMaps
    spec = centerpad_preprocessing(hw)
    dense = np.arange(np.prod(hw), dtype=np.float32).reshape(hw)/100+2
    pooled, coverage = pool_original_depth(dense, hw)
    raw = np.zeros((1, *hw, 3), np.float32)
    params, shapes = GenResizeParameters((1008, 1008))([raw])
    resized = ResizeDepthMaps(interpolation='nearest')([dense], shapes, [params[0]['scale_factor']])
    _, pads, _, _ = CenterPadImages(stride=1, shape=(1008, 1008))([np.zeros((1, *shapes[0], 3), np.float32)], shapes)
    aligned = CenterPadDepthMaps()(resized, pads)[0]
    np.testing.assert_array_equal(align_original_plane(torch.from_numpy(dense)[None, None], spec)[0, 0].numpy(), aligned)
    valid = aligned > 0
    # Compare FP32 adaptive pooling against an independent FP64 reduction;
    # summation order over 196 pixels introduces small FP32 rounding error.
    sums = aligned.reshape(72, 14, 72, 14).sum((1, 3), dtype=np.float64)
    counts = valid.reshape(72, 14, 72, 14).sum((1, 3))
    expected = np.full((72, 72), -1., np.float32)
    np.divide(sums, counts, out=expected, where=counts > 0)
    np.testing.assert_allclose(pooled, expected, rtol=4e-6, atol=1e-6)
    np.testing.assert_array_equal(coverage, counts.astype(np.float32)/196)
    np.testing.assert_array_equal(coverage, padding_patch_coverage(spec))


@pytest.mark.parametrize('hw', [[32, 64], [64, 32]])
def test_mask_box_depth_landmark_and_camera_rays_use_same_pixels(hw):
    r = reader(hw); spec = r.contract['preprocessing']
    mask = np.zeros(hw, np.uint8, order='F'); mask[8:24, 10:22] = 1
    encoded = mask_utils.encode(mask); encoded['counts'] = encoded['counts'].decode()
    transformed_mask = original_mask(encoded, hw)
    box, known, visible = _mask_box(encoded, r)
    ys, xs = transformed_mask.nonzero(as_tuple=True)
    np.testing.assert_array_equal(box, [xs.min(), ys.min(), xs.max()+1, ys.max()+1])
    assert known and visible
    dense = np.where(mask, 3., np.nan).astype(np.float32)
    depth, coverage = pool_original_depth(dense, hw)
    np.testing.assert_array_equal(coverage, transformed_mask.float().reshape(72, 14, 72, 14).mean((1, 3)).numpy())
    np.testing.assert_allclose(depth[coverage > 0], 3., rtol=0, atol=1e-6)
    k = np.array([[80., 0, hw[1]/2], [0, 90., hw[0]/2], [0, 0, 1]], np.float32)
    sx, sy = spec['scale_xy']; left, _, top, _ = spec['padding']
    affine = np.array([[sx, 0, left], [0, sy, top], [0, 0, 1]], np.float32)
    transformed_k = transform_intrinsics(k, spec)
    xyz = np.array([.2, -.1, 3.], np.float32)
    source_uv = k @ xyz; source_uv /= source_uv[2]
    target_uv = transformed_k @ xyz; target_uv /= target_uv[2]
    np.testing.assert_allclose(target_uv, affine @ source_uv, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(np.linalg.solve(transformed_k, target_uv), xyz/xyz[2], rtol=1e-6, atol=1e-7)


def test_partial_boundary_patch_does_not_average_padding_as_zero_depth():
    # 567 pixels of content, with a boundary cutting through a 14-pixel patch.
    hw = [720, 1280]
    pooled, coverage = pool_original_depth(np.full(hw, 7.25, np.float32), hw)
    assert ((coverage > 0) & (coverage < 1)).any()
    np.testing.assert_allclose(pooled[coverage > 0], 7.25, rtol=0, atol=1e-6)
    assert (pooled[coverage == 0] == -1).all()


@pytest.mark.parametrize('hw', [[32, 64], [64, 32]])
def test_non_square_dataset_boxes_masks_camera_depth_and_3d_targets(tmp_path, hw):
    # The fixture's legacy geometry must obey that reader's actual saved-frame
    # contract. It supplies labels/K only, not depth to the new native reader.
    saved_hw = (368, 720) if hw[1] > hw[0] else (720, 368)
    legacy = make_dataset(tmp_path, source_hw=tuple(hw), saved_hw=saved_hw)
    dense = np.full(hw, 6., np.float32); np.save(tmp_path/'depth.npy', dense)
    cache = build_cache(dict(video_id='v0', source_hw=hw, units='camera_z_meters',
        coordinate_space='original_display_pixels', frames=[dict(source_frame_index=0, depth_path='depth.npy')]),
        tmp_path, tmp_path/'native_depth')
    records = deepcopy(legacy.records)
    import hashlib
    records[0].update(native_depth=cache.name, native_depth_sha256=hashlib.sha256(cache.read_bytes()).hexdigest())
    dataset = NativeMaskVideoDataset(records, tmp_path, tmp_path, native_depth_root=cache.parent,
        clip_length=3, random_start=False, decoder=legacy.decoder)
    sample = dataset[0]; targets, inputs = sample['targets'], sample['inputs']
    assert inputs['preprocessing'] == centerpad_preprocessing(hw)
    np.testing.assert_array_equal(inputs['depth_coverage'][0, 0], padding_patch_coverage(inputs['preprocessing']))
    assert not inputs['depth_coverage'][1:].any()  # no future/closest-frame filling
    for n in range(2):
        ys, xs = targets['masks'][0, n].nonzero(as_tuple=True)
        torch.testing.assert_close(targets['boxes2d_xyxy_px'][0, n], torch.tensor([xs.min(), ys.min(), xs.max()+1, ys.max()+1]).float())
    torch.testing.assert_close(inputs['initial_boxes']*1008, targets['boxes2d_xyxy_px'][0])
    torch.testing.assert_close(targets['boxes3d_cam'], legacy[0]['targets']['boxes3d_cam'])


@pytest.mark.parametrize('damage', ['square', 'format', 'padding_depth'])
def test_old_or_misaligned_depth_cache_fails_closed(tmp_path, damage):
    hw = [32, 64]; np.save(tmp_path/'d.npy', np.ones(hw, np.float32))
    path = build_cache(dict(video_id='v', source_hw=hw, units='camera_z_meters',
        coordinate_space='original_display_pixels', frames=[dict(source_frame_index=0, depth_path='d.npy')]),
        tmp_path, tmp_path/'out')
    with np.load(path, allow_pickle=False) as z: values = {k: z[k] for k in z.files}
    meta = json.loads(values['meta_json'].item())
    if damage == 'square': meta['preprocessing'].update(mode='native_square', resized_hw=[1008, 1008], padding=[0, 0, 0, 0])
    elif damage == 'format': meta['format'] = 'wildtrack_native_square_depth_v1'
    else: values['depth_patch'][0, 0, 0] = 2; values['depth_coverage'][0, 0, 0] = 1
    values['meta_json'] = np.array(json.dumps(meta)); np.savez(path, **values)
    with pytest.raises(ValueError, match='fingerprint|coverage'):
        read_native_depth(path, video_id='v', preprocessing=centerpad_preprocessing(hw), frames=[0])


def test_square_rgb_fingerprint_is_not_accepted_as_centerpad():
    old = centerpad_preprocessing([32, 32]); old['mode'] = 'native_square'
    with pytest.raises(ValueError, match='center-pad fingerprint'):
        validate_centerpad_preprocessing(old)
