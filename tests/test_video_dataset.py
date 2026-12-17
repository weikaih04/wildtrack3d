import hashlib
import json

import numpy as np
from PIL import Image
import pytest
import torch
from pycocotools import mask as mask_utils

from wilddet3d.data.clip_ops import DecodedFrames, decode_video_frames, depth_dropout_mask
from wilddet3d.data.legacy.sav_video import SavVideoDataset
from test_sav_patch_contract import write_cache


def encode_mask(region=None, source_hw=(32, 32)):
    mask = np.zeros(source_hw, dtype=np.uint8, order='F')
    if region:
        x0, y0, x1, y1 = region
        mask[y0:y1, x0:x1] = 1
    encoded = mask_utils.encode(mask)
    encoded['counts'] = encoded['counts'].decode()
    return encoded


def fake_decoder(path, indices, *, source_hw):
    # Distinguishes video identity and nonconsecutive source indices in RGB.
    offset = 80 if path.stem == 'v1' else 0
    images = [Image.fromarray(np.full((*source_hw, 3), offset+frame, np.uint8)) for frame in indices]
    return DecodedFrames(images, np.asarray(indices, np.int64), np.asarray(indices, np.float64)/24,
                         {'decoder': 'fixture-with-known-presentation-indices'})


def make_dataset(tmp_path, *, video_id='v0', depth_dropout=False, frames=(0, 4, 12),
                 with_annotation_k=True, hashes=False, source_hw=(32, 32), saved_hw=(512, 512)):
    rgb = tmp_path/f'{video_id}.mp4'
    rgb.touch()
    a, b, empty = (encode_mask(region, source_hw) for region in ((2, 4, 10, 20), (18, 8, 29, 25), None))
    manual = {'video_id': video_id, 'video_height': source_hw[0], 'video_width': source_hw[1], 'video_frame_count': 17,
              'masklet_id': [7, 42, 99], 'source_frame_indices': [0, 4, 12, 16],
              'masklet': [[a, b, empty], [None, empty, a], [a, b, a], [a, b, a]],
              'masklet_first_appeared_frame': [0, 0, 1]}
    manual_path = tmp_path/f'{video_id}.json'
    manual_path.write_text(json.dumps(manual))
    rows = []
    for frame in (0, 4, 12, 16):
        row = {'video_id': video_id, 'frame': frame, 'masklet_id': 7, 'segment_id': 0 if frame < 12 else 1,
               'segment_start_frame': 0 if frame < 12 else 12, 'segment_end_frame': 4 if frame < 12 else 16,
               'smoother': {'has_measurement': frame != 4},
               'box_2d_xyxy': [0, 0, 512, 512],  # Must never replace the manual visible target.
               'box_3d': {'center_xyz': [.3, -.2, 5.], 'dims_wlh': [2., 4., 6.],
                          'quat_wxyz': [np.sqrt(.5), np.sqrt(.5), 0, 0], 'units': 'meters',
                          'coordinate_system': 'opencv_camera_x_right_y_down_z_forward'}}
        if with_annotation_k:
            row.update(intrinsics=[[400., 0, saved_hw[1]/2], [0, 410., saved_hw[0]/2], [0, 0, 1]],
                       intrinsics_coordinate_space='saved_frame_pixels')
        rows.append(row)
    container = write_cache(tmp_path/f'{video_id}.tar', rows=rows, indices=(0, 12), video_id=video_id,
                            source_hw=source_hw, saved_hw=saved_hw)
    record = {'video_id': video_id, 'rgb': rgb.name, 'manual': manual_path.name,
              'container': container.name, 'frame_indices': list(frames)}
    if hashes:
        record['hashes'] = {key: hashlib.sha256((tmp_path/record[key]).read_bytes()).hexdigest()
                            for key in ('rgb', 'manual', 'container')}
    return SavVideoDataset([record], tmp_path, tmp_path, clip_length=len(frames),
                           depth_dropout=depth_dropout, decoder=fake_decoder, random_start=False)


def test_exact_frame_join_manual_visible_unknown_absent_and_2d_only(tmp_path):
    sample = make_dataset(tmp_path)[0]
    inputs, targets = sample['inputs'], sample['targets']
    assert inputs['object_ids'] == [7, 42]  # ID99 appears later; no GT admission.
    assert inputs['source_frame_indices'].tolist() == [0, 4, 12]
    torch.testing.assert_close(inputs['timestamps_s'], torch.tensor([0., 1/6, .5], dtype=torch.float64))
    assert inputs['images'].shape == (3, 3, 1008, 1008)
    torch.testing.assert_close(inputs['images'][:, 0, 0, 0], torch.tensor([0., 4., 12.])/127.5-1)
    assert torch.all(inputs['depth_patches'][1] == -1) and torch.all(inputs['depth_coverage'][1] == 0)
    assert inputs['camera_valid'].tolist() == [True, True, True]  # JSON K, no invented depth.
    assert targets['visibility_known'][1].tolist() == [False, True]
    assert targets['visible'][1].tolist() == [False, False]
    assert not targets['valid3d_components'][:, 1].any()  # Keep manual 2D-only ID42.
    assert targets['valid3d_components'][:, 0].all()
    assert targets['has_measurement'][:, 0].tolist() == [True, False, True]
    assert targets['segment_id'][:, 0].tolist() == [0, 0, 1]
    torch.testing.assert_close(targets['boxes3d_cam'][0, 0, 3:6], torch.tensor([2., 4., 6.]))
    # Independently compute nearest floor sampling for a source box; saved512 is
    # exactly 16x source32, so input edges are ceil(source_edge * 31.5).
    torch.testing.assert_close(targets['boxes2d_xyxy_px'][0, 0], torch.tensor([63., 126., 315., 630.]))
    torch.testing.assert_close(inputs['initial_boxes'][0]*1008, targets['boxes2d_xyxy_px'][0, 0])


def test_missing_camera_disables_only_3d_not_2d(tmp_path):
    sample = make_dataset(tmp_path, with_annotation_k=False)[0]
    assert sample['inputs']['camera_valid'].tolist() == [True, False, True]
    assert not sample['targets']['valid3d_components'][1].any()
    assert sample['targets']['visibility_known'][1, 1]
    assert sample['targets']['boxes2d_xyxy_px'][2].any()


def test_occurrence_rng_is_reproducible_and_dropout_never_changes_targets(tmp_path):
    dataset = make_dataset(tmp_path, depth_dropout=True)
    modes = set()
    baseline = make_dataset(tmp_path, depth_dropout=False)
    expected = baseline[0]['targets']
    for occurrence in range(24):
        sample = dataset[(0, 3, occurrence)]
        modes.add(sample['meta']['depth_dropout_mode'])
        dropped = torch.tensor(sample['meta']['depth_dropped'])
        assert (sample['inputs']['depth_patches'][dropped] == -1).all()
        assert (sample['inputs']['depth_coverage'][dropped] == 0).all()
        for key, value in expected.items():
            torch.testing.assert_close(sample['targets'][key], value)
    assert modes == {'keep', 'whole_clip', 'contiguous_gap'}
    first, again = dataset[(0, 4, 99)], dataset[(0, 4, 99)]
    assert first['meta']['depth_dropped'] == again['meta']['depth_dropped']
    torch.testing.assert_close(first['inputs']['depth_patches'], again['inputs']['depth_patches'])


def test_dropout_intervals_and_disabled_path():
    class RNG:
        def random(self): return .9
        def integers(self, low, high): return high-1
    drop, mode = depth_dropout_mask(8, RNG(), True)
    assert mode == 'contiguous_gap' and drop.tolist() == [False]+[True]*7
    drop, mode = depth_dropout_mask(8, RNG(), False)
    assert not drop.any() and mode == 'disabled'


def test_input_files_are_bound_to_hashes_and_loaded_snapshot(tmp_path):
    dataset = make_dataset(tmp_path, hashes=True)
    sample = dataset[0]
    assert sample['meta']['manifest_sha256'] == dataset.manifest_sha256
    (tmp_path/'v0.json').write_text('{}')
    with pytest.raises(ValueError, match='changed after loading'):
        dataset[0]
    dataset._cache.clear()
    with pytest.raises(ValueError, match='checksum'):
        dataset[0]


def test_decoder_reads_real_pts_and_nonconsecutive_frame_numbers(tmp_path):
    import av
    from fractions import Fraction
    path = tmp_path/'numbered.mkv'
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('ffv1', rate=24)
        stream.width, stream.height, stream.pix_fmt = 32, 32, 'bgr0'
        for index in range(17):
            image = np.zeros((32, 32, 3), np.uint8)
            image[..., 0] = index*10
            image[:8, :8, 1] = 200  # Non-symmetric spatial marker, independent RGB oracle.
            frame = av.VideoFrame.from_ndarray(image, format='rgb24')
            frame.pts, frame.time_base = index, Fraction(1, 24)
            for packet in stream.encode(frame): container.mux(packet)
        for packet in stream.encode(): container.mux(packet)
    decoded = decode_video_frames(path, [0, 4, 12], source_hw=[32, 32])
    assert decoded.source_frame_indices.tolist() == [0, 4, 12]
    np.testing.assert_allclose(decoded.timestamps_s, [0, 1/6, .5], atol=.001)
    for image, value in zip(decoded.images, (0, 40, 120)):
        array = np.asarray(image)
        assert np.all(array[..., 0] == value)
        assert array[0, 0, 1] == 200 and array[-1, -1, 1] == 0


def test_invalid_decoder_identity_is_rejected(tmp_path):
    dataset = make_dataset(tmp_path)
    def broken(path, frames, *, source_hw):
        output = fake_decoder(path, frames, source_hw=source_hw)
        output.source_frame_indices += 1
        return output
    dataset.decoder = broken
    with pytest.raises(ValueError, match='exact source frame identities'):
        dataset[0]


def test_random_start_uses_epoch_and_occurrence_without_worker_rng(tmp_path):
    dataset = make_dataset(tmp_path, frames=(0, 4))
    dataset.records[0].pop('frame_indices')
    dataset.random_start = True
    first = dataset[(0, 5, 11)]
    torch.manual_seed(937)
    np.random.seed(829)
    again = dataset[(0, 5, 11)]
    assert first['inputs']['source_frame_indices'].tolist() == again['inputs']['source_frame_indices'].tolist()
    assert first['inputs']['object_ids'] == again['inputs']['object_ids']
    starts = {dataset[(0, 5, occurrence)]['inputs']['source_frame_indices'][0].item() for occurrence in range(12)}
    assert len(starts) > 1
    assert dataset.accepts_occurrence_index


def test_two_fps_exact_rgb_depth_camera_and_target_join(tmp_path):
    dataset = make_dataset(tmp_path, frames=(0, 12))
    dataset.records[0].pop('frame_indices')
    dataset.sampling_fps = 2.
    sample = dataset[0]
    reference = make_dataset(tmp_path, frames=(0, 12))[0]
    assert sample['inputs']['source_frame_indices'].tolist() == [0, 12]
    assert sample['inputs']['timestamps_s'].tolist() == [0., .5]
    assert sample['meta']['annotation_slots'] == [0, 2]
    assert sample['meta']['source_frame_stride'] == 12
    for key in ('images', 'depth_patches', 'depth_coverage', 'intrinsics', 'camera_valid'):
        torch.testing.assert_close(sample['inputs'][key], reference['inputs'][key])
    for key in sample['targets']:
        torch.testing.assert_close(sample['targets'][key], reference['targets'][key])


def test_two_fps_eight_frames_cover_three_point_five_seconds(tmp_path):
    rgb = tmp_path/'long.mp4'; rgb.touch()
    manual = dict(masklet_id=[7], source_frame_indices=list(range(0, 89, 4)),
                  masklet=[[encode_mask((2, 4, 10, 20))] for _ in range(23)])
    (tmp_path/'long.json').write_text(json.dumps(manual))
    write_cache(tmp_path/'long.tar', video_id='long', indices=tuple(range(0, 89, 4)), source_count=89)
    record = dict(video_id='long', rgb='long.mp4', manual='long.json', container='long.tar')
    dataset = SavVideoDataset([record], tmp_path, tmp_path, clip_length=8, sampling_fps=2,
                              random_start=False, decoder=fake_decoder)
    sample = dataset[0]
    assert sample['inputs']['source_frame_indices'].tolist() == list(range(0, 85, 12))
    torch.testing.assert_close(sample['inputs']['timestamps_s'], torch.arange(8, dtype=torch.float64)/2)
    dataset.random_start = True
    starts = {dataset[(0, 1, i)]['inputs']['source_frame_indices'][0].item() for i in range(8)}
    assert starts == {0, 4}
    assert dataset[(0, 1, 2)]['inputs']['source_frame_indices'].tolist() == dataset[(0, 1, 2)]['inputs']['source_frame_indices'].tolist()


def test_two_fps_rejects_old_fixed_manifest_and_short_video(tmp_path):
    dataset = make_dataset(tmp_path, frames=(0, 4, 12))
    dataset.sampling_fps = 2.
    with pytest.raises(ValueError, match='regenerate the manifest'):
        dataset[0]
    dataset.records[0].pop('frame_indices')
    with pytest.raises(ValueError, match='no annotated clip'):
        dataset[0]


def test_two_fps_does_not_compress_missing_annotations(tmp_path):
    dataset = make_dataset(tmp_path, frames=(0, 12))
    dataset.records[0].pop('frame_indices')
    dataset.sampling_fps = 2.
    path = tmp_path/'v0.json'
    manual = json.loads(path.read_text())
    manual['masklet'][2:] = [None, None]
    path.write_text(json.dumps(manual))
    with pytest.raises(ValueError, match='no annotated clip'):
        dataset[0]


def test_sampling_fps_rejects_noninteger_stride_and_wrong_pts(tmp_path):
    dataset = make_dataset(tmp_path, frames=(0, 12))
    dataset.sampling_fps = 5.
    with pytest.raises(ValueError, match='integer source-frame stride'):
        dataset[0]
    dataset.sampling_fps = 2.
    def wrong_pts(path, frames, **kwargs):
        result = fake_decoder(path, frames, **kwargs)
        result.timestamps_s *= 2
        return result
    dataset.decoder = wrong_pts
    with pytest.raises(ValueError, match='decoded timestamps disagree'):
        dataset[0]


@pytest.mark.parametrize('rate', [0, -1, float('nan'), float('inf')])
def test_sampling_fps_invalid_before_opening_data(tmp_path, rate):
    with pytest.raises(ValueError, match='sampling_fps'):
        SavVideoDataset([], tmp_path, tmp_path, sampling_fps=rate)


@pytest.mark.parametrize('rotation', [90, -90, 180])
def test_decoder_applies_display_rotation_to_pixels(tmp_path, rotation):
    import av
    from pathlib import Path
    import subprocess
    import sys

    original, rotated = tmp_path/'original.mp4', tmp_path/'rotated.mp4'
    with av.open(str(original), 'w') as container:
        stream = container.add_stream('mpeg4', rate=24)
        stream.width, stream.height, stream.pix_fmt = 48, 32, 'yuv420p'
        stream.codec_context.max_b_frames = 2
        for index in range(8):
            array = np.zeros((32, 48, 3), np.uint8)
            array[:12, :12] = [200, 50, index*20]
            array[20:, 24:] = [index*20, 210, 30]
            for packet in stream.encode(av.VideoFrame.from_ndarray(array, format='rgb24')):
                container.mux(packet)
        for packet in stream.encode(): container.mux(packet)
    ffmpeg = Path(sys.base_prefix)/'bin/ffmpeg'
    subprocess.run([str(ffmpeg), '-v', 'error', '-threads', '1',
                    '-display_rotation:v:0', str(rotation), '-i', str(original),
                    '-c', 'copy', str(rotated)],
                   check=True, capture_output=True, timeout=30)
    base = decode_video_frames(original, [1, 4, 7], source_hw=[32, 48])
    display_hw = [48, 32] if rotation != 180 else [32, 48]
    output = decode_video_frames(rotated, [1, 4, 7], source_hw=display_hw)
    assert all((value-rotation) % 360 == 0 for value in output.metadata['rotation_degrees'])
    for image, reference in zip(output.images, base.images):
        np.testing.assert_array_equal(np.asarray(image), np.rot90(np.asarray(reference), rotation//90))
    np.testing.assert_array_equal(output.timestamps_s, base.timestamps_s)


def test_decoder_uses_actual_vfr_pts_with_nonzero_origin(tmp_path):
    import av
    from fractions import Fraction

    path = tmp_path/'vfr.mkv'
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('ffv1', rate=24)
        stream.width, stream.height, stream.pix_fmt = 32, 32, 'bgr0'
        for index, offset in enumerate([0, 1, 3, 7]):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 50*index, np.uint8), format='rgb24')
            frame.pts, frame.time_base = 100+offset, Fraction(1, 24)
            for packet in stream.encode(frame): container.mux(packet)
        for packet in stream.encode(): container.mux(packet)
    output = decode_video_frames(path, [0, 2, 3], source_hw=[32, 32])
    assert output.metadata['pts_origin_s'] > 4
    np.testing.assert_allclose(output.timestamps_s, [0, 3/24, 7/24], atol=.001)
    assert [np.asarray(image)[0, 0, 0] for image in output.images] == [0, 100, 150]


def _color_images():
    grid = torch.linspace(.15, .75, 96).reshape(8, 12)
    image = torch.stack((grid, grid.flip(0)*.7, grid.flip(1)*.4))
    return [image.clone() for _ in range(4)]


def test_photometric_matches_direct_pinned_sam_and_preserves_all_rng_states():
    import random
    from types import SimpleNamespace
    from training.dataset.transforms import ColorJitter, RandomGrayscale
    from wilddet3d.data.clip_ops import apply_sam_photometric

    seed = 928374
    python_state = random.getstate()
    torch_state = torch.get_rng_state().clone()
    numpy_state = np.random.get_state()
    actual = apply_sam_photometric(_color_images(), seed)
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            datapoint = SimpleNamespace(frames=[SimpleNamespace(data=image) for image in _color_images()])
            for transform in [ColorJitter(True, .1, .03, .03, None),
                              RandomGrayscale(True, .05), ColorJitter(False, .1, .05, .05, None)]:
                datapoint = transform(datapoint)
            for output, reference in zip(actual, datapoint.frames):
                torch.testing.assert_close(output, reference.data, atol=0, rtol=0)
        finally:
            random.setstate(python_state)


def test_photometric_preserves_sam_consistent_and_per_frame_stages(monkeypatch):
    import random
    from training.dataset import transforms
    from wilddet3d.data.clip_ops import apply_sam_photometric

    jitter_call, gray_call = transforms.ColorJitter.__call__, transforms.RandomGrayscale.__call__
    stages = []
    def jitter(self, datapoint, **kwargs):
        result = jitter_call(self, datapoint, **kwargs)
        stages.append((self.consistent_transform, [frame.data.clone() for frame in result.frames]))
        return result
    def gray(self, datapoint, **kwargs):
        result = gray_call(self, datapoint, **kwargs)
        stages.append(('gray', [frame.data.clone() for frame in result.frames]))
        return result
    monkeypatch.setattr(transforms.ColorJitter, '__call__', jitter)
    monkeypatch.setattr(transforms.RandomGrayscale, '__call__', gray)
    seed = next(value for value in range(100) if random.Random(value).random() < .05)
    apply_sam_photometric(_color_images(), seed)
    assert [kind for kind, _ in stages] == [True, 'gray', False]
    assert all(torch.equal(stages[0][1][0], image) for image in stages[0][1])
    assert all(torch.equal(stages[1][1][0], image) for image in stages[1][1])
    for image in stages[1][1]:
        torch.testing.assert_close(image[0], image[1], atol=0, rtol=0)
        torch.testing.assert_close(image[0], image[2], atol=0, rtol=0)
    assert any(not torch.equal(stages[2][1][0], image) for image in stages[2][1][1:])


def test_photometric_changes_only_rgb_and_retains_sample_determinism(tmp_path):
    dataset = make_dataset(tmp_path, depth_dropout=True)
    baseline = dataset[(0, 2, 4)]
    dataset.photometric = True
    augmented = dataset[(0, 2, 4)]
    again = dataset[(0, 2, 4)]
    assert not torch.equal(baseline['inputs']['images'], augmented['inputs']['images'])
    torch.testing.assert_close(again['inputs']['images'], augmented['inputs']['images'], atol=0, rtol=0)
    for key, reference in baseline['inputs'].items():
        if key == 'images':
            continue
        if isinstance(reference, torch.Tensor):
            torch.testing.assert_close(augmented['inputs'][key], reference, atol=0, rtol=0)
        else:
            assert augmented['inputs'][key] == reference
    for key, reference in baseline['targets'].items():
        torch.testing.assert_close(augmented['targets'][key], reference, atol=0, rtol=0)
    assert augmented['meta']['photometric']['enabled']
    assert baseline['meta']['photometric']['enabled'] is False
    assert augmented['meta']['photometric']['seed'] == again['meta']['photometric']['seed']


def test_photometric_does_not_color_padding(tmp_path):
    from wilddet3d.data.sav_patch_video import SavPatchVideo
    from wilddet3d.data.clip_ops import prepare_clip_images

    reader = SavPatchVideo(write_cache(tmp_path/'rect.tar', source_hw=(32, 48), saved_hw=(416, 624)))
    image = Image.fromarray(np.full((32, 48, 3), [180, 90, 40], np.uint8))
    outputs = prepare_clip_images([image, image], reader, photometric=True, seed=17)
    left, right, top, bottom = reader.contract['preprocessing']['padding']
    assert top == bottom == 168 and left == right == 0
    assert torch.all(outputs[..., :top, :] == 0)
    assert torch.all(outputs[..., 1008-bottom:, :] == 0)
    assert torch.any(outputs[..., top:1008-bottom, :] != 0)
