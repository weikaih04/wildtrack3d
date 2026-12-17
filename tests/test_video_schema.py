import pytest
import torch

from wilddet3d.data.video_collate import video_collate
from wilddet3d.data.video_schema import validate_video_sample, validate_video_batch
from test_video_dataset import make_dataset


def test_collate_keeps_videos_and_object_axes_independent(tmp_path):
    first = make_dataset(tmp_path, video_id='v0')[0]
    second_dataset = make_dataset(tmp_path, video_id='v1', frames=(0, 12))
    second_dataset.max_objects = 1
    second = second_dataset[0]
    batch = video_collate([first, second])
    assert batch['task'] == 'video_3d'
    assert batch['clips'][0] is first and batch['clips'][1] is second
    assert [len(c['inputs']['object_ids']) for c in batch['clips']] == [2, 1]
    assert [len(c['inputs']['images']) for c in batch['clips']] == [3, 2]
    assert batch['clips'][0]['inputs']['images'][0, 0, 0, 0] == -1
    assert batch['clips'][1]['inputs']['images'][0, 0, 0, 0] > -.4
    assert validate_video_batch(batch) is batch


@pytest.mark.parametrize('damage,match', [
    ('target_leak', 'input fields'), ('duplicate_ids', 'unique'),
    ('frame_order', 'increase'), ('timestamps', 'increase'),
    ('unknown_visible', 'unknown/absent'), ('wrong_dtype', 'torch.float32'),
    ('nan_image', 'nonfinite'), ('bad_coverage', 'integer counts'),
    ('depth_sentinel', 'depth/coverage'), ('initial_prompt', 'initial prompt'),
    ('missing_camera', 'valid camera'), ('zero_quaternion', 'unit wxyz'),
])
def test_schema_rejects_semantically_broken_samples(tmp_path, damage, match):
    sample = make_dataset(tmp_path)[0]
    inputs, targets = sample['inputs'], sample['targets']
    if damage == 'target_leak': inputs['boxes3d_cam'] = targets['boxes3d_cam']
    elif damage == 'duplicate_ids': inputs['object_ids'] = [7, 7]
    elif damage == 'frame_order': inputs['source_frame_indices'][1] = 0
    elif damage == 'timestamps': inputs['timestamps_s'][1] = 0
    elif damage == 'unknown_visible': targets['visible'][1, 0] = True
    elif damage == 'wrong_dtype': inputs['depth_patches'] = inputs['depth_patches'].half()
    elif damage == 'nan_image': inputs['images'][0, 0, 0, 0] = float('nan')
    elif damage == 'bad_coverage': inputs['depth_coverage'][0, 0, 0, 0] = .12345
    elif damage == 'depth_sentinel': inputs['depth_patches'][1] = 0
    elif damage == 'initial_prompt': inputs['initial_boxes'][0, 0] += .001
    elif damage == 'missing_camera': inputs['camera_valid'][0] = False
    elif damage == 'zero_quaternion': targets['boxes3d_cam'][0, 0, 6:] = 0
    with pytest.raises(ValueError, match=match):
        validate_video_sample(sample)


def test_schema_rejects_flattened_or_empty_batch():
    with pytest.raises(ValueError): validate_video_batch({'task': 'video_3d', 'clips': []})
    with pytest.raises(ValueError): validate_video_batch({'task': 'video_3d', 'images': torch.zeros(2, 3, 1008, 1008)})
