"""The V2 native-mask clip sample contract (``wildtrack_native_mask_clip_v2``) shared by every reader:
sample validation, collate, and stored-mask -> center-padded 1008 mask.
"""

import numpy as np
import torch

from .video_schema import validate_video_sample
from .native_preprocessing import (centerpad_preprocessing, validate_centerpad_preprocessing,
                                   align_original_plane)

NATIVE_MASK_SCHEMA = 'wildtrack_native_mask_clip_v2'


def original_mask(rle, source_hw):
    from pycocotools import mask as mask_utils
    if rle is None:
        return torch.zeros(1008, 1008, dtype=torch.bool)
    encoded = dict(rle)
    if list(encoded.get('size', [])) != list(source_hw):
        raise ValueError('mask dimensions differ from original RGB')
    if isinstance(encoded.get('counts'), list):
        encoded = mask_utils.frPyObjects(encoded, *source_hw)
    mask = mask_utils.decode(encoded)
    if mask.ndim != 2:
        raise ValueError('expected one mask per object and frame')
    x = torch.from_numpy(np.array(mask, dtype=np.float32, copy=True))[None, None]
    return align_original_plane(x, centerpad_preprocessing(source_hw))[0, 0].bool()


def validate_native_mask_sample(sample, *, check_values=True):
    validate_video_sample(sample, check_values=check_values, schema_version=NATIVE_MASK_SCHEMA,
                          preprocessing_validator=validate_centerpad_preprocessing)
    inputs, targets = sample['inputs'], sample['targets']
    t, n = len(inputs['images']), len(inputs['object_ids'])
    for key, shape, dtype in [('masks', (t, n, 1008, 1008), torch.bool),
                              ('mask_valid', (t, n), torch.bool), ('mask_source', (t, n), torch.int64)]:
        x = targets.get(key)
        if not isinstance(x, torch.Tensor) or x.shape != shape or x.dtype != dtype:
            raise ValueError(f'invalid V2 {key}')
    if check_values:
        valid, source = targets['mask_valid'], targets['mask_source']
        if ((source < 0) | (source > 2)).any() or not torch.equal(valid, source != 0):
            raise ValueError('mask source/validity mismatch: 0 unknown, 1 manual, 2 teacher')
        if (valid & ~targets['visibility_known']).any():
            raise ValueError('a mask target requires known visibility')
        area = targets['masks'].flatten(2).any(-1)
        if (valid & (area != targets['visible'])).any():
            raise ValueError('known mask area and visibility disagree')
    return sample


def native_mask_collate(samples):
    for sample in samples:
        validate_native_mask_sample(sample, check_values=False)
    return dict(task='video_3d', clips=list(samples))
