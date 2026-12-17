"""Versioned, unpadded per-video clips for the video3D training route.

V1 deliberately keeps a list of independent clips rather than flattening T/B.
Only ``inputs`` may be passed to the recurrent model. Targets and provenance
belong to the criterion and reporting code, respectively.
"""
from collections.abc import Mapping

import torch

from .sav_patch_video import validate_preprocessing

VIDEO_SCHEMA_VERSION = 'wildtrack_video_clip_v1'
VIDEO_IMAGE_SIZE = 1008
VIDEO_DEPTH_GRID = 72


def _tensor(container, name, shape, dtype):
    value = container.get(name)
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(shape) or value.dtype != dtype:
        raise ValueError(f'{name} must be {dtype} with shape {tuple(shape)}')
    return value


def validate_video_sample(sample, *, check_values=True, schema_version=VIDEO_SCHEMA_VERSION,
                          preprocessing_validator=validate_preprocessing):
    """Fail closed on ambiguous shapes, targets in inputs, and invalid geometry."""
    if not isinstance(sample, Mapping) or set(sample) != {'inputs', 'targets', 'meta'}:
        raise ValueError('video sample requires separate inputs, targets, meta')
    inputs, targets, meta = (sample[k] for k in ('inputs', 'targets', 'meta'))
    if not all(isinstance(x, Mapping) for x in (inputs, targets, meta)):
        raise ValueError('video inputs/targets/meta must be mappings')
    if meta.get('schema_version') != schema_version or not isinstance(meta.get('video_id'), str):
        raise ValueError('video schema_version and video_id are required')
    permitted = {'images', 'initial_boxes', 'depth_patches', 'depth_coverage', 'intrinsics',
                 'camera_valid', 'object_ids', 'source_frame_indices', 'timestamps_s', 'preprocessing'}
    if set(inputs) - {'depth_full'} != permitted:     # depth_full: optional full-resolution depth
        raise ValueError(f'video input fields differ from v1: {(set(inputs) - {"depth_full"}) ^ permitted}')
    images = inputs['images']
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
        raise ValueError('images must be nonempty [T,3,1008,1008]')
    t = images.shape[0]
    ids = inputs['object_ids']
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('object_ids must be unique nonnegative integer IDs')
    o = len(ids)
    _tensor(inputs, 'images', (t, 3, 1008, 1008), torch.float32)
    boxes = _tensor(inputs, 'initial_boxes', (o, 4), torch.float32)
    depth = _tensor(inputs, 'depth_patches', (t, 1, 72, 72), torch.float32)
    coverage = _tensor(inputs, 'depth_coverage', (t, 1, 72, 72), torch.float32)
    full = _tensor(inputs, 'depth_full', (t, 1, 1008, 1008), torch.float32) if 'depth_full' in inputs else None
    cameras = _tensor(inputs, 'intrinsics', (t, 3, 3), torch.float32)
    camera_valid = _tensor(inputs, 'camera_valid', (t,), torch.bool)
    indices = _tensor(inputs, 'source_frame_indices', (t,), torch.int64)
    times = _tensor(inputs, 'timestamps_s', (t,), torch.float64)
    preprocessing_validator(inputs['preprocessing'])
    boxes2d = _tensor(targets, 'boxes2d_xyxy_px', (t, o, 4), torch.float32)
    for name in ('box2d_valid', 'visibility_known', 'visible', 'has_measurement'):
        _tensor(targets, name, (t, o), torch.bool)
    boxes3d = _tensor(targets, 'boxes3d_cam', (t, o, 10), torch.float32)
    components = _tensor(targets, 'valid3d_components', (t, o, 4), torch.bool)
    segments = _tensor(targets, 'segment_id', (t, o), torch.int64)
    if not check_values:
        return sample
    for name, value in [('images', images), ('initial_boxes', boxes), ('depth_patches', depth),
                        ('depth_coverage', coverage), ('intrinsics', cameras), ('timestamps_s', times),
                        ('boxes2d_xyxy_px', boxes2d), ('boxes3d_cam', boxes3d)]:
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} contains nonfinite values')
    if full is not None and (not torch.isfinite(full).all() or (full < 0).any()):
        raise ValueError('depth_full must be finite metres >= 0 (0 = invalid)')
    if images.min() < -1.00001 or images.max() > 1.00001:
        raise ValueError('images must use SAM normalization in [-1,1]')
    # a time-reversed training clip (wt3d_clip temporal augmentation) has decreasing source frames; its clock
    # (timestamps_s) still runs forward
    order = -1 if meta.get('time_reversed') else 1
    if (indices < 0).any() or (order * (indices[1:] - indices[:-1]) <= 0).any() or (times[1:] <= times[:-1]).any():
        raise ValueError('source frame indices/timestamps must increase strictly')
    if (coverage < 0).any() or (coverage > 1).any() or not torch.allclose(coverage*196, (coverage*196).round(), atol=2e-5, rtol=0):
        raise ValueError('depth coverage must encode integer counts out of 196')
    if (depth[coverage == 0] != -1).any() or (depth[coverage > 0] <= 0).any():
        raise ValueError('depth/coverage validity mismatch')
    if (boxes < 0).any() or (boxes > 1).any() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError('initial_boxes must be positive-area normalized xyxy')
    known, visible, valid2d = (targets[k] for k in ('visibility_known', 'visible', 'box2d_valid'))
    if (visible & ~known).any() or (valid2d & ~(known & visible)).any():
        raise ValueError('unknown/absent objects cannot carry valid visible boxes')
    if not (known[0] & visible[0] & valid2d[0]).all():
        raise ValueError('all initialized objects must be visible in the first frame')
    if not torch.allclose(boxes*1008, boxes2d[0], atol=1e-4, rtol=1e-6):
        raise ValueError('initial prompt differs from first-frame manual target')
    visible_boxes = boxes2d[valid2d]
    if (visible_boxes < 0).any() or (visible_boxes > 1008).any() or (visible_boxes[:, 2:] <= visible_boxes[:, :2]).any():
        raise ValueError('visible 2D targets require positive half-open pixel boxes')
    valid_k = cameras[camera_valid]
    if (valid_k[:, (0, 1), (0, 1)] <= 0).any() or not torch.allclose(valid_k[:, 2], valid_k.new_tensor([0, 0, 1]).expand(len(valid_k), 3), atol=1e-6, rtol=0) or not torch.allclose(valid_k[:, (0, 1), (1, 0)], torch.zeros_like(valid_k[:, (0, 1), (1, 0)]), atol=1e-6, rtol=0):
        raise ValueError('valid cameras must be zero-skew pinhole intrinsics')
    if (components & ~camera_valid[:, None, None]).any():
        raise ValueError('3D supervision requires a valid camera')
    if (boxes3d[..., 2][components[..., 0] | components[..., 1]] <= 0).any():
        raise ValueError('supervised center/depth requires positive camera Z')
    if (boxes3d[..., 3:6][components[..., 2]] <= 0).any():
        raise ValueError('supervised size requires positive WLH')
    q = boxes3d[..., 6:10][components[..., 3]]
    if not torch.allclose(q.norm(dim=-1), torch.ones_like(q[..., 0]), atol=1e-3, rtol=0):
        raise ValueError('supervised orientation requires unit wxyz quaternion')
    if (segments < -1).any() or (components.any(dim=-1) & (segments < 0)).any():
        raise ValueError('supervised 3D records require a nonnegative segment_id')
    if (targets['has_measurement'] & (segments < 0)).any():
        raise ValueError('measurement cannot exist outside a trajectory segment')
    return sample


def validate_video_batch(batch, *, check_values=True):
    if not isinstance(batch, Mapping) or set(batch) != {'task', 'clips'} or batch['task'] != 'video_3d':
        raise ValueError('v1 video batch requires task=video_3d and independent clips')
    if not isinstance(batch['clips'], list) or not batch['clips']:
        raise ValueError('video batch must contain at least one clip')
    for clip in batch['clips']:
        validate_video_sample(clip, check_values=check_values)
    return batch
