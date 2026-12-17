"""Geometry-checked optional depth for WildDet center-padded V2 RGB."""
import json

import numpy as np
import torch

from wilddet3d.depth.optional_depth import patch_depth
from .native_preprocessing import (centerpad_preprocessing, validate_centerpad_preprocessing,
                                   align_original_plane, padding_patch_coverage)


FORMAT = 'wildtrack_native_centerpad_depth_v2'


def pool_original_depth(depth, source_hw, *, preprocessing=None):
    """Nearest resize registered depth/validity, then reuse valid-mean pooling."""
    array = np.asarray(depth)
    if array.dtype != np.float32 or list(array.shape) != list(source_hw):
        raise ValueError('dense depth must be FP32 in original displayed RGB pixels')
    original = torch.from_numpy(np.array(array, copy=True))[None, None]
    spec = centerpad_preprocessing(list(source_hw)) if preprocessing is None else preprocessing
    validate_centerpad_preprocessing(spec)
    if spec['source_hw'] != list(source_hw):
        raise ValueError('depth source dimensions differ from preprocessing')
    valid = torch.isfinite(original) & (original > 0)
    aligned = align_original_plane(torch.where(valid, original, 0), spec)
    valid = align_original_plane(valid.float(), spec).bool()
    reference = torch.empty(1, 1, 72, 72)
    depth, coverage = patch_depth(aligned, valid, reference, (1008, 1008))
    return depth[0, 0].numpy(), coverage[0, 0].numpy()


def read_native_depth(path, *, video_id, preprocessing, frames):
    validate_centerpad_preprocessing(preprocessing)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta_json'].item()))
        if (meta.get('format') != FORMAT or meta.get('video_id') != video_id
                or meta.get('units') != 'camera_z_meters' or meta.get('preprocessing') != preprocessing):
            raise ValueError('native depth identity/metric/spatial fingerprint mismatch')
        indices, depth, coverage = [archive[k] for k in ('source_frame_indices', 'depth_patch', 'depth_coverage')]
    if (indices.dtype != np.int64 or indices.ndim != 1 or not len(indices)
            or (indices < 0).any() or (np.diff(indices) <= 0).any()):
        raise ValueError('native depth requires ordered exact source indices')
    if (depth.shape != (len(indices), 72, 72) or coverage.shape != depth.shape
            or depth.dtype != np.float32 or coverage.dtype != np.float32
            or not np.isfinite(depth).all() or not np.isfinite(coverage).all()
            or (coverage < 0).any() or (coverage > padding_patch_coverage(preprocessing)[None]+1e-7).any()
            or not np.allclose(coverage*196, np.rint(coverage*196), atol=2e-5, rtol=0)
            or (depth[coverage == 0] != -1).any() or (depth[coverage > 0] <= 0).any()):
        raise ValueError('invalid FP32 native patch depth/coverage')
    slots = {int(frame): i for i, frame in enumerate(indices)}
    result = np.full((len(frames), 1, 72, 72), -1., np.float32)
    valid = np.zeros_like(result)
    for t, frame in enumerate(frames):
        if frame in slots:
            result[t, 0], valid[t, 0] = depth[slots[frame]], coverage[slots[frame]]
    return torch.from_numpy(result), torch.from_numpy(valid)
