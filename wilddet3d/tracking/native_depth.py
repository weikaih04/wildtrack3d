"""Adapt the original optional-depth components to native SAM memory records."""
from functools import partial

import torch

from wilddet3d.data.native_preprocessing import validate_centerpad_preprocessing, padding_patch_coverage
from wilddet3d.depth.optional_depth import encode_patch_depth


def native_depth_tokens(record, visual):
    depth = record.get('depth_patch')
    if (depth is None or depth.dtype != torch.float32
            or depth.shape != (1, 1, *visual.shape[-2:])):
        raise ValueError('native history requires one shared FP32 patch-depth grid per frame')
    encoded = encode_patch_depth(depth.to(visual.device)).to(visual.dtype)
    return encoded.expand(visual.shape[0], -1, -1, -1).flatten(2).permute(2, 0, 1)


def fuse_native_features(features, fusion, *, image_hw, depth_patch=None,
                         depth_coverage=None, preprocessing=None):
    """Use the same observation in both native necks and in persistent history."""
    propagation = features['sam2_backbone_out']
    h, w = propagation['feat_sizes'][-1]
    sequence = propagation['vision_feats'][-1]
    reference = sequence.permute(1, 2, 0).reshape(1, fusion.visual_dim, h, w)
    if depth_patch is not None and preprocessing is None and (depth_patch != -1).any():
        raise ValueError('nonmissing depth requires the original-frame center-pad fingerprint')
    if depth_patch is not None and preprocessing is None:
        # Legacy RGB-only clips explicitly represent the absence of depth.
        if (depth_patch.shape != (1, 1, h, w) or depth_patch.dtype != torch.float32
                or depth_coverage.shape != depth_patch.shape or depth_coverage.dtype != torch.float32
                or (depth_patch != -1).any() or (depth_coverage != 0).any()):
            raise ValueError('invalid explicit missing-depth observation')
        depth_patch = depth_coverage = None
    depth, coverage = fusion.prepare(reference, image_hw=image_hw, depth_patch=depth_patch,
        coverage=depth_coverage, preprocessing=preprocessing,
        preprocessing_validator=partial(validate_centerpad_preprocessing, image_size=image_hw[0], grid=h))
    if preprocessing is not None:
        support = torch.as_tensor(padding_patch_coverage(preprocessing), device=coverage.device)
        if (coverage > support[None, None]+1e-7).any():
            raise ValueError('native depth coverage includes RGB padding')
    result = dict(features)
    for name in ('interactive', 'sam2_backbone_out'):
        if name not in result or result[name] is None:
            continue
        branch = dict(result[name])
        sizes, sequences = branch['feat_sizes'], list(branch['vision_feats'])
        if tuple(sizes[-1]) != (h, w) or sequences[-1].shape != sequence.shape:
            raise ValueError('native necks must share the patch grid and channel width')
        image = sequences[-1].permute(1, 2, 0).reshape(1, fusion.visual_dim, h, w)
        sequences[-1] = fusion.fuse_patch(image, depth, image_hw=image_hw).flatten(2).permute(2, 0, 1)
        branch['vision_feats'] = sequences
        result[name] = branch
    return result, depth, coverage
