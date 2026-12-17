"""One original-frame geometry for V2 RGB, masks, cameras and optional depth.

Matches WildDet3D's deterministic resize/center-pad path, without importing
the detector or adding a Vis4D dependency to the video reader.
"""
import numpy as np
from torch.nn import functional as F

from .patch_depth_cache import preprocessing_spec


def centerpad_preprocessing(source_hw, *, image_size=1008, grid=72):
    if len(source_hw) != 2 or any(type(x) is not int or x <= 0 for x in source_hw):
        raise ValueError('positive integer original-frame dimensions are required')
    if min(image_size, grid) <= 0 or image_size % grid:
        raise ValueError('image size must be divisible by the positive patch grid')
    geometry = preprocessing_spec(source_hw, image_size=image_size, grid=grid)
    return dict(mode='wilddet_centerpad', source_hw=list(source_hw), image_size=image_size,
                grid=grid, patch_size=image_size//grid, resized_hw=geometry['resized_hw'],
                padding=geometry['padding'], scale_xy=geometry['scale_xy'],
                # WildDet pads with zero AFTER ImageNet normalization. Express
                # that exact fill in the SAM-normalized coordinates we consume.
                rgb_padding_sam=[2*x-1 for x in (.485, .456, .406)])


def validate_centerpad_preprocessing(spec, *, image_size=1008, grid=72):
    if (not isinstance(spec, dict) or spec != centerpad_preprocessing(
            spec.get('source_hw', []), image_size=image_size, grid=grid)):
        raise ValueError('V2 requires the original-frame WildDet center-pad fingerprint')
    return spec


def align_original_plane(tensor, spec, *, mode='nearest'):
    """Resize a source-aligned NCHW plane, then pad with zero/invalid values."""
    if list(tensor.shape[-2:]) != spec['source_hw']:
        raise ValueError('plane must be registered to original displayed RGB pixels')
    kwargs = {} if mode == 'nearest' else dict(align_corners=False, antialias=False)
    resized = F.interpolate(tensor, size=spec['resized_hw'], mode=mode, **kwargs)
    return F.pad(resized, spec['padding'])


def padding_patch_coverage(spec):
    """Maximum valid fraction per patch; padding is never a depth observation."""
    size, grid = spec['image_size'], spec['grid']
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    block = size//grid
    starts = np.arange(grid)*block
    ys = np.maximum(0, np.minimum(starts+block, top+rh)-np.maximum(starts, top))
    xs = np.maximum(0, np.minimum(starts+block, left+rw)-np.maximum(starts, left))
    return (ys[:, None]*xs[None, :]).astype(np.float32)/(block*block)
