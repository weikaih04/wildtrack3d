"""Register saved VGGT depth to original RGB before the canonical V2 exporter.

This is a data-source adapter, not a model dependency. It does not recover
detail or precision lost in the saved prediction. Areas outside VGGT's center
crop have no observation and remain NaN, even though RGB covers those pixels.
"""
import math

import numpy as np

from .patch_depth_cache import vggt_rgb_spec


def register_vggt_depth(depth, *, source_hw, metric_scale, source_units):
    """FP16/FP32 up-to-scale camera-Z -> original-pixel FP32 camera-Z meters.

    The pinned balanced VGGT crop/resize is inverted with nearest sampling.
    Then callers use ``pool_original_depth`` / ``prepare_native_depth`` without
    changing the accepted WildDet resize/padding/pooling implementation.
    """
    if source_units != 'model_up_to_scale':
        raise ValueError('expect raw up-to-scale depth, never already metric depth')
    value = np.asarray(depth)
    if value.ndim != 2 or value.dtype not in (np.dtype('float16'), np.dtype('float32')):
        raise ValueError('VGGT source must be a 2D FP16/FP32 saved-frame depth')
    if (len(source_hw) != 2 or any(type(v) is not int or v <= 0 for v in source_hw)):
        raise ValueError('source_hw must be original displayed RGB dimensions')
    if isinstance(metric_scale, bool) or not isinstance(metric_scale, (int, float)):
        raise ValueError('positive finite metric scale required')
    if not math.isfinite(metric_scale) or metric_scale <= 0:
        raise ValueError('positive finite metric scale required')
    with np.errstate(over='ignore', under='ignore'):
        scale32 = np.float32(metric_scale)
    if not np.isfinite(scale32) or scale32 <= 0:
        raise ValueError('metric scale must be representable in FP32')
    geometry = vggt_rgb_spec(source_hw, list(value.shape))
    valid = np.isfinite(value) & (value > 0)
    metric = value.astype(np.float32, copy=True)
    metric[~valid] = 0
    with np.errstate(over='ignore', under='ignore'):
        metric *= scale32
    if np.any(~np.isfinite(metric[valid])) or np.any(metric[valid] <= 0):
        raise ValueError('metric conversion overflows or underflows FP32')
    metric[~valid] = np.nan
    left, top, right, bottom = geometry['crop_xyxy']
    # Exact integer floor avoids float-ratio rounding moving occasional samples
    # across source-pixel boundaries during the inverse source registration.
    yy=np.arange(bottom-top,dtype=np.int64)*value.shape[0]//(bottom-top)
    xx=np.arange(right-left,dtype=np.int64)*value.shape[1]//(right-left)
    restored=metric[yy[:,None],xx]
    original = np.full(tuple(source_hw), np.nan, dtype=np.float32)
    original[top:bottom, left:right] = restored
    return original, geometry
