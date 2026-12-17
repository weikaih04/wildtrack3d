"""Fixed 1008 letterbox / 72x72 metric-depth cache. NumPy-only exporter core.

RGB must first be in the saved VGGT frame coordinates, then receive this exact
resize and center padding. Source-video-to-saved-frame geometry stays explicit.
This cache cannot be reused with arbitrary random crops or a different grid.
"""
import math
import numpy as np

FORMAT = 'sav_metric_patch72_fp32_v1'


def preprocessing_spec(hw, image_size=1008, grid=72):
    h, w = map(int, hw)
    if min(h, w) <= 0 or image_size % grid:
        raise ValueError('invalid source/grid resolution')
    scale = image_size/max(h, w)
    rh, rw = (math.ceil(h*scale-.5), math.ceil(w*scale-.5))
    left, top = (image_size-rw)//2, (image_size-rh)//2
    return dict(source_hw=[h,w], resized_hw=[rh,rw], image_size=image_size,
                grid=grid, padding=[left,image_size-rw-left,top,image_size-rh-top],
                scale_xy=[rw/w,rh/h], interpolation='nearest',
                pooling='positive_finite_mean', missing_depth=-1.)


def convert_depth(depth, metric_scale, spec=None):
    """Apply metric scale exactly once, nearest resize, padding, valid mean.

    Returns FP32 camera-Z meters and uint8 valid counts (out of 14*14).
    Counts preserve the online coverage contract without an extra FP32 cache.
    """
    if depth.ndim != 2 or not np.isfinite(metric_scale) or metric_scale <= 0:
        raise ValueError('expected a 2D depth map and positive finite metric scale')
    spec = preprocessing_spec(depth.shape) if spec is None else spec
    if list(depth.shape) != spec['source_hw']:
        raise ValueError('depth shape changed within video')
    h,w = depth.shape
    rh,rw = spec['resized_hw']; size,grid = spec['image_size'],spec['grid']
    left,right,top,bottom = spec['padding']
    # Same nearest-neighbor index rule as torch interpolate(mode='nearest').
    ys = np.floor(np.arange(rh)*h/rh).astype(np.int64)
    xs = np.floor(np.arange(rw)*w/rw).astype(np.int64)
    metric = depth.astype(np.float32)*np.float32(metric_scale)
    resized = metric[ys[:,None],xs[None,:]]
    valid = np.isfinite(resized) & (resized > 0)
    values = np.zeros((size,size),np.float32)
    keep = np.zeros((size,size),np.uint8)
    values[top:top+rh,left:left+rw] = np.where(valid,resized,0)
    keep[top:top+rh,left:left+rw] = valid
    block = size//grid
    counts = keep.reshape(grid,block,grid,block).sum((1,3),dtype=np.uint16)
    sums = values.reshape(grid,block,grid,block).sum((1,3),dtype=np.float32)
    patch = np.full((grid,grid),-1,np.float32)
    np.divide(sums,counts,out=patch,where=counts>0)
    if block*block > 255:
        raise ValueError('uint8 coverage contract requires <=255 pixels per patch')
    return patch,counts.astype(np.uint8)


def transform_intrinsics(intrinsics, spec):
    k = np.array(intrinsics,dtype=np.float32,copy=True)
    sx,sy = spec['scale_xy']; left,_,top,_ = spec['padding']
    k[...,0,:] *= sx; k[...,1,:] *= sy
    k[...,0,2] += left; k[...,1,2] += top
    return k


class WeightedPatchPool:
    """Equivalent nearest-resize/valid-mean using separable integer weights.

    Each matrix element counts how often a source row/column is selected by
    nearest interpolation in one output patch. Padding contributes no counts.
    FP32 reduction order can differ from the dense reference; semantics and
    integer valid counts are identical. Use one BLAS thread per exporter worker.
    """
    def __init__(self, spec):
        self.spec = spec
        h, w = spec['source_hw']; rh, rw = spec['resized_hw']
        grid, size = spec['grid'], spec['image_size']
        block = size//grid
        if block*block > 255:
            raise ValueError('uint8 coverage contract requires <=255 pixels per patch')
        left, _, top, _ = spec['padding']
        self.wy = np.zeros((grid,h),np.float32)
        self.wx = np.zeros((grid,w),np.float32)
        np.add.at(self.wy, ((np.arange(rh)+top)//block,
                           np.floor(np.arange(rh)*h/rh).astype(np.int64)), 1)
        np.add.at(self.wx, ((np.arange(rw)+left)//block,
                           np.floor(np.arange(rw)*w/rw).astype(np.int64)), 1)

    def __call__(self, depth, metric_scale):
        if list(depth.shape) != self.spec['source_hw']:
            raise ValueError('depth shape changed within video')
        if not np.isfinite(metric_scale) or metric_scale <= 0:
            raise ValueError('positive finite metric scale required')
        metric = depth.astype(np.float32)*np.float32(metric_scale)
        valid = np.isfinite(metric) & (metric > 0)
        totals = (self.wy @ np.where(valid,metric,0)) @ self.wx.T
        counts = (self.wy @ valid.astype(np.float32)) @ self.wx.T
        patch = np.full(counts.shape,-1,np.float32)
        np.divide(totals,counts,out=patch,where=counts>0)
        return patch,counts.astype(np.uint8)


def vggt_rgb_spec(source_hw, saved_hw):
    """Reproduce production VGGT-Omega balanced(512, patch=16) geometry.

    The source annotation's scale-only affine is not sufficient for aspect
    ratios outside [0.5, 2]. Derive the exact integer center crop instead.
    JPEG recompression may differ; this specifies pixel geometry, not byte RGB.
    """
    h, w = map(int, source_hw)
    if min(h, w) <= 0:
        raise ValueError('invalid RGB dimensions')
    ch, cw = min(h, w*2), min(w, h*2)
    top, left = (h-ch)//2, (w-cw)//2
    ratio = ch/cw
    expected = [int(np.round(np.sqrt(1024*ratio)))*16,
                int(np.round(np.sqrt(1024/ratio)))*16]
    if list(saved_hw) != expected:
        raise ValueError(f'unknown VGGT RGB transform: {saved_hw} != {expected}')
    sh, sw = saved_hw
    affine = np.array([[sw/cw, 0, -left*sw/cw],
                       [0, sh/ch, -top*sh/ch], [0, 0, 1]], np.float64)
    return dict(source_hw=[h,w], crop_xyxy=[left,top,left+cw,top+ch],
                saved_hw=list(saved_hw), resize='PIL_BICUBIC',
                source_to_saved_affine=affine.tolist(),
                geometry_only=True)
