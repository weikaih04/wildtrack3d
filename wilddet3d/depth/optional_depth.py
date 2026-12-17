"""Boxer-inspired patch depth conditioning, with no learned depth backbone.

Reference: facebookresearch/boxer, 1f86542dc342a4b1d474c87c97c5d1d6566d9148,
BoxerNet.encode / sdp_to_patches. The release uses valid MEAN pooling and -1
for missing patches. This implementation consumes aligned camera-Z depth in
meters directly. Camera-frame ray directions replace Boxer's gravity-aligned
Pluecker rays; no pose or static-scene assumption is made.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def collate_depth_observations(samples, images):
    """Stack explicit aligned observations; missing samples stay missing.

    Never read depth_maps/depth_gt supervision fields. A training data transform
    may explicitly create depth_input from its chosen sensor/synthetic source.
    """
    if all(s.get('depth_input') is None and s.get('depth_input_valid') is None for s in samples):
        return None, None
    values, masks = [], []
    h, w = images.shape[-2:]
    for sample in samples:
        d, valid = sample.get('depth_input'), sample.get('depth_input_valid')
        if d is None:
            if valid is not None:
                raise ValueError('depth_input_valid requires depth_input')
            values.append(images.new_zeros(1, h, w, dtype=torch.float32))
            masks.append(images.new_zeros(1, h, w, dtype=torch.bool))
            continue
        d = torch.as_tensor(d, device=images.device, dtype=torch.float32)
        while d.ndim > 2 and d.shape[0] == 1:
            d = d.squeeze(0)
        if d.shape != (h, w):
            raise ValueError('depth_input must align with transformed RGB')
        keep = torch.isfinite(d) & (d > 0)
        if valid is not None:
            valid = torch.as_tensor(valid, device=images.device, dtype=torch.bool)
            while valid.ndim > 2 and valid.shape[0] == 1:
                valid = valid.squeeze(0)
            if valid.shape != d.shape:
                raise ValueError('depth_input_valid shape mismatch')
            keep &= valid
        values.append(torch.where(keep, d, 0).unsqueeze(0))
        masks.append(keep.unsqueeze(0))
    return torch.stack(values), torch.stack(masks)


def patch_depth(depth, valid, reference, image_hw, padding=None):
    """Return mean depth and coverage on reference's grid; never modify input."""
    b, _, h, w = reference.shape
    if depth is None:
        if valid is not None:
            raise ValueError("depth_valid requires depth_input")
        return reference.new_full((b, 1, h, w), -1, dtype=torch.float32), reference.new_zeros((b, 1, h, w), dtype=torch.float32)
    depth = depth.unsqueeze(1) if depth.ndim == 3 else depth
    if depth.shape != (b, 1, *image_hw):
        raise ValueError("depth must align with the cropped/resized/padded RGB image")
    depth = depth.to(device=reference.device, dtype=torch.float32)
    keep = torch.isfinite(depth) & (depth > 0)
    if valid is not None:
        valid = valid.unsqueeze(1) if valid.ndim == 3 else valid
        if valid.shape != depth.shape:
            raise ValueError("depth_valid shape must match depth")
        keep = keep & valid.to(device=depth.device, dtype=torch.bool)
    if padding is not None:
        if len(padding) != b:
            raise ValueError("padding must contain one entry per image")
        for i, offsets in enumerate(padding):
            if offsets is None:
                continue
            left, right, top, bottom = map(int, offsets)
            ih, iw = image_hw
            if min(left, right, top, bottom) < 0 or left + right >= iw or top + bottom >= ih:
                raise ValueError("invalid image padding")
            keep[i, :, :top] = False
            keep[i, :, ih-bottom:] = False
            keep[i, :, :, :left] = False
            keep[i, :, :, iw-right:] = False
    coverage = F.adaptive_avg_pool2d(keep.float(), (h, w))
    total = F.adaptive_avg_pool2d(torch.where(keep, depth, 0), (h, w))
    mean = torch.where(coverage > 0, total / coverage.clamp_min(1e-12), -1)
    return mean, coverage  # Preserve metric observations in FP32, even under AMP.


def encode_patch_depth(depth):
    """Fixed log1p(z / 1 meter); invalid observations contribute exactly zero.

    Only the computation uses this encoding. Persistent observations stay in
    FP32 camera-Z meters with -1 for missing. No per-frame statistics or learned
    normalization change the meaning of a depth value across time.
    """
    depth = depth.float()
    valid = torch.isfinite(depth) & (depth > 0)
    return torch.log1p(torch.where(valid, depth, 0))


def prepooled_depth(depth, coverage, reference, image_hw, preprocessing, preprocessing_validator=None):
    """Validate an already pooled observation without upsampling or pooling twice.

    The cache's complete spatial fingerprint is required: a 72-square array
    alone does not establish which RGB crop its patches correspond to.
    """
    from wilddet3d.data.patch_depth_cache import preprocessing_spec
    if not isinstance(preprocessing, dict) or 'source_hw' not in preprocessing:
        raise ValueError('prepooled depth requires the preprocessing fingerprint')
    b, _, h, w = reference.shape
    if h != w or tuple(image_hw) != (preprocessing.get('image_size'),) * 2:
        raise ValueError('prepooled depth image/grid fingerprint mismatch')
    if preprocessing_validator is None:
        expected = preprocessing_spec(preprocessing['source_hw'], image_size=image_hw[0], grid=h)
        if preprocessing != expected:
            raise ValueError('prepooled depth preprocessing fingerprint mismatch')
    else:
        preprocessing_validator(preprocessing)
        if preprocessing.get('grid') != h:
            raise ValueError('prepooled depth grid fingerprint mismatch')
    shape = (b, 1, h, w)
    if depth is None or coverage is None or depth.shape != shape or coverage.shape != shape:
        raise ValueError('prepooled depth and coverage must match [B,1,Hpatch,Wpatch]')
    if depth.dtype != torch.float32 or coverage.dtype != torch.float32:
        raise ValueError('prepooled depth and coverage must preserve FP32')
    depth = depth.to(device=reference.device)
    coverage = coverage.to(device=reference.device)
    if (not torch.isfinite(depth).all() or not torch.isfinite(coverage).all()
            or (coverage < 0).any() or (coverage > 1).any()):
        raise ValueError('nonfinite depth or invalid patch coverage')
    if ((coverage == 0) & (depth != -1)).any() or ((coverage > 0) & (depth <= 0)).any():
        raise ValueError('prepooled depth/coverage validity mismatch')
    return depth, coverage


def patch_rays(intrinsics, reference, image_hw):
    """Unit camera rays at grid-cell centers; intrinsics use input RGB pixels."""
    b, _, h, w = reference.shape
    if intrinsics is None or intrinsics.shape != (b, 3, 3):
        raise ValueError("camera intrinsics [B,3,3] are required when with_rays=True")
    k = intrinsics.to(device=reference.device, dtype=torch.float32)
    if not torch.isfinite(k).all() or (k[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("intrinsics must be finite with positive focal lengths")
    y, x = torch.meshgrid(
        (torch.arange(h, device=k.device).float()+.5) * image_hw[0]/h,
        (torch.arange(w, device=k.device).float()+.5) * image_hw[1]/w,
        indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x))).flatten(1)
    rays = torch.linalg.solve(k, pixels.unsqueeze(0).expand(b, -1, -1))
    return F.normalize(rays, dim=1).reshape(b, 3, h, w).to(reference.dtype)


class OptionalDepthFusion(nn.Module):
    """Fixed visual identity plus a zero-initialized, bias-free depth residual.

    Equivalent to concat projection [I, W_depth], with I fixed. The only learned
    depth map is W_depth * log1p(z / 1m); there is no gate or visual remapping.

    Whole-frame dropout is training-only. For contiguous/whole-video missing
    depth, the data pipeline must supply missing observations for those frames.
    No depth_gt fallback is allowed: targets and optional inputs are separate.
    """
    def __init__(self, visual_dim=256, with_rays=False, depth_dropout=0.5):
        super().__init__()
        if not 0 <= depth_dropout <= 1:
            raise ValueError("depth_dropout must be in [0,1]")
        self.visual_dim = visual_dim
        self.with_rays = with_rays
        self.depth_dropout = depth_dropout
        self.depth_proj = nn.Conv2d(1, visual_dim, 1, bias=False)
        nn.init.zeros_(self.depth_proj.weight)
        # Optional legacy camera conditioning is separate from the depth branch;
        # the chosen image/video configuration uses the existing 3D ray head.
        self.ray_proj = nn.Conv2d(3, visual_dim, 1, bias=False) if with_rays else None
        if self.ray_proj is not None:
            nn.init.zeros_(self.ray_proj.weight)

    def prepare(self, reference, depth=None, valid=None, *, image_hw, padding=None,
                drop=None, depth_patch=None, coverage=None, preprocessing=None,
                preprocessing_validator=None):
        """Pool once; return the exact observation used for fusion AND caching."""
        if depth_patch is not None:
            if depth is not None or valid is not None or padding is not None:
                raise ValueError('dense and prepooled depth inputs are mutually exclusive')
            d, coverage = prepooled_depth(depth_patch, coverage, reference, image_hw, preprocessing,
                                        preprocessing_validator)
        else:
            if coverage is not None or preprocessing is not None:
                raise ValueError('coverage/fingerprint require prepooled depth')
            d, coverage = patch_depth(depth, valid, reference, image_hw, padding)
        if drop is None and self.training and self.depth_dropout:
            drop = torch.rand((reference.shape[0], 1, 1, 1), device=reference.device) < self.depth_dropout
        if drop is not None:
            d = torch.where(drop, -1., d)
            coverage = torch.where(drop, 0., coverage)
        return d, coverage

    def fuse_patch(self, feature, depth_patch, *, intrinsics=None, image_hw):
        if feature.ndim != 4 or feature.shape[1] != self.visual_dim:
            raise ValueError("expected visual features [B,C,H,W]")
        if depth_patch.shape != (feature.shape[0], 1, *feature.shape[-2:]):
            raise ValueError("patch depth must match the visual feature grid")
        if not torch.isfinite(depth_patch).all():
            raise ValueError("patch depth must use -1 for invalid observations")
        encoded = encode_patch_depth(depth_patch).to(feature.dtype)
        delta = self.depth_proj(encoded)
        if self.with_rays:
            delta = delta + self.ray_proj(patch_rays(intrinsics, feature, image_hw))
        observer = getattr(self, '_fusion_observer', None)
        if observer is not None:
            observer(feature, self.depth_proj(encoded) if self.with_rays else delta, encoded)
        return feature + delta

    def forward(self, visual_feats, depth=None, valid=None, *, intrinsics=None,
                image_hw, padding=None):
        if not visual_feats:
            raise ValueError("at least one visual feature map is required")
        # One dropout decision per image, shared across pyramid levels.
        drop = torch.zeros((visual_feats[0].shape[0], 1, 1, 1),
                           device=visual_feats[0].device, dtype=torch.bool)
        if self.training and self.depth_dropout:
            drop = torch.rand(drop.shape, device=drop.device) < self.depth_dropout
        outputs = []
        for feature in visual_feats:
            d, _ = self.prepare(feature, depth, valid, image_hw=image_hw, padding=padding, drop=drop)
            outputs.append(self.fuse_patch(feature, d, intrinsics=intrinsics, image_hw=image_hw))
        return outputs
