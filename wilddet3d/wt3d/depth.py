"""Depth for WT3D-Video, stored in the training format ``wildtrack_native_centerpad_depth_v2``.

Every dataset's depth (dense sensor depth, rendered GT depth or sparse LiDAR) is first registered
to the original RGB pixels as an FP32 metric camera-Z map (NaN = no observation), then pooled by
the exact function the training cache uses (``pool_original_depth``): nearest resize to the
WildDet center-pad geometry and 14x14 valid-mean pooling to 72x72. The result is readable by
``wilddet3d.data.native_depth_cache.read_native_depth``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from wilddet3d.data.native_depth_cache import FORMAT, pool_original_depth
from wilddet3d.data.native_preprocessing import centerpad_preprocessing

from .boxes import project


def points_to_depth(points_cam, K, height, width, *, min_depth=1e-3):
    """Camera points [M, 3] -> FP32 [H, W] nearest-z depth (NaN where nothing projects).

    A point at continuous pixel (u, v) lands in pixel (floor(v), floor(u)), consistent with the
    pixel-edge convention of all WT3D 2D boxes. Points with z <= min_depth are dropped.
    """
    points = np.asarray(points_cam, np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(1) & (points[:, 2] > min_depth)]
    depth = np.full(height*width, np.inf)
    if len(points):
        uv = project(K, points)
        cols, rows = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        np.minimum.at(depth, rows[inside]*width+cols[inside], points[inside, 2])
    depth[~np.isfinite(depth)] = np.nan
    return depth.reshape(height, width).astype(np.float32)


def write_depth_cache(path, video_id, frames, depth_maps, source_hw, *, source):
    """Pool registered depth maps and write one ``wildtrack_native_centerpad_depth_v2`` file.

    ``frames``: source frame indices (strictly increasing); ``depth_maps``: iterable of FP32
    [H, W] metric camera-Z maps aligned to the original RGB (NaN/<=0 invalid); ``source``:
    JSON-serialisable provenance (sensor, registration, raw files).
    """
    frames = [int(f) for f in frames]
    if not frames or frames[0] < 0 or any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError('depth frames must be nonnegative and strictly increasing')
    spec = centerpad_preprocessing([int(source_hw[0]), int(source_hw[1])])
    from .full_depth import capture_env     # tee into full-resolution PNGs when WT3D_FULL_DEPTH_WRITE is set
    depth_maps, finish_full_depth = capture_env(path, video_id, frames, depth_maps, source_hw, source)
    patches, coverage = [], []
    for depth in depth_maps:
        depth = np.asarray(depth, np.float32)
        if depth.shape != tuple(spec['source_hw']):
            raise ValueError(f'depth map {depth.shape} is not registered to RGB {spec["source_hw"]}')
        d, c = pool_original_depth(depth, spec['source_hw'], preprocessing=spec)
        patches.append(d)
        coverage.append(c)
    if len(patches) != len(frames):
        raise ValueError('one depth map per frame is required')
    meta = dict(format=FORMAT, video_id=video_id, units='camera_z_meters', preprocessing=spec,
                resize='nearest_depth_and_validity_then_center_pad_invalid', pooling='valid_mean_14x14',
                source=source,
                source_record_sha256=hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, meta_json=np.array(json.dumps(meta, sort_keys=True)),
                                source_frame_indices=np.asarray(frames, np.int64),
                                depth_patch=np.stack(patches).astype(np.float32),
                                depth_coverage=np.stack(coverage).astype(np.float32))
        os.replace(temporary, path)
        if finish_full_depth is not None:       # the full-depth meta.json only once the cache exists
            finish_full_depth()
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cov = np.stack(coverage)
    return dict(path=str(path), sha256=digest, bytes=path.stat().st_size, format=FORMAT,
                mean_coverage=float(cov.mean()), frames_with_depth=int((cov.reshape(len(cov), -1).max(1) > 0).sum()))


def read_depth_cache(path):
    """(meta, source_frame_indices, depth_patch, depth_coverage) without geometry checks."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta_json'].item()))
        return meta, archive['source_frame_indices'], archive['depth_patch'], archive['depth_coverage']
