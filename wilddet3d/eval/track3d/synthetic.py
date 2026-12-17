"""Deterministic synthetic WT3D-Video scenes for tests (format, metrics, evaluator, visuals)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wilddet3d.wt3d import boxes as box_ops
from wilddet3d.wt3d.schema import ABSENT, PRESENT, SOURCE, UNKNOWN, empty_track_arrays



def default_K(width, height):
    """Pinhole intrinsics with a ~65 degree horizontal field of view, principal point centred."""
    f = 500./640.*width
    return np.array([[f, 0., width/2], [0., f, height/2], [0., 0., 1.]], np.float32)


def rotation_yaw(yaw, pitch=0.):
    """Proper rotation: yaw about camera y (down), then a small pitch about x."""
    return (Rotation.from_euler('x', pitch)*Rotation.from_euler('y', yaw)).as_matrix()


def make_tracks(num_frames, num_tracks, seed=0, fps=10.):
    """Smooth trajectories in front of the camera: (center [F,N,3], dims [F,N,3], R [F,N,3,3])."""
    rng = np.random.default_rng(seed)
    t = np.arange(num_frames)/fps
    center = np.zeros((num_frames, num_tracks, 3))
    dims = np.zeros((num_frames, num_tracks, 3))
    R = np.zeros((num_frames, num_tracks, 3, 3))
    for j in range(num_tracks):
        start = np.array([rng.uniform(-2.5, 2.5), rng.uniform(-0.5, 1.0), rng.uniform(5., 12.)])
        velocity = np.array([rng.uniform(-0.8, 0.8), 0., rng.uniform(-0.6, 0.6)])
        size = np.array([rng.uniform(0.4, 2.0), rng.uniform(0.4, 1.8), rng.uniform(0.6, 4.0)])
        yaw0, yaw_rate = rng.uniform(-np.pi, np.pi), rng.uniform(-0.4, 0.4)
        for f in range(num_frames):
            center[f, j] = start + velocity*t[f]
            dims[f, j] = size
            R[f, j] = rotation_yaw(yaw0 + yaw_rate*t[f], pitch=0.05*np.sin(t[f]))
    return center, dims, R


def make_video(*, video_id='synthetic_000', dataset='synthetic', split='test', num_frames=12, num_tracks=3,
               width=640, height=480, fps=10., seed=0, K=None, frame_root=None, occlude=True,
               unknown_tail=0, tracks=None):
    """(meta, arrays) of a valid video; with ``frame_root`` also writes PNG frames there.

    ``frame_root`` is the WT3D_ROOT root used to resolve ``frame_path``. Each track is occluded
    (ABSENT, no tight box) on frame 3 when ``occlude``; the last ``unknown_tail`` frames have
    UNKNOWN presence.
    """
    K = default_K(width, height) if K is None else np.asarray(K, np.float32)
    center, dims, R = tracks if tracks is not None else make_tracks(num_frames, num_tracks, seed, fps)
    num_frames, num_tracks = center.shape[:2]
    arrays = empty_track_arrays(num_frames, num_tracks)
    proj, trunc, truncation = box_ops.box2d_from_3d(center, dims, R, K, width, height)
    arrays.update(center_cam=center.astype(np.float32), dimensions=dims.astype(np.float32),
                  R_cam=R.astype(np.float32), bbox2D_proj=proj, bbox2D_trunc=trunc, truncation=truncation)
    visible = box_ops.box_present(trunc) & (center[..., 2] > box_ops.NEAR_PLANE)
    presence = np.where(visible, PRESENT, ABSENT).astype(np.int8)
    if occlude and num_frames > 4:
        presence[3] = np.where(visible[3], ABSENT, presence[3])
    if unknown_tail:
        presence[-unknown_tail:] = UNKNOWN
    tight = np.where((presence == PRESENT)[..., None], trunc, -1.).astype(np.float32)
    arrays.update(presence=presence, bbox2D_tight=tight,
                  visibility=np.where(presence == PRESENT, 1., np.where(presence == ABSENT, 0., -1.)).astype(np.float32))
    arrays['valid3D'] = np.ones((num_frames, num_tracks), bool)
    arrays['valid3D_components'] = np.ones((num_frames, num_tracks, 4), bool)
    arrays['box3d_source'] = np.full((num_frames, num_tracks), SOURCE['manual'], np.uint8)
    frames = np.arange(num_frames, dtype=np.int64)*3
    native_fps = fps*3
    arrays.update(frame_index=frames, timestamp_s=frames/native_fps, K=np.asarray(K, np.float32))
    meta_tracks = []
    for j in range(num_tracks):
        rows = np.flatnonzero(presence[:, j] == PRESENT)
        if not len(rows):
            raise ValueError('synthetic track is never visible; change the seed')
        meta_tracks.append(dict(track_id=10+j, category_name=f'object_{j}', rigid=True, symmetry=None,
                                prompt=dict(frame_index=int(frames[rows[0]]), source='bbox2D_tight',
                                            bbox2D=[float(v) for v in tight[rows[0], j]])))
    paths = [f'synthetic/{video_id}/{int(f):06d}.png' for f in frames]
    meta = dict(schema='wt3d_video', schema_version=1, video_id=video_id, dataset=dataset, split=split,
                license='synthetic (tests)', gt_quality='synthetic',
                source=dict(kind='frames', width=width, height=height, native_fps=native_fps, time_base='native_fps'),
                camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='none'),
                tracks=meta_tracks, modalities={}, provenance=dict(converter='wilddet3d.eval.track3d.synthetic', seed=seed))
    arrays['frame_path'] = np.array(paths)
    if frame_root is not None:
        render_frames(meta, arrays, Path(frame_root))
    return meta, arrays


def render_frames(meta, arrays, root):
    """Write simple PNGs: grey background with each visible box's projected footprint filled."""
    import cv2

    width, height = meta['source']['width'], meta['source']['height']
    for f, rel in enumerate(arrays['frame_path']):
        image = np.full((height, width, 3), 90, np.uint8)
        image[height//2:] = 60
        for j in range(arrays['presence'].shape[1]):
            if arrays['presence'][f, j] != PRESENT:
                continue
            c = box_ops.corners(arrays['center_cam'][f, j], arrays['dimensions'][f, j], arrays['R_cam'][f, j])
            if (c[:, 2] <= box_ops.NEAR_PLANE).any():
                continue
            uv = box_ops.project(arrays['K'], c).astype(np.int32)
            shade = 120 + 40*(j % 3)
            cv2.fillConvexPoly(image, cv2.convexHull(uv), (shade, 200-30*j, 140))
        path = Path(root)/str(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image[..., ::-1])
