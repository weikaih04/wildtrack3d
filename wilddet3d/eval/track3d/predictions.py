"""Per-frame predictions of a prompted 3D tracker (``wt3d_pred`` v1).

One ``<video_id>.npz`` per video (or one jsonl for external methods) with, for every predicted
(frame_index, track_id): ``presence_score`` in [0, 1], an optional 3D box in the WildDet3D
convention (``center_cam``, ``dimensions`` [W, H, L], ``R_cam``) and an optional ``bbox2D``.
Frames or tracks without a prediction count as "predicted absent" (score 0, no box).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wilddet3d.wt3d import boxes as box_ops

SCHEMA = 'wt3d_pred'
SCHEMA_VERSION = 1


@dataclass
class VideoPrediction:
    video_id: str
    frame_index: np.ndarray          # [F'] int64, strictly increasing
    track_id: np.ndarray             # [N'] int64, unique
    presence_score: np.ndarray       # [F', N'] float32
    has_box3d: np.ndarray            # [F', N'] bool
    center_cam: np.ndarray           # [F', N', 3]
    dimensions: np.ndarray           # [F', N', 3] (W, H, L)
    R_cam: np.ndarray                # [F', N', 3, 3]
    bbox2D: np.ndarray | None = None  # [F', N', 4], -1 = none
    meta: dict = field(default_factory=dict)

    def check(self):
        F, N = len(self.frame_index), len(self.track_id)
        errors = []
        mask = np.asarray(self.has_box3d)
        if mask.dtype != np.bool_:
            if mask.dtype.kind not in 'iu' or not np.isin(mask, (0, 1)).all():
                raise ValueError(f'{self.video_id}: has_box3d must be boolean')
            self.has_box3d = mask.astype(bool)
        if self.frame_index.ndim != 1 or (np.diff(self.frame_index) <= 0).any():
            errors.append('frame_index must be strictly increasing')
        if len(set(self.track_id.tolist())) != N:
            errors.append('track_id must be unique')
        shapes = dict(presence_score=(F, N), has_box3d=(F, N), center_cam=(F, N, 3),
                      dimensions=(F, N, 3), R_cam=(F, N, 3, 3))
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                errors.append(f'{name} must have shape {shape}')
        if self.bbox2D is not None and self.bbox2D.shape != (F, N, 4):
            errors.append('bbox2D must have shape [F, N, 4]')
        if errors:
            raise ValueError(f'{self.video_id}: ' + '; '.join(errors))
        score = self.presence_score
        if not np.all(np.isnan(score) | ((score >= 0) & (score <= 1))):
            raise ValueError(f'{self.video_id}: presence_score must be in [0, 1] (NaN = none)')
        box = self.has_box3d
        if box.any():
            ok = (np.isfinite(self.center_cam[box]).all(-1) & np.isfinite(self.dimensions[box]).all(-1)
                  & (self.dimensions[box] > 0).all(-1) & box_ops.rotation_is_proper(self.R_cam[box], 1e-2))
            if not ok.all():
                raise ValueError(f'{self.video_id}: {int((~ok).sum())} predicted boxes are not finite, '
                                 'positive-size, proper-rotation boxes')
        return self


def empty(video_id, frame_index, track_ids, *, with_bbox2d=False):
    F, N = len(frame_index), len(track_ids)
    return VideoPrediction(
        video_id=video_id, frame_index=np.asarray(frame_index, np.int64), track_id=np.asarray(track_ids, np.int64),
        presence_score=np.zeros((F, N), np.float32), has_box3d=np.zeros((F, N), bool),
        center_cam=np.zeros((F, N, 3), np.float32), dimensions=np.ones((F, N, 3), np.float32),
        R_cam=np.broadcast_to(np.eye(3, dtype=np.float32), (F, N, 3, 3)).copy(),
        bbox2D=np.full((F, N, 4), -1., np.float32) if with_bbox2d else None)


def write_prediction(path, pred):
    pred.check()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(pred.meta, schema=SCHEMA, schema_version=SCHEMA_VERSION, video_id=pred.video_id)
    arrays = dict(frame_index=pred.frame_index.astype(np.int64), track_id=pred.track_id.astype(np.int64),
                  presence_score=pred.presence_score.astype(np.float32), has_box3d=pred.has_box3d.astype(bool),
                  center_cam=pred.center_cam.astype(np.float32), dimensions=pred.dimensions.astype(np.float32),
                  R_cam=pred.R_cam.astype(np.float32))
    if pred.bbox2D is not None:
        arrays['bbox2D'] = pred.bbox2D.astype(np.float32)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, meta_json=np.array(json.dumps(meta, sort_keys=True)), **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def read_prediction(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta_json'].item()))
        if meta.get('schema') != SCHEMA or meta.get('schema_version') != SCHEMA_VERSION:
            raise ValueError(f'{path} is not a {SCHEMA} v{SCHEMA_VERSION} file')
        arrays = {k: archive[k] for k in archive.files if k != 'meta_json'}
    return VideoPrediction(video_id=meta['video_id'], meta=meta, bbox2D=arrays.pop('bbox2D', None), **arrays).check()


def read_predictions(source):
    """Directory of ``<video_id>.npz`` or a jsonl file -> {video_id: VideoPrediction}."""
    source = Path(source)
    if source.is_dir():
        out = {}
        for path in sorted(source.glob('*.npz')):
            pred = read_prediction(path)
            out[pred.video_id] = pred
        return out
    return from_jsonl(source)


def from_jsonl(path):
    """Rows {video_id, frame_index, track_id, presence_score, [center_cam, dimensions, R_cam], [bbox2D]}."""
    rows = defaultdict(list)
    with open(path) as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                rows[row['video_id']].append(row)
    out = {}
    for video_id, items in rows.items():
        frames = sorted({int(r['frame_index']) for r in items})
        tracks = sorted({int(r['track_id']) for r in items})
        with_2d = any('bbox2D' in r for r in items)
        pred = empty(video_id, frames, tracks, with_bbox2d=with_2d)
        fpos, tpos = {f: i for i, f in enumerate(frames)}, {t: i for i, t in enumerate(tracks)}
        seen = set()
        for r in items:
            i, j = fpos[int(r['frame_index'])], tpos[int(r['track_id'])]
            if (i, j) in seen:
                raise ValueError(f'{video_id}: duplicate prediction for frame {r["frame_index"]} track {r["track_id"]}')
            seen.add((i, j))
            pred.presence_score[i, j] = float(r['presence_score'])
            if r.get('center_cam') is not None:
                pred.has_box3d[i, j] = True
                pred.center_cam[i, j] = r['center_cam']
                pred.dimensions[i, j] = r['dimensions']
                pred.R_cam[i, j] = r['R_cam']
            if with_2d and r.get('bbox2D') is not None:
                pred.bbox2D[i, j] = r['bbox2D']
        out[video_id] = pred.check()
    return out


@dataclass
class Aligned:
    """Predictions on the GT grid [F, N] (GT frame rows x GT track columns)."""
    score: np.ndarray
    has_box3d: np.ndarray
    center_cam: np.ndarray
    dimensions: np.ndarray
    R_cam: np.ndarray
    bbox2D: np.ndarray
    unmatched_tracks: list
    covered: np.ndarray


def align(pred, video):
    """Place a VideoPrediction on a GT video's frame/track grid; missing entries = absent."""
    F, N = video.num_frames, video.num_tracks
    out = Aligned(score=np.zeros((F, N), np.float64), has_box3d=np.zeros((F, N), bool),
                  center_cam=np.zeros((F, N, 3)), dimensions=np.ones((F, N, 3)),
                  R_cam=np.broadcast_to(np.eye(3), (F, N, 3, 3)).copy(), bbox2D=np.full((F, N, 4), -1.),
                  unmatched_tracks=[], covered=np.zeros((F, N), bool))
    if pred is None:
        return out
    gt_rows = {int(f): i for i, f in enumerate(video.arrays['frame_index'])}
    gt_cols = {int(t): j for j, t in enumerate(video.track_ids)}
    rows = np.array([gt_rows.get(int(f), -1) for f in pred.frame_index])
    cols = np.array([gt_cols.get(int(t), -1) for t in pred.track_id])
    out.unmatched_tracks = [int(t) for t, c in zip(pred.track_id, cols) if c < 0]
    ri, ci = np.flatnonzero(rows >= 0), np.flatnonzero(cols >= 0)
    if not len(ri) or not len(ci):
        return out
    R_, C_ = np.ix_(rows[ri], cols[ci])
    P_, Q_ = np.ix_(ri, ci)
    score = pred.presence_score[P_, Q_].astype(np.float64)
    out.score[R_, C_] = np.nan_to_num(score, nan=0.)
    out.covered[R_, C_] = ~np.isnan(score)
    out.has_box3d[R_, C_] = pred.has_box3d[P_, Q_]
    out.center_cam[R_, C_] = pred.center_cam[P_, Q_]
    out.dimensions[R_, C_] = pred.dimensions[P_, Q_]
    out.R_cam[R_, C_] = pred.R_cam[P_, Q_]
    if pred.bbox2D is not None:
        out.bbox2D[R_, C_] = pred.bbox2D[P_, Q_]
    return out
