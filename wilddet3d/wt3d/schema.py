"""WT3D-Video v1: one ``.npz`` per video plus ``index.jsonl`` (docs/TRACK3D_EVAL_DESIGN.md §2).

Every file holds ``meta_json`` (video/track metadata), frame arrays ``[F, ...]`` and per-track
arrays ``[F, N, ...]`` whose names and meanings are WildDet3D's annotation fields. ``write_video``
normalizes dtypes, fills optional fields with their documented defaults and refuses to write a
file that fails ``validate``. Paths inside a file are relative to the benchmark root ``WT3D_ROOT``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import boxes as box_ops

from ..paths import ws

SCHEMA = 'wt3d_video'
SCHEMA_VERSION = 1
DEFAULT_ROOT = ws('data/wt3d')
PRESENT, ABSENT, UNKNOWN = 1, 0, -1
SOURCE = {'none': 0, 'measured': 1, 'interpolated': 2, 'smoothed': 3, 'manual': 4}
GT_QUALITY = ('human', 'pseudo', 'synthetic')
COMPONENTS = ('center', 'depth', 'dimensions', 'rotation')
BOX2D_FIELDS = ('bbox2D_tight', 'bbox2D_proj', 'bbox2D_trunc')
ROTATION_TOL = 1e-3

# name -> (dtype, trailing shape, default fill or None when required)
TRACK_FIELDS = {
    'presence': (np.int8, (), None),
    'center_cam': (np.float32, (3,), 0.),
    'dimensions': (np.float32, (3,), 0.),
    'R_cam': (np.float32, (3, 3), 'identity'),
    'valid3D': (np.bool_, (), None),
    'valid3D_components': (np.bool_, (4,), None),
    'box3d_source': (np.uint8, (), None),
    'bbox2D_tight': (np.float32, (4,), -1.),
    'bbox2D_proj': (np.float32, (4,), -1.),
    'bbox2D_trunc': (np.float32, (4,), -1.),
    'visibility': (np.float32, (), -1.),
    'truncation': (np.float32, (), -1.),
    'behind_camera': (np.bool_, (), False),
    'ignore': (np.bool_, (), False),
    'lidar_pts': (np.int32, (), -1),
    'depth_error': (np.float32, (), -1.),
    'segment_id': (np.int32, (), -1),
    'rotation_valid': (np.bool_, (), 'rotation_component'),
}
FRAME_FIELDS = {'frame_index': np.int64, 'timestamp_s': np.float64}
OPTIONAL_FRAME_FIELDS = ('world_from_camera', 'frame_path', 'camera_valid')
MASK_FIELDS = ('mask_rle', 'mask_index')
KNOWN_FIELDS = (set(TRACK_FIELDS) | set(FRAME_FIELDS) | set(OPTIONAL_FRAME_FIELDS)
                | set(MASK_FIELDS) | {'K', 'meta_json'})
# 'native_fps': timestamp_s = frame_index / native_fps exactly; 'sensor': device timestamps;
# 'nominal': the source has no timestamps, timestamp_s = frame_index / native_fps with an assumed rate.
TIME_BASES = ('native_fps', 'sensor', 'nominal')
TAR_SEP = '::'   # frame_path '<archive>.tar|.zip::<member>': a frame stored inside a tar or zip (read in place)
SAFE_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$')


class ValidationError(ValueError):
    """A WT3D-Video file violates the format; ``errors`` lists every violation found."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__('; '.join(self.errors[:8]) + (' …' if len(self.errors) > 8 else ''))


@dataclass
class Report:
    errors: list = field(default_factory=list)
    warnings: Counter = field(default_factory=Counter)
    examples: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)

    def error(self, message):
        self.errors.append(message)

    def warn(self, key, count=1, example=None):
        if count:
            self.warnings[key] += int(count)
            if example is not None and key not in self.examples:
                self.examples[key] = example

    def to_json(self):
        return dict(errors=self.errors, warnings=dict(self.warnings), examples=self.examples, stats=self.stats)


@dataclass(frozen=True)
class Video:
    meta: dict
    arrays: dict
    path: Path | None = None

    @property
    def video_id(self):
        return self.meta['video_id']

    @property
    def num_frames(self):
        return len(self.arrays['frame_index'])

    @property
    def num_tracks(self):
        return len(self.meta['tracks'])

    @property
    def track_ids(self):
        return [t['track_id'] for t in self.meta['tracks']]

    @property
    def image_hw(self):
        return self.meta['source']['height'], self.meta['source']['width']

    def K(self, t=None):
        K = self.arrays['K']
        if K.ndim == 2:
            return K
        if t is None:
            raise ValueError('per-frame intrinsics need a frame row')
        return K[t]

    def row(self, frame_index):
        rows = np.flatnonzero(self.arrays['frame_index'] == frame_index)
        if len(rows) != 1:
            raise KeyError(f'frame {frame_index} is not stored in {self.video_id}')
        return int(rows[0])

    def column(self, track_id):
        ids = self.track_ids
        if track_id not in ids:
            raise KeyError(f'track {track_id} is not in {self.video_id}')
        return ids.index(track_id)


def data_root():
    """The WT3D root: ``$WT3D_ROOT`` (old name ``$WT3D_BENCH_ROOT`` still honoured), else ``DEFAULT_ROOT``."""
    return Path(os.environ.get('WT3D_ROOT') or os.environ.get('WT3D_BENCH_ROOT') or DEFAULT_ROOT)


def resolve(path, root=None):
    """BENCH-relative (or absolute) path -> absolute Path."""
    path = Path(path)
    return path if path.is_absolute() else Path(root or data_root())/path


def sha256_file(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def empty_track_arrays(num_frames, num_tracks):
    """Arrays for F frames x N tracks: UNKNOWN presence, invalid 3D, missing 2D, defaults.

    ``rotation_valid`` is left out: unless a converter sets it, ``normalize_arrays`` derives it from
    the final rotation component.
    """
    out = {}
    for name, (dtype, tail, default) in TRACK_FIELDS.items():
        shape = (num_frames, num_tracks, *tail)
        if default == 'rotation_component':
            continue
        if name == 'presence':
            out[name] = np.full(shape, UNKNOWN, dtype)
        elif name == 'R_cam':
            out[name] = np.broadcast_to(np.eye(3, dtype=dtype), shape).copy()
        elif default is None:
            out[name] = np.zeros(shape, dtype)
        else:
            out[name] = np.full(shape, default, dtype)
    return out


def _cast(name, value, dtype):
    array = np.asarray(value)
    target = np.dtype(dtype)
    if target == np.bool_:
        if array.dtype != np.bool_:
            raise ValidationError([f'{name} must be boolean, got {array.dtype}'])
        return array
    if target.kind == 'f':
        if array.dtype.kind not in 'fiu':
            raise ValidationError([f'{name} must be numeric, got {array.dtype}'])
        return array.astype(target, copy=False)
    if target.kind in 'iu':
        if array.dtype.kind not in 'iu':
            raise ValidationError([f'{name} must be an integer array, got {array.dtype}'])
        info = np.iinfo(target)
        if array.size and (array.min() < info.min or array.max() > info.max):
            raise ValidationError([f'{name} values do not fit {target}'])
        return array.astype(target, copy=False)
    return array


def normalize_arrays(arrays, num_tracks=None):
    """Cast to canonical dtypes (same kind only) and fill optional per-track defaults."""
    arrays = dict(arrays)
    unknown = set(arrays) - KNOWN_FIELDS
    if unknown:
        raise ValidationError([f'unknown array fields: {sorted(unknown)}'])
    for name, dtype in FRAME_FIELDS.items():
        if name not in arrays:
            raise ValidationError([f'missing required frame array {name}'])
        arrays[name] = _cast(name, arrays[name], dtype)
    if 'K' not in arrays:
        raise ValidationError(['missing intrinsics K'])
    arrays['K'] = _cast('K', arrays['K'], np.float32)
    if 'world_from_camera' in arrays:
        arrays['world_from_camera'] = _cast('world_from_camera', arrays['world_from_camera'], np.float32)
    if 'camera_valid' in arrays:
        arrays['camera_valid'] = _cast('camera_valid', arrays['camera_valid'], np.bool_)
    if 'frame_path' in arrays:
        paths = np.asarray(arrays['frame_path'])
        if paths.dtype.kind != 'U':
            raise ValidationError(['frame_path must be a unicode string array'])
        arrays['frame_path'] = paths
    num_frames = len(arrays['frame_index'])
    if num_tracks is None:
        num_tracks = np.asarray(arrays['presence']).shape[1] if 'presence' in arrays else 0
    defaults = empty_track_arrays(num_frames, num_tracks)
    for name, (dtype, _, default) in TRACK_FIELDS.items():
        if name in arrays:
            arrays[name] = _cast(name, arrays[name], dtype)
        elif default is None:
            raise ValidationError([f'missing required track array {name}'])
        elif default == 'rotation_component':   # rotation supervision = the rotation component unless restricted
            arrays[name] = np.asarray(arrays['valid3D_components'], np.bool_)[..., 3].copy()
        else:
            arrays[name] = defaults[name]
    # rotation supervision never outlives the rotation component (e.g. after editing a loaded video)
    if arrays['rotation_valid'].shape == arrays['valid3D_components'].shape[:-1]:   # else: shape error in validate
        arrays['rotation_valid'] = arrays['rotation_valid'] & arrays['valid3D_components'][..., 3]
    if any(k in arrays for k in MASK_FIELDS):
        if not all(k in arrays for k in MASK_FIELDS):
            raise ValidationError(['mask_rle and mask_index must be stored together'])
        arrays['mask_rle'] = _cast('mask_rle', arrays['mask_rle'], np.uint8)
        arrays['mask_index'] = _cast('mask_index', arrays['mask_index'], np.int64)
    return arrays


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def _check_meta(meta, report):
    required = ('schema', 'schema_version', 'video_id', 'dataset', 'split', 'license', 'gt_quality',
                'source', 'camera', 'tracks', 'modalities', 'provenance')
    missing = [k for k in required if k not in meta]
    if missing:
        report.error(f'meta is missing {missing}')
        return False
    if meta['schema'] != SCHEMA or meta['schema_version'] != SCHEMA_VERSION:
        report.error('meta schema/schema_version mismatch')
    if not isinstance(meta['video_id'], str) or not SAFE_ID.match(meta['video_id']):
        report.error('video_id must be one safe filename component')
    for key in ('dataset', 'split', 'license'):
        if not isinstance(meta[key], str) or not meta[key]:
            report.error(f'meta.{key} must be a non-empty string')
    if meta['gt_quality'] not in GT_QUALITY:
        report.error(f'gt_quality must be one of {GT_QUALITY}')
    source = meta['source']
    if not isinstance(source, dict):
        report.error('meta.source must be an object')
        return False
    if source.get('kind') not in ('video', 'frames'):
        report.error("source.kind must be 'video' or 'frames'")
    for key in ('width', 'height'):
        if type(source.get(key)) is not int or source[key] <= 0:
            report.error(f'source.{key} must be a positive integer')
    if source.get('time_base') not in TIME_BASES:
        report.error(f'source.time_base must be one of {TIME_BASES}')
    if source.get('time_base') in ('native_fps', 'nominal') and not (_is_number(source.get('native_fps'))
                                                                    and source['native_fps'] > 0):
        report.error('time_base native_fps / nominal requires a positive source.native_fps')
    if 'nominal_fps' in source and not (_is_number(source['nominal_fps']) and source['nominal_fps'] > 0):
        report.error('source.nominal_fps must be positive')
    if source.get('rotation', 0) not in (0, 90, 180, 270):
        report.error('source.rotation must be 0, 90, 180 or 270 (degrees clockwise, applied when reading)')
    if source.get('kind') == 'video':
        segments = source.get('segments')
        if segments is None:
            if not isinstance(source.get('path'), str):
                report.error('a video source needs source.path (or source.segments)')
        elif not _segments_ok(segments):
            report.error('source.segments must be [{path, first_frame, num_frames}] with disjoint, increasing ranges')
    camera = meta['camera']
    if not isinstance(camera, dict) or camera.get('model') != 'pinhole' or camera.get('undistorted') is not True:
        report.error('camera must be an undistorted pinhole camera')
    if not isinstance(meta['tracks'], list) or not meta['tracks']:
        report.error('meta.tracks must be a non-empty list')
        return False
    if not isinstance(meta['modalities'], dict) or not isinstance(meta['provenance'], dict):
        report.error('meta.modalities and meta.provenance must be objects')
        return False
    if not isinstance(meta['provenance'].get('converter'), str):
        report.error('provenance.converter is required')
    return not report.errors


def _segments_ok(segments):
    if not isinstance(segments, list) or not segments:
        return False
    end = -1
    for seg in segments:
        if (not isinstance(seg, dict) or not isinstance(seg.get('path'), str) or type(seg.get('first_frame')) is not int
                or type(seg.get('num_frames')) is not int or seg['first_frame'] <= end or seg['num_frames'] < 1):
            return False
        end = seg['first_frame'] + seg['num_frames'] - 1
    return True


def sampling_fps_base(source):
    """Frame rate of ``frame_index`` for fixed-rate clip sampling, or None.

    ``nominal_fps`` if given; else ``native_fps`` for the native_fps / nominal time bases and its
    rounded value for sensor time (e.g. CA-1M ~9.998 Hz -> 10, Waymo 10 Hz).
    """
    if source.get('nominal_fps'):
        return float(source['nominal_fps'])
    fps = source.get('native_fps')
    if not fps:
        return None
    return float(fps) if source.get('time_base') in ('native_fps', 'nominal') else float(round(fps))


def video_segment(source, frame_index):
    """(file path, frame number inside that file) of a source frame of a ``kind='video'`` source.

    A video may be stored as several files (``source.segments``: each file holds the source frames
    ``first_frame .. first_frame + num_frames - 1``, e.g. CA-1M splits a capture at device rotations).
    """
    frame_index = int(frame_index)
    for seg in source.get('segments') or ():
        if seg['first_frame'] <= frame_index < seg['first_frame'] + seg['num_frames']:
            return seg['path'], frame_index - seg['first_frame']
    if source.get('segments'):
        raise KeyError(f'frame {frame_index} is in none of the source segments')
    return source['path'], frame_index


def _fraction_inside(inner, outer, margin=0.):
    """Fraction of each ``inner`` box's area inside ``outer`` enlarged by ``margin`` of its size."""
    inner, outer = np.asarray(inner, np.float64), np.asarray(outer, np.float64)
    pad = np.stack([outer[:, 2]-outer[:, 0], outer[:, 3]-outer[:, 1]], -1)*margin
    lo, hi = outer[:, :2]-pad, outer[:, 2:]+pad
    overlap = np.clip(np.minimum(inner[:, 2:], hi)-np.maximum(inner[:, :2], lo), 0, None)
    area = np.prod(inner[:, 2:]-inner[:, :2], -1)
    return np.prod(overlap, -1)/np.maximum(area, 1e-9)


def _check_boxes2d(name, box, width, height, report, inside):
    present = box_ops.box_present(box)
    bad_values = present & ~(np.all(np.isfinite(box), -1) & (box[..., 2] > box[..., 0])
                             & (box[..., 3] > box[..., 1]))
    if bad_values.any():
        report.error(f'{name}: {int(bad_values.sum())} boxes are not missing (-1) and not x2>x1, y2>y1')
    if inside:
        tol = 0.5
        outside = present & ((box[..., 0] < -tol) | (box[..., 1] < -tol)
                             | (box[..., 2] > width+tol) | (box[..., 3] > height+tol))
        if outside.any():
            report.error(f'{name}: {int(outside.sum())} boxes extend outside the image')
    return present


def validate(meta, arrays, *, check_files=False, root=None):
    """Return a Report; ``report.errors`` empty means the video satisfies WT3D-Video v1."""
    report = Report()
    if not _check_meta(meta, report):
        return report
    try:
        arrays = normalize_arrays(arrays, len(meta['tracks']))
    except ValidationError as error:
        report.errors.extend(error.errors)
        return report
    F, N = len(arrays['frame_index']), len(meta['tracks'])
    W, H = meta['source']['width'], meta['source']['height']
    report.stats.update(num_frames=F, num_tracks=N)
    if F < 1:
        report.error('a video needs at least one frame')
        return report
    # Shapes.
    for name, dtype in FRAME_FIELDS.items():
        if arrays[name].shape != (F,):
            report.error(f'{name} must have shape [F]')
    for name, (_, tail, _) in TRACK_FIELDS.items():
        if arrays[name].shape != (F, N, *tail):
            report.error(f'{name} must have shape {(F, N, *tail)}, got {arrays[name].shape}')
    K = arrays['K']
    if K.shape not in ((3, 3), (F, 3, 3)):
        report.error('K must be [3,3] or [F,3,3]')
    if 'world_from_camera' in arrays and arrays['world_from_camera'].shape != (F, 4, 4):
        report.error('world_from_camera must be [F,4,4]')
    if 'camera_valid' in arrays and arrays['camera_valid'].shape != (F,):
        report.error('camera_valid must be [F]')
    if meta['source']['kind'] == 'frames' and ('frame_path' not in arrays or arrays['frame_path'].shape != (F,)):
        report.error("source.kind 'frames' needs frame_path [F]")
    if report.errors:
        return report
    # Time.
    frames, times = arrays['frame_index'], arrays['timestamp_s']
    if (frames < 0).any() or (np.diff(frames) <= 0).any():
        report.error('frame_index must be nonnegative and strictly increasing')
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        report.error('timestamp_s must be finite and strictly increasing')
    if meta['source']['time_base'] in ('native_fps', 'nominal') and np.isfinite(times).all():
        expected = frames/float(meta['source']['native_fps'])
        if np.max(np.abs(times-expected)) > 1e-6:
            report.error('timestamp_s must equal frame_index / native_fps')
    # Camera.
    Ks = K.reshape(-1, 3, 3).astype(np.float64)
    if (not np.isfinite(Ks).all() or (Ks[:, 0, 0] <= 0).any() or (Ks[:, 1, 1] <= 0).any()
            or np.abs(Ks[:, 2] - np.array([0, 0, 1.])).max() > 1e-6 or np.abs(Ks[:, 1, 0]).max() > 1e-6
            or np.abs(Ks[:, 0, 1]).max() > 1e-6):
        report.error('K must be a finite zero-skew pinhole matrix with fx, fy > 0')
    else:
        off = (Ks[:, 0, 2] < 0) | (Ks[:, 0, 2] > W) | (Ks[:, 1, 2] < 0) | (Ks[:, 1, 2] > H)
        report.warn('principal_point_outside_image', int(off.sum()))
    if 'world_from_camera' in arrays:
        pose = arrays['world_from_camera'].astype(np.float64)
        if (not np.isfinite(pose).all() or np.abs(pose[:, 3] - np.array([0, 0, 0, 1.])).max() > 1e-6
                or not box_ops.rotation_is_proper(pose[:, :3, :3], 1e-3).all()):
            report.error('world_from_camera must be finite rigid transforms')
    # Presence and provenance codes.
    presence = arrays['presence']
    if not np.isin(presence, (PRESENT, ABSENT, UNKNOWN)).all():
        report.error('presence must be 1, 0 or -1')
    if not np.isin(arrays['box3d_source'], list(SOURCE.values())).all():
        report.error(f'box3d_source must be one of {SOURCE}')
    # 3D components.
    comps, valid3d = arrays['valid3D_components'], arrays['valid3D']
    center, dims, R = arrays['center_cam'], arrays['dimensions'], arrays['R_cam']
    behind = arrays['behind_camera']
    if (comps[..., 0] & ~comps[..., 1]).any():
        report.error('a valid center requires a valid depth component')
    if 'camera_valid' in arrays and (comps.any(-1) & ~arrays['camera_valid'][:, None]).any():
        report.error('3D components need a frame with a known camera (camera_valid)')
    if ((arrays['segment_id'] < -1) | ((arrays['segment_id'] >= 0) & (arrays['box3d_source'] == SOURCE['none']))).any():
        report.error('segment_id must be -1 or label a frame that has a 3D box')
    if (valid3d & ~comps.all(-1)).any():
        report.error('valid3D requires all four valid3D_components')
    if (valid3d & (arrays['box3d_source'] == SOURCE['none'])).any():
        report.error("valid3D boxes need a box3d_source other than 'none'")
    if (comps[..., 0] & ~np.isfinite(center).all(-1)).any():
        report.error('valid centers must be finite')
    depth_ok = np.isfinite(center[..., 2]) & ((center[..., 2] > 0) | behind)
    if (comps[..., 1] & ~depth_ok).any():
        report.error('valid depths must be finite and positive (unless behind_camera)')
    if (comps[..., 2] & ~(np.isfinite(dims).all(-1) & (dims > 0).all(-1))).any():
        report.error('valid dimensions must be finite and positive')
    if comps[..., 3].any() and not box_ops.rotation_is_proper(R[comps[..., 3]], ROTATION_TOL).all():
        report.error('valid R_cam must be proper rotations (orthonormal, det +1)')
    # 2D boxes and presence consistency.
    tight = _check_boxes2d('bbox2D_tight', arrays['bbox2D_tight'], W, H, report, inside=True)
    trunc = _check_boxes2d('bbox2D_trunc', arrays['bbox2D_trunc'], W, H, report, inside=True)
    proj = _check_boxes2d('bbox2D_proj', arrays['bbox2D_proj'], W, H, report, inside=False)
    if ((presence == ABSENT) & tight).any():
        report.error('absent objects cannot have a visible (tight) 2D box')
    if ((presence == PRESENT) & ~(tight | trunc)).any():
        report.error('present objects need bbox2D_tight or bbox2D_trunc')
    for name, low in (('visibility', 0.), ('truncation', 0.)):
        value = arrays[name]
        if not ((value == -1) | ((value >= low) & (value <= 1))).all():
            report.error(f'{name} must be -1 or in [0, 1]')
    if (arrays['lidar_pts'] < -1).any():
        report.error('lidar_pts must be >= -1')
    if not ((arrays['depth_error'] == -1) | (arrays['depth_error'] >= 0)).all():
        report.error('depth_error must be -1 or nonnegative')
    # Tracks and prompts.
    ids = []
    for column, track in enumerate(meta['tracks']):
        if not isinstance(track, dict) or type(track.get('track_id')) is not int or track['track_id'] < 0:
            report.error(f'track {column}: track_id must be a nonnegative integer')
            continue
        ids.append(track['track_id'])
        if not track.get('category_name'):   # text-prompted models need it; surfaced in every conversion report
            report.stats['tracks_without_category'] = report.stats.get('tracks_without_category', 0) + 1
        prompt = track.get('prompt')
        if prompt is None:   # kept for training; the evaluation protocol skips unprompted tracks
            report.stats['unprompted_tracks'] = report.stats.get('unprompted_tracks', 0) + 1
            continue
        if not isinstance(prompt, dict) or prompt.get('source') not in BOX2D_FIELDS:
            report.error(f'track {track["track_id"]}: prompt needs a source in {BOX2D_FIELDS}')
            continue
        rows = np.flatnonzero(frames == prompt.get('frame_index'))
        if len(rows) != 1:
            report.error(f'track {track["track_id"]}: prompt frame is not a stored frame')
            continue
        row = int(rows[0])
        if presence[row, column] != PRESENT:
            report.error(f'track {track["track_id"]}: object must be present at its prompt frame')
        stored = arrays[prompt['source']][row, column]
        given = np.asarray(prompt.get('bbox2D', []), np.float64)
        if given.shape != (4,) or not box_ops.box_present(stored) or np.abs(given-stored).max() > 1e-3:
            report.error(f'track {track["track_id"]}: prompt bbox2D must equal {prompt["source"]} at the prompt frame')
        first = np.flatnonzero(presence[:, column] == PRESENT)
        if len(first) and first[0] < row:
            report.warn('present_before_prompt', 1, track['track_id'])
    if len(set(ids)) != len(ids):
        report.error('track_id values must be unique')
    # Soft geometric consistency (counted, not fatal).
    full = valid3d & np.isfinite(center).all(-1)
    report.stats['object_frames_with_3d'] = int(full.sum())
    if full.any():
        Kf = np.broadcast_to(K, (F, 3, 3)) if K.ndim == 2 else K
        rows, cols = np.nonzero(full)
        recomputed = np.full((len(rows), 4), -1., np.float32)
        for t in np.unique(rows):
            sel = rows == t
            recomputed[sel] = box_ops.box2d_from_3d(center[t, cols[sel]], dims[t, cols[sel]], R[t, cols[sel]],
                                                    Kf[t], W, H)[0]
        stored = arrays['bbox2D_proj'][full]
        both = box_ops.box_present(stored) & box_ops.box_present(recomputed)
        if both.any():
            diag = np.hypot(stored[both, 2]-stored[both, 0], stored[both, 3]-stored[both, 1])
            err = np.abs(stored[both]-recomputed[both]).max(-1)
            report.warn('bbox2D_proj_inconsistent_with_3d', int((err > 2+0.01*diag).sum()))
        cover = tight[full] & box_ops.box_present(recomputed)
        if cover.any():
            frac = _fraction_inside(arrays['bbox2D_tight'][full][cover], recomputed[cover], margin=0.1)
            report.warn('tight_box_outside_projected_3d', int((frac < 0.5).sum()))
            report.stats['tight_inside_proj_median'] = float(np.median(frac))
    report.warn('present_but_behind_camera', int(((presence == PRESENT) & behind).sum()))
    report.stats['presence_counts'] = {str(k): int((presence == k).sum()) for k in (PRESENT, ABSENT, UNKNOWN)}
    # Masks.
    if 'mask_rle' in arrays:
        index, blob = arrays['mask_index'], arrays['mask_rle']
        if index.ndim != 2 or index.shape[1] != 4:
            report.error('mask_index must be [M,4] (frame row, track column, offset, length)')
        elif len(index):
            if ((index[:, 0] < 0) | (index[:, 0] >= F) | (index[:, 1] < 0) | (index[:, 1] >= N)).any():
                report.error('mask_index rows/columns out of range')
            if ((index[:, 2] < 0) | (index[:, 3] <= 0) | (index[:, 2]+index[:, 3] > len(blob))).any():
                report.error('mask_index offsets out of range')
            if len({(int(r), int(c)) for r, c in index[:, :2]}) != len(index):
                report.error('at most one mask per (frame, track)')
    # Files.
    if check_files:
        source = meta['source']
        if source['kind'] == 'video':
            for path in ([s['path'] for s in source['segments']] if source.get('segments') else [source['path']]):
                if not resolve(path, root).is_file():
                    report.error(f'missing source video {path}')
            if source.get('segments'):
                try:
                    for f in frames:
                        video_segment(source, f)
                except KeyError as error:
                    report.error(str(error))
        else:
            missing = [p for p in arrays['frame_path'][:: max(1, F//16)]
                       if not resolve(str(p).split(TAR_SEP)[0], root).is_file()]
            if missing:
                report.error(f'missing frame images, e.g. {missing[0]}')
        depth = meta['modalities'].get('depth')
        if depth is not None:
            path = resolve(depth.get('path', ''), root)
            if not path.is_file():
                report.error(f'missing depth cache {depth.get("path")}')
            elif depth.get('sha256') and sha256_file(path) != depth['sha256']:
                report.error('depth cache sha256 mismatch')
    return report


def assert_valid(meta, arrays, **kwargs):
    report = validate(meta, arrays, **kwargs)
    if report.errors:
        raise ValidationError(report.errors)
    return report


def write_video(path, meta, arrays, *, check_files=False, root=None):
    """Validate, then atomically write one video file. Returns (row metadata, Report)."""
    meta = json.loads(json.dumps(meta))  # plain JSON types only
    arrays = normalize_arrays(arrays, len(meta.get('tracks', [])))
    report = assert_valid(meta, arrays, check_files=check_files, root=root)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, meta_json=np.array(json.dumps(meta, sort_keys=True)), **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    info = dict(video_id=meta['video_id'], dataset=meta['dataset'], split=meta['split'],
                sha256=sha256_file(path), bytes=path.stat().st_size, num_frames=len(arrays['frame_index']),
                num_tracks=len(meta['tracks']), gt_quality=meta['gt_quality'])
    return info, report


def read_video(path, *, validate_file=False):
    """Load one file; optional per-track fields absent from older files get their documented defaults."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['meta_json'].item()))
        arrays = {k: archive[k] for k in archive.files if k != 'meta_json'}
    if meta.get('schema') != SCHEMA or meta.get('schema_version') != SCHEMA_VERSION:
        raise ValidationError([f'{path} is not a {SCHEMA} v{SCHEMA_VERSION} file'])
    if validate_file:
        assert_valid(meta, arrays)
    arrays = normalize_arrays(arrays, len(meta['tracks']))
    return Video(meta=meta, arrays=arrays, path=path)


def select_tracks(meta, arrays, keep):
    """(meta, arrays) restricted to track columns ``keep`` (in that order); masks are re-indexed."""
    keep = [int(c) for c in keep]
    out = dict(arrays)
    for name in TRACK_FIELDS:
        if name in arrays:
            out[name] = arrays[name][:, keep]
    if 'mask_index' in arrays:
        remap = {c: k for k, c in enumerate(keep)}
        index = arrays['mask_index']
        new_index = index[np.isin(index[:, 1], keep)].copy()
        new_index[:, 1] = [remap[int(c)] for c in new_index[:, 1]]
        out['mask_index'] = new_index  # byte offsets still point into the unchanged mask_rle blob
    return dict(meta, tracks=[meta['tracks'][c] for c in keep]), out


def prompted_view(video, rule='eval'):
    """The evaluation view of a video: only tracks with a prompt (None if there are none).

    Every split keeps all tracks (training uses unprompted ones too); the evaluation protocol scores
    only prompted tracks, so evaluators, runners and benchmark datasets read videos through this view.
    rule='eval' (default) re-chooses every track's prompt with the benchmark rule
    (``protocol.EVAL_PROMPT_RULE``, wt3d_prompt_v3) from the stored arrays; rule='stored' keeps the
    prompts written at conversion (wt3d_prompt_v2, benchmark v1).
    """
    if rule == 'eval':
        from .protocol import EVAL_PROMPT_RULE, choose_prompt
        tracks = [dict(t, prompt=choose_prompt(video.arrays, c, EVAL_PROMPT_RULE))
                  for c, t in enumerate(video.meta['tracks'])]
        provenance = dict(video.meta.get('provenance', {}), prompt_rule=EVAL_PROMPT_RULE)
        video = Video(meta=dict(video.meta, tracks=tracks, provenance=provenance), arrays=video.arrays, path=video.path)
    elif rule != 'stored':
        raise ValueError(f"prompted_view rule must be 'eval' or 'stored', got {rule}")
    keep = [c for c, t in enumerate(video.meta['tracks']) if t.get('prompt') is not None]
    if not keep:
        return None
    if len(keep) == len(video.meta['tracks']):
        return video
    meta, arrays = select_tracks(video.meta, video.arrays, keep)
    return Video(meta=meta, arrays=arrays, path=video.path)


def write_index(split_dir, rows):
    """Write ``index.jsonl`` (sorted by video_id); each row needs ``path`` relative to split_dir."""
    split_dir = Path(split_dir)
    rows = sorted(rows, key=lambda r: r['video_id'])
    ids = [r['video_id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate video_id in index')
    for row in rows:
        if Path(row['path']).is_absolute():
            raise ValueError('index paths must be relative to the split directory')
    text = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    temporary = split_dir/'.index.jsonl.tmp'
    temporary.write_text(text)
    os.replace(temporary, split_dir/'index.jsonl')
    return split_dir/'index.jsonl'


def read_index(split_dir, *, verify=False):
    split_dir = Path(split_dir)
    rows = [json.loads(line) for line in (split_dir/'index.jsonl').read_text().splitlines() if line.strip()]
    if verify:
        for row in rows:
            path = split_dir/row['path']
            if sha256_file(path) != row['sha256']:
                raise ValidationError([f'{path} sha256 differs from index'])
    return rows


def iter_videos(split_dir, *, verify=False, prompted_only=False):
    """Videos of a split; ``prompted_only`` yields the evaluation view (see ``prompted_view``)."""
    split_dir = Path(split_dir)
    for row in read_index(split_dir, verify=verify):
        video = read_video(split_dir/row['path'])
        if prompted_only:
            video = prompted_view(video)
            if video is None:
                continue
        yield video
