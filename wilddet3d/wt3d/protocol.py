"""Evaluation protocol constants shared by every dataset (docs/TRACK3D_EVAL_DESIGN.md §4).

Prompt rule ``wt3d_prompt_v2``: a track is prompted at its earliest frame that is present, has a
usable 3D box, and whose prompt box (``bbox2D_tight`` if stored, else ``bbox2D_trunc``) is at least
``PROMPT_MIN_SIDE`` pixels on its shorter side, with truncation <= ``PROMPT_MAX_TRUNCATION`` and
visibility >= ``PROMPT_MIN_VISIBILITY`` wherever those are known (-1 = unknown passes). In videos that
store instance masks the frame's mask must also have >= ``PROMPT_MIN_MASK_AREA`` pixels and fill
>= ``PROMPT_MIN_MASK_FILL`` of the prompt box (v2, 2026-10-10: v1 let a box around a few scattered
visible pixels through where visibility is unknown -- SAIL-VOS 3D, ADT). Tracks without such a frame
keep ``prompt = None`` and are not evaluated. Earlier present frames are not scored.

Prompt rule ``wt3d_prompt_v3`` (benchmark v2; docs/WT3D_BENCHMARK.md): every object is
covered from its first appearance. A track is prompted at its earliest frame that is present, has a
usable measured/manual 3D box, and whose prompt box is at least ``PROMPT_V3_MIN_SIDE`` pixels on its
shorter side; no truncation / visibility / mask-fill filter. It is applied at evaluation time from the
stored arrays (``schema.prompted_view``), so the stored v2 prompts of a split are not used by the benchmark.
"""
from __future__ import annotations

import numpy as np

from . import boxes as box_ops
from .schema import PRESENT, SOURCE, select_tracks

PROMPT_RULE = 'wt3d_prompt_v2'
PROMPT_MIN_SIDE = 20.
PROMPT_MAX_TRUNCATION = 0.5
PROMPT_MIN_VISIBILITY = 0.5
PROMPT_SOURCES = (SOURCE['measured'], SOURCE['manual'])
PROMPT_MIN_MASK_AREA = 64
PROMPT_MIN_MASK_FILL = 0.05
TARGET_FPS = 2.
EVAL_PROMPT_RULE = 'wt3d_prompt_v3'
PROMPT_V3_MIN_SIDE = 8.


def frame_stride(source, frame_index, target_fps=TARGET_FPS):
    """(stride in stored frames, the same stride in ``frame_index`` units or None) to sample near ``target_fps``.

    The one rule for training clips and benchmark prediction: the largest whole number of stored
    frames whose rate is still >= ``target_fps``, at least 1. The stored rate is the frame rate of
    ``frame_index`` divided by its median step, e.g. SA-V 6 -> 3, CA-1M / Argoverse2 / ARKitScenes 10 -> 5,
    HOI4D 15 -> 7, Waymo 5 (every 2nd 10 Hz frame) -> 2, EmbodiedScan 3 -> 1, ADT 6 -> 3,
    SAIL-VOS 8 -> 4, nuScenes keyframes 2 -> 1 (TRACK3D_EVAL_DESIGN §10). The ``frame_index`` stride
    is given when every step is a multiple of the median (a regular grid, possibly with gaps); it is
    None for irregular grids (nuScenes keyframes, ARKitScenes), which are sampled by stored frame.
    Raises when the source has no frame rate.
    """
    from math import floor
    from .schema import sampling_fps_base
    fps = sampling_fps_base(source)
    if not fps:
        raise ValueError('frame stride needs a frame rate for frame_index (native_fps / nominal_fps)')
    if not np.isfinite(target_fps) or target_fps <= 0:
        raise ValueError('target_fps must be finite and positive')
    steps = np.diff(np.asarray(frame_index, np.int64))
    step = max(1, int(np.median(steps))) if len(steps) else 1
    rows = max(1, floor(fps / step / target_fps + 1e-6))
    regular = bool(np.all(steps % step == 0))
    return rows, (rows * step if regular else None)


def video_frame_stride(video, target_fps=TARGET_FPS):
    """Stored-frame stride of one WT3D ``Video`` under ``frame_stride`` (benchmark ``--frame-stride auto``)."""
    return frame_stride(video.meta['source'], video.arrays['frame_index'], target_fps)[0]


def prompt_boxes(arrays, column):
    """[F, 4] prompt box per frame (tight if present, else trunc) and its source name per frame."""
    tight, trunc = arrays['bbox2D_tight'][:, column], arrays['bbox2D_trunc'][:, column]
    use_tight = box_ops.box_present(tight)
    boxes = np.where(use_tight[:, None], tight, trunc)
    return boxes, np.where(use_tight, 'bbox2D_tight', 'bbox2D_trunc')


def mask_areas(arrays, column):
    """Int64 [F]: stored mask pixels of the track per frame row (0 where none), or None without masks."""
    if 'mask_index' not in arrays:
        return None
    from .masks import rle_area
    area = np.zeros(len(arrays['frame_index']), np.int64)
    blob = arrays['mask_rle']
    for row, _, offset, length in arrays['mask_index'][arrays['mask_index'][:, 1] == column]:
        area[row] = rle_area(blob[offset:offset+length].tobytes())
    return area


def eligible_rows(arrays, column):
    """Bool [F]: frames where the track may be prompted under ``wt3d_prompt_v2``."""
    boxes, _ = prompt_boxes(arrays, column)
    width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    truncation, visibility = arrays['truncation'][:, column], arrays['visibility'][:, column]
    ok = ((arrays['presence'][:, column] == PRESENT) & arrays['valid3D'][:, column]
          & np.isin(arrays['box3d_source'][:, column], PROMPT_SOURCES)
          & box_ops.box_present(boxes) & (np.minimum(width, height) >= PROMPT_MIN_SIDE)
          & ((truncation < 0) | (truncation <= PROMPT_MAX_TRUNCATION))
          & ((visibility < 0) | (visibility >= PROMPT_MIN_VISIBILITY)))
    area = mask_areas(arrays, column)
    if area is not None:
        ok &= (area >= PROMPT_MIN_MASK_AREA) & (area >= PROMPT_MIN_MASK_FILL * width * height)
    return ok


def eligible_rows_v3(arrays, column):
    """Bool [F]: frames where the track may be prompted under ``wt3d_prompt_v3``."""
    boxes, _ = prompt_boxes(arrays, column)
    width, height = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    return ((arrays['presence'][:, column] == PRESENT) & arrays['valid3D'][:, column]
            & np.isin(arrays['box3d_source'][:, column], PROMPT_SOURCES)
            & box_ops.box_present(boxes) & (np.minimum(width, height) >= PROMPT_V3_MIN_SIDE))


def choose_prompt(arrays, column, rule=PROMPT_RULE):
    """dict(frame_index, source, bbox2D) of the rule's prompt, or None if the track is not promptable."""
    if rule not in (PROMPT_RULE, EVAL_PROMPT_RULE):
        raise ValueError(f'unknown prompt rule {rule}')
    rows = np.flatnonzero((eligible_rows if rule == PROMPT_RULE else eligible_rows_v3)(arrays, column))
    if not len(rows):
        return None
    row = int(rows[0])
    boxes, sources = prompt_boxes(arrays, column)
    return dict(frame_index=int(arrays['frame_index'][row]), source=str(sources[row]),
                bbox2D=[float(v) for v in boxes[row]])


def apply_prompt_rule(meta, arrays, *, keep_unprompted=True):
    """(meta, arrays, unprompted track ids): every track's prompt (re)chosen by the rule.

    Default: tracks without an eligible frame keep ``prompt = None``; they stay in the file (training
    uses them) and the evaluation protocol skips them (``schema.prompted_view``). This is the rule for
    every dataset that has training data. ``keep_unprompted=False`` (benchmark-only datasets without a
    training split) removes those tracks instead and returns ``(None, None, ids)`` if none is left.
    """
    tracks, keep, unprompted = [], [], []
    for column, track in enumerate(meta['tracks']):
        prompt = choose_prompt(arrays, column)
        tracks.append(dict(track, prompt=prompt))
        if prompt is None:
            unprompted.append(track['track_id'])
        if prompt is not None or keep_unprompted:
            keep.append(column)
    if not keep:
        return None, None, unprompted
    meta, arrays = select_tracks(dict(meta, tracks=tracks), arrays, keep)
    meta['provenance'] = dict(meta['provenance'], prompt_rule=PROMPT_RULE)
    return meta, arrays, unprompted
