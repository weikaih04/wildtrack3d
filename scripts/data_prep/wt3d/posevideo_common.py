"""Shared WT3D-Video v1 writer for the pose-annotated video stores (hand-object / 6D-pose slim stores + DROID).

Every converter of these datasets (``convert_{form_hoi,oakink2,taco,dexycb,hocap,ho3d,ycbv,wild6d,droid}.py``)
only reads its slim store and fills one ``View`` per camera; this module turns a ``View`` into one
WT3D-Video file exactly like the other converters (docs/WT3D_DATA.md §4, TRACK3D_EVAL_DESIGN §1-2):

* one video per camera view (like Waymo's three cameras); ``source.kind = 'video'`` = the slim mp4,
  ``frame_index`` = mp4 frame number (0-based), K = the intrinsics of the stored mp4 pixels.
* 3D box of a track = the object's box in its own frame (``lo``/``hi``: mesh AABB, or the dataset's
  oriented box) moved by the per-frame object->camera pose. WildDet3D convention: local x = L, y = H,
  z = W, ``dimensions = [W, H, L]``, ``R_cam`` det +1.
* box axes are named ONCE per track (storage rule, ``gravity.track_relabel``): with a world
  gravity, at the track's first valid frame local y = the object axis closest to gravity, pointing
  down, local x = the first remaining object axis, z = x cross y (``gravity.relabel_to_gravity``),
  and that naming is kept on every frame -- the box follows the object when it is tipped. Without a
  gravity, local x/y/z = the object's own x/y/z (or the converter's ``default_axes``). The training
  loader re-anchors every clip to gravity at its first frame; it never happens here per frame.
* presence: on frames with a stored mask, 1 = mask non-empty, 0 = empty (out of view or occluded);
  on frames without a mask, 0 when the box is out of view / behind the camera, else -1 (unknown) --
  except in views that store no masks at all (``View.masks is None``), where an in-view box is 1 and
  the 2D target is the truncated projection (EmbodiedScan / Waymo style).
* depth: metric camera-Z maps registered to the mp4 pixels -> the 72x72 V2 cache
  (``depth.write_depth_cache``) and the full-resolution store (``wt3d_full_depth_logu16_v1``). Slim
  PNGs that are already logu16 at the mp4 size are hard-linked into the store (no copy).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.wt3d import masks as MK  # noqa: E402
from wilddet3d.wt3d import protocol as PR  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.wt3d import full_depth as FD  # noqa: E402
from wilddet3d.wt3d.gravity import relabel_to_gravity  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

# $WT3D_ROOT: output root (holds wt3d_v1/); $WT3D_FULL_DEPTH_ROOT: full-resolution depth store;
# $WT3D_RAW_ROOT: raw downloads and slim stores (the slim stores of these datasets are <raw>/hoi/<dataset>/slim)
DEFAULT_ROOT = S.data_root()
DEFAULT_FULL_DEPTH_ROOT = Path(os.environ.get('WT3D_FULL_DEPTH_ROOT') or ws('data/wt3d_full_depth/v1'))
HOI_SLIM = Path(os.environ.get('WT3D_RAW_ROOT') or ws('data/raw'))/'hoi'
AXIS_NAMING = 'track_fixed_v1'


@dataclass
class Track:
    """One object in one view. ``R_co`` [F,3,3] / ``t_co`` [F,3]: object -> camera (metres, OpenCV).

    ``lo`` / ``hi`` [3]: the box in object coordinates (mesh AABB or the dataset's oriented box).
    ``valid`` [F]: frames with a usable pose. ``ignore`` [F]: frames flagged by the dataset's QC.
    """
    category_name: Optional[str]
    R_co: np.ndarray
    t_co: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    valid: np.ndarray
    source: str = 'manual'
    ignore: Optional[np.ndarray] = None
    source_ids: dict = field(default_factory=dict)
    symmetry: Optional[object] = None
    default_axes: Optional[np.ndarray] = None   # Q [3,3] used when the view has no gravity (default identity)
    extra: dict = field(default_factory=dict)


@dataclass
class View:
    """One camera view of one sequence = one WT3D video."""
    dataset: str
    split: str
    video_id: str
    rgb: Path                       # mp4 (absolute)
    width: int
    height: int
    native_fps: float
    frame_index: np.ndarray         # [F] mp4 frame numbers
    K: np.ndarray                   # [3,3] or [F,3,3], pixels of the mp4, OpenCV convention (pixel centres
                                    # on integers); stored +0.5 on the principal point (WT3D: pixel edges at 0)
    tracks: list
    license: str
    gt_quality: str                 # human | pseudo | synthetic
    world_from_camera: Optional[np.ndarray] = None   # [F,4,4]
    gravity_up_world: Optional[np.ndarray] = None    # [3], world "up"
    gravity_source: Optional[dict] = None
    time_base: str = 'native_fps'   # native_fps | nominal
    camera_valid: Optional[np.ndarray] = None
    # masks: rows that store masks + loader(row) -> {track column: bool [H,W]}; None = the view has no masks
    mask_rows: Optional[list] = None
    masks: Optional[Callable] = None
    mask_note: Optional[str] = None
    # depth: rows with depth + loader(row) -> FP32 metres [H,W] (NaN/<=0 invalid); or PNGs to hard-link
    depth_rows: Optional[list] = None
    depth: Optional[Callable] = None
    depth_png: Optional[Callable] = None    # row -> Path of a logu16 PNG at (height, width), else None
    depth_note: Optional[dict] = None
    depth_kind: str = 'dense'
    source_extra: dict = field(default_factory=dict)
    camera_extra: dict = field(default_factory=dict)
    provenance_extra: dict = field(default_factory=dict)


def git_head(repo=REPO):
    try:
        return subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                              text=True, timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def rigid(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def name_axes(track, world_from_camera, down_world):
    """(Q [3,3], anchor row or -1, naming) -- the one fixed object->box-axis map of a track."""
    valid = np.asarray(track.valid, bool)
    if down_world is None or world_from_camera is None or not valid.any():
        Q = np.eye(3) if track.default_axes is None else np.asarray(track.default_axes, np.float64)
        return Q, -1, 'object_frame' if track.default_axes is None else 'converter_default'
    row = int(np.flatnonzero(valid)[0])
    R_wo = np.asarray(world_from_camera[row], np.float64)[:3, :3] @ np.asarray(track.R_co[row], np.float64)
    Q, _ = relabel_to_gravity(R_wo, np.asarray(down_world, np.float64))
    return Q, row, 'gravity_at_first_valid_frame'


def track_boxes(track, Q):
    """-> center [F,3], dimensions [F,3] = [W,H,L], R_cam [F,3,3] from the object pose and the fixed Q."""
    lo, hi = np.asarray(track.lo, np.float64), np.asarray(track.hi, np.float64)
    c_obj, ext = (lo + hi) / 2, hi - lo
    R = np.asarray(track.R_co, np.float64)
    center = np.einsum('fij,j->fi', R, c_obj) + np.asarray(track.t_co, np.float64)
    axis = np.argmax(np.abs(Q), 0)                     # object axis of local x, y, z
    L, H, W = ext[axis]
    dims = np.broadcast_to(np.array([W, H, L]), center.shape).copy()
    return center, dims, R @ Q


# Rotation continuity: label noise in some tracks (DROID's per-frame box fits, rare GT pose
# flips of symmetric objects) shows up as 90-180 deg jumps between neighbouring frames.
CONTINUITY = 'box_symmetry_unwrap_v1+dense_rotation_validity_45'
EQUAL_EXTENT_RTOL = 0.02


def _signed_perms():
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            P = np.zeros((3, 3))
            for col, (row, sg) in enumerate(zip(perm, signs)):
                P[row, col] = sg
            if np.linalg.det(P) > 0:
                out.append(P)
    return out


SIGNED_PERMS = _signed_perms()      # the 24 proper signed permutations of a box's local axes


def box_symmetries(dims_whl):
    """Right-multiplied rotations that map the box onto itself (same corners): the 180 deg flips about each
    local axis, plus 90 deg turns about an axis whose two other extents are equal within EQUAL_EXTENT_RTOL."""
    W, H, L = (float(x) for x in dims_whl)
    ext = np.array([L, H, W])                       # local x, y, z
    out = []
    for P in SIGNED_PERMS:
        new = ext[np.argmax(np.abs(P), 0)]
        if np.allclose(new, ext, rtol=EQUAL_EXTENT_RTOL, atol=1e-6):
            out.append(P)
    return out


def _geodesic(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def rotation_continuity(arrays):
    """In place on WT3D arrays: (1) per track, each valid frame takes the representation among the box's own
    symmetries (corners unchanged) closest to the previous valid frame -- removes symmetric flips of the label;
    (2) ``rotation_valid`` &= the SA-V continuity check (``rotation_continuity.dense_rotation_validity``:
    height axis flipped or > 45 deg turn since the true previous frame = noise). -> stats dict."""
    from wilddet3d.data.rotation_continuity import MAX_STEP_DEG
    R, dims, valid = arrays['R_cam'], arrays['dimensions'], arrays['valid3D']
    fi = np.asarray(arrays['frame_index'])
    rv = arrays.get('rotation_valid')
    if rv is None:
        rv = valid.copy()
    cos_limit = np.cos(np.radians(MAX_STEP_DEG))
    unwrapped = invalid = 0
    for j in range(R.shape[1]):
        rows = np.flatnonzero(valid[:, j])
        prev = None
        syms = {}       # per stored size: a renamed track (flip_rename) permutes dims from frame to frame
        for t in rows:
            Rt = R[t, j].astype(np.float64)
            if prev is not None:
                Rp = R[prev, j].astype(np.float64)
                key = tuple(np.asarray(dims[t, j], np.float64))
                if key not in syms:
                    syms[key] = box_symmetries(key)
                best = min(syms[key], key=lambda S: _geodesic(Rp, Rt @ S))
                if not np.allclose(best, np.eye(3)):
                    Rt = Rt @ best
                    R[t, j] = Rt
                    unwrapped += 1
                if fi[t] - fi[prev] == 1:
                    ok = float(Rt[:, 1] @ Rp[:, 1]) >= cos_limit and _geodesic(Rp, Rt) <= MAX_STEP_DEG
                    if not ok and rv[t, j]:
                        rv[t, j] = False
                        invalid += 1
            prev = t
    arrays['rotation_valid'] = rv
    return dict(rotation_unwrapped_frames=int(unwrapped), rotation_invalid_frames=int(invalid))


# Naming flips of pseudo-label tracks (DROID): the per-frame box fits switch between two namings of a
# near-symmetric box (the label spins 70-100 deg in < 1 s while the object stands still; seen on DROID
# ext1 clips). Same repair as SA-V (``wilddet3d.wt3d.flips``): one naming per track in the world frame, the spin
# frames lose rotation supervision. Applied only to ``gt_quality == 'pseudo'``.
FLIP_RULE = 'flip_rename_v1(wilddet3d.wt3d.flips, window = 1 s)'


def flip_rename(arrays, fps):
    """In place: per track, rename each valid frame's box (``R_cam @ G``, dims permuted; corners unchanged) to one
    naming in the world frame (``world_from_camera``) and set ``rotation_valid`` False on detected spins. -> stats."""
    from wilddet3d.wt3d import flips as FL
    R, dims, valid, rv = arrays['R_cam'], arrays['dimensions'], arrays['valid3D'], arrays['rotation_valid']
    fi = np.asarray(arrays['frame_index'])
    wfc = np.asarray(arrays['world_from_camera'], np.float64)[:, :3, :3]
    renamed = transition = episodes = 0
    for j in range(R.shape[1]):
        rows = np.flatnonzero(valid[:, j])
        if len(rows) < 3:
            continue
        Rc = R[rows, j].astype(np.float64)
        ext = dims[rows, j].astype(np.float64)[:, ::-1]                 # [W,H,L] -> local (x, y, z)
        out = FL.name_track(fi[rows], np.einsum('tij,tjk->tik', wfc[rows], Rc), ext, window=int(round(fps)))
        G = out['G']
        changed = ~np.isclose(G, np.eye(3)).all((1, 2))
        R[rows, j] = np.einsum('tij,tjk->tik', Rc, G)
        dims[rows, j] = np.einsum('tji,tj->ti', np.abs(G), ext)[:, ::-1]
        rv[rows[out['transition']], j] = False
        renamed += int(changed.sum())
        transition += int(out['transition'].sum())
        episodes += len(out['episodes'])
    return dict(flip_renamed_frames=renamed, flip_transition_frames=transition, flip_episodes=episodes)


def _link_full_depth(directory, video_id, rows_frames, pngs, hw, source):
    """Hard-link stored logu16 PNGs (already at the RGB size) into the full-depth store; write meta.json."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'meta.json').unlink(missing_ok=True)
    written, frac = [], []
    for frame, png in zip(rows_frames, pngs):
        q = FD.read_png(png)
        if list(q.shape) != list(hw):
            raise ValueError(f'{png}: {q.shape} is not the RGB size {hw}')
        dst = directory/f'{frame}.png'
        dst.unlink(missing_ok=True)
        try:
            os.link(png, dst)
        except OSError:                   # another file system (tests): copy
            import shutil
            shutil.copyfile(png, dst)
        written.append(int(frame))
        frac.append(round(float((q > 0).mean()), 6))
    meta = dict(format=FD.FORMAT, video_id=video_id, layout='original', kind='dense', units='camera_z_meters',
                encoding=dict(d_min=FD.D_MIN, d_max=FD.D_MAX, zero='invalid'), source_hw=list(hw), frames=written,
                valid_fraction=frac, source=source, stored_as='hard links to the slim-store PNGs')
    FD.write_meta(directory, meta)
    return meta


def convert_view(view, root, *, full_depth_root=None, git=None, converter=None):
    """Write ``<root>/wt3d_v1/<dataset>/<split>/videos/<video_id>.npz`` (+ depth). -> (index row or None, note)."""
    root = Path(root)
    F, N = len(view.frame_index), len(view.tracks)
    H, W = int(view.height), int(view.width)
    frame_index = np.asarray(view.frame_index, np.int64)
    K = np.asarray(view.K, np.float64).copy()
    K[..., 0, 2] += 0.5
    K[..., 1, 2] += 0.5
    Kb = K[:, None] if K.ndim == 3 else K
    wfc = None if view.world_from_camera is None else np.asarray(view.world_from_camera, np.float64)
    down = None if view.gravity_up_world is None else -np.asarray(view.gravity_up_world, np.float64)
    arrays = S.empty_track_arrays(F, N)
    arrays['rotation_valid'] = np.zeros((F, N), bool)
    namings = []
    for j, tr in enumerate(view.tracks):
        valid = np.asarray(tr.valid, bool) & np.isfinite(tr.R_co).all((1, 2)) & np.isfinite(tr.t_co).all(1)
        tr.valid = valid
        Q, anchor, naming = name_axes(tr, wfc, down)
        namings.append(dict(naming=naming, anchor_frame=None if anchor < 0 else int(frame_index[anchor]),
                            Q_object_to_box=Q.tolist()))
        c, d, R = track_boxes(tr, Q)
        c[~valid], d[~valid], R[~valid] = 0, 0, np.eye(3)
        arrays['center_cam'][:, j], arrays['dimensions'][:, j], arrays['R_cam'][:, j] = c, d, R
        arrays['valid3D'][:, j] = valid
        arrays['valid3D_components'][:, j] = valid[:, None]
        arrays['rotation_valid'][:, j] = valid
        arrays['box3d_source'][valid, j] = S.SOURCE[tr.source]
        if tr.ignore is not None:
            arrays['ignore'][:, j] = np.asarray(tr.ignore, bool)
    valid3 = arrays['valid3D']
    behind = valid3 & (arrays['center_cam'][..., 2] <= 0)
    arrays['behind_camera'][:] = behind
    proj, trunc, truncation = B.box2d_from_3d(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'], Kb, W, H)
    proj[~valid3], trunc[~valid3], truncation[~valid3] = -1, -1, -1
    arrays['bbox2D_proj'], arrays['bbox2D_trunc'], arrays['truncation'] = proj, trunc, truncation
    in_view = valid3 & B.box_present(trunc) & ~behind

    reasons, entries = defaultdict(int), []
    mask_rows = set(view.mask_rows or [])
    for t in range(F):
        masks = view.masks(t) if (view.masks is not None and t in mask_rows) else None
        for j in range(N):
            m = None if masks is None else masks.get(j)
            if masks is not None:
                if m is not None and m.any():
                    if m.shape != (H, W):
                        raise ValueError(f'mask {m.shape} differs from RGB {(H, W)}')
                    arrays['presence'][t, j] = S.PRESENT
                    arrays['bbox2D_tight'][t, j] = B.mask_box(m)
                    entries.append((t, j, MK.encode(m)))
                    reasons['mask_visible'] += 1
                else:
                    arrays['presence'][t, j] = S.ABSENT
                    reasons['mask_empty_in_view' if in_view[t, j] else 'mask_empty_out_of_view'] += 1
            elif valid3[t, j] and not in_view[t, j]:
                arrays['presence'][t, j] = S.ABSENT
                reasons['out_of_view'] += 1
            elif view.masks is None and in_view[t, j]:
                arrays['presence'][t, j] = S.PRESENT
                reasons['in_view_no_masks'] += 1
            else:
                reasons['unknown'] += 1
    if view.masks is not None:
        arrays['mask_rle'], arrays['mask_index'] = MK.pack(entries)

    arrays.update(frame_index=frame_index, timestamp_s=frame_index / float(view.native_fps),
                  K=K.astype(np.float32))
    if wfc is not None:
        arrays['world_from_camera'] = wfc.astype(np.float32)
    if view.camera_valid is not None:
        arrays['camera_valid'] = np.asarray(view.camera_valid, bool)

    # depth
    modalities, dnote = {}, {}
    depth_rows = list(view.depth_rows or [])
    if depth_rows and (view.depth is not None or view.depth_png is not None):
        dframes = [int(frame_index[r]) for r in depth_rows]
        source = dict(view.depth_note or {})
        if view.depth_png is not None:
            pngs = [view.depth_png(r) for r in depth_rows]
            maps = (FD.decode(FD.read_png(p)) for p in pngs)
        else:
            pngs = None
            maps = (np.asarray(view.depth(r), np.float32) for r in depth_rows)
        depth_rel = Path('wt3d_v1')/view.dataset/view.split/'depth'/f'{view.video_id}.npz'
        full_dir = None if full_depth_root is None else Path(full_depth_root)/view.dataset/view.split/view.video_id
        tee = None
        if full_dir is not None and pngs is None:
            tee = FD.FullDepthTee(full_dir, view.video_id, dframes, (H, W), source=source, kind=view.depth_kind)
            maps = tee.wrap(maps)
        dinfo = D.write_depth_cache(root/depth_rel, view.video_id, dframes, maps, (H, W), source=source)
        full_meta = tee.finish() if tee is not None else (
            _link_full_depth(full_dir, view.video_id, dframes, pngs, (H, W), source) if full_dir is not None else None)
        modalities['depth'] = dict(format=dinfo['format'], path=str(depth_rel), sha256=dinfo['sha256'],
                                   mean_coverage=dinfo['mean_coverage'], frames_with_depth=dinfo['frames_with_depth'],
                                   full_depth=None if full_meta is None else dict(
                                       format=full_meta['format'], frames=len(full_meta['frames']),
                                       directory=f'<full_depth_root>/{view.dataset}/{view.split}/{view.video_id}'),
                                   **source)
        dnote = dict(depth_frames=dinfo['frames_with_depth'], depth_mean_coverage=dinfo['mean_coverage'],
                     full_depth_frames=None if full_meta is None else len(full_meta['frames']))
    if view.masks is not None:
        modalities['mask'] = dict(source=view.mask_note, stored='mask_rle/mask_index on the frames listed by the '
                                  'dataset (others: presence -1 unless the box is out of view)')

    tracks = []
    for j, tr in enumerate(view.tracks):
        tracks.append(dict(track_id=j, category_name=tr.category_name, prompt=None, rigid=True,
                           symmetry=tr.symmetry, source_ids=tr.source_ids,
                           box_object_frame=dict(lo=np.asarray(tr.lo, float).tolist(), hi=np.asarray(tr.hi, float).tolist()),
                           box_axes=namings[j], **tr.extra))
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=view.video_id, dataset=view.dataset,
        split=view.split, license=view.license, gt_quality=view.gt_quality,
        source=dict(kind='video', path=str(view.rgb), native_fps=float(view.native_fps), width=W, height=H,
                    time_base=view.time_base, num_native_frames=F, **view.source_extra),
        camera=dict(model='pinhole', undistorted=True, intrinsics='per_frame' if K.ndim == 3 else 'static',
                    pose='world_from_camera' if wfc is not None else 'none',
                    gravity_world=None if view.gravity_up_world is None else
                    (np.asarray(view.gravity_up_world, float) / np.linalg.norm(view.gravity_up_world)).tolist(),
                    gravity_source=view.gravity_source,
                    pixel_convention='K = the slim store K (OpenCV, pixel centres on integers) + 0.5 on the principal point',
                    **view.camera_extra),
        tracks=tracks, modalities=modalities,
        provenance=dict(converter=converter, common='scripts/data_prep/wt3d/posevideo_common.py', git=git,
                        axis_naming=AXIS_NAMING,
                        box_rule=('object box (lo/hi in object coordinates) x per-frame object->camera pose; axes '
                                  'named once per track (see tracks[].box_axes); no per-frame relabelling'),
                        presence_rule=('mask frames: 1 non-empty / 0 empty; other frames: 0 out of view or behind, '
                                       'else -1; views without masks: in-view boxes are 1 (2D = truncated projection)'),
                        visibility='not stored (-1)', **view.provenance_extra))
    if view.gt_quality == 'pseudo':
        flip = flip_rename(arrays, view.native_fps)
        meta['provenance']['flip_repair'] = dict(rule=FLIP_RULE, **flip)
    cont = rotation_continuity(arrays)
    meta['provenance']['rotation_continuity'] = dict(rule=CONTINUITY, **cont)
    meta, arrays, unprompted = PR.apply_prompt_rule(meta, arrays)
    out = root/'wt3d_v1'/view.dataset/view.split/'videos'/f'{view.video_id}.npz'
    info, report = S.write_video(out, meta, arrays, check_files=True, root=root)
    note = dict(video_id=view.video_id, frames=F, tracks=N, unprompted_tracks=unprompted,
                presence_reasons=dict(reasons), behind_camera=int(behind.sum()),
                object_frames_3d=int(valid3.sum()), **cont, warnings=dict(report.warnings), stats=report.stats, **dnote)
    return dict(info, path=f'videos/{view.video_id}.npz'), note


# ----------------------------------------------------------------------------- G3T gravity records

G3T_METHOD = 'g3t_v1'
GROUP_OUTLIER_DEG = 10.0


def load_gravity(directory, dataset, split, group=None):
    """estimate_gravity.py records (``<dir>/<dataset>_<split>.shard*.jsonl``) -> {video_id: record}.

    Only ``method == g3t_v1`` records are accepted (GeoCalib records are wrong on close-ups, §4b).
    ``group(video_id) -> key``: views that share one world frame (e.g. the cameras of a DexYCB
    capture, all in the master-camera frame) get the robust mean of their world gravities
    (unit-vector mean, views > max(10 deg, median) from it dropped, iterated).
    """
    recs = {}
    for path in sorted(Path(directory).glob(f'{dataset}_{split}.shard*.jsonl')):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('down_world') is None:
                continue
            if r.get('method') != G3T_METHOD:
                raise ValueError(f"{r.get('video_id')}: gravity method {r.get('method')!r} != {G3T_METHOD!r}")
            recs[r['video_id']] = r
    if group is None:
        return recs
    groups = defaultdict(list)
    for vid in recs:
        groups[group(vid)].append(vid)
    out = {}
    for key, vids in groups.items():
        dirs = np.array([recs[v]['down_world'] for v in vids], np.float64)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        keep = np.ones(len(dirs), bool)
        for _ in range(5):
            m = dirs[keep].sum(0)
            m /= np.linalg.norm(m)
            ang = np.degrees(np.arccos(np.clip(dirs @ m, -1, 1)))
            new = ang <= max(GROUP_OUTLIER_DEG, float(np.median(ang)))
            if (new == keep).all():
                break
            keep = new
        for v, a in zip(vids, ang):
            out[v] = dict(recs[v], down_world=m.tolist(), per_video_down_world=recs[v]['down_world'],
                          group=str(key), group_views=len(vids), group_inliers=int(keep.sum()),
                          group_angle_deg=float(a), group_spread_deg=float(np.median(ang)))
    return out


def apply_gravity(view, record):
    """Set a view's world gravity from a G3T record (only when the converter has no true gravity)."""
    if record is None or view.gravity_up_world is not None or view.world_from_camera is None:
        return view
    view.gravity_up_world = -np.asarray(record['down_world'], np.float64)
    view.gravity_source = dict(method=record['method'], code='wilddet3d/wt3d/gravity.py (estimate_gravity.py)',
                               frames=record.get('frames'), inliers=record.get('inliers'),
                               spread_deg=record.get('spread_deg'), spread_max_deg=record.get('spread_max_deg'),
                               **{k: record[k] for k in ('group', 'group_views', 'group_inliers', 'group_angle_deg',
                                                         'group_spread_deg', 'per_video_down_world') if k in record})
    return view


# ----------------------------------------------------------------------------- driver

_GRAVITY = {}

def _work(item):
    make_views, unit, kw = item
    gravity = _GRAVITY       # set by run() before the pool forks (not pickled per task)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    out = []
    try:
        views = make_views(unit)
    except Exception as error:  # noqa: BLE001
        return [(str(unit), None, None, f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=8)}')]
    for view in views:
        if isinstance(view, tuple):          # (video_id, skip reason)
            out.append((view[0], None, dict(video_id=view[0], skipped=view[1]), None))
            continue
        try:
            apply_gravity(view, gravity.get(view.video_id))
            row, note = convert_view(view, **kw)
            out.append((view.video_id, row, note, None))
        except Exception as error:  # noqa: BLE001
            out.append((view.video_id, None, None, f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=8)}'))
    return out


def run(dataset, split, units, make_views, *, root, workers=16, full_depth_root=None, converter=None,
        selection=None, extra_report=None, resume=True, gravity=None):
    """Convert ``units`` (sequences; ``make_views(unit)`` -> list of View or (video_id, skip reason)).

    Resumable: a unit is skipped when its ``_notes/<unit>.json`` exists. Writes index.jsonl and
    conversion_report.json of the split.
    """
    from multiprocessing import get_context
    root = Path(root)
    out_dir = root/'wt3d_v1'/dataset/split
    notes_dir = out_dir/'_notes'
    notes_dir.mkdir(parents=True, exist_ok=True)
    git = git_head()
    global _GRAVITY
    _GRAVITY = gravity or {}
    kw = dict(root=root, full_depth_root=full_depth_root, git=git, converter=converter)
    if gravity:
        print(f'{dataset}/{split}: G3T gravity records for {len(gravity)} videos', flush=True)
    key = lambda u: str(u).replace('/', '_')  # noqa: E731
    todo = [u for u in units if not (resume and (notes_dir/f'{key(u)}.json').exists())]
    started = time.time()
    print(f'{dataset}/{split}: {len(units)} units, {len(todo)} to convert, workers {workers}', flush=True)
    failures = []
    ctx = get_context('fork')
    with ctx.Pool(workers, maxtasksperchild=50) as pool:
        for k, (unit, results) in enumerate(zip(todo, pool.imap(_work, [(make_views, u, kw) for u in todo]))):
            rec = []
            for vid, row, note, err in results:
                if err:
                    failures.append(dict(video_id=vid, error=err))
                    print(f'FAIL {vid}: {err.splitlines()[0]}', flush=True)
                rec.append(dict(video_id=vid, row=row, note=note, error=err))
            (notes_dir/f'{key(unit)}.json').write_text(json.dumps(rec) + '\n')
            if (k + 1) % 50 == 0:
                print(json.dumps(dict(t=time.strftime('%H:%M:%S'), done=k + 1, of=len(todo),
                                      failed=len(failures))), flush=True)
    return write_outputs(dataset, split, out_dir, root, converter, selection, extra_report, started)


def write_outputs(dataset, split, out_dir, root, converter, selection, extra_report, started=None):
    rows, notes, skipped, failures = [], [], [], []
    for path in sorted((out_dir/'_notes').glob('*.json')):
        for rec in json.loads(path.read_text()):
            if rec.get('error'):
                failures.append(dict(video_id=rec['video_id'], error=rec['error'].splitlines()[0]))
            elif rec['row'] is None:
                skipped.append(rec['note'])
            elif (out_dir/rec['row']['path']).exists():
                rows.append(rec['row'])
                notes.append(rec['note'])
    S.write_index(out_dir, rows)
    agg = defaultdict(int)
    warnings = defaultdict(int)
    for n in notes:
        for k2, v in n['presence_reasons'].items():
            agg[k2] += v
        for k2, v in (n.get('warnings') or {}).items():
            warnings[k2] += v
    report = dict(dataset=dataset, split=split, converter=converter, common='posevideo_common.py', git=git_head(),
                  selection=selection, videos=len(rows), tracks=sum(r['num_tracks'] for r in rows),
                  frames=sum(r['num_frames'] for r in rows),
                  unprompted_tracks=sum(len(n['unprompted_tracks']) for n in notes),
                  object_frames_3d=sum(n['object_frames_3d'] for n in notes),
                  depth_frames=sum(n.get('depth_frames') or 0 for n in notes),
                  full_depth_frames=sum(n.get('full_depth_frames') or 0 for n in notes),
                  presence_reasons=dict(agg), validator_warnings=dict(warnings),
                  skipped=skipped, failures=failures, prompt_rule=PR.PROMPT_RULE,
                  seconds_this_run=None if started is None else round(time.time() - started, 1),
                  **(extra_report or {}))
    (out_dir/'conversion_report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('videos', 'tracks', 'frames', 'unprompted_tracks', 'depth_frames')}
                     | dict(skipped=len(skipped), failures=len(failures))), flush=True)
    return report


def base_args(parser, dataset):
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT, help='WT3D root to write (default: $WT3D_ROOT, else data/wt3d)')
    parser.add_argument('--full-depth-root', type=Path, default=DEFAULT_FULL_DEPTH_ROOT)
    parser.add_argument('--no-full-depth', action='store_true')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--only', nargs='*', help='sequence ids to convert (smoke tests)')
    parser.add_argument('--limit', type=int, help='first N sequences only (smoke tests)')
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--gravity', type=Path, help='estimate_gravity.py (G3T) output dir, for views without a true '
                        'gravity (e.g. <wt3d>/raw/<ds>/_checks/gravity_g3t)')
    return parser
