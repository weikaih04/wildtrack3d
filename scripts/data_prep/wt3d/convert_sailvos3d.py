#!/usr/bin/env python
"""Convert SAIL-VOS 3D (GTA-V synthetic video, per-frame object meshes) to WT3D-Video v1 -- every split, one code path.

Input (``--sailvos-root``, the extracted release, read in place; see ``scripts/data_prep/sailvos3d/README.md``):
``sailvos3d/<video>/{images/NNNNNN.bmp, depth/NNNNNN.npy, visible/NNNNNN.npy, camera/NNNNNN.yaml,
rage_matrices/NNNNNN.npz}``, ``mesh/{train,val}/<video>/<IIII>_<Ped|Prop|Vehicle>_.../<NNNNNN>_mesh/mesh.obj``,
``annotation/{train,val}_24.json``, ``split/split_{train,val}.txt``.

``--split heldout`` = official val videos with RGB (the benchmark list of ``raw/sailvos3d/_receipts/selection.json``);
``--split train`` = official train videos with RGB and meshes, minus ``heldout.filter_rows`` (registry). 31 of the 202
videos have no RGB in the release and cannot be converted. Output ``<root>/wt3d_v1/sailvos3d/<split>/``.

Conventions (each checked numerically, see tests/track3d/test_convert_sailvos3d.py and the conversion report):

* Frames: ``frame_index`` = the source frame number (``NNNNNN``; frames are 0..n-1 without holes). No frame rate is
  stored on disk; the SAIL-VOS paper (Hu et al., CVPR 2019, Sec. 3) states the capture loop (resume the game, wait
  1 ms, pause, record) gives "a sampling rate of around 8 frames per second" -> ``time_base='nominal'``,
  ``native_fps = 8``, ``timestamp_s = frame_index / 8`` (game time between frames is not exactly constant).
* Camera: ``camera/*.yaml`` K holds fx, fy only; K_cv = [[fx, 0, W/2], [0, fy, H/2], [0, 0, 1]] (pixel edges on
  integers: projected mesh vertex extents match the modal mask boxes [xmin, ymin, xmax+1, ymax+1] with mean offset
  ~0 px, a centre convention would give 0.5 px). ``Rt`` maps the z-up GTA world (metres) to the OpenGL camera;
  OpenCV camera = diag(1, -1, -1) * OpenGL, ``world_from_camera`` = inverse of [D R | D t], ``gravity_world``
  = [0, 0, 1]. Intrinsics are per frame (cut-scene zooms). Some frames have no camera / rage matrix.
* Shots: box tracks are computed once per source video over every frame with a camera (``sailvos_boxes``), then the
  video is cut into shots, one WT3D video ``sailvos3d_<video>__<k>`` per shot (k = index of the shot among all shots
  of the source video, also when there is one shot). A cut between consecutive camera frames is (a) a camera-centre
  jump > 1 m that is not continuous motion (the step differs from both neighbouring steps by > 0.5x its length),
  (b) an isolated rotation > 30 deg (both neighbouring steps rotate < half as much) or (c) an isolated zoom
  |log(fx ratio)| > 0.2. A run of frames without camera is bridged (kept with ``camera_valid=False``: RGB, masks,
  presence, no 3D, no depth) if it is at most 8 frames long and the cameras on both sides pass (a)-(c) without the
  continuity exemption; otherwise the run is dropped and cuts the video. Camera-less frames at the start / end of a
  video are dropped. Shots with < 2 frames are dropped.
* 3D boxes: ``rigid_track`` (Prop / Vehicle: one box carried by sub-mesh registration, fixed dimensions) or
  ``person_track`` (Ped: torso registration, per-frame extents). World box -> camera: c = corners.mean(0),
  ext = ptp(corners @ R_w, 0) along the box axes (x = long side / facing, y, z = up),
  ``center_cam = R_cv c + t_cv``, ``R_cam = R_cv R_w Q`` with Q = [[1,0,0],[0,0,1],[0,-1,0]] (local y = -up, i.e.
  gravity down; local z = old y), ``dimensions = [W, H, L] = [ext_y, ext_z, ext_x]``. ``box3d_source`` = manual
  for registered frames, interpolated for the nearest-yaw fallback; ``rotation_valid`` = registered. Boxes whose
  centre is not in front of the camera are not stored (``behind_camera``). Two converter-side corrections of the
  ``sailvos_boxes`` output (``retighten_rigid``, ``drop_fragments``): a rigid box fitted in a tilted or partial
  reference frame is refitted in the registered frame where the object is complete and its gravity-aligned box is
  tightest, and boxes fitted to partial mesh dumps (e.g. 141 of 24,539 vertices of a car) are dropped.
* Presence: 1 if the modal instance mask (``visible/*.npy`` == instance id) is non-empty, else 0 (GTA renders every
  instance id, so an empty mask means out of view or fully occluded); -1 only without a ``visible`` file.
  ``bbox2D_tight`` and ``mask_rle`` from that mask; ``bbox2D_proj/trunc/truncation`` from the 3D box.
  ``visibility`` = 1 - ``occlude_rate`` of the annotation json (= area_visible / area of the in-image amodal mask,
  verified exactly), only for the objects of the 24 annotated categories; -1 otherwise.
* Tracks: every object with a non-empty modal mask in at least one frame of the shot; ``track_id`` = instance id;
  prompt by ``wt3d_prompt_v2`` (tracks without an eligible frame keep ``prompt = None``). category = the annotation
  model's category (24 classes), else person / vehicle / object by mesh kind. ``symmetry`` = 'yaw_180' for rigid
  objects (front / back of the fitted box is arbitrary) and for people whose facing vote is 'unknown', None for
  people with a facing vote.
* Depth: GTA depth buffer -> camera Z with the authors' recipe (ndc_z = d / 6 - 4e-5, camera = ndc @ P_inv, row
  vectors, Z = -z/w), pixel centres at ((u + 0.5) * 2 / W - 1, ...); Z depends only on ndc_z (the preview helper's
  2/(W-1) x/y mapping gives identical Z). Invalid (NaN): far plane (ndc_z <= 0), Z <= 0 or Z > 1000 m.
  ``depth.write_depth_cache`` on the shot's camera frames.

Usage (cwd = repo; PYTHONPATH=<repo>[:third_party/sam3]):
  python scripts/data_prep/wt3d/convert_sailvos3d.py --split heldout --root ROOT [--workers 16] [--videos V ...]
  python scripts/data_prep/wt3d/convert_sailvos3d.py --split train   --root ROOT [--workers 16]
  python scripts/data_prep/wt3d/convert_sailvos3d.py visual --split heldout --root ROOT --videos ID ... --out DIR
"""
from __future__ import annotations

import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import collections
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO), str(REPO/'scripts'/'data_prep'/'sailvos3d')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import sailvos_boxes as SB  # noqa: E402
from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.wt3d import masks as MK  # noqa: E402
from wilddet3d.wt3d import protocol as PR  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

DATASET = 'sailvos3d'
SAILVOS_ROOT = str(Path(os.environ.get('WT3D_RAW_ROOT') or ws('data/raw'))/'sailvos3d')   # the extracted release
CONVERTER = 'scripts/data_prep/wt3d/convert_sailvos3d.py'
LICENSE = ('SAIL-VOS 3D terms (sailvos.web.illinois.edu): non-commercial research use only, distributed on request '
           'by the authors, no redistribution; requires owning GTA V')
NATIVE_FPS = 8.0
TIME_NOTE = ('no frame rate is stored in the release; SAIL-VOS (Hu et al., CVPR 2019, Sec. 3): the capture loop '
             '(resume, wait 1 ms, pause, record) gives "a sampling rate of around 8 frames per second". '
             'timestamp_s = frame_index / 8 is nominal; game time between frames is not exactly constant')
GT_NOTE = ('synthetic: masks, depth and cameras are exported by the GTA-V renderer; 3D boxes are fitted to the '
           'released per-frame object meshes (no object frame is released) by sailvos_boxes.py: rigid objects carry '
           'one gravity-aligned box by sub-mesh registration, people get a gravity-aligned box at the registered '
           'torso yaw with per-frame extents (scripts/data_prep/sailvos3d/BOX_TRACKS.md)')
CUT_JUMP_M = 1.0
CUT_CONTINUITY = 0.5
CUT_ROT_DEG = 30.0
CUT_LOG_ZOOM = 0.2
MAX_BRIDGE = 8
MIN_SHOT_FRAMES = 2
MAX_DEPTH_M = 1000.0
DCV = np.diag([1., -1., -1.])  # OpenGL camera -> OpenCV camera
Q_WT3D = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])  # box axes (x, y, z=up) -> WildDet3D (x=L, y=down, z=W)
KIND_CATEGORY = {'Ped': 'person', 'Vehicle': 'vehicle', 'Prop': 'object'}
YAML_LOADER = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)


# ----------------------------------------------------------------------------------------------
# Cameras
# ----------------------------------------------------------------------------------------------
def read_camera(video_dir, frame):
    """(fx, fy, Rt [3, 4]) of a frame, or None when the release has no camera for it."""
    path = Path(video_dir)/'camera'/f'{frame:06d}.yaml'
    if not path.is_file():
        return None
    data = yaml.load(path.read_text(), Loader=YAML_LOADER)
    K, Rt = np.asarray(data['K'], np.float64), np.asarray(data['Rt'], np.float64)
    if K.shape != (3, 3) or Rt.shape != (3, 4) or np.abs(K[[0, 0, 1, 1], [1, 2, 0, 2]]).max() > 0:
        raise ValueError(f'{path}: unexpected camera layout')
    return float(K[0, 0]), float(K[1, 1]), Rt


def intrinsics(fx, fy, width, height):
    """OpenCV K (pixel edges on integers) of a SAIL-VOS camera: principal point at the image centre."""
    return np.array([[fx, 0., width/2], [0., fy, height/2], [0., 0., 1.]])


def cv_from_world(Rt):
    """(R, t) of the OpenCV camera from the z-up GTA world."""
    Rt = np.asarray(Rt, np.float64)
    return DCV @ Rt[:, :3], DCV @ Rt[:, 3]


def world_from_camera(Rt):
    R, t = cv_from_world(Rt)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ t
    return T


def camera_centre(Rt):
    Rt = np.asarray(Rt, np.float64)
    return -Rt[:, :3].T @ Rt[:, 3]


def _angle_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Rb @ Ra.T) - 1)/2, -1, 1))))


def split_shots(num_frames, cams):
    """Shots of a source video from its cameras ``{frame: (fx, fy, Rt)}`` (see module docstring).

    Returns (shots, stats): shots = list of lists of frame numbers (bridged camera-less frames included), in order;
    stats counts the cut reasons and the dropped camera-less frames.
    """
    stats = collections.Counter()
    centre = {f: camera_centre(c[2]) for f, c in cams.items()}
    rot = {f: np.asarray(c[2], np.float64)[:, :3] for f, c in cams.items()}
    zoom = {f: np.log(c[0]) for f, c in cams.items()}

    def step(a, b):
        return centre[b]-centre[a], _angle_deg(rot[a], rot[b]), zoom[b]-zoom[a]

    def big(a, b):  # transition a -> b fails the plain thresholds
        v, ang, dz = step(a, b)
        return np.linalg.norm(v) > CUT_JUMP_M or ang > CUT_ROT_DEG or abs(dz) > CUT_LOG_ZOOM

    def cut_adjacent(f):  # cameras at f and f + 1
        v, ang, dz = step(f, f+1)
        prev = step(f-1, f) if f-1 in cams else None
        nxt = step(f+1, f+2) if f+2 in cams else None
        j = np.linalg.norm(v)
        if j > CUT_JUMP_M:
            dv = [np.linalg.norm(v-n[0]) for n in (prev, nxt) if n is not None]
            if not dv or min(dv) > CUT_CONTINUITY*j:
                return 'translation'
        neighbours = [n for n in (prev, nxt) if n is not None]
        if ang > CUT_ROT_DEG and all(n[1] < 0.5*ang for n in neighbours):
            return 'rotation'
        if abs(dz) > CUT_LOG_ZOOM and all(abs(n[2]) < 0.5*abs(dz) for n in neighbours):
            return 'zoom'
        return None

    with_cam = sorted(cams)
    shots, current = [], []
    if with_cam:
        stats['camera_less_frames_at_start'] = with_cam[0]
        stats['camera_less_frames_at_end'] = num_frames-1-with_cam[-1]
    for a, b in zip(with_cam, with_cam[1:] + [None]):
        current.append(a)
        if b is None:
            break
        gap = b-a-1
        if gap == 0:
            reason = cut_adjacent(a)
        elif gap <= MAX_BRIDGE and not big(a, b):
            current.extend(range(a+1, b))
            stats['camera_less_frames_bridged'] += gap
            reason = None
        else:
            reason = 'camera_less_run'
            stats['camera_less_frames_dropped'] += gap
        if reason:
            stats[f'cut_{reason}'] += 1
            shots.append(current)
            current = []
    if current:
        shots.append(current)
    return shots, stats


# ----------------------------------------------------------------------------------------------
# Boxes
# ----------------------------------------------------------------------------------------------
def box_world_to_wt3d(corners_w, R_w, Rt):
    """``sailvos_boxes`` world box (corners [8, 3], axes R_w [3, 3]; z-up world) -> (center_cam, dims, R_cam)."""
    corners_w, R_w = np.asarray(corners_w, np.float64), np.asarray(R_w, np.float64)
    c = corners_w.mean(0)
    ext = np.ptp(corners_w @ R_w, 0)
    R, t = cv_from_world(Rt)
    return R @ c + t, np.array([ext[1], ext[2], ext[0]]), R @ R_w @ Q_WT3D


def object_kind(mesh_dir_name):
    """'Ped' | 'Prop' | 'Vehicle' from ``<IIII>_<kind>_...``."""
    kind = mesh_dir_name.split('_')[1]
    if kind not in KIND_CATEGORY:
        raise ValueError(f'unknown object kind in {mesh_dir_name}')
    return kind


def box_diagonal(corners, R):
    return float(np.linalg.norm(np.ptp(np.asarray(corners, np.float64) @ np.asarray(R, np.float64), 0)))


def drop_fragments(boxes, person):
    """Remove boxes fitted to a partial mesh dump ({frame: (corners, R, registered)} -> (kept, dropped frames)).

    GTA sometimes dumps only a fragment of an object (e.g. 141 of 24,539 vertices of a car, a lamp's bulb) for a
    run of frames. Such frames cannot be registered, and the nearest-yaw fallback fits its box to the fragment.
    Rigid objects: a fallback box whose diagonal is outside [0.6, 1/0.6] x the registered box diagonal (the fixed
    reference box; median of all frames if none registered) is dropped; registered frames carry the reference box
    and are kept. People (per-frame extents, registered or not): a box whose diagonal is < 0.5 x the track's median
    diagonal is dropped (crouching / sitting / lying stay above 0.6).
    """
    if not boxes:
        return boxes, []
    diag = {f: box_diagonal(c, R) for f, (c, R, _) in boxes.items()}
    if person:
        ref = float(np.median(list(diag.values())))
        bad = [f for f in boxes if diag[f] < 0.5*ref]
    else:
        reg = [diag[f] for f, b in boxes.items() if b[2]]
        ref = float(np.median(reg if reg else list(diag.values())))
        bad = [f for f, b in boxes.items() if not b[2] and not 0.6*ref <= diag[f] <= ref/0.6]
    return {f: b for f, b in boxes.items() if f not in set(bad)}, sorted(bad)


def retighten_rigid(data, track, max_samples=60, complete_frac=0.95, keep_tol=1.05):
    """Re-reference a ``rigid_track`` box to the registered frame where the object is complete and its
    gravity-aligned box is tightest; returns (track, info).

    ``rigid_track`` fits its single box in the frame with the most matched points. When the object is tilted in
    that frame (a bicycle falling over, a thrown prop), the gravity-aligned box is loose and stays loose in every
    frame; when that frame's dump lacks a part (LOD variant without a lamp arm), the box is too small everywhere.
    The registration itself is unaffected, so the box is refitted in a better frame and carried with the same
    per-frame rigid motions: frames whose vertices, expressed in the box frame, span >= 95 % of the largest such
    extent (per axis) are complete; among those (<= 60 evenly sampled), the one whose gravity-aligned
    minimum-area box has the smallest volume is used, unless the original reference is within 5 % of it.
    Unregistered (fallback) frames keep their own per-frame fit.
    """
    reg = [i for i, t in enumerate(track) if t is not None and t['registered'] and data[i] is not None]
    if len(reg) < 2:
        return track, None
    ref = reg[0]   # every registered frame carries the same (rigid) box
    sample = sorted(set(reg[::max(1, len(reg)//max_samples)]))
    centre = {i: np.asarray(track[i]['corners']).mean(0) for i in reg}
    extent = {i: np.ptp((data[i]['V'] - centre[i]) @ track[i]['R'], 0) for i in sample}
    best_ext = np.max(np.stack(list(extent.values())), 0)
    complete = [i for i in sample if np.all(extent[i] >= complete_frac*best_ext)]
    old_volume = float(np.ptp(np.asarray(track[ref]['corners']) @ track[ref]['R'], 0).prod())
    fits = {}
    for i in complete:
        yaw = SB.min_area_yaw(data[i]['V'])
        corners, R = SB.box_at_yaw(data[i]['V'], yaw)
        fits[i] = (float(np.ptp(corners @ R, 0).prod()), corners, R)
    if not fits:
        return track, None
    star = min(fits, key=lambda i: fits[i][0])
    old_covers = np.all(np.ptp(np.asarray(track[ref]['corners']) @ track[ref]['R'], 0) >= complete_frac*best_ext)
    if old_covers and old_volume <= keep_tol*fits[star][0]:
        return track, dict(rereferenced=False, volume=old_volume)
    _, corners_star, R_star = fits[star]
    out = list(track)
    for j in reg:
        M = np.asarray(track[j]['R']) @ np.asarray(track[star]['R']).T     # rigid motion frame star -> frame j
        out[j] = dict(corners=(corners_star - centre[star]) @ M.T + centre[j], R=M @ R_star, registered=True)
    return out, dict(rereferenced=True, frame_index=star, volume=fits[star][0], old_volume=old_volume,
                     old_covered_complete_extent=bool(old_covers))


def object_track(job):
    """Worker: box track of one object over the given camera frames -> dict(frames={f: (corners, R, registered)})."""
    mesh_dir, frames, Rts = job['mesh_dir'], job['frames'], job['Rt']
    started = time.time()
    person = object_kind(Path(mesh_dir).name) == 'Ped'
    try:
        data = SB.load_object_frames(mesh_dir, frames, lambda f: Rts[f], person=person)
        if not any(d is not None for d in data):
            return dict(key=job['key'], frames={}, info={}, seconds=time.time()-started)
        track, info = (SB.person_track if person else SB.rigid_track)(data)
        if not person:
            track, tight = retighten_rigid(data, track)
            if tight and tight.get('frame_index') is not None:
                tight['frame_index'] = frames[tight['frame_index']]
            info['retighten'] = tight
        out = {f: (np.asarray(t['corners'], np.float64), np.asarray(t['R'], np.float64), bool(t['registered']))
               for f, t in zip(frames, track) if t is not None}
        out, fragments = drop_fragments(out, person)
        info = {k: v for k, v in info.items() if k != 'ref'} | ({'ref_frame': frames[info['ref']]} if 'ref' in info else {})
        info['fragment_frames'] = fragments
        return dict(key=job['key'], frames=out, info=info, seconds=time.time()-started)
    except Exception as error:  # noqa: BLE001 - one object never stops a video
        return dict(key=job['key'], frames={}, info={}, error=f'{type(error).__name__}: {error}',
                    traceback=traceback.format_exc(limit=3), seconds=time.time()-started)


# ----------------------------------------------------------------------------------------------
# Depth
# ----------------------------------------------------------------------------------------------
def depth_m(video_dir, frame, height, width):
    """GTA depth buffer -> FP32 OpenCV camera-Z metres [H, W], NaN where invalid (see module docstring)."""
    d = np.load(Path(video_dir)/'depth'/f'{frame:06d}.npy').astype(np.float64)
    if d.shape != (height, width):
        raise ValueError(f'depth {d.shape} != image {(height, width)}')
    P_inv = np.load(Path(video_dir)/'rage_matrices'/f'{frame:06d}.npz')['P_inv'].astype(np.float64)
    ndc_z = d/6.0 - 4e-5
    x = (np.arange(width) + 0.5)*2/width - 1
    y = 1 - (np.arange(height) + 0.5)*2/height
    X, Y = x[None, :], y[:, None]
    z = X*P_inv[0, 2] + Y*P_inv[1, 2] + ndc_z*P_inv[2, 2] + P_inv[3, 2]
    w = X*P_inv[0, 3] + Y*P_inv[1, 3] + ndc_z*P_inv[2, 3] + P_inv[3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        Z = -z/w
    Z[~np.isfinite(Z) | (ndc_z <= 0) | (Z <= 0) | (Z > MAX_DEPTH_M)] = np.nan
    return Z.astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------
def load_annotation(path, videos=None):
    """Compact per-video tables of ``annotation/<split>_24.json``:
    {video: dict(objects={instance id: (model name, category)}, occlude={(frame, instance id): occlude_rate})}."""
    data = json.load(open(path))
    names = {v['id']: v['vid_name'] for v in data['videos']}
    images = {i['id']: (names[i['video_id']], int(i['frame_id'])) for i in data['images']}
    models = {m['id']: (m['name'], m['category_name']) for m in data['models']}
    out = {}
    for a in data['annotations']:
        video, frame = images[a['image_id']]
        if videos is not None and video not in videos:
            continue
        d = out.setdefault(video, dict(objects={}, occlude={}))
        d['objects'][int(a['obj_id'])] = models[a['model_id']]
        d['occlude'][(frame, int(a['obj_id']))] = float(a['occlude_rate'])
    return out


def video_list(args):
    """(videos, selection record) of the split."""
    root = Path(args.sailvos_root)
    has_rgb = lambda v: (root/'sailvos3d'/v/'images').is_dir()  # noqa: E731
    if args.split == 'heldout':
        sel = json.load(open(Path(args.root)/'raw'/DATASET/'_receipts'/'selection.json'))
        vids = [v for v in sel['benchmark'] if has_rgb(v)]
        rec = dict(selection='raw/sailvos3d/_receipts/selection.json benchmark (official val with RGB)',
                   official_val=len(sel['official_heldout_ids']), no_rgb=sorted(sel['no_rgb']))
    else:
        from wilddet3d.wt3d import heldout as H

        official = [v for v in (root/'split'/'split_train.txt').read_text().split() if v]
        usable = [v for v in official if has_rgb(v) and (root/'mesh'/'train'/v).is_dir()]
        registry = H.load_registry(Path(args.root)/H.REGISTRY_NAME)
        kept, dropped = H.filter_rows([dict(video_id=f'{DATASET}_{v}') for v in usable], DATASET,
                                      lambda r: H.source_id(DATASET, r['video_id']), registry)
        vids = [r['video_id'][len(DATASET)+1:] for r in kept]
        rec = dict(selection='official split_train.txt videos with RGB and meshes, minus the held-out registry',
                   official_train=len(official), no_rgb=sorted(v for v in official if not has_rgb(v)),
                   no_mesh=sorted(v for v in official if has_rgb(v) and not (root/'mesh'/'train'/v).is_dir()),
                   held_out=sorted(r['video_id'] for r in dropped))
    if args.videos:
        vids = [v for v in vids if v in set(args.videos)]
    return vids, rec


def mesh_split_of(root, video):
    for split in ('val', 'train'):
        if (Path(root)/'mesh'/split/video).is_dir():
            return split
    raise FileNotFoundError(f'no mesh directory for {video}')


def scan_video(job):
    """Worker, stage 1: frames, cameras, shots and per-frame visible ids/pixel counts of one source video."""
    video, root = job['video'], Path(job['root'])
    vdir = root/'sailvos3d'/video
    frames = sorted(int(p.stem) for p in (vdir/'images').glob('*.bmp'))
    if frames != list(range(len(frames))):
        raise ValueError(f'{video}: image frames are not 0..n-1')
    cams = {}
    for f in frames:
        c = read_camera(vdir, f)
        if c is not None:
            if not (vdir/'rage_matrices'/f'{f:06d}.npz').is_file():
                raise ValueError(f'{video} {f}: camera without rage matrix')
            cams[f] = c
    shots, stats = split_shots(len(frames), cams)
    visible = {}
    for f in frames:
        path = vdir/'visible'/f'{f:06d}.npy'
        if not path.is_file():
            continue
        ids, counts = np.unique(np.load(path), return_counts=True)
        visible[f] = {int(i): int(n) for i, n in zip(ids, counts) if i > 0}
    msplit = mesh_split_of(root, video)
    mesh_dirs = {int(p.name[:4]): p.name for p in (root/'mesh'/msplit/video).iterdir() if p.is_dir()}
    return dict(video=video, num_frames=len(frames), cams=cams, shots=shots, shot_stats=dict(stats), visible=visible,
                mesh_split=msplit, mesh_dirs=mesh_dirs)


# ----------------------------------------------------------------------------------------------
# One shot -> one WT3D video
# ----------------------------------------------------------------------------------------------
def convert_shot(scan, k, shot, tracks_by_id, ann, root, split, width, height):
    """Write one shot; returns (index row or None, note)."""
    video = scan['video']
    sroot = Path(scan['root'])
    vdir = sroot/'sailvos3d'/video
    video_id = f'{DATASET}_{video}__{k}'
    frames = np.asarray(shot, np.int64)
    F = len(frames)
    cams = scan['cams']
    cam_ok = np.array([int(f) in cams for f in frames])
    # placeholder camera for camera-less (bridged) rows: the nearest camera frame of the shot
    cam_rows = np.flatnonzero(cam_ok)
    nearest = [int(frames[cam_rows[np.argmin(np.abs(cam_rows-t))]]) for t in range(F)]
    K = np.stack([intrinsics(cams[f][0], cams[f][1], width, height) for f in nearest])
    pose = np.stack([world_from_camera(cams[f][2]) for f in nearest])
    present_ids = sorted({i for f in shot for i, n in scan['visible'].get(int(f), {}).items() if n > 0})
    N = len(present_ids)
    if N == 0:
        return None, dict(video_id=video_id, frames=F, skipped='no visible object in the shot')
    arrays = S.empty_track_arrays(F, N)
    reg = np.zeros((F, N), bool)
    occ = (ann or {}).get('occlude', {})
    entries, counts = [], collections.Counter()
    for t, f in enumerate(frames.tolist()):
        vis_counts = scan['visible'].get(f)
        has_vis = vis_counts is not None
        vis = np.load(vdir/'visible'/f'{f:06d}.npy') if has_vis and any(i in vis_counts for i in present_ids) else None
        for j, iid in enumerate(present_ids):
            if not has_vis:
                arrays['presence'][t, j] = S.UNKNOWN
                continue
            if iid in vis_counts:
                mask = vis == iid
                arrays['presence'][t, j] = S.PRESENT
                arrays['bbox2D_tight'][t, j] = B.mask_box(mask)
                entries.append((t, j, MK.encode(mask)))
            else:
                arrays['presence'][t, j] = S.ABSENT
            if (f, iid) in occ:
                arrays['visibility'][t, j] = float(np.clip(1 - occ[(f, iid)], 0, 1))
            box = tracks_by_id.get(iid, {}).get('frames', {}).get(f)
            if box is None or not cam_ok[t]:
                if box is not None:
                    counts['box_on_camera_less_frame'] += 1
                continue
            center, dims, R_cam = box_world_to_wt3d(box[0], box[1], cams[f][2])
            if center[2] <= 0:
                arrays['behind_camera'][t, j] = True
                counts['box_center_behind_camera'] += 1
                continue
            arrays['center_cam'][t, j], arrays['dimensions'][t, j], arrays['R_cam'][t, j] = center, dims, R_cam
            arrays['valid3D'][t, j] = True
            arrays['valid3D_components'][t, j] = True
            arrays['box3d_source'][t, j] = S.SOURCE['manual' if box[2] else 'interpolated']
            reg[t, j] = box[2]
    arrays['rotation_valid'] = reg & arrays['valid3D']
    full = arrays['valid3D']
    proj, trunc, truncation = B.box2d_from_3d(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'],
                                              K[:, None], width, height)
    arrays['bbox2D_proj'] = np.where(full[..., None], proj, -1).astype(np.float32)
    arrays['bbox2D_trunc'] = np.where(full[..., None], trunc, -1).astype(np.float32)
    arrays['truncation'] = np.where(full, truncation, -1).astype(np.float32)
    arrays['mask_rle'], arrays['mask_index'] = MK.pack(entries)
    arrays.update(frame_index=frames, timestamp_s=frames/NATIVE_FPS, K=K.astype(np.float32),
                  world_from_camera=pose.astype(np.float32), camera_valid=cam_ok,
                  frame_path=np.array([str(vdir/'images'/f'{f:06d}.bmp') for f in frames.tolist()]))

    depth_frames = frames[cam_ok].tolist()
    depth_rel = Path('wt3d_v1')/DATASET/split/'depth'/f'{video_id}.npz'
    depth_source = dict(dataset=DATASET, sensor='GTA-V depth buffer (synthetic, exact)',
                        raw=str(vdir/'depth') + '/NNNNNN.npy + ' + str(vdir/'rage_matrices') + '/NNNNNN.npz:P_inv',
                        conversion='ndc_z = d / 6 - 4e-5; [x_ndc, y_ndc, ndc_z, 1] @ P_inv (row vectors), '
                                   'Z = -z / w; pixel centres x_ndc = (u + 0.5) * 2 / W - 1, y_ndc = 1 - (v + 0.5) * 2 / H',
                        invalid=f'far plane (ndc_z <= 0), Z <= 0 or Z > {MAX_DEPTH_M:g} m',
                        registration='same pixel grid as RGB')
    dinfo = D.write_depth_cache(Path(root)/depth_rel, video_id, depth_frames,
                                (depth_m(vdir, f, height, width) for f in depth_frames), (height, width),
                                source=depth_source)

    tracks = []
    for j, iid in enumerate(present_ids):
        mesh_dir = scan['mesh_dirs'].get(iid)
        kind = object_kind(mesh_dir) if mesh_dir else None
        model, category = (ann or {}).get('objects', {}).get(iid, (None, None))
        info = tracks_by_id.get(iid, {}).get('info', {})
        facing = info.get('facing')
        symmetry = ('yaw_180' if kind in ('Prop', 'Vehicle') or (kind == 'Ped' and facing != 'vote') else None) \
            if kind else None
        tracks.append(dict(
            track_id=int(iid), category_name=category or (KIND_CATEGORY[kind] if kind else None),
            category_source='annotation_24' if category else ('mesh_kind' if kind else None),
            prompt=None, rigid=None if kind is None else kind != 'Ped', symmetry=symmetry,
            source_ids=dict(instance_id=int(iid), model=model, kind=kind, mesh_dir=mesh_dir),
            box_track=dict(method='person_track' if kind == 'Ped' else 'rigid_track',
                           registered_fraction_video=info.get('registered'), facing=facing,
                           facing_agree=info.get('facing_agree'), residual_cm=info.get('residual_cm'),
                           ref_frame=info.get('ref_frame'), retighten=info.get('retighten'),
                           fragment_frames=len(info.get('fragment_frames', [])),
                           error=tracks_by_id.get(iid, {}).get('error'))
            if kind else None))
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=video_id, dataset=DATASET, split=split,
        license=LICENSE, gt_quality='synthetic', gt_note=GT_NOTE,
        source=dict(kind='frames', width=int(width), height=int(height), native_fps=NATIVE_FPS, time_base='nominal',
                    time_note=TIME_NOTE, video=video, shot=int(k), shot_frames=[int(frames[0]), int(frames[-1])],
                    num_native_frames=int(scan['num_frames']), video_dir=str(vdir),
                    frame_path_template=str(vdir/'images') + '/{frame_index:06d}.bmp',
                    shot_rule=shot_rule()),
        camera=dict(model='pinhole', undistorted=True, intrinsics='per_frame', pose='world_from_camera',
                    gravity_world=[0., 0., 1.],
                    pixel_convention='K = [[fx, 0, W/2], [0, fy, H/2], [0, 0, 1]], pixel edges on integers',
                    note='camera/*.yaml Rt maps the z-up GTA world (metres) to the OpenGL camera; OpenCV = diag(1,-1,-1) '
                         'OpenGL. Rows with camera_valid=False have no camera in the release: their K and '
                         'world_from_camera are copied from the nearest camera frame of the shot (placeholders)'),
        modalities=dict(depth=dict(format=dinfo['format'], path=str(depth_rel), sha256=dinfo['sha256'],
                                   mean_coverage=dinfo['mean_coverage'], frames_with_depth=dinfo['frames_with_depth'],
                                   **depth_source),
                        mask=dict(source='visible/NNNNNN.npy == instance id (modal, GTA instance buffer)',
                                  stored='mask_rle/mask_index, every frame with a non-empty mask')),
        tracks=tracks,
        provenance=dict(
            converter=CONVERTER, git=None, prompt_rule=PR.PROMPT_RULE,
            inputs=dict(sailvos_root=str(sroot), mesh=str(sroot/'mesh'/scan['mesh_split']/video),
                        annotation=str(sroot/'annotation'/f'{scan["mesh_split"]}_24.json')),
            box_mapping='world c = corners.mean(0), ext = ptp(corners @ R_w, 0); center_cam = R_cv c + t_cv, '
                        'R_cam = R_cv R_w Q, Q = [[1,0,0],[0,0,1],[0,-1,0]], dimensions = [ext_y, ext_z, ext_x]',
            box3d_source='manual = registered frame of the box track; interpolated = nearest-yaw fallback frame '
                         '(registered=False); rotation_valid = registered',
            presence_rule='1: modal mask non-empty; 0: empty (GTA renders every instance id: out of view or fully '
                          'occluded); -1: no visible/*.npy for the frame',
            visibility='1 - occlude_rate of annotation/<split>_24.json (in-image amodal); -1 for objects outside '
                       'the 24 annotated categories'))
    prompts = [PR.choose_prompt(arrays, j) for j in range(N)]
    order = sorted(range(N), key=lambda j: (prompts[j] is None, prompts[j]['frame_index'] if prompts[j] else 0,
                                            present_ids[j]))
    meta, arrays = S.select_tracks(meta, arrays, order)
    meta, arrays, unprompted = PR.apply_prompt_rule(meta, arrays)
    for track in meta['tracks']:
        if track['prompt'] is not None:
            track['prompt']['has_mask'] = track['prompt']['source'] == 'bbox2D_tight'
    out = Path(root)/'wt3d_v1'/DATASET/split/'videos'/f'{video_id}.npz'
    info, report = S.write_video(out, meta, arrays, check_files=True, root=root)
    valid = arrays['valid3D']
    kinds = collections.Counter(t['source_ids']['kind'] for t in meta['tracks'])
    note = dict(video_id=video_id, video=video, shot=k, frames=F, camera_less_frames=int((~cam_ok).sum()), tracks=N,
                unprompted_tracks=len(unprompted), kinds=dict(kinds),
                object_frames_3d=int(valid.sum()),
                registered_3d=int((valid & (arrays['box3d_source'] == S.SOURCE['manual'])).sum()),
                present_object_frames=int((arrays['presence'] == S.PRESENT).sum()),
                present_with_3d=int(((arrays['presence'] == S.PRESENT) & valid).sum()),
                counts=dict(counts), depth=dict(mean_coverage=dinfo['mean_coverage'],
                                                frames_with_depth=dinfo['frames_with_depth']),
                warnings=dict(report.warnings), stats=report.stats)
    return dict(info, path=f'videos/{video_id}.npz'), note


def convert_video_job(job):
    """Worker, stage 3: every shot of one source video."""
    started = time.time()
    scan = job['scan']
    rows, notes, errors = [], [], []
    for k, shot in enumerate(scan['shots']):
        if len(shot) < MIN_SHOT_FRAMES:
            notes.append(dict(video_id=f'{DATASET}_{scan["video"]}__{k}', frames=len(shot),
                              skipped=f'shot shorter than {MIN_SHOT_FRAMES} frames'))
            continue
        try:
            row, note = convert_shot(scan, k, shot, job['tracks'], job['ann'], job['root'], job['split'],
                                     job['width'], job['height'])
        except Exception as error:  # noqa: BLE001
            errors.append(dict(video_id=f'{DATASET}_{scan["video"]}__{k}', error=f'{type(error).__name__}: {error}',
                               traceback=traceback.format_exc(limit=5)))
            continue
        notes.append(note)
        if row:
            rows.append(row)
    return dict(video=scan['video'], rows=rows, notes=notes, errors=errors, seconds=time.time()-started)


def shot_rule():
    return dict(translation_m=CUT_JUMP_M, continuity=CUT_CONTINUITY, rotation_deg=CUT_ROT_DEG,
                log_zoom=CUT_LOG_ZOOM, max_bridged_camera_less_frames=MAX_BRIDGE, min_shot_frames=MIN_SHOT_FRAMES,
                rule='cut between consecutive camera frames on a non-continuous centre jump > translation_m, an '
                     'isolated rotation > rotation_deg or an isolated |log fx ratio| > log_zoom; camera-less runs '
                     '<= max_bridged frames with a small motion across them stay in the shot (camera_valid=False), '
                     'longer runs are dropped and cut')


# ----------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------
def image_size(root, video):
    from PIL import Image

    with Image.open(Path(root)/'sailvos3d'/video/'images'/'000000.bmp') as image:
        return image.size


def cmd_convert(args):
    t0 = time.time()
    root, sroot = Path(args.root), Path(args.sailvos_root)
    split_dir = root/'wt3d_v1'/DATASET/args.split
    split_dir.mkdir(parents=True, exist_ok=True)
    vids, selection = video_list(args)
    print(f'{len(vids)} videos', flush=True)
    ctx = mp.get_context('spawn')   # fork deadlocks when the caller already runs threads (e.g. under pytest)
    workers = max(1, min(args.workers, 16))
    timings = {}
    with ctx.Pool(workers) as pool:
        scans = pool.map(scan_video, [dict(video=v, root=str(sroot)) for v in vids], chunksize=1)
    timings['scan'] = time.time()-t0
    for s in scans:
        s['root'] = str(sroot)
    # box tracks: objects visible in some frame of a kept shot, over every camera frame of the source video
    jobs = []
    for s in scans:
        kept = [f for shot in s['shots'] if len(shot) >= MIN_SHOT_FRAMES for f in shot]
        ids = sorted({i for f in kept for i in s['visible'].get(f, {})})
        cam_frames = sorted(s['cams'])
        Rts = {f: s['cams'][f][2] for f in cam_frames}
        mroot = sroot/'mesh'/s['mesh_split']/s['video']
        for i in ids:
            if i in s['mesh_dirs']:
                jobs.append(dict(key=(s['video'], i), mesh_dir=str(mroot/s['mesh_dirs'][i]), frames=cam_frames, Rt=Rts,
                                 size=sum(1 for _ in (mroot/s['mesh_dirs'][i]).iterdir())))
    jobs.sort(key=lambda j: -j['size'])
    print(f'{len(jobs)} object tracks', flush=True)
    t1 = time.time()
    tracks = collections.defaultdict(dict)
    track_errors = []
    with ctx.Pool(workers) as pool:
        for n, r in enumerate(pool.imap_unordered(object_track, jobs, chunksize=1)):
            tracks[r['key'][0]][r['key'][1]] = r
            if 'error' in r:
                track_errors.append(dict(video=r['key'][0], instance=r['key'][1], error=r['error']))
            if n % 500 == 0:
                print(f'  tracks {n}/{len(jobs)} {time.time()-t1:.0f}s', flush=True)
    timings['tracks'] = time.time()-t1
    track_seconds = sum(r['seconds'] for v in tracks.values() for r in v.values())
    object_frames = sum(len(r['frames']) + len(r['info'].get('fragment_frames', [])) for v in tracks.values()
                        for r in v.values())
    t2 = time.time()
    ann_path = sroot/'annotation'/f'{"val" if args.split == "heldout" else "train"}_24.json'
    ann = load_annotation(ann_path, set(vids))
    timings['annotation'] = time.time()-t2
    t3 = time.time()
    convert_jobs = []
    for s in scans:
        W, H = image_size(sroot, s['video'])
        convert_jobs.append(dict(scan=s, tracks=tracks.get(s['video'], {}), ann=ann.get(s['video']),
                                 root=str(root), split=args.split, width=W, height=H))
    convert_jobs.sort(key=lambda j: -j['scan']['num_frames'])
    results = []
    with ctx.Pool(workers) as pool:
        for r in pool.imap_unordered(convert_video_job, convert_jobs, chunksize=1):
            results.append(r)
            print(f'  {r["video"]}: {len(r["rows"])} shots, {r["seconds"]:.0f}s, errors {len(r["errors"])}', flush=True)
    timings['convert'] = time.time()-t3
    rows = [row for r in results for row in r['rows']]
    notes = [n for r in results for n in r['notes']]
    errors = [e for r in results for e in r['errors']]
    for e in errors:
        print('ERROR', e['video_id'], e['traceback'], flush=True)
    converted = {r['video'] for r in results}
    existing = S.read_index(split_dir) if (split_dir/'index.jsonl').exists() and args.videos else []
    keep_old = [r for r in existing if r['video_id'].split('__')[0][len(DATASET)+1:] not in converted
                and (split_dir/r['path']).exists()]
    S.write_index(split_dir, keep_old + rows)
    report = build_report(args, selection, vids, scans, tracks, track_errors, notes, errors, rows, timings,
                          track_seconds, object_frames, time.time()-t0)
    name = 'conversion_report.json' if not args.videos else 'conversion_report_partial.json'
    (split_dir/name).write_text(json.dumps(report, indent=1, default=float) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_video', 'per_shot', 'skipped_shots')},
                     indent=1, default=float), flush=True)
    if errors:
        raise SystemExit(f'{len(errors)} shots failed')


def build_report(args, selection, vids, scans, tracks, track_errors, notes, errors, rows, timings, track_seconds,
                 object_frames, seconds):
    ok = [n for n in notes if 'skipped' not in n]
    skipped = [n for n in notes if 'skipped' in n]
    warn, pres, kinds, counts, shot_stats = (collections.Counter() for _ in range(5))
    for n in ok:
        warn.update(n['warnings'])
        pres.update(n['stats'].get('presence_counts', {}))
        kinds.update(n['kinds'])
        counts.update(n['counts'])
    for s in scans:
        shot_stats.update(s['shot_stats'])
    per_video = []
    for s in scans:
        mine = [n for n in ok if n['video'] == s['video']]
        tr = tracks.get(s['video'], {})
        per_video.append(dict(
            video=s['video'], frames=s['num_frames'], camera_frames=len(s['cams']), shots_detected=len(s['shots']),
            shots_written=len(mine), shots_short=sum(1 for sh in s['shots'] if len(sh) < MIN_SHOT_FRAMES),
            shot_lengths=[len(sh) for sh in s['shots']], frames_written=sum(n['frames'] for n in mine),
            tracks=sum(n['tracks'] for n in mine), objects_tracked=len(tr),
            object_frames_3d=sum(n['object_frames_3d'] for n in mine),
            registered_fraction_3d=(sum(n['registered_3d'] for n in mine)/max(1, sum(n['object_frames_3d'] for n in mine))),
            track_seconds=sum(r['seconds'] for r in tr.values()), shot_stats=s['shot_stats']))
    of3d = sum(n['object_frames_3d'] for n in ok)
    return dict(
        dataset=DATASET, split=args.split, generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        converter=CONVERTER, sailvos_root=str(args.sailvos_root), **selection, source_videos=len(vids),
        shots_detected=sum(len(s['shots']) for s in scans), shots_written=len(rows),
        shots_short_dropped=sum(1 for n in skipped if 'shorter' in n['skipped']),
        shots_without_visible_object=sum(1 for n in skipped if 'no visible' in n['skipped']),
        shot_errors=len(errors), errors=[dict(video_id=e['video_id'], error=e['error']) for e in errors],
        shot_rule=shot_rule(), shot_stats=dict(shot_stats),
        frames_written=sum(n['frames'] for n in ok), camera_less_frames_written=sum(n['camera_less_frames'] for n in ok),
        tracks=sum(n['tracks'] for n in ok), unprompted_tracks=sum(n['unprompted_tracks'] for n in ok),
        track_kinds=dict(kinds), object_tracks_fitted=sum(len(v) for v in tracks.values()),
        object_track_errors=track_errors, object_frames_fitted=object_frames,
        rigid_boxes_rereferenced=sum(bool((r['info'].get('retighten') or {}).get('rereferenced')) for v in tracks.values()
                                     for r in v.values()),
        fragment_frames_dropped=sum(len(r['info'].get('fragment_frames', [])) for v in tracks.values() for r in v.values()),
        object_frames_3d=of3d, registered_fraction_3d=sum(n['registered_3d'] for n in ok)/max(1, of3d),
        present_object_frames=sum(n['present_object_frames'] for n in ok),
        present_with_3d_fraction=sum(n['present_with_3d'] for n in ok)/max(1, sum(n['present_object_frames'] for n in ok)),
        presence_counts=dict(pres), counts=dict(counts), validator_warnings=dict(warn),
        depth=dict(mean_coverage_weighted=float(sum(n['depth']['mean_coverage']*n['frames'] for n in ok)/max(1, sum(n['frames'] for n in ok))),
                   frames_with_depth=sum(n['depth']['frames_with_depth'] for n in ok),
                   note='mean_coverage counts the center-pad border as uncovered'),
        native_fps=NATIVE_FPS, time_base='nominal', time_note=TIME_NOTE,
        timings_s=dict(timings, total=seconds, track_cpu=track_seconds,
                       ms_per_object_frame=1000*track_seconds/max(1, object_frames)),
        per_video=per_video, per_shot=ok, skipped_shots=skipped)


def cmd_visual(args):
    import cv2
    from wilddet3d.eval.track3d import visualize as V

    split_dir = Path(args.root)/'wt3d_v1'/DATASET/args.split
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for vid in args.videos:
        video = S.read_video(split_dir/'videos'/f'{vid}.npz')
        F = video.num_frames
        rows = sorted(set(np.linspace(0, F-1, min(F, 5)).round().astype(int).tolist()))
        sheet = V.contact_sheet(video, rows, root=args.root, tile_height=360)
        path = out/f'{vid}.jpg'
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd')
    for q in (p, sub.add_parser('visual')):
        q.add_argument('--split', choices=('heldout', 'train'), default='heldout')
        q.add_argument('--root', '--bench', default=str(S.data_root()), help='WT3D data root; output <root>/wt3d_v1/sailvos3d/<split>')
        q.add_argument('--sailvos-root', default=SAILVOS_ROOT)
        q.add_argument('--videos', nargs='*', default=None)
    p.add_argument('--workers', type=int, default=16)
    sub.choices['visual'].add_argument('--out', required=True)
    args = p.parse_args(argv)
    if args.cmd == 'visual':
        cmd_visual(args)
    else:
        cmd_convert(args)


if __name__ == '__main__':
    main()
