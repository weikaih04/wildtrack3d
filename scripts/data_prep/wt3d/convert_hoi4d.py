#!/usr/bin/env python
"""HOI4D (CVPR 2022) -> WT3D-Video v1, every split with one code path (docs/WT3D_DATA.md).

Splits (both OURS, built from the public release; HOI4D has no official val split):
  --split val    the instance-held-out benchmark, WT3D_ROOT/raw/hoi4d/_receipts/selection.json (157 sequences);
  --split train  download_hoi4d.train_partition (the other instances of the five val categories + every
                 C13 Knife / C20 Chair sequence) minus the held-out registry (WT3D_ROOT/heldout_registry.json).
Both read the same raw root (``--raw-root``, default the extracted training copy, completed with 2Dseg and
3Dseg/output.log by scripts/data_prep/hoi4d/extract_hoi4d_annotations.py) and the same registration
measurement (``--checks``: registration.json of check_hoi4d_raw.py --sequences all, measured once over
val + train). Output: ``<root>/wt3d_v1/hoi4d/<split>/``; source files are referenced by absolute path,
the depth caches relative to ``--root``.

Raw layout (``--raw-root``, official layout; see WT3D_ROOT/raw/hoi4d/RAW_FORMAT_NOTES.md):
  HOI4D_release/<seq>/align_rgb/image.mp4            1920x1080 H.264, 300 frames, exactly 15 fps
  HOI4D_depth_video/<seq>/align_depth/depth_video.avi FFV1 gray16le, uint16 millimetres, 0 = invalid
  HOI4D_annotations/<seq>/objpose/{t | t:05d}.json   per-frame box: dataList[{id, label, center{x,y,z},
                                                     rotation{x,y,z}, dimensions{length,width,height}}]
  HOI4D_annotations/<seq>/2Dseg/{mask|shift_mask}/<t:05d>.png  palette mask, object = label 1 = RGB (128,0,0)
  HOI4D_annotations/<seq>/3Dseg/output.log           Open3D trajectory: world (= first camera) <- camera
  camera_params/<ZY camera>/intrin.npy               K (Open3D: pixel centres on integers)
<seq> = ZY<camera>/H<person>/C<category>/N<instance>/S<room>/s<layout>/T<task>.

Conversion (each step checked in check_hoi4d_raw.py / tests/track3d/test_convert_hoi4d.py):
  * official box (README read_rtd, objtracking read_pose_from_json): R_off = from_euler('XYZ', rotation),
    centre = center (camera frame, m), full extents (length, width, height) along local (x, y, z);
    HOI4D local z is the object's up axis (height). WildDet3D box local y points DOWN (gravity), so
    without a gravity estimate: local x = L = length (HOI4D x), local y = H = height (HOI4D -z, down),
    local z = W = width (HOI4D y):
        R_cam = R_off @ M,  M = [[1,0,0],[0,0,1],[0,-1,0]] (columns e_x, -e_z, e_y; det +1),
        dimensions [W, H, L] = [width, height, length];  the 8 corners equal the official box's.
    With a per-video gravity (G3T, scripts/data_prep/wt3d/estimate_gravity.py; HOI4D ships no
    gravity) and the camera trajectory, the axes are named ONCE per track (``gravity.track_relabel``):
    local y = the object axis closest to gravity at the first valid frame, pointing down, kept on every
    frame -- the box follows the object when it is tipped or poured (before, every frame was
    relabelled and tipped frames got rotation_valid = False). The training loader names the axes by
    gravity again at every clip's first frame.
  * pixel registration: the released masks match the released RGB (edge test, (0, 0) on every camera),
    but the depth video (and the 3D boxes annotated on it) is translated relative to the RGB. The
    translation t (RGB pixel = depth pixel + t) is MEASURED on the data by check_hoi4d_raw.py
    (registration.json, 10 frames per sequence) and turned into a plan by ``registration_plan``:
    per camera the rounded median over capture sessions of estimator B (depth/grey gradient NCC); a
    session deviating by > SESSION_DEV_PX gets its own t when estimator A (mask boundary vs depth edges)
    confirms it, and is excluded otherwise. Then K = intrin + (0.5 + tx, 0.5 + ty) on the principal point
    (0.5: Open3D pixel centres -> WT3D pixel edges) and the depth map is translated by t (vacated pixels
    invalid). The official objtracking constants (15, -3)/(15, -30) are NOT used.
  * GT quality (same rules in every split): a sequence is not converted when its official box is
    displaced from the object in the registered RGB by more than BOX_MAX_REL of the object's size (CAD
    silhouette vs official mask), or when its depth registration cannot be estimated reliably while
    deviating from the camera (reported with separate reasons in conversion_report.json). An excluded val
    sequence stays held out (registry); an excluded train sequence is simply not used.
  * presence: object mask (label 1) non-empty -> 1; mask file missing -> -1; empty mask and box
    projection outside the image -> 0 (out of view); empty mask and >= 90 % of >= 20 valid depth pixels
    in the box silhouette at least 2 cm in front of the box surface -> 0 (occluded); otherwise -1.
  * bbox2D_tight + RLE from the official mask; bbox2D_proj/trunc/truncation from the 3D box and K.
  * box3d_source = manual (human keyframe boxes every 10 frames, interpolated and refined with
    silhouette/depth/temporal optimisation by the authors, paper Sec. 3.3); gt_quality = human.
  * prompt: shared rule wt3d_prompt_v2 (protocol.apply_prompt_rule); a track without an eligible frame keeps
    prompt = None (training uses it, evaluation skips it). A sequence without any visible frame (no non-empty
    object mask, e.g. no 2Dseg released) is not converted: nothing in it can be supervised or prompted.

Usage (cwd = repo):
  python convert_hoi4d.py --split val   [--root ROOT] [--raw-root RAW] [--checks DIR] [--workers 16]
  python convert_hoi4d.py --split train [--root ROOT] ... [--only SEQ ...] [--visual | --visual-only]
"""
from __future__ import annotations

import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[3])
if REPO not in sys.path:  # run as a script (or with -I): import wilddet3d from this checkout
    sys.path.insert(0, REPO)

import av   # noqa: E402
import cv2   # noqa: E402
import numpy as np   # noqa: E402
from scipy.spatial.transform import Rotation   # noqa: E402

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.wt3d import masks as MK  # noqa: E402
from wilddet3d.wt3d import protocol as P  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.wt3d.gravity import check_record  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

DATASET = 'hoi4d'
SPLITS = ('val', 'train')
RAW_REL = Path('raw')/DATASET  # benchmark receipts: WT3D_ROOT/raw/hoi4d/_receipts
DEFAULT_RAW_ROOT = Path(os.environ.get('WT3D_RAW_ROOT') or ws('data/raw'))/'hoi4d'/'extracted'
# registration.json of `check_hoi4d_raw.py --sequences all --out <this directory>` (val + train)
DEFAULT_CHECKS = S.data_root()/RAW_REL/'_checks'
DEFAULT_GRAVITY = S.data_root()/RAW_REL/'_checks'/'gravity_g3t'  # estimate_gravity.py output
CONVERTER = 'scripts/data_prep/wt3d/convert_hoi4d.py'
SPLIT_NOTES = {
    'val': ('custom val split: object instances held out from the public HOI4D release (release.txt) by '
            'raw/hoi4d/_receipts/selection.json; NOT an official HOI4D split'),
    'train': ('custom train split: download_hoi4d.train_partition (non-held-out instances of C1/C2/C5/C7/C12 + all '
              'C13 Knife / C20 Chair sequences of the public release) minus the held-out registry; NOT an official '
              'HOI4D split'),
}
NATIVE_FPS = 15.0
LICENSE = 'HOI4D: CC BY-NC 4.0 (hoi4d.github.io); non-commercial research use'
GT_NOTE = ('HOI4D category-level object pose: amodal oriented boxes annotated manually every 10 frames on the '
           'RGB-D point clouds, linearly interpolated and refined by optimisation with silhouette, depth, '
           'Chamfer and temporal terms (paper Sec. 3.3)')
CATEGORY_NAMES = {'C1': 'toy car', 'C2': 'mug', 'C5': 'bottle', 'C7': 'bowl', 'C12': 'kettle',
                  'C13': 'knife', 'C20': 'chair'}
SYMMETRIC = {'C5', 'C7'}  # bottle, bowl: rotationally symmetric about the up axis (WildDet3D local y when upright)
OBJECT_RGB = (128, 0, 0)  # palette label 1 (utils/color_map.py), the manipulated object in every category
# WildDet3D local axes (x=L, y=H pointing down, z=W) expressed in HOI4D local axes (x=length, y=width, z=height):
# columns e_x, -e_z, e_y. (An earlier version used [e_x, e_z, -e_y]: local y pointed UP, against WildDet3D.)
AXES = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
# objtracking process_data.py shift_mask() constants -- documented for comparison only, NOT used.
OFFICIAL_SHIFT = {'ZY20210800001': (0, 0), 'ZY20210800002': (15, -3), 'ZY20210800003': (15, -30),
                  'ZY20210800004': (15, -3)}
# registration_plan() parameters (inputs: _checks/registration.json from check_hoi4d_raw.py). The depth->RGB
# translation is estimated per capture SESSION (camera, room S, layout s: sequences recorded together share
# it, e.g. both S346/s03 sequences are ~34 px off) from the per-frame estimates of all its sequences.
# Primary estimator B (depth log-gradient vs grey gradient NCC) -- estimator A (mask boundary vs depth
# edges) is biased on transparent/dark objects and by stereo shadows (A - B up to ~10 px on bottles), so
# it is only used to confirm a deviating session.
MIN_N_B = 5               # a session estimate needs >= 5 B estimates
SESSION_DEV_PX = 10.0     # |B_session - camera| > 10 px on an axis (beyond the ~+-5 px estimator noise) ...
AB_AGREE_PX = 6.0         # ... and A (>= MIN_N_A estimates) within 6 px of B -> the session gets its own shift;
MIN_N_A = 4               #     if A does not confirm it, the session is excluded (registration unverifiable)
BOX_MIN_FRAMES = 3        # box displacement needs >= 3 frames with a CAD silhouette/mask match
BOX_MAX_REL = 0.15        # box displaced by > 15 % of the object size (sqrt of silhouette area) -> excluded
OCCLUSION_MARGIN_M = 0.02
OCCLUDED_FRACTION = 0.9
MIN_DEPTH_PX = 20


# ----------------------------------------------------------------------------- raw readers

def source_id(seq):
    return seq.replace('/', '-')


def video_id_of(seq):
    return f'{DATASET}_{source_id(seq)}'


def objpose_path(seq_dir, t):
    """Frame t's objpose JSON; HOI4D names it '<t>.json' in some sequences and '<t:05d>.json' in others."""
    found = [p for p in (seq_dir/'objpose'/f'{t}.json', seq_dir/'objpose'/f'{t:05d}.json') if p.exists()]
    if len(found) > 1 and found[0].read_bytes() != found[1].read_bytes():
        raise ValueError(f'{seq_dir}: conflicting objpose files for frame {t}')
    return found[0] if found else None


def read_objpose(seq_dir, num_frames):
    """[num_frames] list of {id: (center, euler_xyz, lwh, label)} (empty dict where missing) + isEffective."""
    out, effective = [], []
    for t in range(num_frames):
        path = objpose_path(seq_dir, t)
        if path is None:
            out.append({})
            effective.append(None)
            continue
        data = json.loads(path.read_text())
        objects = data.get('dataList', data.get('objects', []))
        out.append({int(o['id']): (np.array([o['center'][k] for k in 'xyz'], float),
                                   np.array([o['rotation'][k] for k in 'xyz'], float),
                                   np.array([o['dimensions'][k] for k in ('length', 'width', 'height')], float),
                                   o.get('label')) for o in objects})
        effective.append(data.get('isEffective'))
    return out, effective


def official_box(center, euler_xyz, lwh):
    """(center, R_off, lwh) exactly as HOI4D-Instructions read_rtd / objtracking read_pose_from_json."""
    return np.asarray(center, float), Rotation.from_euler('XYZ', euler_xyz).as_matrix(), np.asarray(lwh, float)


def official_corners(center, R_off, lwh):
    """8 corners of the official box (local extents length/width/height along x/y/z)."""
    return center + (B.CORNER_SIGNS*np.asarray(lwh)/2) @ np.asarray(R_off).T


def to_wilddet(center, R_off, lwh):
    """Official box -> WildDet3D (center_cam, dimensions [W, H, L], R_cam)."""
    l, w, h = lwh
    return np.asarray(center, float), np.array([w, h, l]), np.asarray(R_off) @ AXES


def k_wt3d(K_official, shift):
    """intrin.npy (Open3D pixel centres) + per-camera RGB shift -> WT3D K of the released RGB pixels."""
    K = np.asarray(K_official, np.float64).copy()
    K[0, 2] += 0.5 + shift[0]
    K[1, 2] += 0.5 + shift[1]
    return K


def object_mask(path):
    """Boolean object mask (palette label 1) of a 2Dseg PNG, or None if the file does not exist."""
    if path is None or not Path(path).exists():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'unreadable mask {path}')
    r, g, b = OBJECT_RGB
    return (bgr[..., 2] == r) & (bgr[..., 1] == g) & (bgr[..., 0] == b)


def mask_path(seq_dir, t):
    for sub in ('shift_mask', 'mask'):
        p = seq_dir/'2Dseg'/sub/f'{t:05d}.png'
        if p.exists():
            return p
    return None


def read_trajectory(path, num_frames):
    """Open3D .log trajectory -> world_from_camera [F,4,4] (rotation polar-projected), or None."""
    if not Path(path).exists():
        return None
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if len(lines) != 5*num_frames:
        return None
    T = np.array([[[float(x) for x in lines[5*i+1+r]] for r in range(4)] for i in range(num_frames)])
    if [int(lines[5*i][0]) for i in range(num_frames)] != list(range(num_frames)):
        return None
    U, _, Vt = np.linalg.svd(T[:, :3, :3])
    d = np.ones((num_frames, 3))
    d[:, 2] = np.sign(np.linalg.det(U @ Vt))
    T[:, :3, :3] = (U*d[:, None, :]) @ Vt
    T[:, 3] = (0, 0, 0, 1)
    return T


def decode_depth(path):
    """FFV1 gray16le depth video -> list of uint16 [H, W] (millimetres)."""
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            frames.append(frame.to_ndarray(format='gray16le'))
    return frames


def video_info(path):
    with av.open(str(path)) as container:
        st = container.streams.video[0]
        pts = [f.pts for f in container.demux(st) if f.pts is not None]
        return dict(width=st.codec_context.width, height=st.codec_context.height, frames=len(pts),
                    rate=float(st.average_rate), time_base=float(st.time_base), pts=sorted(pts))


def translate(image, shift, fill=0):
    """Image translated by (dx, dy) pixels (content moves +dx right, +dy down); vacated pixels = fill."""
    dx, dy = int(shift[0]), int(shift[1])
    if dx == 0 and dy == 0:
        return image
    out = np.full_like(image, fill)
    H, W = image.shape[:2]
    ys, yd = (slice(0, H-dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H+dy))
    xs, xd = (slice(0, W-dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W+dx))
    out[yd, xd] = image[ys, xs]
    return out


def box_entry_depth(center, dims, R, K, height, width):
    """Camera-z of the first intersection of each pixel ray (through pixel centres) with a WildDet3D box
    (inf where the ray misses); computed only inside the box's projected rectangle."""
    zbuf = np.full((height, width), np.inf)
    proj, trunc, _ = B.box2d_from_3d(center, dims, R, K, width, height)
    if not B.box_present(trunc):
        return zbuf
    x0, y0 = int(np.floor(trunc[0])), int(np.floor(trunc[1]))
    x1, y1 = int(np.ceil(trunc[2])), int(np.ceil(trunc[3]))
    us, vs = np.meshgrid(np.arange(x0, x1)+0.5, np.arange(y0, y1)+0.5)
    rays = np.stack([us, vs, np.ones_like(us)], -1) @ np.linalg.inv(K).T  # z = 1
    half = np.asarray(dims, float)[::-1]/2  # local (x, y, z) half extents = (L, H, W)/2
    o = -(np.asarray(R).T @ np.asarray(center, float))  # camera origin in box frame
    d = rays @ np.asarray(R)  # ray directions in box frame
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (-half - o)/d
        t2 = (half - o)/d
    tmin = np.nanmax(np.minimum(t1, t2), -1)
    tmax = np.nanmin(np.maximum(t1, t2), -1)
    hit = (tmax >= tmin) & (tmax > 0)
    entry = np.where(tmin > 0, tmin, 0.)
    zbuf[y0:y1, x0:x1] = np.where(hit, entry, np.inf)  # ray z = t (rays have z = 1)
    return zbuf


def presence_rule(mask, box_zbuf, depth_m):
    """(presence, reason) from the official mask (None = no file), box z-buffer and depth (m, 0 = invalid)."""
    if mask is None:
        return S.UNKNOWN, 'no_mask_file'
    if mask.any():
        return S.PRESENT, 'mask'
    sil = np.isfinite(box_zbuf)
    if not sil.any():
        return S.ABSENT, 'out_of_view'
    valid = sil & (depth_m > 0)
    if valid.sum() >= MIN_DEPTH_PX:
        if (depth_m[valid] < box_zbuf[valid] - OCCLUSION_MARGIN_M).mean() >= OCCLUDED_FRACTION:
            return S.ABSENT, 'occluded'
    return S.UNKNOWN, 'empty_mask_in_view'


def symmetry_of(category):
    if category in SYMMETRIC:
        return dict(type='continuous', axis_local='y',
                    note='category prior: shape rotationally symmetric about the up axis (HOI4D local z = '
                         'WildDet3D local y = H); HOI4D does not annotate symmetry; labels/textures may break it')
    return None


# ----------------------------------------------------------------------------- one sequence

def _round(v):
    return [int(np.round(x)) for x in v]


def session_of(seq):
    p = seq.split('/')
    return f'{p[0]}/{p[4]}/{p[5]}'  # camera / room / layout


def _stats(values):
    a = np.asarray(values, float).reshape(-1, 2)
    if not len(a):
        return dict(median=None, mad=None, n=0)
    m = np.median(a, 0)
    return dict(median=m.tolist(), mad=np.median(np.abs(a - m), 0).tolist(), n=int(len(a)))


def registration_plan(report):
    """Registration + GT-quality decisions from check_hoi4d_raw.py's registration.json content.

    Returns dict(camera_shift={camera: [tx, ty]}, sessions={session: stats + decision},
    sequences={seq: dict(shift, shift_source, status, reasons, session, box_displacement_px/rel)}, rules).
    Translations follow ``RGB pixel = depth (or box-projection) pixel + t``.
    """
    seqs = [r for r in report['sequences'] if 'error' not in r]
    errors = [r['sequence'] for r in report['sequences'] if 'error' in r]
    if errors:
        raise ValueError(f'registration.json has failed sequences: {errors[:3]}')
    pooled = {}
    for r in seqs:
        e = pooled.setdefault(session_of(r['sequence']), dict(A=[], B=[], sequences=[]))
        e['sequences'].append(r['sequence'])
        for f in r['frames']:
            for k in ('A', 'B'):
                if f.get(k) is not None:
                    e[k].append(f[k])
    sessions = {}
    for key, e in pooled.items():
        sessions[key] = dict(A=_stats(e['A']), B=_stats(e['B']), all=_stats(e['A'] + e['B']), sequences=e['sequences'])
    camera_shift = {}
    for cam in sorted({k.split('/')[0] for k in sessions}):
        meds = [st['B']['median'] for k, st in sessions.items() if k.startswith(cam) and st['B']['n'] >= MIN_N_B]
        if not meds:
            raise ValueError(f'{cam}: no session with >= {MIN_N_B} B estimates')
        camera_shift[cam] = [int(v) for v in np.round(np.median(np.asarray(meds), 0))]
    for key, st in sessions.items():
        cam_t = np.asarray(camera_shift[key.split('/')[0]], float)
        st['shift'] = list(camera_shift[key.split('/')[0]])
        if st['B']['n'] < MIN_N_B:
            st.update(decision='camera_shift_few_estimates', deviation_px=None)
            continue
        st['deviation_px'] = float(np.abs(np.asarray(st['B']['median']) - cam_t).max())
        if st['deviation_px'] <= SESSION_DEV_PX:
            st['decision'] = 'camera_shift'
        elif st['A']['n'] >= MIN_N_A and np.abs(np.subtract(st['A']['median'], st['B']['median'])).max() <= AB_AGREE_PX:
            st.update(decision='session_shift', shift=[int(v) for v in np.round(st['all']['median'])])
        else:
            st['decision'] = 'exclude_unverified'
    out = {}
    for r in seqs:
        key = session_of(r['sequence'])
        st = sessions[key]
        rec = dict(session=key, shift=list(st['shift']), reasons=[],
                   shift_source='session' if st['decision'] == 'session_shift' else 'camera',
                   registration=st['decision'])
        if st['decision'] == 'session_shift':
            rec['reasons'].append(f'session {key} depth->RGB (B {st["B"]["median"]}, A {st["A"]["median"]}) deviates '
                                  f'{st["deviation_px"]:.0f} px from the camera: session shift {st["shift"]}')
        if st['decision'] == 'exclude_unverified':
            rec['reasons'].append(f'rgb_depth_misregistration: session {key} depth->RGB estimate B {st["B"]["median"]} '
                                  f'deviates {st["deviation_px"]:.0f} px from the camera shift {st["shift"]} and '
                                  f'estimator A {st["A"]["median"]} does not confirm it (registration unverifiable)')
        b = r['box_to_rgb']
        if b['n'] >= BOX_MIN_FRAMES and r.get('box_size_px'):
            disp = np.asarray(b['median']) - np.asarray(rec['shift'], float)
            rec['box_displacement_px'] = disp.tolist()
            rec['box_displacement_rel'] = float(np.linalg.norm(disp)/r['box_size_px'])
            if rec['box_displacement_rel'] > BOX_MAX_REL:
                rec['reasons'].append(f'box_displaced: official box is {np.round(disp).astype(int).tolist()} px '
                                      f'({rec["box_displacement_rel"]:.0%} of the object size '
                                      f'{r["box_size_px"]:.0f} px) off the object in the registered RGB')
        else:
            rec['box_displacement_px'] = rec['box_displacement_rel'] = None
        rec['status'] = 'exclude' if any(x.startswith(('box_displaced', 'rgb_depth_misregistration'))
                                         for x in rec['reasons']) else 'keep'
        out[r['sequence']] = rec
    return dict(camera_shift=camera_shift, sessions=sessions, sequences=out,
                rules=dict(primary_estimator='B', min_n_b=MIN_N_B, session_dev_px=SESSION_DEV_PX,
                           ab_agree_px=AB_AGREE_PX, min_n_a=MIN_N_A, box_min_frames=BOX_MIN_FRAMES, box_max_rel=BOX_MAX_REL,
                           session='camera/room S/layout s', convention='RGB pixel = depth / box-projection pixel + shift'))


def load_registration_plan(checks):
    """registration_plan() of a registration.json (``checks`` = the file or its directory; required)."""
    path = Path(checks)
    path = path/'registration.json' if path.suffix != '.json' else path
    if not path.exists():
        raise FileNotFoundError(f'{path} is missing: run check_hoi4d_raw.py first (registration is measured there)')
    return registration_plan(json.loads(path.read_text()))


def git_head(repo):
    try:
        return subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def gravity_boxes(R_off, lwh, T_wc, down_world, valid):
    """Axes named once per track -> (R_cam [F,3,3], dims [F,3] = [W,H,L], rotation_ok [F] all True).

    ``gravity.track_relabel``: local y = the object axis closest to gravity at the first valid frame,
    pointing down; that same naming is kept on every frame, so the box follows the object when it is
    tipped or poured (no per-frame relabelling, no label jumps; the loader re-anchors every clip).
    """
    from wilddet3d.wt3d.gravity import track_relabel
    R_w = np.asarray(T_wc, np.float64)[:, :3, :3] @ R_off
    Q, order, _ = track_relabel(R_w, down_world, valid)
    R_cam = R_off @ Q
    ext = np.asarray(lwh, np.float64)[:, order]                            # (L, H, W) along local x, y, z
    return R_cam, ext[:, ::-1].copy(), np.ones(len(R_off), bool)


def convert_sequence(raw, root, seq, *, shift, split, shift_note=None, git=None, num_frames=None, gravity=None):
    """Convert one sequence of the raw root ``raw`` into ``<root>/wt3d_v1/hoi4d/<split>``.

    ``gravity`` = this video's G3T record (estimate_gravity.py) or None. ``shift`` = (tx, ty) with
    RGB pixel = depth/box pixel + shift (registration_plan). Returns
    (index row or None, note); the note has ``skipped`` when the sequence is not converted.
    """
    raw, root = Path(raw).absolute(), Path(root)
    camera, _, category, instance = seq.split('/')[:4]
    video_id = video_id_of(seq)
    shift = tuple(int(v) for v in shift)
    ann = raw/'HOI4D_annotations'/seq
    rgb_path = raw/'HOI4D_release'/seq/'align_rgb'/'image.mp4'
    depth_path = raw/'HOI4D_depth_video'/seq/'align_depth'/'depth_video.avi'
    info = video_info(rgb_path)
    width, height = info['width'], info['height']  # 1920x1080 in the release
    F = num_frames or info['frames']
    pts_s = np.array(info['pts'][:F])*info['time_base']
    stamps = np.arange(F)/NATIVE_FPS
    native = len(pts_s) == F and np.abs(pts_s - stamps).max() < 1e-6
    depth_frames = decode_depth(depth_path)
    if depth_frames[0].shape != (height, width):
        raise ValueError(f'depth {depth_frames[0].shape} is not on the RGB grid {(height, width)}')
    if len(depth_frames) < F:
        raise ValueError(f'depth video has {len(depth_frames)} frames < {F}')
    poses, effective = read_objpose(ann, F)
    ids = sorted({i for frame in poses for i in frame})
    if not ids:
        return None, dict(video_id=video_id, sequence=seq, skipped='no objpose boxes')
    labels = {i: sorted({frame[i][3] for frame in poses if i in frame}) for i in ids}
    # the manipulated object is palette label 1; HOI4D rigid sequences annotate exactly that object
    if len(ids) != 1:
        raise ValueError(f'expected one annotated object, found ids {ids} labels {labels}')
    oid = ids[0]
    K_off = np.load(raw/'camera_params'/camera/'intrin.npy').astype(np.float64)
    K = k_wt3d(K_off, shift)

    arrays = S.empty_track_arrays(F, 1)
    has = np.array([oid in poses[t] for t in range(F)])
    eff = np.array([e in (1, None) for e in effective])
    center = np.zeros((F, 3))
    dims = np.ones((F, 3))
    R = np.tile(np.eye(3), (F, 1, 1))
    R_off_all, lwh_all = np.tile(np.eye(3), (F, 1, 1)), np.ones((F, 3))
    for t in np.flatnonzero(has):
        c, R_off_all[t], lwh_all[t] = official_box(*poses[t][oid][:3])
        center[t], dims[t], R[t] = to_wilddet(c, R_off_all[t], lwh_all[t])
    valid = has & eff & (center[:, 2] > 0) & (dims > 0).all(1) & np.isfinite(center).all(1)
    T_wc = read_trajectory(ann/'3Dseg'/'output.log', F)
    down_world = (gravity or {}).get('down_world')
    rotation_ok = np.ones(F, bool)
    if down_world is not None and T_wc is not None:
        R, dims, rotation_ok = gravity_boxes(R_off_all, lwh_all, T_wc, down_world, valid)
    arrays['center_cam'][:, 0] = center
    arrays['dimensions'][:, 0] = dims
    arrays['R_cam'][:, 0] = R
    arrays['valid3D'][:, 0] = valid
    arrays['valid3D_components'][:, 0] = valid[:, None]
    arrays['rotation_valid'] = (valid & rotation_ok)[:, None]
    arrays['box3d_source'][:, 0] = np.where(valid, S.SOURCE['manual'], S.SOURCE['none'])
    proj, trunc, truncation = B.box2d_from_3d(center, dims, R, K, width, height)
    proj[~valid], trunc[~valid], truncation[~valid] = -1, -1, -1
    arrays['bbox2D_proj'][:, 0] = proj
    arrays['bbox2D_trunc'][:, 0] = trunc
    arrays['truncation'][:, 0] = truncation
    arrays['behind_camera'][:, 0] = valid & (center[:, 2] <= 0)

    mask_entries, depth_maps, reasons = [], [], {}
    mask_px = np.zeros(F, np.int64)
    mask_in_proj = np.full(F, np.nan)
    for t in range(F):
        mask = object_mask(mask_path(ann, t))
        dep = translate(depth_frames[t], shift, 0)
        depth_m = dep.astype(np.float32)/1000.
        if mask is not None and mask.shape != (height, width):
            raise ValueError(f'frame {t}: mask shape {mask.shape}')
        if mask is not None and mask.any():
            p, reason = S.PRESENT, 'mask'
        elif valid[t]:
            p, reason = presence_rule(mask, box_entry_depth(center[t], dims[t], R[t], K, height, width), depth_m)
        else:
            p, reason = S.UNKNOWN, 'no_mask_file' if mask is None else 'empty_mask_no_box'
        reasons[reason] = reasons.get(reason, 0) + 1
        arrays['presence'][t, 0] = p
        if mask is not None and mask.any():
            mask_px[t] = int(mask.sum())
            arrays['bbox2D_tight'][t, 0] = B.mask_box(mask)
            mask_entries.append((t, 0, MK.encode(mask)))
            if valid[t] and B.box_present(proj[t]):
                ys, xs = np.nonzero(mask)
                inside = (xs+0.5 >= proj[t, 0]) & (xs+0.5 <= proj[t, 2]) & (ys+0.5 >= proj[t, 1]) & (ys+0.5 <= proj[t, 3])
                mask_in_proj[t] = float(inside.mean())
        depth_maps.append(np.where(dep > 0, depth_m, np.nan).astype(np.float32))
    if not (arrays['presence'][:, 0] == S.PRESENT).any():
        return None, dict(video_id=video_id, sequence=seq, camera=camera, category=category,
                          skipped=f'no visible frame (no non-empty object mask; presence reasons {reasons})')
    arrays['mask_rle'], arrays['mask_index'] = MK.pack(mask_entries)

    frames = np.arange(F, dtype=np.int64)
    arrays['frame_index'] = frames

    depth_out = Path('wt3d_v1')/DATASET/split/'depth'/f'{video_id}.npz'
    depth_source = dict(
        sensor='Kinect v2 (ToF) or Intel RealSense D455 (paper Sec. 3.1)',
        raw=str(Path('HOI4D_depth_video')/seq/'align_depth'/'depth_video.avi'),
        encoding='FFV1 gray16le video, uint16 millimetres, 0 = invalid; frame i = RGB frame i',
        registration=(f'official align_depth (1920x1080, frame-locked to RGB), translated by the measured '
                      f'depth->RGB offset {list(shift)} px (vacated pixels invalid; {shift_note or "registration_plan"})'))
    dinfo = D.write_depth_cache(root/depth_out, video_id, frames, depth_maps, (height, width), source=depth_source)

    track = dict(track_id=oid, category_name=CATEGORY_NAMES.get(category), rigid=True, symmetry=symmetry_of(category),
                 prompt=None,
                 source_ids=dict(sequence=seq, objpose_id=oid, objpose_label=labels[oid], category_id=category,
                                 instance=int(instance[1:])),
                 box_axes=('named once per track (object-fixed): at the first valid frame local y = the object axis '
                           'closest to the G3T gravity, pointing down; local x = first remaining object axis; '
                           'local z = x cross y; the same naming on every frame'
                           if down_world is not None and T_wc is not None else
                           'WildDet3D local x = L = HOI4D length (local x); local y = H = HOI4D height pointing down '
                           '(local -z); local z = W = HOI4D width (local y); R_cam = R_off @ [[1,0,0],[0,0,1],[0,-1,0]]'))
    arrays.update(timestamp_s=stamps, K=K.astype(np.float32))
    if T_wc is not None:
        arrays['world_from_camera'] = T_wc.astype(np.float32)
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=video_id, dataset=DATASET, split=split,
        license=LICENSE, gt_quality='human', gt_note=GT_NOTE,
        source=dict(kind='video', path=str(rgb_path), sha256=S.sha256_file(rgb_path), width=width, height=height,
                    native_fps=NATIVE_FPS, time_base='native_fps' if native else 'sensor', num_native_frames=F,
                    sequence=seq, camera=camera),
        camera=dict(model='pinhole', undistorted=True, intrinsics='static',
                    pose='world_from_camera' if T_wc is not None else 'none',
                    gravity_world=(None if down_world is None else (-np.asarray(down_world, float)).tolist()),
                    gravity_source=(None if down_world is None else dict(
                        method=gravity['method'], code='wilddet3d/wt3d/gravity.py',
                        frames=gravity.get('frames'), inliers=gravity.get('inliers'),
                        spread_deg=gravity.get('spread_deg'), spread_max_deg=gravity.get('spread_max_deg'))),
                    K_official=K_off.tolist(), rgb_pixel_shift=list(shift), rgb_pixel_shift_note=shift_note,
                    pixel_convention=('K = intrin.npy + (0.5 + shift) on the principal point: Open3D pixel centres '
                                      '-> WT3D pixel edges, and RGB pixel = depth/box pixel + shift, the depth->RGB '
                                      'translation measured on the data (check_hoi4d_raw.py, registration_plan)'),
                    note='world = first camera of the sequence (3Dseg/output.log, Open3D trajectory, camera -> world); '
                         'HOI4D has no gravity: gravity_world (up) is the G3T estimate when present'),
        tracks=[track],
        modalities=dict(depth=dict(format=dinfo['format'], path=str(depth_out), sha256=dinfo['sha256'],
                                   mean_coverage=dinfo['mean_coverage'], frames_with_depth=dinfo['frames_with_depth'],
                                   **depth_source),
                        mask=dict(source='official HOI4D 2D motion segmentation (2Dseg/mask or shift_mask), label 1 '
                                         '= manipulated object (modal)', stored='mask_rle/mask_index, every non-empty frame')),
        provenance=dict(
            axis_naming='track_fixed_v1',
            converter=CONVERTER, git=git, raw_dir=str(ann), split_note=SPLIT_NOTES[split],
            objpose=str(ann/'objpose'),
            box_mapping=('official read_rtd box; local y down at the track start: one gravity relabelling per track '
                         'when gravity_world is set, else '
                         'R_cam = R_off @ [[1,0,0],[0,0,1],[0,-1,0]], dimensions [W,H,L] = [width, height, length]'),
            presence_rule=('1: object mask non-empty; 0: empty mask and box projection outside the image, or >= '
                           f'{OCCLUDED_FRACTION:.0%} of >= {MIN_DEPTH_PX} valid depth pixels in the box silhouette '
                           f'are >= {OCCLUSION_MARGIN_M*100:.0f} cm in front of the box surface; -1: otherwise or no mask file'),
            visibility='not provided by HOI4D (stored -1)', prompt_rule=P.PROMPT_RULE,
            isEffective_zero_frames=int((~eff).sum())))
    meta, arrays, _ = P.apply_prompt_rule(meta, arrays)  # keeps the track; prompt None if no eligible frame
    prompt = meta['tracks'][0]['prompt']
    if prompt is not None:
        prompt['has_mask'] = prompt['source'] == 'bbox2D_tight'
    out = root/'wt3d_v1'/DATASET/split/'videos'/f'{video_id}.npz'
    winfo, report = S.write_video(out, meta, arrays, check_files=True, root=root)
    sampled = mask_in_proj[np.isfinite(mask_in_proj)]
    note = dict(video_id=video_id, sequence=seq, camera=camera, category=category, frames=F,
                warnings=dict(report.warnings), stats=report.stats, presence_reasons=reasons,
                time_base=meta['source']['time_base'], prompt_frame=None if prompt is None else int(prompt['frame_index']),
                frames_without_box=int((~has).sum()), isEffective_zero=int((~eff).sum()),
                mask_px_median=float(np.median(mask_px[mask_px > 0])) if (mask_px > 0).any() else 0.,
                mask_inside_proj_median=float(np.median(sampled)) if len(sampled) else None,
                mask_inside_proj_p10=float(np.percentile(sampled, 10)) if len(sampled) else None,
                depth_mean_coverage=dinfo['mean_coverage'], depth_frames=dinfo['frames_with_depth'],
                world_from_camera=T_wc is not None, rgb_pixel_shift=list(shift),
                gravity=down_world is not None and T_wc is not None,
                rotation_invalid_tipped=int((valid & ~rotation_ok).sum()),
                dimensions_WHL_m=np.median(dims[valid], 0).tolist() if valid.any() else None,
                center_depth_m=[float(center[valid, 2].min()), float(center[valid, 2].max())] if valid.any() else None)
    return dict(winfo, path=f'videos/{video_id}.npz'), note


# ----------------------------------------------------------------------------- driver

def load_gravity(directory, split):
    """{video_id: estimate_gravity.py record} of this split (all shards); empty if none."""
    out = {}
    for f in sorted(Path(directory).glob(f'{DATASET}_{split}.shard*.jsonl')) if directory else []:
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get('down_world') is not None:
                    check_record(r)
                    out[r['video_id']] = r
    return out


def _limit_threads():
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _work(args):
    raw, root, seq, shift, note, split, git, gravity = args
    _limit_threads()
    try:
        return seq, convert_sequence(raw, root, seq, shift=shift, split=split, shift_note=note, git=git,
                                     gravity=gravity), None
    except Exception as error:  # reported per sequence; the run continues
        return seq, (None, None), f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}'


def visualize_split(root, split_dir, *, sheets=8, gifs=2):
    from wilddet3d.eval.track3d import visualize as V

    vis_dir = split_dir/'_visual'
    vis_dir.mkdir(exist_ok=True)
    rows = S.read_index(split_dir)
    by_cat = {}
    for row in rows:  # spread the sheets over categories and cameras
        key = (row['video_id'].split('-')[2], row['video_id'].split('-')[0][-1])
        by_cat.setdefault(key, row)
    picked = list(by_cat.values())[::max(1, len(by_cat)//sheets)][:sheets]
    written = []
    for k, row in enumerate(picked):
        video = S.read_video(split_dir/row['path'])
        F = video.num_frames
        sheet = V.contact_sheet(video, sorted({0, F//3, (2*F)//3, F-1}), root=root)
        path = vis_dir/f'{video.video_id}.jpg'
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(str(path))
        if k < gifs:
            gif = vis_dir/f'{video.video_id}.gif'
            V.write_gif(video, gif, list(range(0, F, 6))[:50], root=root, tile_height=300, fps=5)
            written.append(str(gif))
    return written


def _download_module():
    path = Path(__file__).resolve().with_name('download_hoi4d.py')
    spec = importlib.util.spec_from_file_location('download_hoi4d', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_sequences(split, wt3d_root):
    """(sequences of the split, selection record for the report)."""
    wt3d_root = Path(wt3d_root)
    sel = json.loads((wt3d_root/RAW_REL/'_receipts'/'selection.json').read_text())
    if split == 'val':
        return list(sel['sequences']), dict(rule='WT3D_ROOT raw/hoi4d/_receipts/selection.json', split_kind=sel['split_kind'],
                                            sequences=len(sel['sequences']))
    from wilddet3d.wt3d import heldout as H

    DL = _download_module()
    release, train_all = DL.official_lists(wt3d_root)
    _, val, _ = DL.build_split(release, train_all)
    if val != sel['sequences']:
        raise RuntimeError('selection.json differs from download_hoi4d.build_split: the partition is stale')
    pool = DL.train_partition(release, train_all)
    registry = H.load_registry(wt3d_root/H.REGISTRY_NAME)
    kept, dropped = H.filter_rows(pool, DATASET, lambda s: H.source_id(DATASET, video_id_of(s)), registry)
    return kept, dict(rule='download_hoi4d.train_partition minus the held-out registry (heldout.filter_rows)',
                      split_kind='custom_train_from_release', partition=len(pool),
                      categories=sorted({*DL.CATEGORIES, *DL.TRAIN_EXTRA_CATEGORIES}, key=lambda c: int(c[1:])),
                      registry=str(wt3d_root/H.REGISTRY_NAME), held_out_by_registry=sorted(dropped))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', choices=SPLITS, default='val')
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root(),
                        help='WT3D data root; output <root>/wt3d_v1/hoi4d/<split>')
    parser.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT, help='HOI4D raw data, official layout')
    parser.add_argument('--checks', type=Path, default=DEFAULT_CHECKS,
                        help='registration.json (or its directory) of check_hoi4d_raw.py --sequences all')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--gravity', type=Path, default=DEFAULT_GRAVITY,
                        help='directory of estimate_gravity.py outputs (<split> rows used); missing -> no relabelling')
    parser.add_argument('--only', nargs='*', help='HOI4D sequence paths (must belong to the split)')
    parser.add_argument('--visual', action='store_true')
    parser.add_argument('--visual-only', action='store_true')
    args = parser.parse_args(argv)
    _limit_threads()
    split, root, raw = args.split, args.root, args.raw_root.absolute()
    out_dir = root/'wt3d_v1'/DATASET/split
    if args.visual_only:
        print('visual:', visualize_split(root, out_dir), flush=True)
        return 0
    selected, selection = split_sequences(split, args.root)
    if args.only:
        foreign = sorted(set(args.only) - set(selected))
        if foreign:
            raise SystemExit(f'--only sequences not in split {split}: {foreign[:3]}')
    seqs = [s for s in selected if not args.only or s in args.only]
    plan = load_registration_plan(args.checks)
    missing = [s for s in selected if s not in plan['sequences']]
    if missing:
        raise ValueError(f'registration.json lacks {len(missing)} {split} sequences, e.g. {missing[:2]}')
    excluded = {s: '; '.join(p['reasons']) for s, p in plan['sequences'].items() if p['status'] == 'exclude'}
    quality_skipped = [dict(video_id=video_id_of(s), sequence=s, skipped=excluded[s], reason='registration_plan')
                       for s in seqs if s in excluded]
    seqs = [s for s in seqs if s not in excluded]
    git = git_head(Path(__file__).resolve().parents[3])
    gravity = load_gravity(args.gravity, split)
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seq in seqs:
        p = plan['sequences'][seq]
        note = f"{p['registration']} ({p['session']})" + (f"; {'; '.join(p['reasons'])}" if p['reasons'] else '')
        jobs.append((raw, root, seq, p['shift'], note, split, git, gravity.get(video_id_of(seq))))
    rows, notes, failures = [], list(quality_skipped), []
    workers = max(1, min(args.workers, 24, len(jobs) or 1))
    with ProcessPoolExecutor(workers) as pool:
        for job in as_completed([pool.submit(_work, j) for j in jobs]):
            seq, (row, note), error = job.result()
            if error:
                failures.append(dict(sequence=seq, error=error))
                print(f'{seq} FAILED: {error}', flush=True)
                continue
            notes.append(note)
            if row:
                rows.append(row)
            print(f'{seq}: {note.get("skipped") or note.get("warnings")} {note.get("presence_reasons")}', flush=True)
    existing = {r['video_id']: r for r in (S.read_index(out_dir) if (out_dir/'index.jsonl').exists() else [])}
    existing.update({r['video_id']: r for r in rows})
    selected_ids = {video_id_of(s) for s in selected}
    excluded_ids = {video_id_of(s) for s in excluded}
    skipped_now = {n['video_id'] for n in notes if n.get('skipped')}
    all_rows = [r for vid, r in sorted(existing.items())
                if vid in selected_ids and vid not in excluded_ids | skipped_now and (out_dir/r['path']).exists()]
    S.write_index(out_dir, all_rows)
    old = out_dir/'conversion_report.json'
    old_report = json.loads(old.read_text()) if old.exists() else {}
    if old_report.get('split') not in (None, split) or 'selection' not in old_report:
        old_report = {}  # a report of another split or of the pre-unification converter: start afresh
    old_notes = {n['video_id']: n for n in old_report.get('per_video', [])}
    old_notes.update({n['video_id']: n for n in notes if not n.get('skipped')})
    skipped = {n['video_id']: n for n in old_report.get('skipped', [])}
    skipped.update({n['video_id']: n for n in notes if n.get('skipped')})
    kept_ids = {r['video_id'] for r in all_rows}
    skipped = [n for vid, n in sorted(skipped.items()) if vid not in kept_ids and vid in selected_ids]
    notes_all = [old_notes[r['video_id']] for r in all_rows if r['video_id'] in old_notes]
    warnings, presence, reasons = {}, {'1': 0, '0': 0, '-1': 0}, {}
    for n in notes_all:
        for key, value in (n.get('warnings') or {}).items():
            warnings[key] = warnings.get(key, 0) + value
        for key, value in (n.get('stats') or {}).get('presence_counts', {}).items():
            presence[key] += value
        for key, value in (n.get('presence_reasons') or {}).items():
            reasons[key] = reasons.get(key, 0) + value
    per_cat, per_cam = {}, {}
    for n in notes_all:
        for table, key in ((per_cat, n['category']), (per_cam, n['camera'])):
            e = table.setdefault(key, dict(videos=0, frames=0, unprompted=0, mask_inside_proj=[]))
            e['videos'] += 1
            e['frames'] += n['frames']
            e['unprompted'] += n['prompt_frame'] is None
            if n['mask_inside_proj_median'] is not None:
                e['mask_inside_proj'].append(n['mask_inside_proj_median'])
    for table in (per_cat, per_cam):
        for e in table.values():
            vals = e.pop('mask_inside_proj')
            e['mask_inside_proj_median'] = float(np.median(vals)) if vals else None
    cov = [n['depth_mean_coverage'] for n in notes_all]
    selected_set = set(selected)
    split_excluded = {s: r for s, r in excluded.items() if s in selected_set}
    report = dict(
        dataset=DATASET, split=split, split_kind=selection['split_kind'], split_note=SPLIT_NOTES[split],
        selection={k: v for k, v in selection.items() if k != 'split_kind'}, raw_root=str(raw),
        registration_checks=str(args.checks), converter=CONVERTER, git=git,
        videos=len(all_rows), tracks=sum(r['num_tracks'] for r in all_rows), frames=sum(r['num_frames'] for r in all_rows),
        unprompted_videos=sum(n['prompt_frame'] is None for n in notes_all),
        object_frames_with_3d=sum((n.get('stats') or {}).get('object_frames_with_3d', 0) for n in notes_all),
        presence_counts=presence, presence_reasons=reasons, validator_warnings=warnings,
        per_category=per_cat, per_camera=per_cam, registration=dict(camera_shift=plan['camera_shift'], rules=plan['rules'],
                          session_overrides={s: p['shift'] for s, p in plan['sequences'].items()
                                                  if p['shift_source'] == 'session' and s in selected_set},
                          not_used_official_objtracking_shift=OFFICIAL_SHIFT),
        depth=dict(format='wildtrack_native_centerpad_depth_v2', videos_with_depth=len(cov),
                   mean_patch_coverage=float(np.mean(cov)) if cov else None,
                   frames_with_depth=sum(n['depth_frames'] for n in notes_all)),
        quality_excluded=len(split_excluded), selected=len(selected), failures=failures, skipped=skipped,
        prompt_rule=P.PROMPT_RULE, seconds_this_run=round(time.time()-started, 1),
        per_video=sorted(notes_all, key=lambda n: n['video_id']))
    (out_dir/'conversion_report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_video', 'selection')}, indent=1), flush=True)
    if args.visual and all_rows:
        print('visual:', visualize_split(root, out_dir), flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
