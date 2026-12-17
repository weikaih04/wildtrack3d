"""Convert the ARKitScenes 3DOD Validation subset to WT3D-Video v1.

Raw layout and every convention used here are documented, with evidence, in
``WT3D_ROOT/raw/arkitscenes/RAW_FORMAT_NOTES.md``. In short:

* RGB: ``raw/Validation/<vid>/vga_wide/<vid>_<t>.png`` (640x480, 30 FPS, same wide camera as the 3DOD
  ``lowres_wide``, which is exactly its 0.4x downscale). For every 10 Hz pose sample of
  ``3dod/.../lowres_wide.traj`` the nearest vga frame is kept (|dt| <= 1 ms for ~half of them, otherwise one
  60 Hz tick = 16.7 ms); this gives <= 10 FPS without gaps. ``frame_index`` is the frame's position in the
  full sorted vga sequence, ``timestamp_s`` the ARKit timestamp (``time_base='sensor'``).
* Pose: a traj line ``t rx ry rz tx ty tz`` is world->camera (OpenCV axes): ``X_cam = Rodrigues(r) X_w + t``
  (official tenFpsDataLoader.TrajStringToMatrix inverts it to camera->world). Frames 16.7 ms off a sample get
  the camera-to-world pose interpolated (slerp rotation, linear camera centre) between the two samples.
* Boxes: ``segments.obbAligned`` (metres, world frame, z up); ``normalizedAxes`` reshaped (3, 3) row-major has
  the box axes a0, a1, a2 as ROWS with lengths ``axesLengths`` (official box_utils.compute_box_3d). WildDet3D:
  ``dimensions = [W, H, L] = [len1, len2, len0]`` and ``R_cam = R_cw N^T P`` with
  ``P = [[1,0,0],[0,0,1],[0,-1,0]]`` (local x=L along a0, y=H along -a2 i.e. down, z=W along a1);
  ``center_cam = R_cw c + t_cw``. Verified bit-exactly against Omni3D's own ARKitScenes_test conversion.
* Upright frames: the per-video image rotation ``k`` (``np.rot90(image, k)``) is the majority of the official
  ``rectify_im.decide_pose`` over all poses (metadata ``sky_direction`` is wrong for some videos). Rotated
  copies are written as PNG under ``wt3d_v1/arkitscenes/<split>/frames/``; unrotated videos reference the raw
  PNGs. Camera frame, K, boxes, poses and depth are all rotated consistently (``Q = rot_cam(k)``).
* Intrinsics: the official 3DOD ``lowres_wide_intrinsics`` (one constant K, the one shipped with the GT
  boxes and poses) scaled to vga: f = 2.5 f_low, principal point = full-res centre-at-integer value
  (7.5 c_low = 959.5, 719.5) -> continuous (+0.5) -> /3, i.e. exactly the image centre (320, 240); rotated with
  the image. The per-frame raw ``vga_wide_intrinsics`` (device calibration, principal point up to 8 px from the
  centre) are NOT used: a mesh->RGB alignment test (RAW_FORMAT_NOTES.md) shows they misalign the annotated
  geometry by 4-11 px on several devices, while the 3DOD K is closer to the optimum on 4 of 6 videos.
* Depth: raw 60 FPS ``lowres_depth`` (uint16 mm, 256x192, registered to the 0.4x RGB) at the frame's own
  timestamp, confidence >= 1, nearest-upsampled x2.5 with pixel-centre alignment, rotated, written with
  ``wilddet3d.wt3d.depth.write_depth_cache``.
* Presence (static objects): points on the camera-facing faces of the box (12x12 per face) are tested
  against the registered depth: a point is visible if it projects into the image, z > 0.1 m and
  ``depth >= z - max(0.10, 0.05 z)``. ``visibility = (#visible / #known-depth) * (#in-image / #front)``;
  presence 1 if visibility >= 0.10, 0 if lower (or nothing in view), -1 if less than 30% of the in-image
  points have depth or the camera is inside the box.
* Tracks: every annotated object; prompt by the shared rule ``wt3d_prompt_v2``
  (``wilddet3d.wt3d.protocol.choose_prompt``; ARKitScenes has no modal 2D boxes, so the prompt box is
  ``bbox2D_trunc``); objects without an eligible frame are dropped and listed in provenance/report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.wt3d import protocol as P  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402

CONVERTER = 'scripts/data_prep/wt3d/convert_arkitscenes.py'
DATASET = 'arkitscenes'
FOLD = 'Validation'
LICENSE = ('ARKitScenes (Apple) - LICENSE of github.com/apple-aiml-research/ARKitScenes: non-commercial licence '
           '(+ 2024 commercial terms for licensees < 700M MAU); README 2021-12..2024-09 stated CC BY-NC-SA 4.0')
P_AXES = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
VGA_W, VGA_H, LOW_W, LOW_H = 640, 480, 256, 192
LOW_SCALE = LOW_W/VGA_W  # 0.4, verified by image registration
MATCH_TOL = 0.0011       # s, exact frame match (file names are rounded to 1 ms)
TICK_TOL = 0.0175        # s, at most one 60 Hz tick away from a pose sample
NEAR = 0.1
MAX_FRAMES = 2000      # longer videos are split in time (TRACK3D_DATA_ACQUISITION.md §5)
FACE_GRID = 12
PRESENCE = dict(tau_abs=0.10, tau_rel=0.05, visible_min=0.10, known_min=0.30, near=NEAR, face_grid=FACE_GRID,
                min_confidence=1)
PROMPT = dict(rule=P.PROMPT_RULE, min_side_px=P.PROMPT_MIN_SIDE, max_truncation=P.PROMPT_MAX_TRUNCATION,
              min_visibility=P.PROMPT_MIN_VISIBILITY)
DECIDE_POSE_TO_K = {0: 0, 1: 3, 2: 2, 3: 1}   # official decide_pose index -> np.rot90 k
SKY_TO_K = {'Up': 0, 'Left': 3, 'Down': 2, 'Right': 1}


# ------------------------------------------------------------------------------------------- geometry
def rot_cam(k):
    """Camera rotation Q (X' = Q X) matching ``np.rot90(image, k)`` (k counter-clockwise quarter turns)."""
    return {0: np.eye(3), 1: np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]]), 2: np.diag([-1., -1, 1]),
            3: np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])}[int(k) % 4]


def rot_K(K, k, width, height):
    """Continuous-pixel K of an image (width x height) after ``np.rot90(image, k)``."""
    K = np.asarray(K, np.float64)
    fx, fy, cx, cy = K[..., 0, 0], K[..., 1, 1], K[..., 0, 2], K[..., 1, 2]
    k = int(k) % 4
    if k == 0:
        nfx, nfy, ncx, ncy = fx, fy, cx, cy
    elif k == 1:
        nfx, nfy, ncx, ncy = fy, fx, cy, width-cx
    elif k == 2:
        nfx, nfy, ncx, ncy = fx, fy, width-cx, height-cy
    else:
        nfx, nfy, ncx, ncy = fy, fx, height-cy, cx
    out = np.zeros(K.shape)
    out[..., 0, 0], out[..., 1, 1], out[..., 0, 2], out[..., 1, 2], out[..., 2, 2] = nfx, nfy, ncx, ncy, 1.
    return out


def official_corners(lengths, centroid, axes):
    """box_utils.compute_box_3d of the official repo: world corners [8, 3] (its own corner order)."""
    l, h, w = [x/2 for x in lengths]
    x = [l, l, -l, -l, l, l, -l, -l]
    y = [h, -h, -h, h, h, -h, -h, h]
    z = [w, w, w, w, -w, -w, -w, -w]
    return (np.asarray(axes).T @ np.vstack([x, y, z])).T + np.reshape(centroid, 3)


def obb_to_wt3d(centroid, lengths, axes, R_cw, t_cw, Q=None):
    """ARKitScenes obbAligned (world) -> WildDet3D (center_cam, dimensions [W,H,L], R_cam) in camera Q*cam."""
    Q = np.eye(3) if Q is None else Q
    centroid, lengths, axes = (np.asarray(v, np.float64) for v in (centroid, lengths, axes))
    R_cw, t_cw = np.asarray(R_cw, np.float64), np.asarray(t_cw, np.float64)
    center = Q @ (R_cw @ centroid + t_cw)
    dims = np.array([lengths[1], lengths[2], lengths[0]])
    R = Q @ R_cw @ axes.reshape(3, 3).T @ P_AXES
    return center, dims, R


def parse_traj(path):
    """lowres_wide.traj -> (t [T], R_cw [T,3,3], t_cw [T,3]); lines are world->camera."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] != 7:
        raise ValueError(f'{path}: expected 7 columns')
    R = Rotation.from_rotvec(data[:, 1:4]).as_matrix()
    return data[:, 0], R, data[:, 4:7]


def decide_pose_k(R_cw):
    """Official rectify_im.decide_pose on camera->world (row 2 of R_wc = world up in camera) -> rot90 k."""
    up = np.asarray(R_cw)[..., :, 2]   # R_wc[2, :] == R_cw[:, 2]
    ref = np.array([[0, -1, 0], [-1, 0, 0], [0, 1, 0], [1, 0, 0.]])
    idx = np.argmax(up @ ref.T, axis=-1)
    return np.vectorize(DECIDE_POSE_TO_K.get)(idx)


def interpolate_pose(ts, R_cw, t_cw, query):
    """World->camera pose at ``query`` times: exact at samples, else slerp R_wc + lerp camera centre."""
    query = np.asarray(query, np.float64)
    R_wc = np.transpose(R_cw, (0, 2, 1))
    centres = -np.einsum('nij,nj->ni', R_wc, t_cw)
    j = np.clip(np.searchsorted(ts, query), 1, len(ts)-1)
    out_R, out_t = np.empty((len(query), 3, 3)), np.empty((len(query), 3))
    for q, (time_q, jj) in enumerate(zip(query, j)):
        a, b = jj-1, jj
        exact = [i for i in (a, b) if abs(ts[i]-time_q) < 1e-4]
        if exact:
            out_R[q], out_t[q] = R_cw[exact[0]], t_cw[exact[0]]
            continue
        if not ts[a] <= time_q <= ts[b]:
            raise ValueError(f'time {time_q} outside the pose samples')
        w = (time_q-ts[a])/(ts[b]-ts[a])
        Rq = Slerp([0., 1.], Rotation.from_matrix(R_wc[[a, b]]))([w]).as_matrix()[0]
        cq = (1-w)*centres[a] + w*centres[b]
        out_R[q] = Rq.T
        out_t[q] = -Rq.T @ cq
    return out_R, out_t


def read_pincam(path):
    w, h, fx, fy, cx, cy = np.loadtxt(path)
    return int(w), int(h), fx, fy, cx, cy


def K_from_pincam(values, half_pixel=0.5):
    """pincam (centre-at-integer convention) -> continuous-pixel K (pixel edges at integers)."""
    _, _, fx, fy, cx, cy = values
    return np.array([[fx, 0, cx+half_pixel], [0, fy, cy+half_pixel], [0, 0, 1.]])


def nominal_vga_K(frames_dir):
    """Official 3DOD lowres_wide_intrinsics (constant per video) -> continuous-pixel K of the 640x480 frames.

    The lowres file is the full-resolution centre-at-integer K divided by 7.5 (c_low * 7.5 = 959.5, 719.5);
    continuous full-res = +0.5; vga = /3. f_vga = 2.5 f_low.
    """
    files = sorted(os.listdir(Path(frames_dir)/'lowres_wide_intrinsics'))
    values = np.array([np.loadtxt(Path(frames_dir)/'lowres_wide_intrinsics'/f) for f in (files[0], files[len(files)//2], files[-1])])
    if np.abs(values - values[0]).max() > 1e-9 or values[0][0] != LOW_W or values[0][1] != LOW_H:
        raise ValueError(f'{frames_dir}: lowres_wide_intrinsics are not one constant 256x192 K')
    _, _, fx, fy, cx, cy = values[0]
    full = VGA_W*3/LOW_W   # 7.5
    return np.array([[fx*VGA_W/LOW_W, 0, (cx*full+0.5)/3], [0, fy*VGA_W/LOW_W, (cy*full+0.5)/3], [0, 0, 1.]])


def face_samples(n=FACE_GRID):
    """Unit-box face samples: (points [6*n*n, 3] in [-1,1]^3, face id [6*n*n], normals [6, 3])."""
    g = (np.arange(n)+0.5)/n*2-1
    a, b = np.meshgrid(g, g, indexing='ij')
    a, b = a.ravel(), b.ravel()
    points, ids, normals = [], [], []
    for f, (axis, sign) in enumerate([(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]):
        p = np.zeros((n*n, 3))
        others = [i for i in range(3) if i != axis]
        p[:, axis] = sign
        p[:, others[0]], p[:, others[1]] = a, b
        normal = np.zeros(3)
        normal[axis] = sign
        points.append(p)
        ids.append(np.full(n*n, f))
        normals.append(normal)
    return np.concatenate(points), np.concatenate(ids), np.stack(normals)


UNIT_POINTS, UNIT_FACE, UNIT_NORMALS = face_samples()


def presence_test(center, dims, R, K_depth, depth, params=PRESENCE):
    """Static-box presence from projection + depth occlusion (all inputs in ONE camera frame).

    center [N,3], dims [N,3] (W,H,L), R [N,3,3]; K_depth: continuous K of the depth grid; depth [h, w] metres
    (NaN = unknown). Returns dict of per-object arrays: presence (1/0/-1), visibility (or -1), counts.
    """
    h, w = depth.shape
    N = len(center)
    out = dict(presence=np.zeros(N, np.int8), visibility=np.full(N, -1., np.float32),
               n_front=np.zeros(N, int), n_in=np.zeros(N, int), n_known=np.zeros(N, int), n_vis=np.zeros(N, int),
               inside=np.zeros(N, bool))
    for i in range(N):
        half = np.array([dims[i][2], dims[i][1], dims[i][0]])/2       # local extents (x=L, y=H, z=W)
        local_cam = -R[i].T @ center[i]                                 # camera centre in box coordinates
        if np.all(np.abs(local_cam) <= half):
            out['inside'][i] = True
            out['presence'][i] = S.UNKNOWN
            continue
        face_centres = center[i] + (R[i] @ (UNIT_NORMALS*half).T).T
        normals = (R[i] @ UNIT_NORMALS.T).T
        front = np.einsum('fj,fj->f', normals, face_centres) < 0
        sel = front[UNIT_FACE]
        pts = center[i] + (R[i] @ (UNIT_POINTS[sel]*half).T).T
        n_front = len(pts)
        z = pts[:, 2]
        ok = z > params['near']
        uv = np.full((n_front, 2), -1.)
        uv[ok] = B.project(K_depth, pts[ok])
        inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        d = np.full(n_front, np.nan)
        cols, rows = np.floor(uv[inside, 0]).astype(int), np.floor(uv[inside, 1]).astype(int)
        d[inside] = depth[rows, cols]
        known = inside & np.isfinite(d)
        tau = np.maximum(params['tau_abs'], params['tau_rel']*z)
        vis = known & (d >= z - tau)
        n_in, n_known, n_vis = int(inside.sum()), int(known.sum()), int(vis.sum())
        out['n_front'][i], out['n_in'][i], out['n_known'][i], out['n_vis'][i] = n_front, n_in, n_known, n_vis
        if n_front == 0 or n_in == 0:
            out['presence'][i] = S.ABSENT
            out['visibility'][i] = 0.
            continue
        in_view = n_in/n_front
        if n_known < params['known_min']*n_in:
            out['presence'][i] = S.ABSENT if in_view < params['visible_min'] else S.UNKNOWN
            if in_view < params['visible_min']:
                out['visibility'][i] = 0.
            continue
        visibility = in_view*n_vis/n_known
        out['visibility'][i] = visibility
        out['presence'][i] = S.PRESENT if visibility >= params['visible_min'] else S.ABSENT
    return out


def lidar_points_in_boxes(depth, K_depth, center, dims, R, stride=2):
    """Number of registered depth pixels (subsampled by ``stride``) whose 3D point lies inside each box."""
    h, w = depth.shape
    vv, uu = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[vv, uu]
    ok = np.isfinite(d) & (d > 0)
    z = d[ok]
    x = (uu[ok]+0.5-K_depth[0, 2])/K_depth[0, 0]*z
    y = (vv[ok]+0.5-K_depth[1, 2])/K_depth[1, 1]*z
    pts = np.stack([x, y, z], 1)
    counts = np.zeros(len(center), np.int32)
    for i in range(len(center)):
        half = np.array([dims[i][2], dims[i][1], dims[i][0]])/2
        local = (pts-center[i]) @ R[i]
        counts[i] = int(np.all(np.abs(local) <= half, axis=1).sum())
    return counts


# ------------------------------------------------------------------------------------------- raw access
def sha256(path):
    return S.sha256_file(path)


def stamp(name, vid):
    return float(name[len(vid)+1:-4])


def load_annotation(path):
    gt = json.load(open(path))
    objects = []
    for j, d in enumerate(gt['data']):
        ob = d['segments']['obbAligned']
        objects.append(dict(index=j, uid=d['uid'], label=d['label'], object_id=d.get('objectId'),
                            centroid=np.array(ob['centroid'], np.float64),
                            lengths=np.array(ob['axesLengths'], np.float64),
                            axes=np.array(ob['normalizedAxes'], np.float64).reshape(3, 3),
                            attributes=(d.get('attributes') or {}).get('attributes', {})))
    return gt, objects


def select_frames(vga_names, vid, traj_ts):
    """For every pose sample, the nearest vga frame (unique, |dt| <= one 60 Hz tick, no pose extrapolation)."""
    vts = np.array([stamp(n, vid) for n in vga_names])
    j = np.clip(np.searchsorted(vts, traj_ts), 1, len(vts)-1)
    near = np.where(np.abs(vts[j-1]-traj_ts) <= np.abs(vts[j]-traj_ts), j-1, j)
    dt = vts[near]-traj_ts
    keep = np.abs(dt) <= TICK_TOL
    rows = []
    seen = set()
    for i in np.flatnonzero(keep):
        if near[i] in seen:
            continue
        exact = abs(dt[i]) <= MATCH_TOL
        if not exact and not traj_ts[0] < vts[near[i]] < traj_ts[-1]:
            continue    # would need pose extrapolation (one tick before the first / after the last sample)
        seen.add(int(near[i]))
        rows.append(dict(traj_row=int(i), vga_index=int(near[i]), name=vga_names[near[i]], exact=bool(exact),
                         t=float(traj_ts[i]) if exact else float(vts[near[i]]), dt=float(dt[i])))
    return rows


def low_depth(raw_dir, vid, t, names_ts, names):
    """Raw 60 FPS lowres_depth (+confidence) at time t -> (metres [192,256] NaN invalid, file name) or None."""
    j = int(np.argmin(np.abs(names_ts-t)))
    if abs(names_ts[j]-t) > MATCH_TOL:
        return None, None
    name = names[j]
    d = cv2.imread(str(raw_dir/'lowres_depth'/name), cv2.IMREAD_UNCHANGED)
    c = cv2.imread(str(raw_dir/'confidence'/name), cv2.IMREAD_UNCHANGED)
    if d is None or d.shape != (LOW_H, LOW_W):
        return None, None
    depth = d.astype(np.float32)/1000.
    bad = d == 0
    if c is not None and c.shape == d.shape:
        bad |= c < PRESENCE['min_confidence']
    depth[bad] = np.nan
    return depth, name


UP_ROWS = np.floor((np.arange(VGA_H)+0.5)*LOW_SCALE).astype(int)
UP_COLS = np.floor((np.arange(VGA_W)+0.5)*LOW_SCALE).astype(int)


def upsample_depth(depth_low):
    """Nearest x2.5 upsampling with pixel-centre alignment (vga pixel centre -> containing lowres pixel)."""
    return depth_low[UP_ROWS][:, UP_COLS]


# ------------------------------------------------------------------------------------------- conversion
def convert(vid, wt3d_root, split='val', write_frames=True, k_override=None, max_frames=None):
    wt3d_root = Path(wt3d_root)
    raw = wt3d_root/'raw'/DATASET
    F3 = raw/'3dod'/FOLD/vid
    frames_dir = F3/f'{vid}_frames'
    RV = raw/'raw'/FOLD/vid
    out_dir = wt3d_root/'wt3d_v1'/DATASET/split
    video_id = f'{DATASET}_{vid}'
    meta_rows = {r.split(',')[0]: r.strip().split(',') for r in open(raw/'3dod'/'metadata.csv').readlines()[1:]}
    sky = meta_rows[vid][2]
    ann_path = F3/f'{vid}_3dod_annotation.json'
    gt, objects = load_annotation(ann_path)
    if gt.get('skipped') or not objects:
        return [], [dict(video_id=video_id, skipped='annotation skipped or empty')]
    traj_path = frames_dir/'lowres_wide.traj'
    ts, R_all, t_all = parse_traj(traj_path)
    ks = decide_pose_k(R_all)
    counts = np.bincount(ks, minlength=4)
    k = int(np.argmax(counts)) if k_override is None else int(k_override)
    Q = rot_cam(k)
    W, H = (VGA_W, VGA_H) if k % 2 == 0 else (VGA_H, VGA_W)
    vga_names = sorted(os.listdir(RV/'vga_wide'))
    rows = select_frames(vga_names, vid, ts)[:max_frames]
    depth_names = sorted(os.listdir(RV/'lowres_depth'))
    depth_ts = np.array([stamp(n, vid) for n in depth_names])
    times = np.array([r['t'] for r in rows])
    R_cw, t_cw = interpolate_pose(ts, R_all, t_all, times)
    Fn, N = len(rows), len(objects)
    arrays = S.empty_track_arrays(Fn, N)
    K_sensor = nominal_vga_K(frames_dir)
    K_up = rot_K(K_sensor, k, VGA_W, VGA_H)
    K_low = np.broadcast_to(np.diag([LOW_SCALE, LOW_SCALE, 1.]) @ K_sensor, (len(rows), 3, 3))
    world_from_camera = np.zeros((Fn, 4, 4))
    vis_variants = {}
    depth_source, frame_paths, depth_maps_files, raw_k_dev = [], [], [], []
    for f, r in enumerate(rows):
        centers, dims, Rs, centers_s, Rs_s = [], [], [], [], []
        for o in objects:
            c, d, Rm = obb_to_wt3d(o['centroid'], o['lengths'], o['axes'], R_cw[f], t_cw[f], Q)
            cs, _, Rss = obb_to_wt3d(o['centroid'], o['lengths'], o['axes'], R_cw[f], t_cw[f])
            centers.append(c), dims.append(d), Rs.append(Rm), centers_s.append(cs), Rs_s.append(Rss)
        centers, dims, Rs = np.array(centers), np.array(dims), np.array(Rs)
        arrays['center_cam'][f], arrays['dimensions'][f], arrays['R_cam'][f] = centers, dims, Rs
        R_wc = R_cw[f].T
        world_from_camera[f, :3, :3] = R_wc @ Q.T
        world_from_camera[f, :3, 3] = -R_wc @ t_cw[f]
        world_from_camera[f, 3, 3] = 1.
        depth, dname = low_depth(RV, vid, r['t'] if r['exact'] else stamp(r['name'], vid), depth_ts, depth_names)
        if depth is None:
            depth = np.full((LOW_H, LOW_W), np.nan, np.float32)
            depth_source.append('none')
        else:
            depth_source.append('raw_lowres_depth_exact')
        depth_maps_files.append(dname)
        res = presence_test(np.array(centers_s), dims, np.array(Rs_s), K_low[f], depth)
        raw_K = read_pincam(RV/'vga_wide_intrinsics'/(r['name'][:-4]+'.pincam'))
        raw_k_dev.append([raw_K[2]-K_sensor[0, 0], raw_K[4]+0.5-K_sensor[0, 2], raw_K[5]+0.5-K_sensor[1, 2]])
        arrays['presence'][f] = res['presence']
        arrays['visibility'][f] = res['visibility']
        arrays['lidar_pts'][f] = lidar_points_in_boxes(depth, K_low[f], np.array(centers_s), dims, np.array(Rs_s))
        for tau_abs, vmin in ((0.05, 0.10), (0.20, 0.10), (0.10, 0.05), (0.10, 0.25)):
            p = presence_test(np.array(centers_s), dims, np.array(Rs_s), K_low[f], depth,
                              dict(PRESENCE, tau_abs=tau_abs, visible_min=vmin))['presence']
            vis_variants.setdefault(f'tau{tau_abs}_vmin{vmin}', []).append(p)
        if k == 0:
            frame_paths.append(str((RV/'vga_wide'/r['name']).relative_to(wt3d_root)))
        else:
            rel = Path('wt3d_v1')/DATASET/split/'frames'/video_id/f'{r["vga_index"]:06d}.png'
            frame_paths.append(str(rel))
            if write_frames:
                dst = wt3d_root/rel
                if not dst.exists():
                    image = cv2.imread(str(RV/'vga_wide'/r['name']), cv2.IMREAD_UNCHANGED)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.tmp.png')
                    cv2.imwrite(str(tmp), np.ascontiguousarray(np.rot90(image, k)), [cv2.IMWRITE_PNG_COMPRESSION, 3])
                    os.replace(tmp, dst)
    # 2D boxes from 3D; flags.
    proj, trunc, truncation = B.box2d_from_3d(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'],
                                              K_up, W, H)
    arrays['bbox2D_proj'], arrays['bbox2D_trunc'], arrays['truncation'] = proj, trunc, truncation
    corners = B.corners(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'])
    arrays['behind_camera'] = (corners[..., 2] <= 0).any(-1)            # Omni3D: any corner behind the camera
    arrays['valid3D'] = np.ones((Fn, N), bool)
    arrays['valid3D_components'] = np.ones((Fn, N, 4), bool)   # static GT box known in every frame
    arrays['box3d_source'] = np.full((Fn, N), S.SOURCE['manual'], np.uint8)
    no_trunc = (arrays['presence'] == S.PRESENT) & ~B.box_present(trunc)
    arrays['presence'][no_trunc] = S.UNKNOWN
    frame_index_all = np.array([r['vga_index'] for r in rows], np.int64)
    upright_ok = float(np.mean(ks == k))
    depth_source_record = dict(sensor='iPad Pro LiDAR (ARKit sceneDepth), ARKitScenes raw 60 FPS lowres_depth',
                               raw_files=f'raw/{DATASET}/raw/{FOLD}/{vid}/lowres_depth/<vid>_<t>.png',
                               registration='lowres grid = 0.4 x vga RGB (same camera, verified by image '
                                            'registration); nearest x2.5 upsampling with pixel-centre alignment; '
                                            f'np.rot90 k={k}', confidence_min=PRESENCE['min_confidence'],
                               units='uint16 mm -> float32 m; 0 or low confidence -> NaN')
    # Videos longer than MAX_FRAMES are split into equal consecutive time segments (TRACK3D_DATA_ACQUISITION §5).
    n_seg = int(np.ceil(Fn/MAX_FRAMES))
    bounds = np.linspace(0, Fn, n_seg+1).round().astype(int)
    out_rows, out_notes = [], []
    for seg in range(n_seg):
        lo, hi = int(bounds[seg]), int(bounds[seg+1])
        seg_id = video_id if n_seg == 1 else f'{video_id}_s{seg}'
        seg_arrays = {name: value[lo:hi] for name, value in arrays.items()}
        seg_arrays['frame_index'] = frame_index_all[lo:hi]
        # Tracks: shared prompt rule wt3d_prompt_v2 (protocol.choose_prompt); unpromptable tracks are dropped.
        keep, tracks, dropped = [], [], []
        for j, o in enumerate(objects):
            prompt = P.choose_prompt(seg_arrays, j)
            if prompt is None:
                ever = bool((seg_arrays['presence'][:, j] == S.PRESENT).any())
                dropped.append(dict(uid=o['uid'], label=o['label'],
                                    reason='no wt3d_prompt_v2-eligible frame' if ever else 'never present in the selected frames'))
                continue
            keep.append(j)
            tracks.append(dict(track_id=int(o['index']), category_name=o['label'], rigid=True, symmetry=None,
                               source_ids=dict(uid=o['uid'], object_id=o['object_id']),
                               annotation_attributes=o['attributes'], prompt=prompt))
        del seg_arrays['frame_index']
        if not keep:
            out_notes.append(dict(video_id=seg_id, skipped='no promptable object', dropped_tracks=dropped))
            continue
        seg_arrays = {name: value[:, keep] for name, value in seg_arrays.items()}
        seg_variants = {name: np.array(v)[lo:hi][:, keep] for name, v in vis_variants.items()}
        frame_index = frame_index_all[lo:hi]
        seg_times = times[lo:hi]
        seg_arrays.update(frame_index=frame_index, timestamp_s=seg_times.astype(np.float64),
                          K=np.asarray(K_up, np.float32), world_from_camera=world_from_camera[lo:hi].astype(np.float32),
                          frame_path=np.array(frame_paths[lo:hi]))
        depth_rel = Path('wt3d_v1')/DATASET/split/'depth'/f'{seg_id}.npz'

        def depth_iter(names=depth_maps_files[lo:hi]):
            for name in names:
                if name is None:
                    yield np.full((H, W), np.nan, np.float32)
                    continue
                dl, _ = low_depth(RV, vid, stamp(name, vid), depth_ts, depth_names)
                yield np.ascontiguousarray(np.rot90(upsample_depth(dl), k)).astype(np.float32)
        dinfo = D.write_depth_cache(wt3d_root/depth_rel, seg_id, frame_index, depth_iter(), (H, W), source=depth_source_record)
        meta = dict(
            schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=seg_id, dataset=DATASET, split=split,
            license=LICENSE, gt_quality='human',
            source=dict(kind='frames', width=W, height=H, native_fps=30.0, time_base='sensor',
                        stream='ARKitScenes raw vga_wide (640x480 wide camera, 30 FPS)',
                        raw_frames=f'raw/{DATASET}/raw/{FOLD}/{vid}/vga_wide', upright_rot90_k=k,
                        segment=dict(index=seg, of=n_seg, raw_video=vid),
                        note='frame_index = position in the sorted vga_wide sequence; timestamp_s = ARKit seconds; '
                             'frames are rotated upright with np.rot90(raw, k) (copies under frames/ when k != 0)'),
            camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='world_from_camera',
                        gravity_world=None, world_up=[0., 0., 1.],
                        note='K = official 3DOD lowres_wide_intrinsics scaled to 640x480 (principal point at the image '
                             'centre), rotated upright; raw per-frame vga_wide_intrinsics deliberately not used (they '
                             'misalign the annotated mesh/boxes by 4-11 px on some devices, see RAW_FORMAT_NOTES.md); '
                             'ARKit images are not rectified and no distortion model is published (pinhole as Omni3D); '
                             'poses = lowres_wide.traj (world->camera, OpenCV), slerp-interpolated when the frame is '
                             'one 60 Hz tick off a 10 Hz sample'),
            tracks=tracks,
            modalities=dict(depth=dict(format=dinfo['format'], path=str(depth_rel), sha256=dinfo['sha256'],
                                       sensor='iPad LiDAR (ARKit), raw lowres_depth at the frame timestamp',
                                       confidence_min=PRESENCE['min_confidence'])),
            provenance=dict(converter=CONVERTER, raw_root=f'raw/{DATASET}', video=vid, fold=FOLD,
                            annotation=dict(path=str(ann_path.relative_to(wt3d_root)), sha256=sha256(ann_path),
                                            label_version=gt.get('label_version')),
                            traj=dict(path=str(traj_path.relative_to(wt3d_root)), sha256=sha256(traj_path)),
                            box_mapping='dimensions=[len1,len2,len0]; R_cam=Q R_cw N^T [[1,0,0],[0,0,1],[0,-1,0]]; '
                                        'center=Q(R_cw c+t_cw) (obbAligned; verified vs Omni3D ARKitScenes_test)',
                            orientation=dict(k=k, metadata_sky_direction=sky, metadata_k=SKY_TO_K.get(sky),
                                             pose_k_counts=counts.tolist(), pose_k_agreement=upright_ok),
                            frame_selection='nearest vga frame to every 10 Hz pose sample (|dt|<=16.7 ms)',
                            presence_rule=PRESENCE, prompt_rule=P.PROMPT_RULE, dropped_tracks=dropped))
        info, report = S.write_video(out_dir/'videos'/f'{seg_id}.npz', meta, seg_arrays, check_files=True, root=wt3d_root)
        dts = np.array([r['dt'] for r in rows[lo:hi]])
        pres = seg_arrays['presence']
        variants = {name: dict(flip_rate=float(np.mean(v != pres)), present=int((v == S.PRESENT).sum()))
                    for name, v in seg_variants.items()}
        vis = seg_arrays['visibility']
        out_rows.append(dict(info, path=f'videos/{seg_id}.npz'))
        out_notes.append(dict(
            video_id=seg_id, raw_video=vid, warnings=dict(report.warnings), stats=report.stats,
            frames=hi-lo, exact_frames=int(sum(r['exact'] for r in rows[lo:hi])),
            max_abs_dt_ms=float(np.abs(dts).max()*1e3), fps=float((hi-lo-1)/(seg_times[-1]-seg_times[0])),
            max_gap_s=float(np.diff(seg_times).max()), depth_frames=int(sum(x != 'none' for x in depth_source[lo:hi])),
            depth_mean_coverage=dinfo['mean_coverage'], depth_frames_with_coverage=dinfo['frames_with_depth'],
            tracks=len(keep), dropped_tracks=dropped, k=k, sky_direction=sky, pose_k_agreement=upright_ok,
            raw_vga_K_minus_used_median=np.median(np.array(raw_k_dev), 0).round(3).tolist(),
            visibility_hist=np.histogram(vis[vis >= 0], bins=10, range=(0, 1))[0].tolist(),
            presence_variants=variants,
            lidar_pts_present_median=float(np.median(seg_arrays['lidar_pts'][pres == S.PRESENT])) if (pres == S.PRESENT).any() else None,
            present_with_zero_lidar=int(((pres == S.PRESENT) & (seg_arrays['lidar_pts'] == 0)).sum())))
    return out_rows, out_notes

def make_visuals(wt3d_root, split, video_ids, gif_ids=(), rows_per_sheet=6):
    """Contact sheets (and GIFs) rendered from the CONVERTED files only (wilddet3d.eval.track3d.visualize)."""
    from wilddet3d.eval.track3d import visualize as V
    split_dir = Path(wt3d_root)/'wt3d_v1'/DATASET/split
    out = split_dir/'_visual'
    out.mkdir(exist_ok=True)
    written = []
    for vid in video_ids:
        video = S.read_video(split_dir/'videos'/f'{vid}.npz')
        present = (video.arrays['presence'] == S.PRESENT).sum(1)
        candidates = np.flatnonzero(present > 0)
        rows = [int(candidates[int(i)]) for i in np.linspace(0, len(candidates)-1, rows_per_sheet)]
        sheet = V.contact_sheet(video, rows, root=wt3d_root)
        cv2.imwrite(str(out/f'{vid}.jpg'), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(str(out/f'{vid}.jpg'))
        if vid in gif_ids:
            gif_rows = list(range(0, video.num_frames, max(1, video.num_frames//60)))[:60]
            V.write_gif(video, out/f'{vid}.gif', gif_rows, root=wt3d_root, tile_height=300, fps=5)
            written.append(str(out/f'{vid}.gif'))
    return written


def _work(args):
    vid, wt3d_root, split = args
    try:
        return vid, convert(vid, wt3d_root, split), None
    except Exception as error:  # reported per video; the others continue
        return vid, ([], []), f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root())
    parser.add_argument('--split', default='val')
    parser.add_argument('--videos', nargs='*', help='raw video ids (default: _receipts/selection.json)')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--visual', nargs='*', help='only render _visual/ sheets for these WT3D video ids')
    parser.add_argument('--gif', nargs='*', default=[], help='WT3D video ids that also get a GIF')
    args = parser.parse_args(argv)
    if args.visual is not None:
        print('\n'.join(make_visuals(args.root, args.split, args.visual, args.gif)))
        return
    raw = args.root/'raw'/DATASET
    selection = json.load(open(raw/'_receipts'/'selection.json'))
    vids = args.videos or selection['video_ids']
    out_dir = args.root/'wt3d_v1'/DATASET/args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows, notes, failures = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(_work, (v, str(args.root), args.split)) for v in vids]
        for job in as_completed(jobs):
            vid, (vrows, vnotes), error = job.result()
            if error:
                failures.append(dict(video=vid, error=error))
                print(f'FAIL {vid}: {error}', flush=True)
                continue
            notes.extend(vnotes)
            rows.extend(vrows)
            for note in vnotes:
                print(f'{note["video_id"]}: {note.get("frames")} frames, {note.get("tracks")} tracks, '
                      f'warnings {note.get("warnings")} {note.get("skipped", "")}', flush=True)
    if not args.videos:
        S.write_index(out_dir, rows)
    notes.sort(key=lambda n: n['video_id'])
    warnings, presence = {}, {'1': 0, '0': 0, '-1': 0}
    for n in notes:
        for key, value in (n.get('warnings') or {}).items():
            warnings[key] = warnings.get(key, 0) + value
        for key in presence:
            presence[key] += n.get('stats', {}).get('presence_counts', {}).get(key, 0)
    vis_hist = np.sum([n['visibility_hist'] for n in notes if 'visibility_hist' in n], 0).tolist() if notes else []
    variants = {}
    for n in notes:
        for name, v in n.get('presence_variants', {}).items():
            variants.setdefault(name, []).append(v['flip_rate'])
    report = dict(dataset=DATASET, split=args.split, raw_fold=FOLD, videos=len(rows),
                  raw_videos=len({n.get('raw_video', n['video_id']) for n in notes}),
                  failures=failures, skipped=[n for n in notes if n.get('skipped')],
                  tracks=sum(r['num_tracks'] for r in rows), frames=sum(r['num_frames'] for r in rows),
                  exact_frames=sum(n.get('exact_frames', 0) for n in notes),
                  dropped_tracks=sum(len(n.get('dropped_tracks', [])) for n in notes),
                  dropped_by_reason={r: sum(1 for n in notes for d in n.get('dropped_tracks', []) if d['reason'] == r)
                                     for r in ('never present in the selected frames', 'no wt3d_prompt_v2-eligible frame')},
                  object_frames_with_3d=sum(n.get('stats', {}).get('object_frames_with_3d', 0) for n in notes),
                  presence_counts=presence, visibility_hist_0_1_by_0p1=vis_hist,
                  presence_variant_mean_flip_rate={k: float(np.mean(v)) for k, v in variants.items()},
                  validator_warnings=warnings,
                  depth_mean_coverage=float(np.mean([n['depth_mean_coverage'] for n in notes if 'depth_mean_coverage' in n])) if notes else None,
                  depth_frames=sum(n.get('depth_frames', 0) for n in notes),
                  present_with_zero_lidar=sum(n.get('present_with_zero_lidar', 0) for n in notes),
                  per_video=notes, seconds=time.time()-started, presence_rule=PRESENCE, prompt_rule=PROMPT)
    name = 'conversion_report.json' if not args.videos else 'conversion_report_partial.json'
    (out_dir/name).write_text(json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_video', 'failures', 'skipped')}, indent=1))
    print(f'failures: {len(failures)}')


if __name__ == '__main__':
    main()
