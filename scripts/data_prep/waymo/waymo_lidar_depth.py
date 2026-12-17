"""Sparse LiDAR depth (OpenCV camera-Z) for the Waymo Open v2 camera frames kept by ``slim_waymo_v2_camera.py``.

For every kept frame (5 Hz) of the FRONT / FRONT_LEFT / FRONT_RIGHT cameras this writes a uint16 PNG of the
full image size in which pixel (x, y) = round(256 * z) of the nearest first-return LiDAR point that Waymo's
``lidar_camera_projection`` maps to that pixel (0 = no point). z is the OpenCV camera-Z (metres along the
optical axis), the quantity WildDet3D / WildTrack3D call "depth".

Geometry, from the official v2 components only (mirrors ``waymo_open_dataset.v2.perception.utils.lidar_utils``):
  1. range image -> vehicle frame: one inclination per row (``beam_inclination.values``, or uniform between
     ``min`` and ``max``; row 0 = highest beam), one azimuth per column corrected by the extrinsic yaw.
  2. motion compensation: TOP-lidar points go to the world frame with their per-pixel vehicle pose
     (``lidar_pose``), the other lidars with the frame pose (``vehicle_pose``).
  3. world -> camera at the moment the point's pixel was exposed: the camera image's vehicle pose at
     ``pose_timestamp`` moved with its linear (world frame) / angular (vehicle frame) velocity by the
     rolling-shutter offset of that pixel's readout line, then the inverse camera extrinsic.
     Depth = forward axis (Waymo camera x = OpenCV z). Without step 3's shutter correction the residual
     below is 6-12 px instead of ~1.4 px, and z is off by up to ~0.4 m at 18 m/s.
Every point is re-projected with Waymo's camera model and compared with the official projection pixel; points
more than ``MAX_REPROJ_PX`` away are dropped (the official projection sometimes puts points 60-80 deg off a
camera's axis into it; their tiny camera-Z would win the z-buffer). Per-image residuals and drop counts land
in ``meta.json`` so a geometry error is visible without opening an image.

``--mode range`` reproduces WildDet3D's ``generate_waymo_depth_maps.py`` (FRONT camera only, LiDAR *range*,
truncated instead of rounded) bit-exactly; it exists to compare with ``data/waymo/depth.hdf5``.

Output: ``<out>/<split>/<segment>.tar`` with ``<camera>/<timestamp_us>.png`` and ``meta.json``, written
atomically. Re-running skips finished segments; ``--delete-raw`` removes the segment's LiDAR parquet files
after its tar has been written and re-read.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing
import os
import sys
import tarfile
import time
import traceback

import numpy as np

FORMAT = 'waymo_v2_lidar_camera_z_v2'  # v2: drops official projections our camera model cannot reproduce
MAX_REPROJ_PX = 30.0  # genuine points re-project within ~20 px (TOP column width); bogus ones are 80 px to 1e12 px
FORMAT_RANGE = 'wilddet3d_waymo_lidar_range_legacy'
DEPTH_SCALE = 256.0
TOP = 1
LASERS = (1, 2, 3, 4, 5)
CAMERAS = (1, 2, 3)  # FRONT, FRONT_LEFT, FRONT_RIGHT
RAW_COMPONENTS = ('lidar', 'lidar_camera_projection', 'lidar_pose', 'lidar_calibration', 'vehicle_pose')
# CameraCalibration.RollingShutterReadOutDirection
TOP_TO_BOTTOM, LEFT_TO_RIGHT, BOTTOM_TO_TOP, RIGHT_TO_LEFT, GLOBAL_SHUTTER = 1, 2, 3, 4, 5

TS = 'key.frame_timestamp_micros'
CAM = 'key.camera_name'
LASER = 'key.laser_name'
CI = '[CameraImageComponent]'
CC = '[CameraCalibrationComponent]'
LC = '[LiDARCalibrationComponent]'
LI = '[LiDARComponent]'
LP = '[LiDARPoseComponent]'
PJ = '[LiDARCameraProjectionComponent]'
VP = '[VehiclePoseComponent]'


# ----------------------------------------------------------------------------------------------- geometry

def rpy_to_matrix(roll, pitch, yaw):
    """Rz(yaw) @ Ry(pitch) @ Rx(roll), as ``transform_utils.get_rotation_matrix``; [...] -> [..., 3, 3]."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    m = np.empty(np.shape(roll) + (3, 3))
    m[..., 0, 0], m[..., 0, 1], m[..., 0, 2] = cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr
    m[..., 2, 0], m[..., 2, 1], m[..., 2, 2] = -sp, cp * sr, cp * cr
    return m


def rotvec_to_matrix(rv):
    """Rodrigues: [N, 3] rotation vectors -> [N, 3, 3]."""
    rv = np.asarray(rv, np.float64)
    theta = np.linalg.norm(rv, axis=-1)
    k = rv / np.where(theta > 0, theta, 1.0)[..., None]
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -kz, ky, kz
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -kx, -ky, kx
    s, c = np.sin(theta)[..., None, None], np.cos(theta)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def beam_inclinations(values, vmin, vmax, height):
    """Per-row inclination (rad) of a range image, row 0 = highest beam (``compute_inclination`` + reverse)."""
    if values is not None and len(values):
        inc = np.asarray(values, np.float64)
        if inc.shape != (height,):
            raise ValueError(f'{inc.shape[0]} beam inclinations for a range image of height {height}')
    else:
        if vmin is None or vmax is None:
            raise ValueError('calibration has neither beam_inclination.values nor min/max')
        inc = vmin + (np.arange(height) + 0.5) / height * (vmax - vmin)
    return inc[::-1].copy()


def range_image_to_vehicle(range_m, extrinsic, inclination):
    """[H, W] range (m) -> [H, W, 3] points in the vehicle frame (``compute_range_image_cartesian``)."""
    h, w = range_m.shape
    az_correction = np.arctan2(extrinsic[1, 0], extrinsic[0, 0])
    ratios = (np.arange(w, 0, -1) - 0.5) / w
    azimuth = (ratios * 2.0 - 1.0) * np.pi - az_correction
    ca, sa = np.cos(azimuth)[None, :], np.sin(azimuth)[None, :]
    ci, si = np.cos(inclination)[:, None], np.sin(inclination)[:, None]
    r = np.asarray(range_m, np.float64)
    pts = np.stack([ca * ci * r, sa * ci * r, np.broadcast_to(si * r, r.shape)], -1)
    return pts @ extrinsic[:3, :3].T + extrinsic[:3, 3]


def pixel_pose_to_world(points, pose6):
    """Apply per-pixel world_from_vehicle poses ``[..., 6] = (roll, pitch, yaw, x, y, z)`` to ``[..., 3]``."""
    R = rpy_to_matrix(pose6[..., 0], pose6[..., 1], pose6[..., 2])
    return np.einsum('...ij,...j->...i', R, points) + pose6[..., 3:6]


def readout_fraction(x, y, width, height, direction):
    """Position of pixel (x, y) along the rolling-shutter readout: 0 = first line read, (n-1)/n = last."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if direction == TOP_TO_BOTTOM:
        return y / height
    if direction == BOTTOM_TO_TOP:
        return (height - 1 - y) / height
    if direction == LEFT_TO_RIGHT:
        return x / width
    if direction == RIGHT_TO_LEFT:
        return (width - 1 - x) / width
    return np.zeros_like(x)  # GLOBAL_SHUTTER / UNKNOWN: the whole image is exposed at once


def exposure_time(frac, trigger, readout_done, shutter):
    """Mid-exposure time (s) of the readout line at ``frac``: first line centred at trigger + shutter / 2."""
    return trigger + 0.5 * shutter + frac * (readout_done - trigger - shutter)


def vehicle_pose_at(world_from_vehicle, linear_velocity, angular_velocity, dt):
    """Constant-velocity extrapolation of a world_from_vehicle pose by ``dt`` [N] s -> R [N,3,3], t [N,3].

    The linear velocity is in the world frame (it matches the pose differences between cameras); the
    angular velocity is applied in the vehicle frame, R(dt) = R0 exp([w] dt). Against the official
    projection on 5 validation segments this is never worse than the world-frame reading and better on
    turning segments (median residual 1.38 vs 1.81 px on 10203656353524179475_7625_000_7645_000).
    """
    dt = np.asarray(dt, np.float64)
    R = world_from_vehicle[:3, :3][None] @ rotvec_to_matrix(dt[:, None] * np.asarray(angular_velocity, np.float64)[None])
    t = world_from_vehicle[:3, 3][None] + dt[:, None] * np.asarray(linear_velocity, np.float64)[None]
    return R, t


def world_to_camera(points_world, R_wv, t_wv, vehicle_from_camera):
    """[N, 3] world points -> Waymo camera frame (x forward, y left, z up), per-point vehicle pose R/t."""
    p_vehicle = np.einsum('nji,nj->ni', R_wv, points_world - t_wv)  # R^T (p - t)
    R_vc, t_vc = vehicle_from_camera[:3, :3], vehicle_from_camera[:3, 3]
    return (p_vehicle - t_vc) @ R_vc


def project_waymo(p_cam, intr):
    """Waymo pinhole + Brown-Conrady projection of Waymo-camera-frame points -> (u, v) pixels (no shutter)."""
    x, y, z = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
    un, vn = -y / x, -z / x
    r2 = un * un + vn * vn
    radial = 1 + intr['k1'] * r2 + intr['k2'] * r2 * r2 + intr['k3'] * r2 * r2 * r2
    ud = un * radial + 2 * intr['p1'] * un * vn + intr['p2'] * (r2 + 2 * un * un)
    vd = vn * radial + intr['p1'] * (r2 + 2 * vn * vn) + 2 * intr['p2'] * un * vn
    return intr['f_u'] * ud + intr['c_u'], intr['f_v'] * vd + intr['c_v']


def zbuffer(xs, ys, zs, width, height):
    """Nearest positive z per pixel; points outside the image are dropped. -> float64 [H, W], 0 = empty."""
    xs, ys, zs = np.asarray(xs), np.asarray(ys), np.asarray(zs, np.float64)
    ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height) & (zs > 0) & np.isfinite(zs)
    buf = np.full(height * width, np.inf)
    np.minimum.at(buf, ys[ok].astype(np.int64) * width + xs[ok].astype(np.int64), zs[ok])
    buf[np.isinf(buf)] = 0.0
    return buf.reshape(height, width)


def encode_depth(depth_m):
    """Metres -> uint16 (round(256 z)); values that do not fit (>= 256 m) are dropped."""
    q = np.rint(np.asarray(depth_m, np.float64) * DEPTH_SCALE)
    q[(q < 0) | (q > 65535)] = 0
    return q.astype(np.uint16)


def decode_depth(png_u16):
    return png_u16.astype(np.float32) / DEPTH_SCALE


# --------------------------------------------------------------------------------------------- parquet io

def _pq():
    import pyarrow.parquet as pq
    return pq


def _list_rows(table, column):
    """list<...> column -> list of 1-D numpy arrays (no Python-object round trip)."""
    arr = table.column(column).combine_chunks()
    offsets, flat = arr.offsets.to_numpy(), arr.values.to_numpy(zero_copy_only=False)
    return [flat[offsets[i]:offsets[i + 1]] for i in range(len(arr))]


def _tensor_rows(table, prefix):
    """``<prefix>.values`` + ``<prefix>.shape`` columns -> list of reshaped arrays."""
    shapes = table.column(f'{prefix}.shape').to_pylist()
    return [v.reshape(s) for v, s in zip(_list_rows(table, f'{prefix}.values'), shapes)]


def read_camera_frames(slim_root, split, segment, cameras=CAMERAS):
    """Kept camera frames: {(ts, cam): dict(pose, v_lin, v_ang, pose_time, trigger, readout_done, shutter)}."""
    pq = _pq()
    cols = [TS, CAM, f'{CI}.pose.transform', f'{CI}.pose_timestamp',
            f'{CI}.rolling_shutter_params.shutter', f'{CI}.rolling_shutter_params.camera_trigger_time',
            f'{CI}.rolling_shutter_params.camera_readout_done_time'] + \
        [f'{CI}.velocity.{k}_velocity.{a}' for k in ('linear', 'angular') for a in 'xyz']
    t = pq.read_table(os.path.join(slim_root, split, 'camera_image', f'{segment}.parquet'), columns=cols)
    out = {}
    for r in t.to_pylist():
        if r[CAM] not in cameras:
            continue
        out[(r[TS], r[CAM])] = dict(
            pose=np.asarray(r[f'{CI}.pose.transform'], np.float64).reshape(4, 4),
            v_lin=np.array([r[f'{CI}.velocity.linear_velocity.{a}'] for a in 'xyz'], np.float64),
            v_ang=np.array([r[f'{CI}.velocity.angular_velocity.{a}'] for a in 'xyz'], np.float64),
            pose_time=r[f'{CI}.pose_timestamp'], shutter=r[f'{CI}.rolling_shutter_params.shutter'],
            trigger=r[f'{CI}.rolling_shutter_params.camera_trigger_time'],
            readout_done=r[f'{CI}.rolling_shutter_params.camera_readout_done_time'])
    return out


def read_camera_calibration(slim_root, split, segment, cameras=CAMERAS):
    pq = _pq()
    t = pq.read_table(os.path.join(slim_root, split, 'camera_calibration', f'{segment}.parquet'))
    out = {}
    for r in t.to_pylist():
        if r[CAM] in cameras:
            out[r[CAM]] = dict(
                intr={k: float(r[f'{CC}.intrinsic.{k}']) for k in ('f_u', 'f_v', 'c_u', 'c_v', 'k1', 'k2', 'p1', 'p2', 'k3')},
                extrinsic=np.asarray(r[f'{CC}.extrinsic.transform'], np.float64).reshape(4, 4),
                width=int(r[f'{CC}.width']), height=int(r[f'{CC}.height']),
                direction=int(r[f'{CC}.rolling_shutter_direction']))
    return out


def read_lidar_calibration(raw_root, split, segment):
    pq = _pq()
    t = pq.read_table(os.path.join(raw_root, split, 'lidar_calibration', f'{segment}.parquet'))
    out = {}
    for r in t.to_pylist():
        out[int(r[LASER])] = dict(
            extrinsic=np.asarray(r[f'{LC}.extrinsic.transform'], np.float64).reshape(4, 4),
            values=r[f'{LC}.beam_inclination.values'], vmin=r[f'{LC}.beam_inclination.min'],
            vmax=r[f'{LC}.beam_inclination.max'])
    return out


def read_frame_poses(raw_root, split, segment):
    pq = _pq()
    t = pq.read_table(os.path.join(raw_root, split, 'vehicle_pose', f'{segment}.parquet'),
                      columns=[TS, f'{VP}.world_from_vehicle.transform'])
    return {r[TS]: np.asarray(r[f'{VP}.world_from_vehicle.transform'], np.float64).reshape(4, 4)
            for r in t.to_pylist()}


def read_lidar_frames(raw_root, split, segment, timestamps):
    """{ts: {laser: dict(range [H,W] f32, proj [H,W,6] i32, pose6 [H,W,6] or None)}} for the given timestamps."""
    import pyarrow as pa
    pq = _pq()
    flt = [(TS, 'in', pa.array(sorted(timestamps), pa.int64()))]
    path = lambda c: os.path.join(raw_root, split, c, f'{segment}.parquet')  # noqa: E731
    lid = pq.read_table(path('lidar'), filters=flt, columns=[TS, LASER, f'{LI}.range_image_return1.values',
                                                            f'{LI}.range_image_return1.shape'])
    prj = pq.read_table(path('lidar_camera_projection'), filters=flt,
                        columns=[TS, LASER, f'{PJ}.range_image_return1.values', f'{PJ}.range_image_return1.shape'])
    pos = pq.read_table(path('lidar_pose'), filters=flt,
                        columns=[TS, LASER, f'{LP}.range_image_return1.values', f'{LP}.range_image_return1.shape'])
    out = {}
    for t, prefix, key in ((lid, f'{LI}.range_image_return1', 'range'),
                           (prj, f'{PJ}.range_image_return1', 'proj'),
                           (pos, f'{LP}.range_image_return1', 'pose6')):
        for ts, laser, arr in zip(t.column(TS).to_pylist(), t.column(LASER).to_pylist(), _tensor_rows(t, prefix)):
            if key == 'range':
                arr = arr[..., 0]
            entry = out.setdefault(ts, {}).setdefault(int(laser), {})
            if key in entry:
                raise ValueError(f'duplicate {key} row for {segment} ts={ts} laser={laser}')
            entry[key] = arr
    return out


# ----------------------------------------------------------------------------------------- per frame

def frame_points(lasers, lidar_calib, frame_pose):
    """World points + projection of every first return of one frame.

    -> dict(world [N,3], range [N], proj [N,6] int) over all lasers, valid (range > 0) returns only.
    """
    world, rng, proj = [], [], []
    for laser in LASERS:
        d = lasers.get(laser)
        if d is None or 'range' not in d or 'proj' not in d:
            raise ValueError(f'laser {laser}: missing range image or camera projection')
        r = np.asarray(d['range'], np.float64)
        c = lidar_calib[laser]
        inc = beam_inclinations(c['values'], c['vmin'], c['vmax'], r.shape[0])
        pts = range_image_to_vehicle(r, c['extrinsic'], inc)
        if laser == TOP:
            if d.get('pose6') is None:
                raise ValueError('TOP lidar without per-pixel pose')
            pts = pixel_pose_to_world(pts, np.asarray(d['pose6'], np.float64))
        else:
            pts = pts @ frame_pose[:3, :3].T + frame_pose[:3, 3]
        ok = r > 0
        world.append(pts[ok])
        rng.append(r[ok])
        proj.append(np.asarray(d['proj'])[ok])
    if not world:
        return dict(world=np.zeros((0, 3)), range=np.zeros(0), proj=np.zeros((0, 6), np.int32))
    return dict(world=np.concatenate(world), range=np.concatenate(rng), proj=np.concatenate(proj))


def camera_depth(points, cam_name, frame_cam, calib):
    """Depth image (m, float64 [H, W]) + stats for one camera from ``frame_points`` output."""
    sel = []
    for slot in (0, 3):
        m = points['proj'][:, slot] == cam_name
        sel.append((np.flatnonzero(m), points['proj'][m, slot + 1], points['proj'][m, slot + 2]))
    idx = np.concatenate([s[0] for s in sel])
    xs = np.concatenate([s[1] for s in sel]).astype(np.int64)
    ys = np.concatenate([s[2] for s in sel]).astype(np.int64)
    w, h = calib['width'], calib['height']
    frac = readout_fraction(xs, ys, w, h, calib['direction'])
    t = exposure_time(frac, frame_cam['trigger'], frame_cam['readout_done'], frame_cam['shutter'])
    R, tr = vehicle_pose_at(frame_cam['pose'], frame_cam['v_lin'], frame_cam['v_ang'], t - frame_cam['pose_time'])
    p_cam = world_to_camera(points['world'][idx], R, tr, calib['extrinsic'])
    z = p_cam[:, 0]
    # The official projection occasionally assigns a point to a camera it cannot be seen by (60-80 deg off
    # axis, 1-2 m from the car; Waymo's own camera model rejects them). Such points have a tiny camera-Z and
    # would win the z-buffer, so keep only points whose re-projection lands near their official pixel.
    # Official pixels are floor(u), floor(v) (median offset ~ +0.45 px): measure to the pixel centre.
    res_all = np.full(len(z), np.inf)
    pos = z > 0
    if pos.any():
        u, v = project_waymo(p_cam[pos], calib['intr'])
        res_all[pos] = np.hypot(u - xs[pos] - 0.5, v - ys[pos] - 0.5)
    keep = pos & (res_all <= MAX_REPROJ_PX)
    depth = zbuffer(xs[keep], ys[keep], z[keep], w, h)
    stats = dict(points=int(len(idx)), kept=int(keep.sum()), dropped_reproj=int((pos & ~keep).sum()),
                 pixels=int((depth > 0).sum()), behind=int((~pos).sum()))
    front = keep
    if front.any():
        res = res_all[front]
        R0, t0 = vehicle_pose_at(frame_cam['pose'], frame_cam['v_lin'], frame_cam['v_ang'], np.zeros(1))
        p0 = world_to_camera(points['world'][idx][front], np.repeat(R0, front.sum(), 0),
                             np.repeat(t0, front.sum(), 0), calib['extrinsic'])
        u0, v0 = project_waymo(p0, calib['intr'])
        res0 = np.hypot(u0 - xs[front] - 0.5, v0 - ys[front] - 0.5)
        ratio = z[front] / points['range'][idx][front]
        stats.update(
            reproj_px_median=float(np.median(res)), reproj_px_p95=float(np.percentile(res, 95)),
            reproj_px_max=float(res.max()), reproj_px_median_no_shutter=float(np.median(res0)),
            z_over_range_median=float(np.median(ratio)), z_over_range_min=float(ratio.min()),
            z_max=float(z[front].max()))
    return depth, stats


def legacy_range_depth(lasers, width, height, camera=1):
    """Exactly WildDet3D's ``generate_waymo_depth_maps.process_segment`` for one frame -> uint16 [H, W]."""
    depth_map = np.zeros((height, width), dtype=np.float32)
    for laser in LASERS:
        d = lasers.get(laser)
        if d is None or 'range' not in d or 'proj' not in d:
            continue
        ranges = np.asarray(d['range'])
        proj = np.asarray(d['proj'])
        for off in (0, 3):
            mask = (proj[:, :, off] == camera) & (ranges > 0)
            xs = proj[:, :, off + 1][mask].astype(np.int32)
            ys = proj[:, :, off + 2][mask].astype(np.int32)
            ds = ranges[mask]
            ok = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
            xs, ys, ds = xs[ok], ys[ok], ds[ok]
            buf = np.full(depth_map.shape, np.inf, np.float32)
            np.minimum.at(buf, (ys, xs), ds.astype(np.float32))
            hit = np.isfinite(buf) & ((depth_map == 0) | (buf < depth_map))
            depth_map[hit] = buf[hit]
    return (depth_map * 256).astype(np.uint16)


# --------------------------------------------------------------------------------------- per segment

def png_bytes(u16):
    import cv2
    ok, buf = cv2.imencode('.png', u16, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError('PNG encoding failed')
    return buf.tobytes()


def png_decode(data):
    import cv2
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.dtype != np.uint16:
        raise ValueError('not a uint16 PNG')
    return a


def read_depth_tar(path):
    """-> (meta dict, {(camera, ts): uint16 array})."""
    frames, meta = {}, None
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            data = tf.extractfile(m).read()
            if m.name == 'meta.json':
                meta = json.loads(data)
            else:
                cam, ts = m.name[:-4].split('/')
                frames[(int(cam), int(ts))] = png_decode(data)
    return meta, frames


def process_segment(segment, split, raw_root, slim_root, out_root, mode='camera_z', cameras=CAMERAS,
                    delete_raw=False):
    if mode not in ('camera_z', 'range'):
        raise ValueError(f'unknown mode {mode!r}')
    if delete_raw and mode != 'camera_z':
        raise ValueError('--delete-raw is only allowed with --mode camera_z')
    out_dir = os.path.join(out_root, split)
    out = os.path.join(out_dir, f'{segment}.tar')
    want_format = FORMAT_RANGE if mode == 'range' else FORMAT
    if os.path.exists(out):
        with tarfile.open(out) as tf:
            have = json.loads(tf.extractfile('meta.json').read()).get('format')
        if have != want_format:
            raise ValueError(f'{out} holds {have!r}, not {want_format!r}; use another --out-root or remove it')
        return dict(segment=segment, status='skipped')
    t0 = time.time()
    cams = (1,) if mode == 'range' else tuple(cameras)
    frames_cam = read_camera_frames(slim_root, split, segment, cams)
    calib = read_camera_calibration(slim_root, split, segment, cams)
    lidar_calib = read_lidar_calibration(raw_root, split, segment)
    frame_poses = read_frame_poses(raw_root, split, segment)
    timestamps = sorted({ts for ts, _ in frames_cam})
    lidar = read_lidar_frames(raw_root, split, segment, timestamps)
    missing = [ts for ts in timestamps if ts not in lidar or ts not in frame_poses]
    if missing:
        raise ValueError(f'{segment}: {len(missing)} kept frames without LiDAR / vehicle pose, e.g. {missing[:3]}')

    members, per_frame = [], []
    for ts in timestamps:
        if mode == 'range':
            c = calib[1]
            members.append((f'1/{ts}.png', png_bytes(legacy_range_depth(lidar[ts], c['width'], c['height']))))
            continue
        pts = frame_points(lidar[ts], lidar_calib, frame_poses[ts])
        for cam in cams:
            if (ts, cam) not in frames_cam:
                continue
            depth, st = camera_depth(pts, cam, frames_cam[(ts, cam)], calib[cam])
            members.append((f'{cam}/{ts}.png', png_bytes(encode_depth(depth))))
            per_frame.append(dict(camera=cam, timestamp=ts, **st))

    meta = dict(format=FORMAT_RANGE if mode == 'range' else FORMAT, segment=segment, split=split,
                depth='uint16 PNG, metres = value / 256, 0 = no LiDAR point',
                quantity='LiDAR range from the sensor (legacy WildDet3D)' if mode == 'range' else
                'OpenCV camera-Z of the nearest first-return point per pixel',
                pixel='official lidar_camera_projection pixel (raw, distorted image)',
                cameras={str(c): dict(width=calib[c]['width'], height=calib[c]['height']) for c in cams},
                timestamps=timestamps, frames=per_frame, script=os.path.basename(__file__))
    os.makedirs(out_dir, exist_ok=True)
    tmp = f'{out}.{os.getpid()}.tmp'
    try:
        with open(tmp, 'wb') as fh:
            with tarfile.open(fileobj=fh, mode='w') as tf:
                for name, data in [('meta.json', json.dumps(meta).encode())] + members:
                    info = tarfile.TarInfo(name)
                    info.size, info.mtime = len(data), int(time.time())
                    tf.addfile(info, io.BytesIO(data))
            fh.flush()
            os.fsync(fh.fileno())
        meta_back, back = read_depth_tar(tmp)  # re-read before publishing
        expected = len(timestamps) if mode == 'range' else sum((ts, c) in frames_cam for ts in timestamps for c in cams)
        if len(back) != expected or meta_back['segment'] != segment:
            raise RuntimeError(f'{segment}: tar re-read found {len(back)} images, expected {expected}')
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    dfd = os.open(out_dir, os.O_RDONLY)
    try:
        os.fsync(dfd)  # the rename is durable before any raw file is deleted
    finally:
        os.close(dfd)
    if delete_raw:
        for comp in RAW_COMPONENTS:
            p = os.path.join(raw_root, split, comp, f'{segment}.parquet')
            if os.path.exists(p):
                os.remove(p)
    summary = dict(segment=segment, status='ok', frames=len(timestamps), images=len(back),
                   seconds=round(time.time() - t0, 1))
    if per_frame:
        med = [f['reproj_px_median'] for f in per_frame if 'reproj_px_median' in f]
        summary.update(
            reproj_px_median=float(np.median(med)) if med else None,
            reproj_px_p95_max=float(max(f.get('reproj_px_p95', 0) for f in per_frame)),
            dropped_reproj=int(sum(f['dropped_reproj'] for f in per_frame)),
            empty_images=sum(f['pixels'] == 0 for f in per_frame))
    return summary


def _worker(args):
    try:
        return process_segment(*args)
    except Exception as e:  # one bad segment must not stop the run
        return dict(segment=args[0], status='failed', error=f'{type(e).__name__}: {e}',
                    trace=traceback.format_exc(limit=3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-root', required=True, help='<root>/<split>/<component>/<segment>.parquet (LiDAR parts)')
    ap.add_argument('--slim-root', required=True, help='slim_waymo_v2_camera.py output (camera_image/calibration)')
    ap.add_argument('--out-root', required=True)
    ap.add_argument('--split', required=True, choices=['training', 'validation'])
    ap.add_argument('--segments', nargs='*', help='default: every segment of the slim camera_image')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--mode', default='camera_z', choices=['camera_z', 'range'])
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--delete-raw', action='store_true')
    a = ap.parse_args(argv)
    segs = a.segments or sorted(f[:-8] for f in os.listdir(os.path.join(a.slim_root, a.split, 'camera_image'))
                                if f.endswith('.parquet'))
    if a.limit:
        segs = segs[:a.limit]
    jobs = [(s, a.split, a.raw_root, a.slim_root, a.out_root, a.mode, CAMERAS, a.delete_raw) for s in segs]
    results, t0 = [], time.time()
    log = os.path.join(a.out_root, f'{a.split}.{a.mode}.progress.jsonl')
    os.makedirs(a.out_root, exist_ok=True)
    with multiprocessing.get_context('spawn').Pool(a.procs) as pool, open(log, 'a') as fh:
        for r in pool.imap_unordered(_worker, jobs):
            results.append(r)
            fh.write(json.dumps(r) + '\n')
            fh.flush()
    status = {}
    for r in results:
        status[r['status']] = status.get(r['status'], 0) + 1
    print(json.dumps(dict(split=a.split, mode=a.mode, segments=len(segs), status=status,
                          failed=[r['segment'] for r in results if r['status'] == 'failed'][:20],
                          seconds=round(time.time() - t0, 1))))
    return 1 if status.get('failed') else 0


if __name__ == '__main__':
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    sys.exit(main())
