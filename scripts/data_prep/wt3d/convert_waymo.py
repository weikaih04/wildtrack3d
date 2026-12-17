#!/usr/bin/env python
"""Waymo Open Dataset v2 -> WT3D-Video v1 (one video per segment x front camera), every split.

``--split val`` = the benchmark segments (``raw/waymo/_receipts/selection.json``), ``--split train`` =
every training segment not held out by the registry; both read the same inputs (``--raw-root``, default
``$WT3D_RAW_ROOT/waymo_v2_video/slim/{validation,training}``, see ``raw/waymo/RAW_FORMAT_NOTES.md``): the official
v2 parquet components ``camera_image`` (slimmed: cameras 1-3, even frames = 5 Hz, original JPEG bytes),
``camera_calibration``, ``camera_box``, ``camera_to_lidar_box_association``, ``lidar_box``,
``vehicle_pose`` and the LiDAR camera-Z depth tars (``--depth-root``, default
``$WT3D_RAW_ROOT/waymo_v2_video/lidar_depth_camz_v2/<split>/<segment>.tar``; ``waymo_lidar_depth.py``: uint16 PNG,
metres = value / 256, at the raw distorted pixel of Waymo's ``lidar_camera_projection``).

Videos   ``waymo_<segment>_<CAMERA>`` for CAMERA in FRONT, FRONT_LEFT, FRONT_RIGHT; frames = the kept
         5 Hz frames. ``frame_index`` = index of the frame in the segment's 10 Hz frame sequence
         (sorted ``vehicle_pose`` timestamps; the kept frames are the even ones); ``timestamp_s`` =
         mid-exposure time of the image centre line minus the segment's first frame timestamp
         (``time_base='sensor'``).
Images   Waymo images are distorted (OpenCV k1, k2, p1, p2, k3; k2 ~ -0.34). WT3D is pinhole, so every
         frame is undistorted (bilinear ``cv2.remap``) into a pinhole image of the same size with the
         SAME K (f_u, f_v, c_u, c_v; OpenCV ``undistort`` default) and stored as JPEG (q92) under
         ``<root>/wt3d_v1/waymo/<split>/frames/<video_id>/`` (derived data; the raw parquet stays untouched).
         Pixel convention: Waymo's continuous pixel u = f_u x_d + c_u has pixel i covering [i, i+1)
         (the official lidar_camera_projection pixel is floor(u)), identical to WT3D (edges on
         integers), so K needs no half-pixel shift.
Boxes    ``lidar_box`` = 7-DoF upright boxes in the frame vehicle coordinate system (``vehicle_pose`` = the
         Frame pose; it differs from the FRONT image pose in ~7 % of frames) at frame time t_frame. Each box is
         placed with the camera pose at t_cap, the rolling-shutter time at which this camera exposed the box
         centre (fixed point t = t_pixel(project(c, camera pose(t))); ego pose extrapolated from the image pose
         with its world-frame linear and vehicle-frame angular velocity, as camera_model.cc). The object itself
         is NOT moved by its labelled velocity (Waymo's camera_synced_box does c + v (t_cap - t_frame); ``speed``
         is in the WORLD frame, verified against box-centre finite differences): the shift does not improve
         the agreement with the official projected_lidar_box, the human camera labels or the LiDAR returns
         (numbers in RAW_FORMAT_NOTES.md section 6), so the published boxes use the simpler 'capture' mode.
            center_cam = A T_cam_world(t_cap) T_world_frame c
            R_cam      = A R_cam_world(t_cap) R_world_frame Rz(heading) P,  dimensions = [width, height, length]
         with A = OpenCV-from-Waymo-camera ([[0,-1,0],[0,0,-1],[1,0,0]]) and P = Waymo box local from
         WildDet3D local ([[1,0,0],[0,0,1],[0,-1,0]]: x = L forward, y = H down, z = W left).
Presence 1  labelled at this frame, the 3D box projects into the image, and (an official camera label
            is associated with it in this camera (pedestrians, cyclists), or num_lidar_points_in_box > 0 and
            >= 1 LiDAR return of this camera's depth image lies inside the box (no margin));
         0  labelled and the box does not project into the image (outside the view / behind), or it
            projects into the image with num_lidar_points_in_box == 0 within 50 m (no LiDAR return
            at all: fully occluded) and no associated camera label;
         -1 otherwise (in view without visible returns, or not labelled at this frame).
         Caveat: the depth image is a sparse z-buffer of LiDAR returns, so a return that the LiDAR (mounted
         higher than the camera) sees through a gap may land in a pixel where the camera sees an occluder;
         such see-through returns count as visible.
2D       ``bbox2D_tight`` = the associated official camera label (kept only if >= 50 % of it lies inside the
         projected 3D box + 10 %; wrong crowd associations are dropped) (``camera_box`` +
         ``camera_to_lidar_box_association``; in validation 312k pedestrian + 10k cyclist labels; vehicles never) mapped to undistorted
         pixels (bounding box of its undistorted outline, clipped to the image).
Depth    every depth-tar pixel (x, y) -> continuous (x + 0.5, y + 0.5) -> undistorted pixel, camera-Z
         kept, nearest z per undistorted pixel -> ``wildtrack_native_centerpad_depth_v2``. Time model: the
         depth tar gives each pixel the camera-Z at THAT pixel's exposure time (same rolling-shutter + ego
         velocity model as here); a box uses the exposure time of its centre pixel for all of its corners
         (a rigid box). Within one box the two differ by the readout time across the box's width (FRONT:
         44 ms / 1920 px, i.e. 2.3 ms per 100 px, ~2 cm at 10 m/s ego speed), far below label accuracy.
         Only ``lidar_depth_camz_v2`` tars (format ``waymo_v2_lidar_camera_z_v2``) are accepted.

Tracks: every labelled object present at least once in the camera; prompt by the shared rule
``wt3d_prompt_v2``; tracks without an eligible frame keep ``prompt = None`` (training only).

Run:
  PYTHONPATH=<repo> python \\
      scripts/data_prep/wt3d/convert_waymo.py --split val|train --root <WT3D root> --workers 32
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import io
import json
import subprocess
import tarfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wilddet3d.wt3d import boxes as B
from wilddet3d.wt3d import schema as S
from wilddet3d.wt3d.protocol import apply_prompt_rule
from wilddet3d.paths import ws

CONVERTER = "scripts/data_prep/wt3d/convert_waymo.py"
DATASET = "waymo"
RAW_REL = Path("raw") / DATASET
DATA = Path(os.environ.get("WT3D_RAW_ROOT") or ws("data/raw"))   # raw downloads and slim stores
SLIM_ROOT = DATA / "waymo_v2_video" / "slim"                    # <split_raw>/<component>/<segment>.parquet
DEPTH_ROOT = DATA / "waymo_v2_video" / "lidar_depth_camz_v2"    # <split_raw>/<segment>.tar
SPLIT_RAW = {"val": "validation", "train": "training"}
CAMERAS = {1: "FRONT", 2: "FRONT_LEFT", 3: "FRONT_RIGHT"}
NATIVE_FPS = 10.0  # Waymo frame rate; stored frames are every second frame (5 Hz)
LICENSE = ("Waymo Open Dataset License Agreement for Non-Commercial Use (https://waymo.com/open/terms): "
           "non-commercial research only, no redistribution; downloaded by the user's registered account")
CATEGORY = {1: "vehicle", 2: "pedestrian", 3: "sign", 4: "cyclist"}  # label.proto Label.Type (0 = unknown)
NON_RIGID = {"pedestrian", "cyclist"}
BOX_RULE = {
    "capture": ("lidar_box (frame vehicle coordinates of vehicle_pose) -> camera pose at t_cap, the rolling-shutter "
                "exposure time of the box centre in this camera (ego motion from the image pose + velocities; the "
                "object is not moved); center_cam = A T_cam_world(t_cap) T_world_frame c; R_cam = A R_cam_world(t_cap) "
                "R_world_frame Rz(heading) [[1,0,0],[0,0,1],[0,-1,0]]; dimensions = [width, height, length]"),
    "synced": "as 'capture' plus the object moved by its labelled velocity, c + v (t_cap - t_frame) (camera_synced_box)",
    "image": "camera pose at the image-centre exposure time, object not moved",
    "none": "no motion compensation (vehicle_from_camera extrinsic applied in the frame vehicle coordinates)",
}
POINT_MARGIN_M = 0.0  # visible returns must lie inside the box itself (a 0.2 m margin admitted ground / pole returns)
ZERO_PTS_OCCLUDED_MAX_DIST_M = 50.0
IN_IMAGE_MIN_SIDE = 1.0
# An associated camera label is used (tight box + presence evidence) only if >= half of it lies inside the
# projected 3D box enlarged by 10 % per side (the validator's consistency test); ~0.5 % of the official
# associations, all pedestrians in crowds, put the label on another person hundreds of pixels away.
ASSOC_MARGIN, ASSOC_MIN_INSIDE = 0.1, 0.5
JPEG_QUALITY = 92
DEPTH_SCALE = 256.0
# v2 drops official projections that Waymo's camera model cannot reproduce (> 30 px); v1 had 1-2 bogus near
# pixels in ~12 % of images, which would also create false "visible LiDAR return" presence evidence.
DEPTH_FORMAT = "waymo_v2_lidar_camera_z_v2"
# Rolling shutter readout directions (dataset.proto CameraCalibration.RollingShutterReadOutDirection).
TOP_TO_BOTTOM, LEFT_TO_RIGHT, BOTTOM_TO_TOP, RIGHT_TO_LEFT, GLOBAL_SHUTTER = 1, 2, 3, 4, 5
# OpenCV camera (x right, y down, z forward) from Waymo camera (x forward, y left, z up).
A_CV_FROM_WAYMO = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
# Columns: WildDet3D local axes (x = L, y = H down, z = W) in Waymo box axes (x = length/heading, y = width
# (left), z = height (up)).
P_WAYMO_FROM_WD = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])

TS = "key.frame_timestamp_micros"
CAM = "key.camera_name"
CI = "[CameraImageComponent]"
CC = "[CameraCalibrationComponent]"
LB = "[LiDARBoxComponent]"
CB = "[CameraBoxComponent]"
PB = "[ProjectedLiDARBoxComponent]"
VP = "[VehiclePoseComponent]"


# ----------------------------------------------------------------------------- camera geometry
def distort_normalized(x, y, intr):
    """OpenCV / Waymo Brown-Conrady distortion of normalized coordinates (camera_model.cc)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    r2 = x * x + y * y
    radial = 1 + intr["k1"] * r2 + intr["k2"] * r2 * r2 + intr["k3"] * r2 * r2 * r2
    xd = x * radial + 2 * intr["p1"] * x * y + intr["p2"] * (r2 + 2 * x * x)
    yd = y * radial + intr["p1"] * (r2 + 2 * y * y) + 2 * intr["p2"] * x * y
    return xd, yd


def undistort_normalized(xd, yd, intr, iterations=100, tol=1e-14):
    """Inverse of ``distort_normalized`` by the fixed-point iteration of Waymo's IterateUndistortion."""
    xd, yd = np.asarray(xd, np.float64), np.asarray(yd, np.float64)
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1 + intr["k1"] * r2 + intr["k2"] * r2 * r2 + intr["k3"] * r2 * r2 * r2
        tx = 2 * intr["p1"] * x * y + intr["p2"] * (r2 + 2 * x * x)
        ty = intr["p1"] * (r2 + 2 * y * y) + 2 * intr["p2"] * x * y
        nx, ny = (xd - tx) / radial, (yd - ty) / radial
        done = np.max(np.abs(nx - x), initial=0) < tol and np.max(np.abs(ny - y), initial=0) < tol
        x, y = nx, ny
        if done:
            break
    return x, y


def K_of(intr) -> np.ndarray:
    return np.array([[intr["f_u"], 0., intr["c_u"]], [0., intr["f_v"], intr["c_v"]], [0., 0., 1.]])


def undistort_pixels(u, v, intr):
    """Raw (distorted) continuous pixels -> pinhole pixels of the undistorted image (same K)."""
    x, y = undistort_normalized((np.asarray(u, np.float64) - intr["c_u"]) / intr["f_u"],
                                (np.asarray(v, np.float64) - intr["c_v"]) / intr["f_v"], intr)
    return intr["f_u"] * x + intr["c_u"], intr["f_v"] * y + intr["c_v"]


def distort_pixels(u, v, intr):
    """Pinhole (undistorted) continuous pixels -> raw distorted continuous pixels."""
    xd, yd = distort_normalized((np.asarray(u, np.float64) - intr["c_u"]) / intr["f_u"],
                                (np.asarray(v, np.float64) - intr["c_v"]) / intr["f_v"], intr)
    return intr["f_u"] * xd + intr["c_u"], intr["f_v"] * yd + intr["c_v"]


def project_distorted(points_cv, intr):
    """OpenCV camera points [..., 3] (z > 0) -> raw distorted pixels (u, v) (Waymo camera model)."""
    p = np.asarray(points_cv, np.float64)
    xd, yd = distort_normalized(p[..., 0] / p[..., 2], p[..., 1] / p[..., 2], intr)
    return intr["f_u"] * xd + intr["c_u"], intr["f_v"] * yd + intr["c_v"]


def check_undistortion(intr, width, height, tol_px=1e-3):
    """Raise unless raw <-> undistorted round trips on the image border (where the distortion is largest) and the
    distortion is monotonic there: Brown-Conrady folds back beyond some radius, which must lie outside the image."""
    t = np.linspace(0., 1., 257)
    u = np.concatenate([t * width, np.full_like(t, width), t * width, np.zeros_like(t)])
    v = np.concatenate([np.zeros_like(t), t * height, np.full_like(t, height), t * height])
    uu, vv = undistort_pixels(u, v, intr)
    u2, v2 = distort_pixels(uu, vv, intr)
    err = float(np.hypot(u2 - u, v2 - v).max()) if np.isfinite(uu).all() and np.isfinite(vv).all() else np.inf
    x, y = (uu - intr["c_u"]) / intr["f_u"], (vv - intr["c_v"]) / intr["f_v"]
    r2 = x * x + y * y
    # d(r_d)/dr > 0  <=>  1 + 3 k1 r^2 + 5 k2 r^4 + 7 k3 r^6 > 0
    slope = 1 + 3 * intr["k1"] * r2 + 5 * intr["k2"] * r2 ** 2 + 7 * intr["k3"] * r2 ** 3
    if not err < tol_px or not np.all(slope > 0.2):
        raise ValueError(f"undistortion is not invertible on this image (round trip {err:.3g} px, "
                         f"min radial slope {float(np.min(slope)):.3g})")
    return err


def undistort_maps(intr, width, height):
    """cv2.remap maps for the undistorted image: destination pixel centre (x + .5, y + .5) samples the raw
    image at its distorted position; cv2 puts pixel centres on integers, hence the -0.5."""
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    ud, vd = distort_pixels(xs, ys, intr)
    return (ud - 0.5).astype(np.float32), (vd - 0.5).astype(np.float32)


def undistort_image(image, maps):
    import cv2
    return cv2.remap(image, maps[0], maps[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def undistort_box(box, intr, width, height, samples=16):
    """Axis-aligned raw-pixel box [x1, y1, x2, y2] -> bounding box of its undistorted outline (clipped)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    t = np.linspace(0., 1., samples)
    us = np.concatenate([x1 + (x2 - x1) * t, np.full(samples, x2), x2 - (x2 - x1) * t, np.full(samples, x1)])
    vs = np.concatenate([np.full(samples, y1), y1 + (y2 - y1) * t, np.full(samples, y2), y2 - (y2 - y1) * t])
    u, v = undistort_pixels(us, vs, intr)
    out = np.array([max(u.min(), 0.), max(v.min(), 0.), min(u.max(), width), min(v.max(), height)])
    if out[2] <= out[0] or out[3] <= out[1]:
        return B.MISSING_BOX.copy()
    return out.astype(np.float32)


# ----------------------------------------------------------------------------- time and poses
def pixel_time(u, v, cam_image, calib):
    """Mid-exposure time (s) of raw pixel (u, v): Waymo camera_model.cc GetPixelTimestamp (continuous)."""
    readout = cam_image["readout_done"] - cam_image["trigger"] - cam_image["shutter"]
    base = cam_image["trigger"] + 0.5 * cam_image["shutter"]
    W, H, d = calib["width"], calib["height"], calib["direction"]
    u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
    if d == TOP_TO_BOTTOM:
        frac = v / H
    elif d == BOTTOM_TO_TOP:
        frac = (H - v) / H
    elif d == LEFT_TO_RIGHT:
        frac = u / W
    elif d == RIGHT_TO_LEFT:
        frac = (W - u) / W
    else:  # global shutter / unknown: the whole image at the base time
        frac = np.zeros_like(u)
    return base + np.clip(frac, 0., 1.) * readout


def image_centre_time(cam_image, calib):
    return float(pixel_time(calib["width"] / 2, calib["height"] / 2, cam_image, calib))


def skew(w):
    return np.array([[0., -w[2], w[1]], [w[2], 0., -w[0]], [-w[1], w[0], 0.]])


def rotvec_to_matrix(rv):
    rv = np.asarray(rv, np.float64)
    theta = np.linalg.norm(rv)
    if theta < 1e-15:
        return np.eye(3) + skew(rv)
    K = skew(rv / theta)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def vehicle_pose_at(cam_image, t):
    """world_from_vehicle at time t (s), extrapolated from the image's pose at pose_timestamp with constant
    velocity: linear velocity in the world frame, angular velocity in the vehicle frame (camera_model.cc
    PrepareProjection; same model as waymo_lidar_depth.vehicle_pose_at)."""
    dt = float(t) - cam_image["pose_time"]
    T = np.eye(4)
    T[:3, :3] = cam_image["pose"][:3, :3] @ rotvec_to_matrix(dt * cam_image["v_ang"])
    T[:3, 3] = cam_image["pose"][:3, 3] + dt * cam_image["v_lin"]
    return T


def inv_se3(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def cv_from_world(cam_image, calib, t):
    """4x4 OpenCV camera <- world at time t."""
    world_from_cam = vehicle_pose_at(cam_image, t) @ calib["extrinsic"]
    T = inv_se3(world_from_cam)
    out = np.eye(4)
    out[:3, :3] = A_CV_FROM_WAYMO @ T[:3, :3]
    out[:3, 3] = A_CV_FROM_WAYMO @ T[:3, 3]
    return out


def rot_z(heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def capture_time(center_frame, speed_frame, t_frame, world_from_frame, cam_image, calib,
                 iterations=6, tol=1e-6):
    """Time (s) at which the camera exposes the (moving) box centre: fixed point of
    t = pixel_time(project(c + v (t - t_frame), camera(t))) with c and v both in the frame vehicle coordinates;
    the image-centre time when the centre is behind the camera. Returns (t, converged)."""
    t = image_centre_time(cam_image, calib)
    c = np.asarray(center_frame, np.float64)
    v = np.asarray(speed_frame, np.float64)
    for _ in range(iterations):
        p_world = world_from_frame[:3, :3] @ (c + v * (t - t_frame)) + world_from_frame[:3, 3]
        T = cv_from_world(cam_image, calib, t)
        p = T[:3, :3] @ p_world + T[:3, 3]
        if p[2] <= B.NEAR_PLANE:
            return image_centre_time(cam_image, calib), False
        u, w = project_distorted(p, calib["intr"])
        t_new = float(pixel_time(u, w, cam_image, calib))
        if abs(t_new - t) < tol:
            return t_new, True
        t = t_new
    return t, True


def box_to_camera(center_frame, size_lwh, heading, speed_world, t_frame, world_from_frame, cam_image, calib,
                  *, mode="capture"):
    """One Waymo lidar_box -> (center_cam, dimensions [W,H,L], R_cam, t_used, converged).

    mode
      'capture' (default): camera pose at the rolling-shutter time at which the camera exposes the box centre
                 (ego motion only; the object is not moved). Best agreement with LiDAR, human camera labels and
                 the official projected_lidar_box (RAW_FORMAT_NOTES.md section 6).
      'synced':  same, but the box centre is moved by its labelled velocity, c + v (t_cap - t_frame), as
                 Waymo's camera_synced_box recipe (label.proto). ``speed_world`` (lidar_box.speed) is in the WORLD
                 frame (finite differences of world box centres: 0.7 % median error read as world, 177 % read as
                 frame-vehicle) and is rotated into the frame vehicle coordinates: v = R_world_frame^T speed.
                 Not better than 'capture' on this data (RAW_FORMAT_NOTES.md section 6).
      'image':   camera pose at the image-centre exposure time, object not moved.
      'none':    no motion compensation (camera extrinsic applied in the frame vehicle coordinates), as
                 WildDet3D's Waymo converter.
    """
    c = np.asarray(center_frame, np.float64)
    v = (world_from_frame[:3, :3].T @ np.asarray(speed_world, np.float64)) if mode == "synced" else np.zeros(3)
    converged = True
    if mode == "none":
        T = inv_se3(calib["extrinsic"])
        T_cv_frame = np.eye(4)
        T_cv_frame[:3, :3], T_cv_frame[:3, 3] = A_CV_FROM_WAYMO @ T[:3, :3], A_CV_FROM_WAYMO @ T[:3, 3]
        t = np.nan
    elif mode in ("capture", "synced", "image"):
        if mode == "image":
            t = image_centre_time(cam_image, calib)
        else:
            t, converged = capture_time(c, v, t_frame, world_from_frame, cam_image, calib)
        T_cv_frame = cv_from_world(cam_image, calib, t) @ world_from_frame
    else:
        raise ValueError(f"unknown box mode {mode!r}")
    pos = c + v * (t - t_frame if mode == "synced" else 0.)
    center = T_cv_frame[:3, :3] @ pos + T_cv_frame[:3, 3]
    R = T_cv_frame[:3, :3] @ rot_z(heading) @ P_WAYMO_FROM_WD
    length, width, height = (float(x) for x in size_lwh)
    return center, np.array([width, height, length]), R, t, converged


# ----------------------------------------------------------------------------- raw readers
def _pq():
    import pyarrow.parquet as pq
    return pq


def segment_path(raw_root, split, component, segment):
    return Path(raw_root) / split / component / f"{segment}.parquet"


def read_calibration(raw_root, split, segment):
    t = _pq().read_table(segment_path(raw_root, split, "camera_calibration", segment)).to_pylist()
    out = {}
    for r in t:
        cam = int(r[CAM])
        if cam not in CAMERAS:
            continue
        out[cam] = dict(
            intr={k: float(r[f"{CC}.intrinsic.{k}"]) for k in ("f_u", "f_v", "c_u", "c_v", "k1", "k2", "p1", "p2", "k3")},
            extrinsic=np.asarray(r[f"{CC}.extrinsic.transform"], np.float64).reshape(4, 4),
            width=int(r[f"{CC}.width"]), height=int(r[f"{CC}.height"]), direction=int(r[f"{CC}.rolling_shutter_direction"]))
    return out


def read_camera_images(raw_root, split, segment, *, with_jpeg=False, cameras=tuple(CAMERAS)):
    """{(ts, cam): dict(pose, v_lin, v_ang, pose_time, trigger, readout_done, shutter[, jpeg])}."""
    cols = [TS, CAM, f"{CI}.pose.transform", f"{CI}.pose_timestamp", f"{CI}.rolling_shutter_params.shutter",
            f"{CI}.rolling_shutter_params.camera_trigger_time", f"{CI}.rolling_shutter_params.camera_readout_done_time"]
    cols += [f"{CI}.velocity.{k}_velocity.{a}" for k in ("linear", "angular") for a in "xyz"]
    if with_jpeg:
        cols.append(f"{CI}.image")
    out = {}
    for r in _pq().read_table(segment_path(raw_root, split, "camera_image", segment), columns=cols).to_pylist():
        cam = int(r[CAM])
        if cam not in cameras:
            continue
        d = dict(pose=np.asarray(r[f"{CI}.pose.transform"], np.float64).reshape(4, 4),
                 v_lin=np.array([r[f"{CI}.velocity.linear_velocity.{a}"] for a in "xyz"], np.float64),
                 v_ang=np.array([r[f"{CI}.velocity.angular_velocity.{a}"] for a in "xyz"], np.float64),
                 pose_time=float(r[f"{CI}.pose_timestamp"]), shutter=float(r[f"{CI}.rolling_shutter_params.shutter"]),
                 trigger=float(r[f"{CI}.rolling_shutter_params.camera_trigger_time"]),
                 readout_done=float(r[f"{CI}.rolling_shutter_params.camera_readout_done_time"]))
        if with_jpeg:
            d["jpeg"] = r[f"{CI}.image"]
        out[(int(r[TS]), cam)] = d
    return out


def read_vehicle_poses(raw_root, split, segment):
    t = _pq().read_table(segment_path(raw_root, split, "vehicle_pose", segment)).to_pylist()
    return {int(r[TS]): np.asarray(r[f"{VP}.world_from_vehicle.transform"], np.float64).reshape(4, 4) for r in t}


def read_lidar_boxes(raw_root, split, segment):
    """pandas DataFrame with ts, oid, center[3], size_lwh[3], heading, speed[3], type, npts, det/track difficulty."""
    import pandas as pd
    df = _pq().read_table(segment_path(raw_root, split, "lidar_box", segment)).to_pandas()
    out = pd.DataFrame(dict(ts=df[TS].astype(np.int64), oid=df["key.laser_object_id"].astype(str),
                            type=df[f"{LB}.type"].astype(int), npts=df[f"{LB}.num_lidar_points_in_box"].astype(np.int64),
                            heading=df[f"{LB}.box.heading"].astype(np.float64)))
    for name, prefix in (("c", "box.center"), ("s", "box.size"), ("v", "speed")):
        for a in "xyz":
            col = f"{LB}.{prefix}.{a}"
            out[f"{name}{a}"] = df[col].astype(np.float64).fillna(0.0) if name == "v" else df[col].astype(np.float64)
    out["speed_missing"] = df[f"{LB}.speed.x"].isna().to_numpy()
    for k in ("detection", "tracking"):
        out[f"diff_{k}"] = df[f"{LB}.difficulty_level.{k}"].fillna(0).astype(int)
    return out


def read_camera_boxes(raw_root, split, segment):
    """camera_box rows joined with camera_to_lidar_box_association -> DataFrame (ts, cam, cid, box xyxy raw, type, oid)."""
    pq = _pq()
    cb = pq.read_table(segment_path(raw_root, split, "camera_box", segment)).to_pandas()
    asc = pq.read_table(segment_path(raw_root, split, "camera_to_lidar_box_association", segment)).to_pandas()
    cx, cy = cb[f"{CB}.box.center.x"].to_numpy(), cb[f"{CB}.box.center.y"].to_numpy()
    sx, sy = cb[f"{CB}.box.size.x"].to_numpy(), cb[f"{CB}.box.size.y"].to_numpy()
    import pandas as pd
    out = pd.DataFrame(dict(ts=cb[TS].astype(np.int64), cam=cb[CAM].astype(int), cid=cb["key.camera_object_id"].astype(str),
                            x1=cx - sx / 2, y1=cy - sy / 2, x2=cx + sx / 2, y2=cy + sy / 2, type=cb[f"{CB}.type"].astype(int)))
    a = pd.DataFrame(dict(ts=asc[TS].astype(np.int64), cam=asc[CAM].astype(int), cid=asc["key.camera_object_id"].astype(str),
                          oid=asc["key.laser_object_id"].astype(str)))
    return out.merge(a, on=["ts", "cam", "cid"], how="left")


def read_projected_boxes(raw_root, split, segment):
    import pandas as pd
    pb = _pq().read_table(segment_path(raw_root, split, "projected_lidar_box", segment)).to_pandas()
    cx, cy = pb[f"{PB}.box.center.x"].to_numpy(), pb[f"{PB}.box.center.y"].to_numpy()
    sx, sy = pb[f"{PB}.box.size.x"].to_numpy(), pb[f"{PB}.box.size.y"].to_numpy()
    return pd.DataFrame(dict(ts=pb[TS].astype(np.int64), cam=pb[CAM].astype(int), oid=pb["key.laser_object_id"].astype(str),
                             x1=cx - sx / 2, y1=cy - sy / 2, x2=cx + sx / 2, y2=cy + sy / 2))


def read_depth_tar(path):
    """-> (meta, {(camera, ts): uint16 [H, W]}) (same as waymo_lidar_depth.read_depth_tar)."""
    import cv2
    frames, meta = {}, None
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            data = tf.extractfile(m).read()
            if m.name == "meta.json":
                meta = json.loads(data)
                continue
            cam, ts = m.name[:-4].split("/")
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if img is None or img.dtype != np.uint16:
                raise ValueError(f"{path}:{m.name} is not a uint16 PNG")
            frames[(int(cam), int(ts))] = img
    return meta, frames


def raw_depth_points(depth_u16):
    """Non-zero raw depth pixels -> (u, v) continuous pixel centres and camera-Z (m)."""
    ys, xs = np.nonzero(depth_u16)
    return xs + 0.5, ys + 0.5, depth_u16[ys, xs].astype(np.float64) / DEPTH_SCALE


def undistorted_depth(depth_u16, intr, width, height):
    """Raw-pixel camera-Z image -> FP32 [H, W] camera-Z on the undistorted pinhole pixels (NaN = none)."""
    u, v, z = raw_depth_points(depth_u16)
    uu, vv = undistort_pixels(u, v, intr)
    cols, rows = np.floor(uu).astype(np.int64), np.floor(vv).astype(np.int64)
    ok = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height) & (z > 0)
    buf = np.full(height * width, np.inf)
    np.minimum.at(buf, rows[ok] * width + cols[ok], z[ok])
    buf[~np.isfinite(buf)] = np.nan
    return buf.reshape(height, width).astype(np.float32)


def backproject(depth, K):
    """FP32 depth [H, W] (NaN = none) -> [M, 3] OpenCV camera points at pixel centres."""
    rows, cols = np.nonzero(np.isfinite(depth))
    z = depth[rows, cols].astype(np.float64)
    x = (cols + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (rows + 0.5 - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1)


def points_in_box(points, center, dims, R, margin=0.0):
    """Number of points inside the box (WildDet3D convention) enlarged by ``margin`` metres per side."""
    if not len(points):
        return 0
    local = (points - center) @ R  # R^T (p - c)
    half = np.array([dims[2], dims[1], dims[0]]) / 2 + margin  # local x = L, y = H, z = W
    return int(np.all(np.abs(local) <= half, axis=1).sum())


def fraction_inside(inner, outer, margin=0.0):
    """Fraction of the area of box ``inner`` inside box ``outer`` enlarged by ``margin`` of its size per side."""
    inner, outer = np.asarray(inner, np.float64), np.asarray(outer, np.float64)
    pw, ph = (outer[2] - outer[0]) * margin, (outer[3] - outer[1]) * margin
    ix = max(0., min(inner[2], outer[2] + pw) - max(inner[0], outer[0] - pw))
    iy = max(0., min(inner[3], outer[3] + ph) - max(inner[1], outer[1] - ph))
    return ix * iy / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


# ----------------------------------------------------------------------------- presence
def presence_state(in_image, associated, visible_returns, num_lidar_points, dist,
                   max_occluded_dist=ZERO_PTS_OCCLUDED_MAX_DIST_M):
    """Presence of labelled boxes in one camera image (1 / 0 / -1), vectorised over boxes.

    in_image: the 3D box projects into the image (bbox2D_trunc side >= IN_IMAGE_MIN_SIDE);
    associated: an official camera label of this camera is associated with the box;
    visible_returns: LiDAR returns of this camera's depth image inside the box (no margin);
    num_lidar_points: num_lidar_points_in_box of the label; dist: |center_cam| in metres.
    Returns only count when the label itself has LiDAR points: num_lidar_points_in_box == 0 stays absent
    (<= 50 m) or unknown unless an associated camera label says present.
    """
    in_image = np.asarray(in_image, bool)
    associated = np.asarray(associated, bool)
    state = np.full(in_image.shape, S.UNKNOWN, np.int8)
    state[~in_image] = S.ABSENT
    occluded = in_image & ~associated & (np.asarray(num_lidar_points) == 0) & (np.asarray(dist) <= max_occluded_dist)
    state[occluded] = S.ABSENT
    has_points = np.asarray(num_lidar_points) > 0
    state[in_image & (associated | (has_points & (np.asarray(visible_returns) >= 1)))] = S.PRESENT
    return state


# ----------------------------------------------------------------------------- conversion
def video_id_for(segment: str, cam: int) -> str:
    return f"waymo_{segment}_{CAMERAS[cam]}"


def _receipt_hashes(wt3d_root: Path, split_raw: str, segment: str) -> dict:
    path = Path(wt3d_root) / RAW_REL / "_receipts" / f"{split_raw}_{segment}.json"
    if not path.is_file():
        return {}
    return {f["path"]: f["sha256"] for f in json.loads(path.read_text())["files"]}


def _encode_jpeg(image_bgr) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def convert_segment(segment, wt3d_root, out_dir, *, split="val", split_raw="validation", cameras=tuple(CAMERAS),
                    with_depth=True, write_frames=True, box_mode="capture", raw_root=None, depth_root=None,
                    receipts=None):
    """Convert one segment into one video per camera. Returns [(index row or None, note)].

    ``wt3d_root`` = the WT3D root the outputs (frames, depth caches) are written under and relative to;
    ``raw_root`` / ``depth_root`` default to ``wt3d_root/raw/waymo`` and ``<raw_root>/lidar_depth_camz_v2``.
    """
    import cv2

    wt3d_root, out_dir = Path(wt3d_root), Path(out_dir)
    raw_root = Path(raw_root) if raw_root is not None else wt3d_root / RAW_REL
    depth_root = Path(depth_root) if depth_root is not None else raw_root / "lidar_depth_camz_v2"
    t_start = time.time()
    calib = read_calibration(raw_root, split_raw, segment)
    images = read_camera_images(raw_root, split_raw, segment, with_jpeg=write_frames, cameras=cameras)
    poses = read_vehicle_poses(raw_root, split_raw, segment)
    lb = read_lidar_boxes(raw_root, split_raw, segment)
    cb = read_camera_boxes(raw_root, split_raw, segment)
    depth_tar = depth_root / split_raw / f"{segment}.tar"
    depth_meta, depth_raw = read_depth_tar(depth_tar)  # also needed for presence (visible LiDAR returns)
    if (depth_meta or {}).get("format") != DEPTH_FORMAT:
        raise ValueError(f"{depth_tar}: depth format {(depth_meta or {}).get('format')!r}, expected {DEPTH_FORMAT!r}")
    all_ts = np.array(sorted(poses), np.int64)  # the segment's 10 Hz frames
    position = {int(t): i for i, t in enumerate(all_ts)}
    t0 = all_ts[0] / 1e6
    origin = poses[int(all_ts[0])][:3, 3].copy()
    boxes_at = {int(t): g for t, g in lb[lb["type"] > 0].groupby("ts")}
    unknown_type = int((lb["type"] == 0).sum())
    assoc = {(int(r.ts), int(r.cam), r.oid): r for r in cb.itertuples() if isinstance(r.oid, str)}
    hashes = _receipt_hashes(receipts if receipts is not None else wt3d_root, split_raw, segment)
    results = []
    for cam in cameras:
        vid = video_id_for(segment, cam)
        cal = calib[cam]
        intr, W, H = cal["intr"], cal["width"], cal["height"]
        K = K_of(intr)
        check_undistortion(intr, W, H)
        stamps = sorted(ts for ts, c in images if c == cam)
        missing_pose = [ts for ts in stamps if ts not in position]
        if missing_pose:
            raise ValueError(f"{vid}: {len(missing_pose)} images without a vehicle_pose frame")
        F = len(stamps)
        # Track columns: every labelled object of the stored frames, ordered by (first stored frame, id).
        first = {}
        for ts in stamps:
            g = boxes_at.get(ts)
            if g is None:
                continue
            for oid in g["oid"]:
                first.setdefault(oid, ts)
        oids = sorted(first, key=lambda o: (first[o], o))
        col = {o: j for j, o in enumerate(oids)}
        N = len(oids)
        if not N:
            results.append((None, dict(video_id=vid, skipped="no labelled object in the stored frames")))
            continue
        arrays = S.empty_track_arrays(F, N)
        returns = np.full((F, N), -1, np.int64)
        typ = {}
        dt_cap, not_converged, n_assoc, rejected_assoc = [], 0, 0, 0
        world_from_camera = np.zeros((F, 4, 4))
        timestamps = np.zeros(F)
        maps = undistort_maps(intr, W, H) if write_frames else None
        frame_dir = out_dir / "frames" / vid
        frame_paths, depth_maps, depth_pix = [], [], []
        for row, ts in enumerate(stamps):
            cimg = images[(ts, cam)]
            t_mid = image_centre_time(cimg, cal)
            timestamps[row] = t_mid - t0
            T_cw = inv_se3(cv_from_world(cimg, cal, t_mid))
            T_cw[:3, 3] -= origin
            world_from_camera[row] = T_cw
            fpath = frame_dir / f"{position[ts]:04d}_{ts}.jpg"
            frame_paths.append(str(fpath.relative_to(wt3d_root)))
            if write_frames:
                raw_img = cv2.imdecode(np.frombuffer(cimg["jpeg"], np.uint8), cv2.IMREAD_COLOR)
                if raw_img is None or raw_img.shape[:2] != (H, W):
                    raise ValueError(f"{vid}: bad JPEG at {ts}")
                fpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = fpath.with_name(fpath.name + ".tmp")
                tmp.write_bytes(_encode_jpeg(undistort_image(raw_img, maps)))
                os.replace(tmp, fpath)
            dz = depth_raw.get((cam, ts))
            if dz is None or dz.shape != (H, W):
                raise ValueError(f"{vid}: depth tar has no {W}x{H} image for {ts}")
            dmap = undistorted_depth(dz, intr, W, H)
            depth_maps.append(dmap)
            depth_pix.append(float(np.isfinite(dmap).mean()))
            pts = backproject(dmap, K)
            g = boxes_at.get(ts)
            if g is None:
                continue
            Twf = poses[ts]
            cols = np.array([col[o] for o in g["oid"]], np.int64)
            centers, dims, Rs = np.zeros((len(g), 3)), np.zeros((len(g), 3)), np.zeros((len(g), 3, 3))
            for k, r in enumerate(g.itertuples()):
                c = np.array([r.cx, r.cy, r.cz])
                v = np.array([r.vx, r.vy, r.vz])
                centers[k], dims[k], Rs[k], t_used, ok = box_to_camera(c, [r.sx, r.sy, r.sz], r.heading, v, ts / 1e6,
                                                                       Twf, cimg, cal, mode=box_mode)
                not_converged += not ok
                if np.isfinite(t_used):
                    dt_cap.append(t_used - ts / 1e6)
                typ.setdefault(r.oid, collections.Counter())[int(r.type)] += 1
            proj, trunc, truncation = B.box2d_from_3d(centers, dims, Rs, K, W, H)
            side = np.minimum(trunc[:, 2] - trunc[:, 0], trunc[:, 3] - trunc[:, 1])
            in_image = B.box_present(trunc) & (side >= IN_IMAGE_MIN_SIDE)
            vis = np.array([points_in_box(pts, centers[k], dims[k], Rs[k], POINT_MARGIN_M) if in_image[k] else 0
                            for k in range(len(g))])
            tight = np.full((len(g), 4), -1, np.float32)
            associated = np.zeros(len(g), bool)
            for k, oid in enumerate(g["oid"]):
                a = assoc.get((ts, cam, oid))
                if a is None:
                    continue
                box = undistort_box([a.x1, a.y1, a.x2, a.y2], intr, W, H)
                if not B.box_present(box):
                    continue
                n_assoc += 1
                if not B.box_present(proj[k]) or fraction_inside(box, proj[k], ASSOC_MARGIN) < ASSOC_MIN_INSIDE:
                    rejected_assoc += 1  # official association inconsistent with the 3D label (crowds)
                    continue
                tight[k] = box
                associated[k] = True
            npts = g["npts"].to_numpy(np.int64)
            pres = presence_state(in_image, associated, vis, npts, np.linalg.norm(centers, axis=1))
            tight[pres != S.PRESENT] = -1  # an associated label outside the projected view is not used
            arrays["presence"][row, cols] = pres
            arrays["center_cam"][row, cols] = centers
            arrays["dimensions"][row, cols] = dims
            arrays["R_cam"][row, cols] = Rs
            arrays["valid3D"][row, cols] = True
            arrays["valid3D_components"][row, cols] = True
            arrays["box3d_source"][row, cols] = S.SOURCE["manual"]
            arrays["bbox2D_proj"][row, cols] = proj
            arrays["bbox2D_trunc"][row, cols] = trunc
            arrays["bbox2D_tight"][row, cols] = tight
            arrays["truncation"][row, cols] = truncation
            arrays["behind_camera"][row, cols] = (B.corners(centers, dims, Rs)[..., 2] < 0).any(-1)
            arrays["lidar_pts"][row, cols] = npts.astype(np.int32)
            returns[row, cols] = vis
        frame_index = np.array([position[ts] for ts in stamps], np.int64)
        # Tracks present at least once; the shared prompt rule decides the rest.
        keep, tracks, dropped = [], [], collections.Counter()
        for j, oid in enumerate(oids):
            if not (arrays["presence"][:, j] == S.PRESENT).any():
                dropped["never_present_in_camera" if (arrays["presence"][:, j] == S.ABSENT).any()
                        or not B.box_present(arrays["bbox2D_trunc"][:, j]).any() else "in_view_without_visible_returns"] += 1
                continue
            t_code = typ[oid].most_common(1)[0][0]
            name = CATEGORY[t_code]
            keep.append(j)
            tracks.append(dict(track_id=j, category_name=name, rigid=name not in NON_RIGID, symmetry=None,
                               source_ids=dict(laser_object_id=oid, waymo_type=t_code),
                               prompt=dict(frame_index=0, source="bbox2D_trunc", bbox2D=[-1, -1, -1, -1])))
        note = dict(video_id=vid, segment=segment, camera=CAMERAS[cam], frames=F, candidate_tracks=N)
        if not keep:
            results.append((None, dict(note, skipped="no track present in this camera", dropped=dict(dropped))))
            continue
        all_presence = {str(k): int((arrays["presence"] == k).sum()) for k in (1, 0, -1)}
        returns_kept = returns[:, keep]
        arrays = {k: v[:, keep] for k, v in arrays.items()}
        arrays.update(frame_index=frame_index, timestamp_s=timestamps, K=K.astype(np.float32),
                      world_from_camera=world_from_camera.astype(np.float32), frame_path=np.array(frame_paths))
        modalities, depth_note = {}, None
        if with_depth:
            from wilddet3d.wt3d import depth as D
            rel = Path("wt3d_v1") / DATASET / split / "depth" / f"{vid}.npz"
            source = dict(
                sensor="Waymo 5 LiDARs, first returns (lidar_camera_projection pixels), camera-Z per raw pixel",
                raw_depth=str(depth_tar.resolve()),
                raw_depth_format=(depth_meta or {}).get("format"),
                registration=("waymo_lidar_depth.py: points moved into the camera at the rolling-shutter time of their "
                              "pixel; here each raw pixel centre (x + 0.5, y + 0.5) is undistorted (inverse Brown-Conrady, "
                              "same K) and its camera-Z kept; nearest z per undistorted pixel"),
                camera=CAMERAS[cam], units="camera_z_meters")
            info = D.write_depth_cache(wt3d_root / rel, vid, frame_index, depth_maps, (H, W), source=source)
            modalities["depth"] = dict(format=info["format"], path=str(rel), sha256=info["sha256"], sensor="lidar",
                                       sparse=True, mean_patch_coverage=info["mean_coverage"],
                                       frames_with_depth=info["frames_with_depth"])
            depth_note = dict(mean_patch_coverage=info["mean_coverage"], frames_with_depth=info["frames_with_depth"],
                              mean_pixel_coverage=float(np.mean(depth_pix)), bytes=info["bytes"])
        dt_cap = np.array(dt_cap) if dt_cap else np.zeros(1)
        meta = dict(
            schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=vid, dataset=DATASET, split=split,
            license=LICENSE, gt_quality="human",
            source=dict(kind="frames", width=int(W), height=int(H), native_fps=NATIVE_FPS, time_base="sensor",
                        num_native_frames=int(len(all_ts)), segment=segment, camera=CAMERAS[cam], camera_name=int(cam),
                        t0_us=int(all_ts[0]), stored_frames="every second 10 Hz frame (5 Hz), as kept by slim_waymo_v2_camera.py",
                        frame_index="index of the frame in the segment's sorted 10 Hz frame timestamps (vehicle_pose)",
                        timestamp=("mid-exposure time of the image centre line (camera_trigger_time + shutter/2 + "
                                   "readout/2) minus the first frame timestamp"),
                        frames=("undistorted from the raw JPEG (same K, bilinear remap, JPEG q%d); raw image = "
                                "camera_image parquet, key (frame_timestamp_micros, camera_name)" % JPEG_QUALITY)),
            camera=dict(model="pinhole", undistorted=True, intrinsics="static", pose="world_from_camera",
                        world="Waymo segment world frame translated by -world_origin (first frame vehicle position), z up",
                        world_origin=origin.tolist(), gravity_world=[0.0, 0.0, 1.0],
                        raw_distortion={k: intr[k] for k in ("k1", "k2", "p1", "p2", "k3")},
                        rolling_shutter_direction=int(cal["direction"]),
                        note=("K = raw f_u, f_v, c_u, c_v; frames undistorted to this pinhole; world_from_camera at the "
                              "image-centre exposure time; boxes are placed at their own capture time (see provenance)")),
            tracks=tracks, modalities=modalities,
            provenance=dict(
                converter=CONVERTER, git=_git_head(), raw_segment=segment, raw_split=split_raw, raw_sha256=hashes,
                raw_root=str(raw_root.resolve()),
                boxes=BOX_RULE[box_mode],
                box_mode=box_mode,
                capture_minus_frame_ms=dict(median=float(np.median(dt_cap) * 1e3), min=float(dt_cap.min() * 1e3),
                                            max=float(dt_cap.max() * 1e3)),
                capture_time_not_converged=int(not_converged),
                associated_camera_labels=int(n_assoc), associated_camera_labels_rejected=int(rejected_assoc),
                presence_rule=("1: labelled, projects into the image (>= 1 px) and (associated camera label or "
                               "(num_lidar_points_in_box > 0 and >= 1 LiDAR return of this camera's depth image inside the "
                               "box, no margin)); 0: labelled "
                               "and outside the image, or in the image with num_lidar_points_in_box == 0 within "
                               f"{ZERO_PTS_OCCLUDED_MAX_DIST_M:.0f} m and no camera label; -1 otherwise"),
                bbox2D_tight=("official camera_box associated via camera_to_lidar_box_association (pedestrians and cyclists only), "
                              "outline undistorted, bounding box clipped to the image"),
                lidar_pts="num_lidar_points_in_box (all LiDARs, whole box)",
                dropped_tracks=dict(dropped), unknown_type_labels_skipped=unknown_type))
        meta, arrays, unprompted = apply_prompt_rule(meta, arrays)  # shared rule wt3d_prompt_v2 (keeps all tracks)
        dropped["unprompted_" + "wt3d_prompt_v2"] += len(unprompted)
        info, report = S.write_video(out_dir / "videos" / f"{vid}.npz", meta, arrays, check_files=True, root=wt3d_root)
        pres = arrays["presence"]
        note.update(tracks=len(meta["tracks"]), dropped=dict(dropped), warnings=dict(report.warnings), stats=report.stats,
                    presence_all_tracks=all_presence, depth=depth_note,
                    present_with_1_2_returns=int(((pres == 1) & (returns_kept >= 1) & (returns_kept <= 2)).sum()),
                    present_by_label_only=int(((pres == 1) & (returns_kept == 0)).sum()),
                    tight_boxes=int(B.box_present(arrays["bbox2D_tight"]).sum()),
                    associations=int(n_assoc), associations_rejected=int(rejected_assoc),
                    prompt_sources=dict(collections.Counter((t["prompt"] or {}).get("source") for t in meta["tracks"])),
                    categories=dict(collections.Counter(t["category_name"] for t in meta["tracks"])),
                    capture_minus_frame_ms=meta["provenance"]["capture_minus_frame_ms"],
                    seconds=time.time() - t_start)
        results.append((dict(info, path=f"videos/{vid}.npz"), note))
    return results


_GIT = None


def _git_head():
    global _GIT
    if _GIT is None:
        try:
            repo = Path(__file__).resolve().parents[3]
            _GIT = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip() + " (+ uncommitted converter)"
        except Exception:
            _GIT = "unknown"
    return _GIT


def _work(args):
    segment, root, out_dir, split, with_depth, write_frames, raw_root, depth_root, receipts = args
    try:
        import cv2
        cv2.setNumThreads(1)
        return segment, convert_segment(segment, root, out_dir, split=split, split_raw=SPLIT_RAW[split],
                                        with_depth=with_depth, write_frames=write_frames, raw_root=raw_root,
                                        depth_root=depth_root, receipts=receipts), None
    except Exception as error:  # reported; the other segments continue
        return segment, [], f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=5)}"


# ----------------------------------------------------------------------------- visuals
def write_visuals(wt3d_root, split_dir, sheet_ids, gif_ids, tile_height=420):
    import cv2

    from wilddet3d.eval.track3d import visualize as V

    vis_dir = Path(split_dir) / "_visual"
    vis_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for vid in sheet_ids:
        video = S.read_video(Path(split_dir) / "videos" / f"{vid}.npz")
        F = video.num_frames
        present = (video.arrays["presence"] == S.PRESENT).sum(1)
        rows = sorted(set(np.linspace(0, F - 1, 5).round().astype(int).tolist()) | {int(np.argmax(present))})
        sheet = V.contact_sheet(video, rows, root=wt3d_root, tile_height=tile_height)
        path = vis_dir / f"{vid}.jpg"
        cv2.imwrite(str(path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(dict(file=path.name, rows=rows))
    for vid in gif_ids:
        video = S.read_video(Path(split_dir) / "videos" / f"{vid}.npz")
        rows = list(range(0, min(video.num_frames, 50)))  # first 10 s at 5 Hz
        path = vis_dir / f"{vid}.gif"
        V.write_gif(video, path, rows, root=wt3d_root, tile_height=300, fps=5)
        written.append(dict(file=path.name, rows=f"0..{rows[-1]}"))
    (vis_dir / "visuals.json").write_text(json.dumps(written, indent=1))
    return written


# ----------------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", "--bench", type=Path, default=S.data_root(),
                        help="WT3D root for the output (default: $WT3D_ROOT, else data/wt3d)")
    parser.add_argument("--split", default="val", choices=sorted(SPLIT_RAW))
    parser.add_argument("--raw-root", type=Path, default=SLIM_ROOT)
    parser.add_argument("--depth-root", type=Path, default=DEPTH_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--segments", nargs="*")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-frames", action="store_true", help="do not (re)write undistorted frames")
    parser.add_argument("--visual-only", action="store_true")
    args = parser.parse_args(argv)
    root = args.root or args.root
    split_dir = root / "wt3d_v1" / DATASET / args.split
    if args.split == "val":
        sel = json.loads((args.root / RAW_REL / "_receipts" / "selection.json").read_text())
        pool_segments = sel["segments"]
        selection = dict(rule=sel["rule"], N=sel["N"], K=sel["K"])
    else:
        from wilddet3d.wt3d import heldout as H
        available = sorted(p.stem for p in (args.raw_root / SPLIT_RAW[args.split] / "lidar_box").glob("*.parquet"))
        registry = H.load_registry(args.root / H.REGISTRY_NAME)
        kept, held = H.filter_rows([dict(segment=s) for s in available], DATASET,
                                   lambda r: H.source_id(DATASET, f"waymo_{r['segment']}"), registry)
        pool_segments = [r["segment"] for r in kept]
        selection = dict(rule="every training segment minus the held-out registry", N=len(available),
                         K=len(pool_segments), held_out=[r["segment"] for r in held])
    segments = args.segments or pool_segments[: args.limit]
    sheet_ids = [video_id_for(s, c) for s, c in zip(pool_segments[::max(1, len(pool_segments)//6)][:6], (1, 2, 3, 1, 1, 2))]
    gif_ids = [video_id_for(pool_segments[0], 1), video_id_for(pool_segments[len(pool_segments)*3//8], 3)]
    if args.visual_only:
        print(write_visuals(root, split_dir, sheet_ids, gif_ids))
        return 0
    (split_dir / "videos").mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows, notes, failures = [], [], []
    jobs = [(s, str(root), str(split_dir), args.split, not args.no_depth, not args.no_frames, str(args.raw_root),
             str(args.depth_root), str(args.root)) for s in segments]
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures)):
            segment, results, error = fut.result()
            if error:
                failures.append(dict(segment=segment, error=error))
                print("FAILED", segment, error, flush=True)
                continue
            for row, note in results:
                notes.append(note)
                if row:
                    rows.append(row)
            print(f"{k + 1}/{len(jobs)} {segment} tracks={[n.get('tracks') for _, n in results]} "
                  f"{time.time() - started:.0f}s", flush=True)
            free_gb = __import__("shutil").disk_usage(root).free / 1e9
            if free_gb < 700 and not args.no_frames:      # the guard protects the undistorted-frame writes
                for f in futures:
                    f.cancel()
                raise SystemExit(f"disk guard: {free_gb:.0f} GB free under {root} (< 700 GB)")
    rows.sort(key=lambda r: r["video_id"])
    S.write_index(split_dir, rows)
    ok = [n for n in notes if "stats" in n]
    cnt = lambda key: dict(sum((collections.Counter(n.get(key) or {}) for n in ok), collections.Counter()))  # noqa: E731
    per_cam = collections.defaultdict(collections.Counter)
    for n in ok:
        per_cam[n["camera"]].update(videos=1, tracks=n["tracks"], frames=n["frames"])
    depth = [n["depth"] for n in ok if n.get("depth")]
    dts = [n["capture_minus_frame_ms"]["median"] for n in ok]
    report = dict(
        dataset=DATASET, split=args.split, selection=selection, raw_root=str(args.raw_root), depth_root=str(args.depth_root),
        videos=len(rows), failures=failures, skipped=[n for n in notes if n.get("skipped")],
        tracks=sum(r["num_tracks"] for r in rows), frames=sum(r["num_frames"] for r in rows),
        object_frames_with_3d=sum(n["stats"].get("object_frames_with_3d", 0) for n in ok),
        presence_counts={k: sum(n["stats"]["presence_counts"].get(k, 0) for n in ok) for k in ("1", "0", "-1")},
        presence_counts_all_tracks={k: sum(n["presence_all_tracks"][k] for n in ok) for k in ("1", "0", "-1")},
        present_by_camera_label_only=sum(n["present_by_label_only"] for n in ok),
        present_with_1_2_returns=sum(n["present_with_1_2_returns"] for n in ok),
        tight_boxes=sum(n["tight_boxes"] for n in ok), prompt_sources=cnt("prompt_sources"),
        associated_camera_labels=sum(n["associations"] for n in ok),
        associated_camera_labels_rejected=sum(n["associations_rejected"] for n in ok),
        dropped_tracks=cnt("dropped"), categories=cnt("categories"),
        per_camera={c: dict(v) for c, v in sorted(per_cam.items())},
        capture_minus_frame_ms_median_by_camera={c: float(np.median([n["capture_minus_frame_ms"]["median"] for n in ok
                                                                     if n["camera"] == c])) for c in per_cam},
        capture_minus_frame_ms_range=[float(min(n["capture_minus_frame_ms"]["min"] for n in ok)),
                                      float(max(n["capture_minus_frame_ms"]["max"] for n in ok))] if dts else None,
        validator_warnings=cnt("warnings"),
        depth=dict(format="wildtrack_native_centerpad_depth_v2", videos=len(depth),
                   frames_with_depth=sum(d["frames_with_depth"] for d in depth),
                   mean_patch_coverage=float(np.mean([d["mean_patch_coverage"] for d in depth])) if depth else None,
                   mean_pixel_coverage=float(np.mean([d["mean_pixel_coverage"] for d in depth])) if depth else None,
                   bytes=sum(d["bytes"] for d in depth)),
        per_video={n["video_id"]: {k: n.get(k) for k in ("tracks", "candidate_tracks", "dropped", "warnings", "depth",
                                                          "capture_minus_frame_ms", "seconds")} for n in ok},
        converter=CONVERTER, git=_git_head(), seconds=time.time() - started)
    (split_dir / "conversion_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_video", "failures", "skipped")}, indent=1))
    print(f"failures: {len(failures)}; skipped: {len(report['skipped'])}")
    if not args.limit and not args.segments:
        print(write_visuals(root, split_dir, sheet_ids, gif_ids))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
