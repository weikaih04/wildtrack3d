#!/usr/bin/env python
"""Phase-1 checks for the Argoverse 2 Sensor subset (``argoverse2``, camera ``ring_front_center``).

Proves the raw conventions numerically before any converter is written
(docs/TRACK3D_DATA_ACQUISITION.md section 3, phase 1). For every selected log and every
annotation sweep that has a ring_front_center image within the official 25 ms tolerance:

1. Raw-format facts: schemas, rates, image size, calibration, pose coverage, timestamp offsets.
2. Box convention proof. Every annotated cuboid is converted to WildDet3D fields
   (center_cam, dimensions = [W, H, L], R_cam; local x = L heading, y = H, z = W) and its corners,
   computed with the library formula ``wilddet3d.wt3d.boxes.corners``, are compared in order
   with the official av2-api result: ``Cuboid.vertices_m`` (av2/structures/cuboid.py:77-117)
   moved to the camera by ``PinholeCamera.project_ego_to_img_motion_compensated``
   (av2/geometry/camera/pinhole_camera.py:201-262). Asserted: max corner difference < 1e-4 m.
   Also compared: a numpy-only re-implementation (what the converter will use), the projected
   pixels, Vis4D ``boxes3d_to_corners`` (WildDet3D evaluator path) and the 3D-MOOD converter
   that produced WildDet3D's zero-shot Argoverse_val.json (yaw-only rotations).
3. Presence statistics: projected 2D boxes, annotated and recomputed interior LiDAR points, and
   LiDAR points inside the box that are visible from the camera (occlusion z-buffer test).
4. Overlays: (a) official ``CuboidList.project_to_cam`` | (b) WildDet3D boxes drawn from the
   converted fields; and projected LiDAR camera-Z depth overlays.

The official av2 package (v0.3.6) is used only here (installed with pip --no-deps); the
converter itself must not depend on it. Run e.g.

  PYTHONPATH=<repo> python -P \\
      scripts/data_prep/wt3d/check_argoverse2_raw.py --root $WT3D_ROOT/raw/argoverse2
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import datetime as dt
import json
import multiprocessing as mp
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from wilddet3d.wt3d import boxes as wt

CAM = "ring_front_center"
# Official lidar->ring-camera matching tolerance: half the 20 Hz camera period.
# av2/utils/synchronization_database.py:97-102 (MAX_LIDAR_RING_CAM_TIMESTAMP_DIFF) and
# av2/datasets/sensor/sensor_dataloader.py:432 (merge_asof tolerance for src=lidar).
SYNC_TOL_NS = 25_000_000
NEAR = wt.NEAR_PLANE
# av2/structures/cuboid.py:96-107 (vertex order 0..7, scaled by (length, width, height) / 2).
AV2_UNIT_VERTICES = np.array([[+1, +1, +1], [+1, -1, +1], [+1, -1, -1], [+1, +1, -1],
                              [-1, +1, +1], [-1, -1, +1], [-1, -1, -1], [-1, +1, -1]], np.float64)
# Columns = WildDet3D local axes expressed in AV2 cuboid axes (x fwd = length, y left = width,
# z up = height): local x (L, heading) = +x_av2, local y (H, "down") = -z_av2,
# local z (W) = x_wd cross y_wd = +y_av2. det = +1.  R_cam = cam_R_obj @ AV2_FROM_WD.
AV2_FROM_WD = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
PERM_WD_FROM_AV2 = [int(np.flatnonzero((AV2_UNIT_VERTICES == AV2_FROM_WD @ s).all(1))[0])
                    for s in wt.CORNER_SIGNS]
# 3D-MOOD: Omni3D bbox3D_cam = Vis4D OPENCV corners[[6, 4, 0, 2, 7, 5, 1, 3]]
# (cvg/3D-MOOD scripts/argoverse/convert_av2.py:502-512).
VIS4D_TO_OMNI3D = [6, 4, 0, 2, 7, 5, 1, 3]
OCCLUSION_KERNEL_PX = 7
OCCLUSION_MARGIN_M = 0.5
# Proposed presence rule (RAW_FORMAT_NOTES.md "Presence"): within this range a cuboid with zero
# LiDAR returns is treated as fully occluded (absent); beyond it zero returns are ambiguous.
ZERO_POINTS_OCCLUDED_MAX_DIST_M = 50.0


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_feather(path: Path) -> pd.DataFrame:
    """Feather v2 == Arrow IPC file (same data as av2.utils.io.read_feather, utils/io.py:27-47)."""
    with pa.memory_map(str(path), "r") as src:
        return pa.ipc.open_file(src).read_all().to_pandas()


def quat_wxyz_to_mat(q) -> np.ndarray:
    """Scalar-first quaternion -> rotation; == av2.geometry.geometry.quat_to_mat (geometry.py:70-85)."""
    q = np.asarray(q, np.float64)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


def make_se3(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv_se3(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_se3(R.T, -R.T @ t)


def rot_angle_deg(R1, R2) -> np.ndarray:
    rel = np.einsum("...ji,...jk->...ik", R1, R2)
    cos = np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos))


class LogData:
    """One AV2 log in the official layout <root>/sensor/val/<log_id>/."""

    def __init__(self, log_dir: Path):
        self.dir = log_dir
        self.log_id = log_dir.name
        self.ann = read_feather(log_dir / "annotations.feather")
        poses = read_feather(log_dir / "city_SE3_egovehicle.feather")
        rots = quat_wxyz_to_mat(poses[["qw", "qx", "qy", "qz"]].to_numpy())
        trans = poses[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64)
        self.pose_ts = poses["timestamp_ns"].to_numpy(np.int64)
        self.city_T_ego = {int(t): make_se3(R, p) for t, R, p in zip(self.pose_ts, rots, trans)}
        intr_all = read_feather(log_dir / "calibration" / "intrinsics.feather").set_index("sensor_name")
        intr = intr_all.loc[CAM]
        self.K = np.array([[intr.fx_px, 0, intr.cx_px], [0, intr.fy_px, intr.cy_px], [0, 0, 1.]])
        self.H, self.W = int(intr.height_px), int(intr.width_px)
        self.dist = [float(intr.k1), float(intr.k2), float(intr.k3)]
        ext = read_feather(log_dir / "calibration" / "egovehicle_SE3_sensor.feather").set_index("sensor_name")
        self.ext_all = ext
        e = ext.loc[CAM]
        self.ego_T_cam = make_se3(quat_wxyz_to_mat([e.qw, e.qx, e.qy, e.qz]), [e.tx_m, e.ty_m, e.tz_m])
        self.cam_T_ego = inv_se3(self.ego_T_cam)
        self.cam_ts = np.array(sorted(int(p.stem) for p in (log_dir / "sensors" / "cameras" / CAM).glob("*.jpg")),
                               np.int64)
        self.lidar_ts = np.array(sorted(int(p.stem) for p in (log_dir / "sensors" / "lidar").glob("*.feather")),
                                 np.int64)
        self.ann_ts = np.unique(self.ann["timestamp_ns"].to_numpy(np.int64))

    def pair(self):
        """Annotation (= lidar sweep) timestamp -> nearest ring_front_center image (ties -> earlier)."""
        idx = np.searchsorted(self.cam_ts, self.ann_ts)
        lo, hi = np.clip(idx - 1, 0, len(self.cam_ts) - 1), np.clip(idx, 0, len(self.cam_ts) - 1)
        d_lo, d_hi = np.abs(self.cam_ts[lo] - self.ann_ts), np.abs(self.cam_ts[hi] - self.ann_ts)
        j = np.where(d_hi < d_lo, hi, lo)
        dt_ns = self.cam_ts[j] - self.ann_ts
        ok = np.abs(dt_ns) <= SYNC_TOL_NS
        return [(int(tl), int(self.cam_ts[jj]), int(jj), int(d)) for tl, jj, d, o in
                zip(self.ann_ts, j, dt_ns, ok) if o], [(int(tl), int(d)) for tl, d, o in
                                                      zip(self.ann_ts, dt_ns, ok) if not o]

    def cam_T_egolidar(self, t_lidar: int, t_cam: int) -> np.ndarray:
        """camera(t_cam) <- ego(t_cam) <- city <- ego(t_lidar); = pinhole_camera.py:256-262 then
        extrinsics (pinhole_camera.py:75-78, 156-158)."""
        return self.cam_T_ego @ inv_se3(self.city_T_ego[t_cam]) @ self.city_T_ego[t_lidar]

    def sweep_xyz(self, t_lidar: int) -> np.ndarray:
        df = read_feather(self.dir / "sensors" / "lidar" / f"{t_lidar}.feather")
        return df[["x", "y", "z"]].to_numpy(np.float64)  # stored as float16 (halffloat)

    def image_path(self, t_cam: int) -> Path:
        return self.dir / "sensors" / "cameras" / CAM / f"{t_cam}.jpg"


def av2_rows_to_wilddet3d(rows: pd.DataFrame, cam_T_egolidar: np.ndarray):
    """AV2 cuboids (ego frame at the sweep time) -> WildDet3D (center_cam, dimensions [W,H,L], R_cam)."""
    R_obj = quat_wxyz_to_mat(rows[["qw", "qx", "qy", "qz"]].to_numpy())
    t_obj = rows[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64)
    Rc, tc = cam_T_egolidar[:3, :3], cam_T_egolidar[:3, 3]
    center = t_obj @ Rc.T + tc
    R_cam = Rc @ R_obj @ AV2_FROM_WD
    dims = rows[["width_m", "height_m", "length_m"]].to_numpy(np.float64)
    return center, dims, R_cam


def av2_style_vertices_cam(rows: pd.DataFrame, cam_T_egolidar: np.ndarray) -> np.ndarray:
    """Numpy mirror of Cuboid.vertices_m (cuboid.py:96-117) + motion-compensated camera transform."""
    R_obj = quat_wxyz_to_mat(rows[["qw", "qx", "qy", "qz"]].to_numpy())
    t_obj = rows[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64)
    lwh = rows[["length_m", "width_m", "height_m"]].to_numpy(np.float64)
    verts_obj = lwh[:, None, :] / 2.0 * AV2_UNIT_VERTICES[None]
    verts_ego = np.einsum("nij,nkj->nki", R_obj, verts_obj) + t_obj[:, None]
    return verts_ego @ cam_T_egolidar[:3, :3].T + cam_T_egolidar[:3, 3]


def three_d_mood_replica(rows: pd.DataFrame, log: LogData, t_lidar: int, t_cam: int):
    """Exact replica (float32, Vis4D ops) of cvg/3D-MOOD scripts/argoverse/convert_av2.py:310-500."""
    import torch
    from vis4d.data.const import AxisMode
    from vis4d.op.box.box3d import transform_boxes3d
    from vis4d.op.geometry.rotation import quaternion_to_matrix
    from vis4d.op.geometry.transform import inverse_rigid_transform

    def get_pose(q_wxyz, t):  # convert_av2.py:121-143
        pose = np.eye(4).astype(np.float32)
        pose[:3, :3] = quaternion_to_matrix(torch.from_numpy(np.asarray([q_wxyz], np.float32))).numpy()[0]
        pose[:3, 3] = np.asarray(t, np.float32)
        return torch.from_numpy(pose)

    e = log.ext_all.loc[CAM]
    cam_to_ego_cam = get_pose([e.qw, e.qx, e.qy, e.qz], [e.tx_m, e.ty_m, e.tz_m])
    ego_cam_to_cam = inverse_rigid_transform(cam_to_ego_cam)
    poses = read_feather(log.dir / "city_SE3_egovehicle.feather").set_index("timestamp_ns")
    pl, pc = poses.loc[t_lidar], poses.loc[t_cam]
    ego_lidar_to_city = get_pose([pl.qw, pl.qx, pl.qy, pl.qz], [pl.tx_m, pl.ty_m, pl.tz_m])
    ego_cam_to_city = get_pose([pc.qw, pc.qx, pc.qy, pc.qz], [pc.tx_m, pc.ty_m, pc.tz_m])
    city_to_ego_cam = inverse_rigid_transform(ego_cam_to_city)
    ego_lidar_to_cam = ego_cam_to_cam @ city_to_ego_cam @ ego_lidar_to_city
    box3d = torch.tensor(rows[["tx_m", "ty_m", "tz_m", "width_m", "length_m", "height_m",
                               "qw", "qx", "qy", "qz"]].to_numpy(np.float64), dtype=torch.float32)
    box3d_cam = transform_boxes3d(box3d, ego_lidar_to_cam, source_axis_mode=AxisMode.ROS,
                                  target_axis_mode=AxisMode.OPENCV)  # default only_yaw=True
    b = box3d_cam.numpy().astype(np.float64)
    center = b[:, :3]
    dims = b[:, [3, 5, 4]]  # "wlh to whl"
    R = quaternion_to_matrix(box3d_cam[:, 6:]).numpy().astype(np.float64)
    return center, dims, R


def vis4d_corners(center, dims, R) -> np.ndarray:
    import torch
    from vis4d.data.const import AxisMode
    from vis4d.op.box.box3d import boxes3d_to_corners
    b = torch.from_numpy(wt.to_vis4d(center, dims, R))
    return boxes3d_to_corners(b, AxisMode.OPENCV).numpy()


class Official:
    """The official av2-api objects for one log (only used in this phase-1 check)."""

    def __init__(self, log: LogData):
        from av2.geometry.camera.pinhole_camera import PinholeCamera
        from av2.structures.cuboid import CuboidList
        from av2.utils.io import read_city_SE3_ego
        self.CuboidList = CuboidList
        self.cam = PinholeCamera.from_feather(log.dir, CAM)
        self.poses = read_city_SE3_ego(log.dir)
        allc = CuboidList.from_feather(log.dir / "annotations.feather").cuboids
        self.by_ts: dict[int, list] = {}
        for c in allc:  # keeps the feather row order
            self.by_ts.setdefault(int(c.timestamp_ns), []).append(c)

    def vertices_cam(self, t_lidar, t_cam):
        cl = self.by_ts[t_lidar]
        verts = np.stack([c.vertices_m for c in cl])
        uv, pts_cam, _ = self.cam.project_ego_to_img_motion_compensated(
            verts.reshape(-1, 3), city_SE3_ego_cam_t=self.poses[t_cam],
            city_SE3_ego_lidar_t=self.poses[t_lidar])
        n = len(cl)
        return pts_cam[:, :3].reshape(n, 8, 3), uv.reshape(n, 8, 2)

    def draw(self, img_bgr, t_lidar, t_cam):
        return self.CuboidList(cuboids=self.by_ts[t_lidar]).project_to_cam(
            img_bgr, self.cam, city_SE3_ego_cam_t=self.poses[t_cam], city_SE3_ego_lidar_t=self.poses[t_lidar])

    def project_points(self, pts_ego_lidar, t_lidar, t_cam):
        return self.cam.project_ego_to_img_motion_compensated(
            pts_ego_lidar, city_SE3_ego_cam_t=self.poses[t_cam], city_SE3_ego_lidar_t=self.poses[t_lidar])


def zbuffer(points_cam, K, H, W):
    """Nearest-z per pixel with av2/Vis4D pixel indexing round(u), round(v); inf where empty."""
    pts = points_cam[points_cam[:, 2] > NEAR]
    uv = wt.project(K, pts)
    c, r = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    depth = np.full(H * W, np.inf)
    np.minimum.at(depth, r[ok] * W + c[ok], pts[ok, 2])
    return depth.reshape(H, W)


def interior_mask(points_ego, t_obj, R_obj, lwh):
    """Points inside one cuboid (closed box), all in the ego frame of the sweep."""
    local = (points_ego - t_obj) @ R_obj
    return np.all(np.abs(local) <= lwh / 2.0, axis=1)


def process_log(task):
    root, log_id, overlay, out_dir = task
    try:
        return _process_log(Path(root), log_id, overlay, Path(out_dir))
    except Exception:  # surface worker errors
        return {"log_id": log_id, "error": traceback.format_exc()}


def _process_log(root: Path, log_id: str, overlay: bool, out_dir: Path):
    log = LogData(root / "sensor" / "val" / log_id)
    off = Official(log)
    pairs, unpaired = log.pair()
    ann = log.ann
    by_ts = {int(t): g for t, g in ann.groupby("timestamp_ns", sort=True)}

    # ---- raw-format facts
    Rec = log.ego_T_cam[:3, :3]
    z_cam, x_cam, y_cam = Rec[:, 2], Rec[:, 0], Rec[:, 1]
    img_sizes = {}
    for t in log.cam_ts:
        with Image.open(log.image_path(int(t))) as im:
            img_sizes[im.size] = img_sizes.get(im.size, 0) + 1
    pose_set = set(int(t) for t in log.pose_ts)
    first_sweep = read_feather(log.dir / "sensors" / "lidar" / f"{int(log.lidar_ts[0])}.feather")
    yaw = np.arctan2(ann["qz"].to_numpy(), ann["qw"].to_numpy()) * 2
    track_frames = ann.groupby("track_uuid")["timestamp_ns"].apply(
        lambda s: np.searchsorted(log.ann_ts, np.sort(s.to_numpy())))
    gaps = int(sum((np.diff(v) > 1).sum() for v in track_frames))
    facts = {
        "log_id": log_id,
        "num_annotation_rows": int(len(ann)), "num_annotation_timestamps": int(len(log.ann_ts)),
        "num_tracks": int(ann["track_uuid"].nunique()),
        "num_lidar_sweeps": int(len(log.lidar_ts)), "num_cam_images": int(len(log.cam_ts)),
        "annotation_ts_equal_lidar_ts": bool(np.array_equal(log.ann_ts, log.lidar_ts)),
        "lidar_period_ms": [float(np.median(np.diff(log.lidar_ts)) / 1e6), float(np.min(np.diff(log.lidar_ts)) / 1e6),
                            float(np.max(np.diff(log.lidar_ts)) / 1e6)],
        "cam_period_ms": [float(np.median(np.diff(log.cam_ts)) / 1e6), float(np.min(np.diff(log.cam_ts)) / 1e6),
                          float(np.max(np.diff(log.cam_ts)) / 1e6)],
        "image_sizes_wh": {f"{k[0]}x{k[1]}": v for k, v in img_sizes.items()},
        "intrinsics": {"fx": log.K[0, 0], "fy": log.K[1, 1], "cx": log.K[0, 2], "cy": log.K[1, 2],
                       "width_px": log.W, "height_px": log.H, "k1_k2_k3": log.dist},
        "ego_T_cam_t": log.ego_T_cam[:3, 3].tolist(),
        "cam_axes_in_ego": {"x": x_cam.tolist(), "y": y_cam.tolist(), "z": z_cam.tolist()},
        "cam_pitch_up_deg": float(np.degrees(np.arcsin(z_cam[2]))),
        "cam_yaw_left_deg": float(np.degrees(np.arctan2(z_cam[1], z_cam[0]))),
        "cam_roll_deg": float(np.degrees(np.arcsin(-x_cam[2]))),
        "up_lidar_t": log.ext_all.loc["up_lidar", ["tx_m", "ty_m", "tz_m"]].to_numpy(float).tolist(),
        "down_lidar_t": log.ext_all.loc["down_lidar", ["tx_m", "ty_m", "tz_m"]].to_numpy(float).tolist(),
        "poses_rows": int(len(log.pose_ts)),
        "pose_at_every_cam_ts": bool(all(int(t) in pose_set for t in log.cam_ts)),
        "pose_at_every_lidar_ts": bool(all(int(t) in pose_set for t in log.lidar_ts)),
        "lidar_columns": {c: str(first_sweep[c].dtype) for c in first_sweep.columns},
        "lidar_points_first_sweep": int(len(first_sweep)),
        "lidar_offset_ns_range": [int(first_sweep["offset_ns"].min()), int(first_sweep["offset_ns"].max())],
        "annotation_columns": {c: str(ann[c].dtype) for c in ann.columns},
        "max_abs_qx_qy": float(max(ann["qx"].abs().max(), ann["qy"].abs().max())),
        "quat_norm_err": float(np.abs(np.linalg.norm(ann[["qw", "qx", "qy", "qz"]].to_numpy(), axis=1) - 1).max()),
        "yaw_range_deg": [float(np.degrees(yaw.min())), float(np.degrees(yaw.max()))],
        "num_interior_pts_zero_frac": float((ann["num_interior_pts"] == 0).mean()),
        "categories": ann["category"].value_counts().to_dict(),
        "track_internal_gaps": gaps,
        "num_paired": len(pairs), "num_unpaired": len(unpaired),
        "unpaired_dt_ms": [d / 1e6 for _, d in unpaired],
        "paired_dt_ms": [d / 1e6 for _, _, _, d in pairs],
    }

    # ---- per-frame proof + presence statistics
    max_err = {"wd_vs_official_m": 0.0, "numpy_vs_official_m": 0.0, "wd_vs_official_px": 0.0,
               "vis4d_vs_wd_ordered_m": 0.0, "det_minus_1": 0.0, "orth": 0.0}
    mood = {"angle_deg": [], "corner_m": [], "center_m": [], "dims_m": []}
    tilt_deg, motion = [], []
    rows_out = []
    best = None
    for t_lidar, t_cam, cam_idx, dt_ns in pairs:
        rows = by_ts[t_lidar]
        T = log.cam_T_egolidar(t_lidar, t_cam)
        center, dims, R_cam = av2_rows_to_wilddet3d(rows, T)
        cw = wt.corners(center, dims, R_cam)
        ref, uv_ref = off.vertices_cam(t_lidar, t_cam)
        ref, uv_ref = ref[:, PERM_WD_FROM_AV2], uv_ref[:, PERM_WD_FROM_AV2]
        e = np.abs(cw - ref).max()
        assert e < 1e-4, f"{log_id} {t_lidar}: corner mismatch {e}"
        max_err["wd_vs_official_m"] = max(max_err["wd_vs_official_m"], float(e))
        npy = av2_style_vertices_cam(rows, T)[:, PERM_WD_FROM_AV2]
        max_err["numpy_vs_official_m"] = max(max_err["numpy_vs_official_m"], float(np.abs(npy - ref).max()))
        front = cw[..., 2] > NEAR
        if front.any():
            px = np.abs(wt.project(log.K, cw[front]) - uv_ref[front]).max()
            max_err["wd_vs_official_px"] = max(max_err["wd_vs_official_px"], float(px))
        cv = vis4d_corners(center, dims, R_cam)[:, VIS4D_TO_OMNI3D]
        max_err["vis4d_vs_wd_ordered_m"] = max(max_err["vis4d_vs_wd_ordered_m"], float(np.abs(cv - cw).max()))
        max_err["det_minus_1"] = max(max_err["det_minus_1"], float(np.abs(np.linalg.det(R_cam) - 1).max()))
        max_err["orth"] = max(max_err["orth"], float(np.abs(np.einsum("nji,njk->nik", R_cam, R_cam) - np.eye(3)).max()))
        # 3D-MOOD (WildDet3D zero-shot AV2 GT) replica
        mc, md, mR = three_d_mood_replica(rows, log, t_lidar, t_cam)
        mood["angle_deg"].append(rot_angle_deg(mR, R_cam))
        mood["corner_m"].append(np.abs(wt.corners(mc, md, mR) - cw).max(axis=(1, 2)))
        mood["center_m"].append(np.linalg.norm(mc - center, axis=1))
        mood["dims_m"].append(np.abs(md - dims).max(axis=1))
        tilt_deg.append(np.degrees(np.arccos(np.clip(R_cam[:, 1, 1], -1, 1))))
        D = inv_se3(log.city_T_ego[t_cam]) @ log.city_T_ego[t_lidar]
        motion.append([dt_ns / 1e6, float(np.linalg.norm(D[:3, 3])), float(rot_angle_deg(D[:3, :3], np.eye(3)))])

        # presence statistics
        proj, trunc, truncation = wt.box2d_from_3d(center, dims, R_cam, log.K, log.W, log.H)
        in_img = wt.box_present(trunc)
        pts_ego = log.sweep_xyz(t_lidar)
        pts_cam = pts_ego @ T[:3, :3].T + T[:3, 3]
        zb = zbuffer(pts_cam, log.K, log.H, log.W)
        zmin = cv2.erode(np.where(np.isfinite(zb), zb, 1e9).astype(np.float32),
                         np.ones((OCCLUSION_KERNEL_PX, OCCLUSION_KERNEL_PX), np.uint8))
        tree = cKDTree(pts_ego)
        R_obj = quat_wxyz_to_mat(rows[["qw", "qx", "qy", "qz"]].to_numpy())
        t_obj = rows[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64)
        lwh = rows[["length_m", "width_m", "height_m"]].to_numpy(np.float64)
        n_rec = np.full(len(rows), -1, np.int64)
        n_cam = np.full(len(rows), -1, np.int64)
        n_vis = np.full(len(rows), -1, np.int64)
        for i in np.flatnonzero(in_img):
            cand = tree.query_ball_point(t_obj[i], np.linalg.norm(lwh[i]) / 2 + 1e-3)
            if not cand:
                n_rec[i] = n_cam[i] = n_vis[i] = 0
                continue
            cand = np.asarray(cand)
            m = interior_mask(pts_ego[cand], t_obj[i], R_obj[i], lwh[i])
            n_rec[i] = int(m.sum())
            p = pts_cam[cand[m]]
            p = p[p[:, 2] > NEAR]
            uv = wt.project(log.K, p)
            c, r = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
            ok = (c >= 0) & (c < log.W) & (r >= 0) & (r < log.H)
            n_cam[i] = int(ok.sum())
            n_vis[i] = int((p[ok, 2] <= zmin[r[ok], c[ok]] + OCCLUSION_MARGIN_M).sum())
        area = np.where(in_img, (trunc[:, 2] - trunc[:, 0]) * (trunc[:, 3] - trunc[:, 1]), 0.0)
        frame_rows = pd.DataFrame({
            "log_id": log_id, "t_lidar": t_lidar, "t_cam": t_cam, "cam_frame_index": cam_idx,
            "dt_ms": dt_ns / 1e6, "track_uuid": rows["track_uuid"].to_numpy(),
            "category": rows["category"].to_numpy(), "num_interior_pts": rows["num_interior_pts"].to_numpy(),
            "n_interior_recomputed": n_rec, "n_cam_interior": n_cam, "n_cam_visible": n_vis,
            "center_z": center[:, 2], "dist": np.linalg.norm(center, axis=1), "in_image": in_img,
            "trunc_area_px": area, "truncation": truncation, "proj_x1": proj[:, 0], "proj_y1": proj[:, 1],
            "proj_x2": proj[:, 2], "proj_y2": proj[:, 3]})
        rows_out.append(frame_rows)
        npres = int(((n_vis >= 1) & in_img).sum())
        if best is None or npres > best[0]:
            best = (npres, t_lidar, t_cam)

    table = pd.concat(rows_out, ignore_index=True)
    ang = np.concatenate(mood["angle_deg"])
    result = {
        "log_id": log_id, "facts": facts, "max_err": max_err,
        "num_boxes_compared": int(len(table)),
        "three_d_mood": {
            "rotation_angle_deg": {"median": float(np.median(ang)), "p95": float(np.percentile(ang, 95)),
                                   "max": float(ang.max())},
            "corner_diff_m": {"median": float(np.median(np.concatenate(mood["corner_m"]))),
                              "p95": float(np.percentile(np.concatenate(mood["corner_m"]), 95)),
                              "max": float(np.concatenate(mood["corner_m"]).max())},
            "center_diff_m_max": float(np.concatenate(mood["center_m"]).max()),
            "dims_diff_m_max": float(np.concatenate(mood["dims_m"]).max())},
        "up_axis_tilt_deg": {"median": float(np.median(np.concatenate(tilt_deg))),
                             "max": float(np.concatenate(tilt_deg).max())},
        "motion": np.asarray(motion).tolist(),
        "best_frame": [int(best[1]), int(best[2])],
    }
    table.to_feather(out_dir / f"presence_{log_id}.feather")
    if overlay:
        result["overlay"] = render_overlay(log, off, best[1], best[2], out_dir)
    return result


def draw_wd_boxes(img, center, dims, R_cam, K, labels):
    """Draw boxes from WildDet3D fields: +x (heading) face yellow, others blue (as av2's renderer)."""
    cw = wt.corners(center, dims, R_cam)
    order = np.argsort(-center[:, 2])
    front_face = {(1, 2), (2, 6), (6, 5), (5, 1)}  # corners with s_x = +1: local +x = heading
    for i in order:
        for a, b in wt.EDGES:
            pa, pb = cw[i, a].copy(), cw[i, b].copy()
            za, zb = pa[2] - NEAR, pb[2] - NEAR
            if za < 0 and zb < 0:
                continue
            if za < 0:
                pa = pa + (pb - pa) * (za / (za - zb))
            elif zb < 0:
                pb = pb + (pa - pb) * (zb / (zb - za))
            ua, ub = wt.project(K, pa), wt.project(K, pb)
            if not (np.isfinite(ua).all() and np.isfinite(ub).all()):
                continue
            col = (0, 255, 255) if (a, b) in front_face or (b, a) in front_face else (255, 128, 0)
            cv2.line(img, (int(round(ua[0])), int(round(ua[1]))), (int(round(ub[0])), int(round(ub[1]))),
                     col, 3, cv2.LINE_AA)
    return img


def render_overlay(log: LogData, off: Official, t_lidar: int, t_cam: int, out_dir: Path):
    rows = log.ann[log.ann["timestamp_ns"] == t_lidar]
    T = log.cam_T_egolidar(t_lidar, t_cam)
    center, dims, R_cam = av2_rows_to_wilddet3d(rows, T)
    ref, _ = off.vertices_cam(t_lidar, t_cam)
    err = float(np.abs(wt.corners(center, dims, R_cam) - ref[:, PERM_WD_FROM_AV2]).max())
    assert err < 1e-4
    img = cv2.imread(str(log.image_path(t_cam)))
    a = off.draw(img.copy(), t_lidar, t_cam)
    b = draw_wd_boxes(img.copy(), center, dims, R_cam, log.K, rows["category"].tolist())
    # show only boxes that pass the box-in-image test in panel (b) labels
    _, trunc, _ = wt.box2d_from_3d(center, dims, R_cam, log.K, log.W, log.H)
    for i in np.flatnonzero(wt.box_present(trunc)):
        x1, y1 = int(trunc[i, 0]), int(trunc[i, 1])
        cv2.putText(b, rows["category"].iloc[i].lower()[:12], (x1 + 2, max(y1 - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    pad = np.zeros((log.H, 20, 3), np.uint8)
    canvas = np.concatenate([a, pad, b], axis=1)
    head = np.zeros((170, canvas.shape[1], 3), np.uint8)
    lines = [f"AV2 val {log.log_id}  ring_front_center  lidar/annotation t={t_lidar}  camera t={t_cam}"
             f"  dt={(t_cam - t_lidar) / 1e6:+.1f} ms  ({len(rows)} cuboids)",
             "(a) official av2-api CuboidList.project_to_cam (motion-compensated; yellow = +x/front face)",
             "(b) converted WildDet3D center_cam / dimensions[W,H,L] / R_cam, corners = c + R (s*[L,H,W]/2);"
             " yellow = local +x (heading) face",
             f"ordered corner max |(b)-(a)| = {err:.2e} m   (assert < 1e-4 m)"]
    for k, s in enumerate(lines):
        cv2.putText(head, s, (20, 38 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 2, cv2.LINE_AA)
    canvas = np.concatenate([head, canvas], axis=0)
    scale = 0.55
    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    name = f"overlay_{log.log_id[:8]}_{t_lidar}.png"
    cv2.imwrite(str(out_dir / name), canvas)
    return {"file": name, "t_lidar": t_lidar, "t_cam": t_cam, "num_cuboids": int(len(rows)),
            "max_corner_diff_m": err}


def render_depth(root: Path, log_id: str, out_dir: Path, t_lidar: int, t_cam: int):
    log = LogData(root / "sensor" / "val" / log_id)
    off = Official(log)
    pts_ego = log.sweep_xyz(t_lidar)
    T = log.cam_T_egolidar(t_lidar, t_cam)
    pts_cam = pts_ego @ T[:3, :3].T + T[:3, 3]
    uv_off, pc_off, valid_off = off.project_points(pts_ego, t_lidar, t_cam)
    e_cam = float(np.abs(pc_off[:, :3] - pts_cam).max())
    front = pts_cam[:, 2] > NEAR
    e_px = float(np.abs(uv_off[front] - wt.project(log.K, pts_cam[front])).max())
    # registered depth: nearest camera-Z per pixel, pixel = round(u), round(v) (av2 / Vis4D indexing)
    zb = zbuffer(pts_cam, log.K, log.H, log.W)
    valid = np.isfinite(zb)
    # the same map through the WT3D helper with the half-pixel shift of the principal point
    from wilddet3d.wt3d.depth import points_to_depth
    K_edge = log.K.copy()
    K_edge[0, 2] += 0.5
    K_edge[1, 2] += 0.5
    d2 = points_to_depth(pts_cam, K_edge, log.H, log.W)
    same = bool(np.array_equal(np.isfinite(d2), valid) and np.allclose(d2[valid], zb[valid], atol=1e-5))
    img = cv2.imread(str(log.image_path(t_cam)))
    dark = (img * 0.45).astype(np.uint8)
    rr, cc = np.nonzero(valid)
    z = zb[rr, cc]
    cmap = cv2.applyColorMap(np.clip(255 * (1 - np.log(np.clip(z, 1, 80)) / np.log(80)), 0, 255).astype(np.uint8)
                             .reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    order = np.argsort(-z)
    for k in order:
        cv2.circle(dark, (int(cc[k]), int(rr[k])), 3, tuple(int(x) for x in cmap[k]), -1)
    head = np.zeros((130, log.W, 3), np.uint8)
    lines = [f"AV2 {log_id[:8]} LiDAR t={t_lidar} -> camera t={t_cam} ({(t_cam - t_lidar) / 1e6:+.1f} ms)",
             f"camera-Z depth, nearest per pixel, {valid.sum()} px ({100 * valid.mean():.2f}%), "
             f"z {z.min():.1f}-{z.max():.1f} m",
             f"vs official project_ego_to_img_motion_compensated: {e_cam:.1e} m, {e_px:.1e} px"]
    for k, s in enumerate(lines):
        cv2.putText(head, s, (12, 34 + 38 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    canvas = np.concatenate([head, dark], axis=0)
    # colour bar
    bar = np.linspace(1, 80, 256)
    barc = cv2.applyColorMap(np.clip(255 * (1 - np.log(bar) / np.log(80)), 0, 255).astype(np.uint8).reshape(1, -1),
                             cv2.COLORMAP_TURBO)
    barc = cv2.resize(barc, (log.W - 200, 30), interpolation=cv2.INTER_NEAREST)
    foot = np.zeros((70, log.W, 3), np.uint8)
    foot[5:35, 100:log.W - 100] = barc
    for zt in (1, 5, 10, 20, 40, 80):
        x = 100 + int((log.W - 200) * np.log(zt) / np.log(80))
        cv2.putText(foot, f"{zt}m", (max(x - 15, 0), 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    canvas = np.concatenate([canvas, foot], axis=0)
    canvas = cv2.resize(canvas, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    name = f"lidar_depth_{log_id[:8]}_{t_lidar}.png"
    cv2.imwrite(str(out_dir / name), canvas)
    return {"file": name, "log_id": log_id, "t_lidar": t_lidar, "t_cam": t_cam,
            "num_points_sweep": int(len(pts_ego)), "num_pixels_with_depth": int(valid.sum()),
            "coverage": float(valid.mean()), "z_range_m": [float(z.min()), float(z.max())],
            "max_cam_diff_vs_official_m": e_cam, "max_px_diff_vs_official": e_px,
            "points_to_depth_with_K_plus_half_equals_round_indexing": same}


def presence_states(t: pd.DataFrame) -> np.ndarray:
    """Proposed 3-state presence for paired, annotated (track, frame) rows (1 / 0 / -1)."""
    state = np.full(len(t), -1, np.int8)
    state[(~t["in_image"]).to_numpy()] = 0  # annotated but entirely outside the view / behind the camera
    occluded = t["in_image"] & (t["num_interior_pts"] == 0) & (t["dist"] <= ZERO_POINTS_OCCLUDED_MAX_DIST_M)
    state[occluded.to_numpy()] = 0
    state[(t["in_image"] & (t["n_cam_interior"] >= 1)).to_numpy()] = 1
    return state


def _crop_tile(log: LogData, row, tile=300):
    rows = log.ann[(log.ann["timestamp_ns"] == row.t_lidar) & (log.ann["track_uuid"] == row.track_uuid)]
    T = log.cam_T_egolidar(int(row.t_lidar), int(row.t_cam))
    center, dims, R_cam = av2_rows_to_wilddet3d(rows, T)
    img = cv2.imread(str(log.image_path(int(row.t_cam))))
    img = draw_wd_boxes(img, center, dims, R_cam, log.K, None)
    _, trunc, _ = wt.box2d_from_3d(center, dims, R_cam, log.K, log.W, log.H)
    x1, y1, x2, y2 = trunc[0]
    side = max(x2 - x1, y2 - y1) * 1.8 + 120
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    c, d = int(min(cx + side / 2, log.W)), int(min(cy + side / 2, log.H))
    crop = cv2.resize(img[b:d, a:c], (tile, tile), interpolation=cv2.INTER_AREA)
    txt = f"{row.category.lower()[:14]} {row.dist:.0f}m pts={row.num_interior_pts}"
    cv2.rectangle(crop, (0, 0), (tile, 22), (0, 0, 0), -1)
    cv2.putText(crop, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def presence_montage(root: Path, t: pd.DataFrame, mask, title: str, name: str, out_dir: Path, n=16, seed=0):
    sub = t[mask]
    if len(sub) == 0:
        return None
    pick = sub.iloc[np.sort(np.random.default_rng(seed).choice(len(sub), min(n, len(sub)), replace=False))]
    logs = {}
    tiles = []
    for row in pick.itertuples():
        if row.log_id not in logs:
            logs[row.log_id] = LogData(root / "sensor" / "val" / row.log_id)
        tiles.append(_crop_tile(logs[row.log_id], row))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
    head = np.zeros((40, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / name), np.concatenate([head, grid], 0))
    return {"file": name, "population": int(len(sub)), "shown": int(len(pick)), "seed": seed}


def presence_report(root: Path, out_dir: Path):
    sel = json.loads((root / "_receipts" / "selection.json").read_text())
    t = pd.concat([pd.read_feather(out_dir / f"presence_{lid}.feather") for lid in sel["log_ids"]],
                  ignore_index=True)
    t["state"] = presence_states(t)
    ii = t[t["in_image"]]
    bins = [0, 10, 20, 30, 50, 75, 100, 150, 250]
    by_dist = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = ii[(ii["dist"] > lo) & (ii["dist"] <= hi)]
        side = np.minimum(b["proj_x2"].clip(0, 1550) - b["proj_x1"].clip(0, 1550),
                          b["proj_y2"].clip(0, 2048) - b["proj_y1"].clip(0, 2048))
        by_dist.append({"dist_m": [lo, hi], "n_in_image": int(len(b)),
                        "zero_interior_pts_frac": float((b["num_interior_pts"] == 0).mean()) if len(b) else None,
                        "no_cam_interior_given_pts_frac": float(((b["n_cam_interior"] == 0) & (b["num_interior_pts"] > 0)).sum()
                                                               / max((b["num_interior_pts"] > 0).sum(), 1)),
                        "median_num_interior_pts": float(b["num_interior_pts"].median()) if len(b) else None,
                        "median_min_side_px": float(side.median()) if len(b) else None})
    # per-video [F, N] view: tracks of a log x its paired frames; unannotated cells are -1
    cells, tracks_present, prompt_ok = {1: 0, 0: 0, -1: 0}, 0, {}
    per_log = []
    for lid, g in t.groupby("log_id"):
        F = g["t_lidar"].nunique()
        N = g["track_uuid"].nunique()
        vc = g["state"].value_counts().to_dict()
        n1, n0, nm = int(vc.get(1, 0)), int(vc.get(0, 0)), int(vc.get(-1, 0))
        cells[1] += n1
        cells[0] += n0
        cells[-1] += nm + F * N - len(g)
        present_tracks = g.loc[g["state"] == 1, "track_uuid"].nunique()
        tracks_present += present_tracks
        per_log.append({"log_id": lid, "paired_frames": int(F), "tracks": int(N),
                        "tracks_with_presence": int(present_tracks), "present_cells": n1})
    p = t[t["state"] == 1]
    side = np.minimum(p["proj_x2"].clip(0, 1550) - p["proj_x1"].clip(0, 1550),
                      p["proj_y2"].clip(0, 2048) - p["proj_y1"].clip(0, 2048))
    for name, m in {"min_side>=16px": side >= 16,
                    "min_side>=16px & truncation<=0.3": (side >= 16) & (p["truncation"] <= 0.3),
                    "min_side>=16px & truncation<=0.3 & n_cam_interior>=5": (side >= 16) & (p["truncation"] <= 0.3)
                    & (p["n_cam_interior"] >= 5)}.items():
        prompt_ok[name] = int(p[m.to_numpy()].groupby(["log_id", "track_uuid"]).ngroups)
    montages = [
        presence_montage(root, t, (t["in_image"] & (t["num_interior_pts"] == 0) & (t["dist"] <= 50)).to_numpy(),
                         "in image, num_interior_pts == 0, dist <= 50 m (proposed: absent/occluded)",
                         "presence_zero_pts_le50m.png", out_dir),
        presence_montage(root, t, (t["in_image"] & (t["num_interior_pts"] == 0) & (t["dist"] > 50)).to_numpy(),
                         "in image, num_interior_pts == 0, dist > 50 m (proposed: unknown)",
                         "presence_zero_pts_gt50m.png", out_dir, seed=1),
        presence_montage(root, t, (t["in_image"] & t["n_cam_interior"].between(1, 2)).to_numpy(),
                         "in image, 1-2 interior LiDAR points inside the image (proposed: present)",
                         "presence_1to2_pts.png", out_dir, seed=2),
    ]
    rep = {
        "created_utc": utc_now(),
        "rule": {"present (1)": "annotated at the paired sweep AND bbox2D_trunc exists AND n_cam_interior >= 1",
                 "absent (0)": "annotated at the paired sweep AND (no bbox2D_trunc OR (num_interior_pts == 0 AND "
                               f"center distance <= {ZERO_POINTS_OCCLUDED_MAX_DIST_M} m))",
                 "unknown (-1)": "everything else (not annotated at this sweep, unpaired sweep, in view with "
                                 "points only outside the image, or zero points beyond the range)"},
        "paired_annotation_rows": int(len(t)), "in_image_rows": int(len(ii)),
        "num_interior_pts_recomputed_equal_frac": float((ii["n_interior_recomputed"] == ii["num_interior_pts"]).mean()),
        "row_states": {str(k): int(v) for k, v in t["state"].value_counts().items()},
        "video_cells_FxN": {str(k): v for k, v in cells.items()},
        "tracks_total": int(t.groupby(["log_id", "track_uuid"]).ngroups),
        "tracks_with_any_in_image": int(ii.groupby(["log_id", "track_uuid"]).ngroups),
        "tracks_with_presence": int(tracks_present),
        "tracks_with_prompt_candidate": prompt_ok,
        "crosstab_num_interior_pts_vs_n_cam_visible": pd.crosstab(ii["num_interior_pts"].clip(0, 5),
                                                                  ii["n_cam_visible"].clip(0, 5)).to_dict(),
        "occlusion_test": {"kernel_px": OCCLUSION_KERNEL_PX, "margin_m": OCCLUSION_MARGIN_M,
                           "n_cam_visible_zero_given_n_cam_interior_ge1": float(
                               ((ii["n_cam_visible"] == 0) & (ii["n_cam_interior"] >= 1)).sum()
                               / max((ii["n_cam_interior"] >= 1).sum(), 1))},
        "by_distance_in_image": by_dist,
        "present_dist_quantiles_m": {str(q): float(p["dist"].quantile(q)) for q in (0.5, 0.9, 0.99)},
        "present_categories": p["category"].value_counts().to_dict(),
        "per_log": per_log, "montages": [m for m in montages if m],
    }
    with open(out_dir / "presence_stats.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)
    return rep


def verify_converted(root: Path, split_dir: Path, out_dir: Path):
    """Converted WT3D files vs the official av2-api, for every annotated (frame, track) cell."""
    from wilddet3d.wt3d import schema as S
    from wilddet3d.eval.track3d import visualize as V

    wt3d_root = split_dir.parents[2]
    overlay_frames = {}
    check = out_dir / "box_convention_check.json"
    if check.is_file():
        for o in json.loads(check.read_text())["overlays"]:
            overlay_frames[o["file"].split("_")[1]] = o["t_lidar"]
    vis_dir = split_dir / "_visual"
    vis_dir.mkdir(exist_ok=True)
    per_video, comparisons = [], []
    for row in S.read_index(split_dir, verify=True):
        video = S.read_video(split_dir / row["path"], validate_file=True)
        a, meta = video.arrays, video.meta
        log = LogData(root / "sensor" / "val" / meta["source"]["log_id"])
        off = Official(log)
        col = {t["source_ids"]["track_uuid"]: c for c, t in enumerate(meta["tracks"])}
        prov = meta["provenance"]
        e_m = e_px = 0.0
        n = 0
        for r, (t_l, t_c) in enumerate(zip(prov["t_lidar_ns"], prov["t_cam_ns"])):
            assert log.image_path(t_c).name == Path(str(a["frame_path"][r])).name
            assert int(np.flatnonzero(log.cam_ts == t_c)[0]) == int(a["frame_index"][r])
            ref, uv = off.vertices_cam(t_l, t_c)
            uuids = log.ann.loc[log.ann["timestamp_ns"] == t_l, "track_uuid"].tolist()
            for k, u in enumerate(uuids):
                c = col.get(u)
                if c is None:
                    continue
                assert a["valid3D"][r, c]
                got = wt.corners(a["center_cam"][r, c], a["dimensions"][r, c], a["R_cam"][r, c])
                e_m = max(e_m, float(np.abs(got - ref[k][PERM_WD_FROM_AV2]).max()))
                front = got[:, 2] > 1.0
                if front.any():
                    e_px = max(e_px, float(np.abs(wt.project(a["K"], got[front]) - uv[k][PERM_WD_FROM_AV2][front]).max()))
                n += 1
        per_video.append(dict(video_id=video.video_id, cells=n, max_corner_diff_m=e_m, max_px_diff_z_gt_1m=e_px))
        key = meta["source"]["log_id"][:8]
        if key in overlay_frames:
            t_l = overlay_frames[key]
            r = prov["t_lidar_ns"].index(t_l)
            t_c = prov["t_cam_ns"][r]
            img = cv2.imread(str(log.image_path(t_c)))
            left = off.draw(img.copy(), t_l, t_c)
            right = V.render_frame(video, r, img[..., ::-1].copy())[..., ::-1]
            canvas = np.concatenate([left, np.zeros((log.H, 20, 3), np.uint8), np.ascontiguousarray(right)], 1)
            head = np.zeros((90, canvas.shape[1], 3), np.uint8)
            cv2.putText(head, f"{video.video_id}  frame_index {int(a['frame_index'][r])}  (left) official av2-api "
                        "CuboidList.project_to_cam on the raw log | (right) WT3D file via visualize.render_frame",
                        (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(head, f"all {n} annotated cells of this video: max ordered corner diff {e_m:.1e} m",
                        (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
            canvas = cv2.resize(np.concatenate([head, canvas], 0), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            path = vis_dir / f"compare_official_{video.video_id}.jpg"
            cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
            comparisons.append(str(path.relative_to(split_dir)))
    summary = dict(created_utc=utc_now(), split_dir=str(split_dir.relative_to(wt3d_root)), videos=len(per_video),
                   cells=sum(v["cells"] for v in per_video),
                   max_corner_diff_m=max(v["max_corner_diff_m"] for v in per_video),
                   max_px_diff_z_gt_1m=max(v["max_px_diff_z_gt_1m"] for v in per_video),
                   note="WT3D arrays are float32; reference = official av2-api in float64",
                   comparisons=comparisons, per_video=per_video)
    assert summary["max_corner_diff_m"] < 1e-3
    with open(out_dir / "converted_vs_official.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", default=str(Path(os.environ.get("WT3D_ROOT") or Path(os.environ.get("WT3D_WORKSPACE") or Path(__file__).resolve().parents[3]) / "data" / "wt3d") / "raw" / "argoverse2"))
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--overlay-logs", type=int, nargs="*", default=[0, 4, 9, 14],
                    help="selection positions that get a cuboid overlay")
    ap.add_argument("--depth-logs", type=int, nargs="*", default=[0, 9])
    ap.add_argument("--only", type=int, nargs="*", default=None, help="debug: selection positions to run")
    ap.add_argument("--report-only", action="store_true", help="only rebuild presence_stats.json + montages")
    ap.add_argument("--verify-converted", type=Path, default=None,
                    help="WT3D split dir (WT3D_ROOT/wt3d_v1/argoverse2/val): compare converted files with av2-api")
    args = ap.parse_args()
    root = Path(args.root)
    out_dir = root / "_checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = json.loads((root / "_receipts" / "selection.json").read_text())
    if args.verify_converted is not None:
        summary = verify_converted(root, args.verify_converted, out_dir)
        print(json.dumps({k: v for k, v in summary.items() if k != "per_video"}, indent=1))
        return
    if args.report_only:
        rep = presence_report(root, out_dir)
        print(json.dumps({k: rep[k] for k in ("row_states", "video_cells_FxN", "tracks_total",
                                              "tracks_with_presence", "tracks_with_prompt_candidate")}, indent=1))
        return
    positions = list(range(len(sel["log_ids"]))) if args.only is None else args.only
    tasks = [(str(root), sel["log_ids"][i], i in args.overlay_logs, str(out_dir)) for i in positions]
    with mp.get_context("spawn").Pool(min(args.workers, 16, len(tasks))) as pool:
        results = pool.map(process_log, tasks)
    errors = [r for r in results if "error" in r]
    if errors:
        for r in errors:
            print(r["log_id"], r["error"], file=sys.stderr)
        sys.exit(1)
    depth = []
    for i in args.depth_logs:
        if i in positions:
            r = results[positions.index(i)]
            depth.append(render_depth(root, r["log_id"], out_dir, *r["best_frame"]))
    max_err = {k: max(r["max_err"][k] for r in results) for k in results[0]["max_err"]}
    assert max_err["wd_vs_official_m"] < 1e-4 and max_err["vis4d_vs_wd_ordered_m"] < 1e-4
    summary = {
        "created_utc": utc_now(), "camera": CAM, "sync_tolerance_ms": SYNC_TOL_NS / 1e6,
        "perm_wd_corner_to_av2_vertex": PERM_WD_FROM_AV2, "av2_from_wd": AV2_FROM_WD.tolist(),
        "num_logs": len(results), "num_paired_frames": sum(r["facts"]["num_paired"] for r in results),
        "num_unpaired_annotation_sweeps": sum(r["facts"]["num_unpaired"] for r in results),
        "num_boxes_compared": sum(r["num_boxes_compared"] for r in results),
        "max_err": max_err,
        "assertion": "max ordered corner difference (converted WildDet3D vs official av2-api) < 1e-4 m",
        "overlays": [r["overlay"] for r in results if "overlay" in r], "depth_overlays": depth,
        "logs": results,
    }
    if args.only is not None:
        out_dir = out_dir / "_debug"
        out_dir.mkdir(exist_ok=True)
    with open(out_dir / "box_convention_check.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    if args.only is None:
        rep = presence_report(root, out_dir)
        print(json.dumps({k: rep[k] for k in ("row_states", "video_cells_FxN", "tracks_total",
                                              "tracks_with_presence", "tracks_with_prompt_candidate")}, indent=1))
    print(json.dumps({k: summary[k] for k in ("num_logs", "num_paired_frames", "num_unpaired_annotation_sweeps",
                                              "num_boxes_compared", "max_err", "overlays", "depth_overlays")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
