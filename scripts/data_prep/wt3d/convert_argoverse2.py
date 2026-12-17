#!/usr/bin/env python
"""Convert the Argoverse 2 Sensor val subset (camera ring_front_center) to WT3D-Video v1.

Input: the official layout written by download_argoverse2.py,
``WT3D_ROOT/raw/argoverse2/sensor/val/<log_id>/`` (+ ``_receipts/selection.json``).
Output: ``WT3D_ROOT/wt3d_v1/argoverse2/val/{index.jsonl, videos/<video_id>.npz, depth/<video_id>.npz,
conversion_report.json}``. Conventions are proven in WT3D_ROOT/raw/argoverse2/RAW_FORMAT_NOTES.md and
``_checks/`` (check_argoverse2_raw.py, against the official av2-api code); summary:

* Frames: one video per log. Stored frames are the 10 Hz annotation sweeps (annotation timestamps
  == LiDAR sweep timestamps), each paired with the nearest ring_front_center image within 25 ms
  (official av2 tolerance: half the 20 Hz camera period). ``frame_index`` = index of that image in
  the log's sorted 20 Hz image sequence; ``timestamp_s`` = (t_cam - first image t) / 1e9
  (``time_base='sensor'``). Sweeps without an image within 25 ms are not stored.
* Boxes: AV2 cuboids live in the ego frame at the sweep time t_l. Motion compensation as in
  ``PinholeCamera.project_ego_to_img_motion_compensated``:
  ``cam_T_egolidar = inv(ego_SE3_cam) @ inv(city_SE3_ego(t_cam)) @ city_SE3_ego(t_l)``;
  ``center_cam = cam_T_egolidar(t_obj)``, ``R_cam = R(cam_T_egolidar) @ R_obj @ AV2_FROM_WD``,
  ``dimensions = [width_m, height_m, length_m]``. AV2_FROM_WD maps WildDet3D local axes
  (x = L heading, y = H down, z = W) to AV2 cuboid axes (x forward = length, y left = width,
  z up = height). Full rotation is kept (WildDet3D's own AV2 GT from 3D-MOOD is yaw-only, <= 0.5 deg
  different).
* Presence (per stored frame and track): 1 if annotated at the sweep, part of the box projects into
  the image (bbox2D_trunc exists) and >= 1 of the box's own LiDAR returns (closed-cuboid test on the
  sweep, same count as ``num_interior_pts``) projects inside the image; 0 if annotated and either no
  part projects into the image (outside the view / behind the camera) or the box has zero LiDAR
  returns within 50 m of the camera (fully occluded); -1 otherwise (not annotated at this sweep,
  points only outside the image, or zero returns beyond 50 m).
* 2D: no modal/tight boxes exist in AV2 (bbox2D_tight = -1); prompts use bbox2D_trunc at the first
  frame with presence 1 (and valid 3D). ``lidar_pts`` = ``num_interior_pts``; visibility unknown (-1).
* Depth: the single LiDAR sweep of each stored frame, motion-compensated to the image time, nearest
  camera-Z per pixel (``depth.points_to_depth``, K as stored) -> ``wildtrack_native_centerpad_depth_v2``.
* K is stored exactly as calibrated (images are undistorted; k1..k3 unused, as in av2-api).

Only numpy/scipy/pandas/pyarrow/PIL and ``wilddet3d.eval.track3d`` are used (no av2 package).

Run:
  PYTHONPATH=<repo> python -P \\
      scripts/data_prep/wt3d/convert_argoverse2.py --workers 15
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from wilddet3d.data.native_preprocessing import centerpad_preprocessing, padding_patch_coverage
from wilddet3d.wt3d import boxes as B
from wilddet3d.wt3d import depth as D
from wilddet3d.wt3d import schema as S
from wilddet3d.wt3d.protocol import apply_prompt_rule  # noqa: E402

CONVERTER = "scripts/data_prep/wt3d/convert_argoverse2.py"
DATASET = "argoverse2"
CAM = "ring_front_center"
NATIVE_FPS = 20.0
SYNC_TOL_NS = 25_000_000  # av2 synchronization_database.py:97-102, sensor_dataloader.py:432
ZERO_PTS_OCCLUDED_MAX_DIST_M = 50.0
LICENSE = ("Argoverse 2 Sensor Dataset: CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike; "
           "https://www.argoverse.org/about.html Terms of Use); av2-api code MIT")
# Columns = WildDet3D local axes (x = L heading, y = H, z = W) in AV2 cuboid axes (x fwd, y left, z up).
AV2_FROM_WD = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
NON_RIGID = {"PEDESTRIAN", "BICYCLIST", "MOTORCYCLIST", "WHEELED_RIDER", "DOG", "ANIMAL",
             "OFFICIAL_SIGNALER", "ARTICULATED_BUS", "STROLLER", "WHEELCHAIR"}
CUBOID_COLUMNS = ["tx_m", "ty_m", "tz_m", "length_m", "width_m", "height_m", "qw", "qx", "qy", "qz"]


# ----------------------------------------------------------------------------- raw IO + geometry
def read_feather(path) -> pd.DataFrame:
    """Feather v2 (Arrow IPC) -> DataFrame (as av2.utils.io.read_feather)."""
    with pa.memory_map(str(path), "r") as src:
        return pa.ipc.open_file(src).read_all().to_pandas()


def quat_wxyz_to_mat(q) -> np.ndarray:
    """Scalar-first quaternion(s) -> rotation matrices (av2 geometry.quat_to_mat)."""
    q = np.asarray(q, np.float64)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


def make_se3(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv_se3(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_se3(R.T, -R.T @ t)


def load_raw_log(log_dir: Path) -> dict:
    log_dir = Path(log_dir)
    ann = read_feather(log_dir / "annotations.feather")
    poses = read_feather(log_dir / "city_SE3_egovehicle.feather")
    rots = quat_wxyz_to_mat(poses[["qw", "qx", "qy", "qz"]].to_numpy())
    trans = poses[["tx_m", "ty_m", "tz_m"]].to_numpy(np.float64)
    city_T_ego = {int(t): make_se3(R, p) for t, R, p in zip(poses["timestamp_ns"].to_numpy(np.int64), rots, trans)}
    intr = read_feather(log_dir / "calibration" / "intrinsics.feather").set_index("sensor_name").loc[CAM]
    K = np.array([[intr.fx_px, 0., intr.cx_px], [0., intr.fy_px, intr.cy_px], [0., 0., 1.]], np.float64)
    ext = read_feather(log_dir / "calibration" / "egovehicle_SE3_sensor.feather").set_index("sensor_name").loc[CAM]
    ego_T_cam = make_se3(quat_wxyz_to_mat([ext.qw, ext.qx, ext.qy, ext.qz]), [ext.tx_m, ext.ty_m, ext.tz_m])
    cam_ts = np.array(sorted(int(p.stem) for p in (log_dir / "sensors" / "cameras" / CAM).glob("*.jpg")), np.int64)
    lidar_ts = np.array(sorted(int(p.stem) for p in (log_dir / "sensors" / "lidar").glob("*.feather")), np.int64)
    return dict(dir=log_dir, log_id=log_dir.name, ann=ann, city_T_ego=city_T_ego, K=K,
                H=int(intr.height_px), W=int(intr.width_px), ego_T_cam=ego_T_cam, cam_T_ego=inv_se3(ego_T_cam),
                cam_ts=cam_ts, lidar_ts=lidar_ts, ann_ts=np.unique(ann["timestamp_ns"].to_numpy(np.int64)))


def pair_sweeps_to_camera(ann_ts, cam_ts, tol_ns=SYNC_TOL_NS):
    """Nearest camera image per annotation sweep (ties -> earlier image) within ``tol_ns``.

    Returns (pairs [(t_lidar, cam_index, t_cam)], unpaired [(t_lidar, signed dt_ns of the nearest)]).
    """
    ann_ts, cam_ts = np.asarray(ann_ts, np.int64), np.asarray(cam_ts, np.int64)
    if not len(cam_ts):
        return [], [(int(t), None) for t in ann_ts]
    idx = np.searchsorted(cam_ts, ann_ts)
    lo, hi = np.clip(idx - 1, 0, len(cam_ts) - 1), np.clip(idx, 0, len(cam_ts) - 1)
    j = np.where(np.abs(cam_ts[hi] - ann_ts) < np.abs(cam_ts[lo] - ann_ts), hi, lo)
    dt = cam_ts[j] - ann_ts
    pairs, unpaired = [], []
    for t, jj, d in zip(ann_ts, j, dt):
        (pairs if abs(int(d)) <= tol_ns else unpaired).append(
            (int(t), int(jj), int(cam_ts[jj])) if abs(int(d)) <= tol_ns else (int(t), int(d)))
    cams = [p[1] for p in pairs]
    if any(b <= a for a, b in zip(cams, cams[1:])):
        raise ValueError("two annotation sweeps paired with the same camera image")
    return pairs, unpaired


def cam_T_egolidar(raw: dict, t_lidar: int, t_cam: int) -> np.ndarray:
    """camera(t_cam) <- ego(t_cam) <- city <- ego(t_lidar) (av2 motion compensation)."""
    return raw["cam_T_ego"] @ inv_se3(raw["city_T_ego"][t_cam]) @ raw["city_T_ego"][t_lidar]


def cuboids_to_wilddet3d(params: np.ndarray, T: np.ndarray):
    """AV2 cuboids [N, 10] (CUBOID_COLUMNS, ego frame at the sweep) -> center_cam, [W,H,L], R_cam."""
    params = np.asarray(params, np.float64).reshape(-1, 10)
    R_obj = quat_wxyz_to_mat(params[:, 6:10])
    center = params[:, :3] @ T[:3, :3].T + T[:3, 3]
    R_cam = T[:3, :3] @ R_obj @ AV2_FROM_WD
    dims = params[:, [4, 5, 3]]  # width, height, length
    return center, dims, R_cam


def interior_counts(points_ego: np.ndarray, points_cam: np.ndarray, params: np.ndarray, K, W, H, which):
    """Per cuboid (rows ``which``): LiDAR returns inside the closed cuboid, and how many of them
    project inside the image (z > near, pixel floor(u), floor(v) in range). -1 for other rows."""
    n_int = np.full(len(params), -1, np.int64)
    n_cam = np.full(len(params), -1, np.int64)
    if not len(which):
        return n_int, n_cam
    tree = cKDTree(points_ego)
    R_obj = quat_wxyz_to_mat(params[:, 6:10])
    for i in which:
        lwh = params[i, 3:6]
        cand = tree.query_ball_point(params[i, :3], float(np.linalg.norm(lwh)) / 2 + 1e-3)
        if not cand:
            n_int[i] = n_cam[i] = 0
            continue
        cand = np.asarray(cand)
        local = (points_ego[cand] - params[i, :3]) @ R_obj[i]
        inside = cand[np.all(np.abs(local) <= lwh / 2, axis=1)]
        n_int[i] = len(inside)
        p = points_cam[inside]
        p = p[p[:, 2] > B.NEAR_PLANE]
        if len(p):
            uv = B.project(K, p)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            n_cam[i] = int(ok.sum())
        else:
            n_cam[i] = 0
    return n_int, n_cam


def presence_state(in_image, n_cam_interior, num_interior_pts, dist,
                   max_occluded_dist=ZERO_PTS_OCCLUDED_MAX_DIST_M) -> np.ndarray:
    """Presence for annotated cuboids (1 / 0 / -1); unannotated cells are -1 by construction."""
    in_image = np.asarray(in_image, bool)
    state = np.full(in_image.shape, S.UNKNOWN, np.int8)
    state[~in_image] = S.ABSENT
    occluded = in_image & (np.asarray(num_interior_pts) == 0) & (np.asarray(dist) <= max_occluded_dist)
    state[occluded] = S.ABSENT
    state[in_image & (np.asarray(n_cam_interior) >= 1)] = S.PRESENT
    return state


def read_sweep_xyz(log_dir: Path, t_lidar: int) -> np.ndarray:
    df = read_feather(Path(log_dir) / "sensors" / "lidar" / f"{t_lidar}.feather")
    return df[["x", "y", "z"]].to_numpy(np.float64)  # stored as float16


def category_name(raw_category: str) -> str:
    return raw_category.lower().replace("_", " ")


# ----------------------------------------------------------------------------- conversion
def video_id_for(log_id: str) -> str:
    return f"av2_{log_id}_{CAM}"


def _receipt_hashes(wt3d_root: Path, log_id: str) -> dict:
    path = wt3d_root / "raw" / DATASET / "_receipts" / f"val_{log_id}.json"
    if not path.is_file():
        return {}
    keep = ("annotations.feather", "city_SE3_egovehicle.feather", "intrinsics.feather",
            "egovehicle_SE3_sensor.feather")
    rec = json.loads(path.read_text())
    return {f["path"]: f["sha256"] for f in rec["files"] if f["path"].endswith(keep)}


def convert_log(log_dir: Path, wt3d_root: Path, out_dir: Path, split: str = "val", with_depth: bool = True):
    """Convert one log; returns (index row or None, note dict)."""
    t_start = time.time()
    raw = load_raw_log(log_dir)
    log_id, K, W, H = raw["log_id"], raw["K"], raw["W"], raw["H"]
    vid = video_id_for(log_id)
    pairs, unpaired = pair_sweeps_to_camera(raw["ann_ts"], raw["cam_ts"])
    if not pairs:
        return None, dict(video_id=vid, skipped="no annotation sweep has a camera image within 25 ms")
    F = len(pairs)
    ann = raw["ann"]
    # Stable track ids: all tracks of the log ordered by (first annotation time, uuid).
    first = ann.groupby("track_uuid")["timestamp_ns"].min().reset_index().sort_values(["timestamp_ns", "track_uuid"])
    uuids = first["track_uuid"].tolist()
    col_of = {u: j for j, u in enumerate(uuids)}
    N = len(uuids)
    cats = ann.groupby("track_uuid")["category"].agg(lambda s: s.value_counts().index[0])
    cat_changes = int((ann.groupby("track_uuid")["category"].nunique() > 1).sum())

    arrays = S.empty_track_arrays(F, N)
    n_int_all = np.full((F, N), -1, np.int64)
    n_cam_all = np.full((F, N), -1, np.int64)
    frame_index = np.array([p[1] for p in pairs], np.int64)
    t_lidar_ns = [p[0] for p in pairs]
    t_cam_ns = [p[2] for p in pairs]
    t0 = int(raw["cam_ts"][0])
    by_ts = {int(t): g for t, g in ann.groupby("timestamp_ns", sort=True)}
    world_from_camera = np.zeros((F, 4, 4))
    depth_frames = []
    raw_rel = Path(raw["dir"]).relative_to(wt3d_root)
    for row, (t_l, _, t_c) in enumerate(pairs):
        T = cam_T_egolidar(raw, t_l, t_c)
        world_from_camera[row] = raw["city_T_ego"][t_c] @ raw["ego_T_cam"]
        g = by_ts[t_l]
        cols = np.array([col_of[u] for u in g["track_uuid"]], np.int64)
        params = g[CUBOID_COLUMNS].to_numpy(np.float64)
        center, dims, R_cam = cuboids_to_wilddet3d(params, T)
        proj, trunc, truncation = B.box2d_from_3d(center, dims, R_cam, K, W, H)
        in_image = B.box_present(trunc)
        pts_ego = read_sweep_xyz(raw["dir"], t_l)
        pts_cam = pts_ego @ T[:3, :3].T + T[:3, 3]
        n_int, n_cam = interior_counts(pts_ego, pts_cam, params, K, W, H, np.flatnonzero(in_image))
        nip = g["num_interior_pts"].to_numpy(np.int64)
        dist = np.linalg.norm(center, axis=1)
        arrays["presence"][row, cols] = presence_state(in_image, n_cam, nip, dist)
        arrays["center_cam"][row, cols] = center
        arrays["dimensions"][row, cols] = dims
        arrays["R_cam"][row, cols] = R_cam
        arrays["valid3D"][row, cols] = True
        arrays["valid3D_components"][row, cols] = True
        arrays["box3d_source"][row, cols] = S.SOURCE["manual"]
        arrays["bbox2D_proj"][row, cols] = proj
        arrays["bbox2D_trunc"][row, cols] = trunc
        arrays["truncation"][row, cols] = truncation
        arrays["behind_camera"][row, cols] = center[:, 2] <= 0
        arrays["lidar_pts"][row, cols] = nip.astype(np.int32)
        n_int_all[row, cols] = n_int
        n_cam_all[row, cols] = n_cam
        if with_depth:
            depth_frames.append((t_l, t_c, pts_cam))
    # Interior counts recomputed on the sweep must equal the annotation's num_interior_pts.
    checked = n_int_all >= 0
    mismatch = int((n_int_all[checked] != arrays["lidar_pts"][checked]).sum())

    # Tracks: keep those with a prompt (first frame with presence 1, valid 3D, bbox2D_trunc).
    keep, tracks, dropped = [], [], {}
    for j, u in enumerate(uuids):
        ok = (arrays["presence"][:, j] == S.PRESENT) & arrays["valid3D"][:, j] & B.box_present(arrays["bbox2D_trunc"][:, j])
        rows = np.flatnonzero(ok)
        if not len(rows):
            annotated = arrays["valid3D"][:, j]
            if not annotated.any():
                reason = "not annotated at any stored frame"
            elif not B.box_present(arrays["bbox2D_trunc"][annotated, j]).any():
                reason = "never inside the camera view"
            else:
                reason = "in view only without LiDAR returns inside the image"
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        r = int(rows[0])
        keep.append(j)
        raw_cat = str(cats[u])
        tracks.append(dict(track_id=j, category_name=category_name(raw_cat), rigid=raw_cat not in NON_RIGID,
                           symmetry=None, source_ids=dict(track_uuid=u, category=raw_cat),
                           prompt=dict(frame_index=int(frame_index[r]), source="bbox2D_trunc",
                                       bbox2D=[float(v) for v in arrays["bbox2D_trunc"][r, j]])))
    if not keep:
        return None, dict(video_id=vid, skipped="no track is present in ring_front_center", dropped=dropped)
    stats_full = dict(presence_all_tracks={str(k): int((arrays["presence"] == k).sum()) for k in (1, 0, -1)})
    arrays = {k: v[:, keep] for k, v in arrays.items()}
    n_cam_kept = n_cam_all[:, keep]
    arrays.update(frame_index=frame_index, timestamp_s=(np.asarray(t_cam_ns, np.int64) - t0) / 1e9,
                  K=K.astype(np.float32), world_from_camera=world_from_camera.astype(np.float32),
                  frame_path=np.array([str(raw_rel / "sensors" / "cameras" / CAM / f"{t}.jpg") for t in t_cam_ns]))

    modalities, depth_note = {}, None
    if with_depth:
        depth_path = out_dir / "depth" / f"{vid}.npz"
        pix_cov = []

        def maps():
            for t_l, t_c, pts_cam in depth_frames:
                dmap = D.points_to_depth(pts_cam, K, H, W)
                pix_cov.append(float(np.isfinite(dmap).mean()))
                yield dmap

        source = dict(sensor="AV2 roof LiDAR (two 32-beam lidars aggregated into one 10 Hz sweep, "
                             "ego-motion compensated by AV2 to the sweep timestamp; xyz stored as float16)",
                      registration=("single sweep at the annotation timestamp t_l; points ego(t_l) -> city -> "
                                    "ego(t_cam) -> camera (av2 motion compensation); nearest camera-Z per pixel "
                                    "floor(u), floor(v) with K as stored; no sweep accumulation"),
                      camera=CAM, log_id=log_id,
                      raw_lidar=[str(raw_rel / "sensors" / "lidar" / f"{t}.feather") for t in t_lidar_ns],
                      units="camera_z_meters")
        info = D.write_depth_cache(depth_path, vid, frame_index, maps(), (H, W), source=source)
        _, _, _, cov = D.read_depth_cache(depth_path)
        image_patches = padding_patch_coverage(centerpad_preprocessing([H, W])) > 0
        patch_frac = [(c[image_patches] > 0).mean() for c in cov]
        modalities["depth"] = dict(format=info["format"], path=str(depth_path.relative_to(wt3d_root)),
                                   sha256=info["sha256"], sensor="lidar", sparse=True,
                                   mean_patch_coverage=info["mean_coverage"],
                                   image_patches_with_depth=float(np.mean(patch_frac)))
        depth_note = dict(mean_patch_coverage=info["mean_coverage"], frames_with_depth=info["frames_with_depth"],
                          mean_pixel_coverage=float(np.mean(pix_cov)), bytes=info["bytes"],
                          image_patches_with_depth=float(np.mean(patch_frac)))

    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=vid, dataset=DATASET, split=split,
        license=LICENSE, gt_quality="human",
        source=dict(kind="frames", width=int(W), height=int(H), native_fps=NATIVE_FPS, time_base="sensor",
                    num_native_frames=int(len(raw["cam_ts"])), t0_ns=t0, camera=CAM, log_id=log_id,
                    frame_path_template=str(raw_rel / "sensors" / "cameras" / CAM / "{timestamp_ns}.jpg"),
                    note=("stored frames = 10 Hz annotation sweeps paired to the nearest ring_front_center image "
                          "within 25 ms; frame_index = index in the sorted 20 Hz image sequence")),
        camera=dict(model="pinhole", undistorted=True, intrinsics="static", pose="world_from_camera",
                    world="AV2 city frame (city_SE3_egovehicle; z up)", gravity_world=[0.0, 0.0, 1.0],
                    note="gravity_world is the world up direction; K stored as calibrated (k1..k3 unused)"),
        tracks=tracks, modalities=modalities,
        provenance=dict(
            converter=CONVERTER, raw_log=str(raw_rel), raw_sha256=_receipt_hashes(wt3d_root, log_id),
            pairing=f"nearest {CAM} image per annotation sweep, |dt| <= 25 ms, ties -> earlier image",
            t_lidar_ns=t_lidar_ns, t_cam_ns=t_cam_ns,
            unpaired_annotation_sweeps=[dict(t_lidar_ns=t, nearest_dt_ns=d) for t, d in unpaired],
            boxes=("center/R from cam_T_egolidar = inv(ego_SE3_cam) inv(city_SE3_ego(t_cam)) city_SE3_ego(t_lidar); "
                   "R_cam = R(cam_T_egolidar) R_obj [[1,0,0],[0,0,1],[0,-1,0]]; dimensions = [width, height, length]"),
            presence_rule=("1: annotated, bbox2D_trunc exists and >= 1 own LiDAR return projects into the image; "
                           "0: annotated and (no bbox2D_trunc or (num_interior_pts == 0 and |center| <= 50 m)); "
                           "-1: otherwise"),
            lidar_pts="num_interior_pts of annotations.feather (recomputed on the sweep: identical)",
            dropped_tracks=dropped, category_changes_within_track=cat_changes))
    ids_before = [t["track_id"] for t in meta["tracks"]]
    meta, arrays, rule_dropped = apply_prompt_rule(meta, arrays, keep_unprompted=False)  # shared rule wt3d_prompt_v2 (benchmark-only dataset)
    if meta is None:
        return None, dict(video_id=vid, skipped='no track satisfies wt3d_prompt_v2')
    tracks = meta['tracks']
    kept_cols = [ids_before.index(t["track_id"]) for t in tracks]
    n_cam_kept = n_cam_kept[:, kept_cols]
    keep = [keep[c] for c in kept_cols]
    dropped = dict(dropped, prompt_rule=len(rule_dropped))  # counts, like the other reasons
    info, report = S.write_video(out_dir / "videos" / f"{vid}.npz", meta, arrays, check_files=True, root=wt3d_root)
    pres = arrays["presence"]
    prompt_sides = [min(t["prompt"]["bbox2D"][2] - t["prompt"]["bbox2D"][0],
                        t["prompt"]["bbox2D"][3] - t["prompt"]["bbox2D"][1]) for t in tracks]
    note = dict(video_id=vid, log_id=log_id, frames=F, tracks=len(keep), tracks_in_log=N, dropped=dropped,
                unpaired_sweeps=len(unpaired), warnings=dict(report.warnings), stats=report.stats,
                stats_all_tracks=stats_full, interior_count_mismatch=mismatch, depth=depth_note,
                present_cells_with_1_2_points=int(((pres == 1) & (n_cam_kept >= 1) & (n_cam_kept <= 2)).sum()),
                prompt_min_side_px=prompt_sides, categories=pd.Series([t["category_name"] for t in tracks]).value_counts().to_dict(),
                pair_dt_ms=[(c - l) / 1e6 for l, c in zip(t_lidar_ns, t_cam_ns)], seconds=time.time() - t_start)
    return dict(info, path=f"videos/{vid}.npz"), note


def _work(args):
    log_dir, wt3d_root, out_dir, split, with_depth = args
    try:
        return log_dir, convert_log(Path(log_dir), Path(wt3d_root), Path(out_dir), split, with_depth), None
    except Exception as error:  # reported, the other logs continue
        return log_dir, (None, None), f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}"


VISUAL_LOGS = ("02678d04", "42f92807", "a91d4c7b", "f1275002", "29a00842", "d770f926")  # phase-1 overlay logs + 2
GIF_LOGS = ("f1275002", "29a00842")


def write_visuals(wt3d_root: Path, out_dir: Path, rows_per_sheet: int = 6, tile_height: int = 480):
    """Contact sheets (``V.contact_sheet``) and GIFs (``V.write_gif``) drawn from the converted files only."""
    import cv2

    from wilddet3d.eval.track3d import visualize as V

    vis_dir = out_dir / "_visual"
    vis_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for row in S.read_index(out_dir):
        prefix = row["video_id"][4:12]
        if prefix not in VISUAL_LOGS and prefix not in GIF_LOGS:
            continue
        video = S.read_video(out_dir / row["path"])
        F = video.num_frames
        present = (video.arrays["presence"] == S.PRESENT).sum(1)
        busiest = int(np.argmax(present))
        rows = sorted(set(np.linspace(0, F - 1, rows_per_sheet - 1).round().astype(int).tolist()) | {busiest})
        if prefix in VISUAL_LOGS:
            sheet = V.contact_sheet(video, rows, root=wt3d_root, tile_height=tile_height)
            path = vis_dir / f"{video.video_id}.jpg"
            cv2.imwrite(str(path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            written.append(dict(file=str(path.relative_to(out_dir)), rows=rows, busiest_row=busiest,
                                busiest_frame_index=int(video.arrays["frame_index"][busiest])))
        if prefix in GIF_LOGS:
            gif_rows = list(range(0, min(F, 100), 2))  # 5 Hz, first 10 s
            path = vis_dir / f"{video.video_id}.gif"
            V.write_gif(video, path, gif_rows, root=wt3d_root, tile_height=360, fps=5)
            written.append(dict(file=str(path.relative_to(out_dir)), rows=f"0..{gif_rows[-1]} step 2"))
    (vis_dir / "visuals.json").write_text(json.dumps(written, indent=1))
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", "--bench", type=Path, default=S.data_root())
    parser.add_argument("--split", default="val")
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--visual-only", action="store_true", help="only (re)write <split>/_visual/ sheets and GIFs")
    args = parser.parse_args(argv)
    if args.visual_only:
        for item in write_visuals(args.root, args.root / "wt3d_v1" / DATASET / args.split):
            print(item)
        return 0
    raw_root = args.root / "raw" / DATASET
    sel = json.loads((raw_root / "_receipts" / "selection.json").read_text())
    log_ids = sel["log_ids"][:args.limit]
    out_dir = args.root / "wt3d_v1" / DATASET / args.split
    (out_dir / "videos").mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows, notes, failures = [], [], []
    jobs = [(str(raw_root / "sensor" / args.split / lid), str(args.root), str(out_dir), args.split, not args.no_depth)
            for lid in log_ids]
    with ProcessPoolExecutor(min(args.workers, 16, len(jobs))) as pool:
        for fut in as_completed([pool.submit(_work, j) for j in jobs]):
            log_dir, (row, note), error = fut.result()
            if error:
                failures.append(dict(log=log_dir, error=error))
                print("FAILED", log_dir, error, flush=True)
                continue
            notes.append(note)
            if row:
                rows.append(row)
            print(f"{note['video_id']}: {note.get('frames')} frames, {note.get('tracks')} tracks, "
                  f"{note.get('seconds', 0):.0f}s", flush=True)
    S.write_index(out_dir, rows)
    ok = [n for n in notes if "stats" in n]
    sum_dict = lambda key: {k: sum(n[key].get(k, 0) for n in ok) for k in sorted({k for n in ok for k in n[key]})}
    warnings = sum_dict("warnings")
    presence = {k: sum(n["stats"]["presence_counts"].get(k, 0) for n in ok) for k in ("1", "0", "-1")}
    dropped = sum_dict("dropped")
    sides = np.concatenate([n["prompt_min_side_px"] for n in ok]) if ok else np.zeros(0)
    dts = np.concatenate([n["pair_dt_ms"] for n in ok]) if ok else np.zeros(0)
    cats = {}
    for n in ok:
        for k, v in n["categories"].items():
            cats[k] = cats.get(k, 0) + v
    depth = [n["depth"] for n in ok if n.get("depth")]
    report = dict(
        dataset=DATASET, split=args.split, camera=CAM, selection=dict(rule=sel["rule"], N=sel["N"], K=sel["K"]),
        videos=len(rows), failures=failures, skipped=[n for n in notes if n.get("skipped")],
        tracks=sum(r["num_tracks"] for r in rows), frames=sum(r["num_frames"] for r in rows),
        tracks_in_logs=sum(n["tracks_in_log"] for n in ok), dropped_tracks=dropped,
        unpaired_annotation_sweeps=sum(n["unpaired_sweeps"] for n in ok),
        pair_dt_ms=dict(min=float(dts.min()), median=float(np.median(dts)), max=float(dts.max())) if len(dts) else None,
        object_frames_with_3d=sum(n["stats"].get("object_frames_with_3d", 0) for n in ok),
        presence_counts=presence,
        presence_counts_all_tracks={
            k: sum(n["stats_all_tracks"]["presence_all_tracks"][k] for n in ok) for k in ("1", "0", "-1")},
        present_cells_with_1_2_points=sum(n["present_cells_with_1_2_points"] for n in ok),
        interior_count_mismatch_vs_num_interior_pts=sum(n["interior_count_mismatch"] for n in ok),
        prompt_min_side_px=dict(median=float(np.median(sides)), lt16=int((sides < 16).sum()),
                                lt32=int((sides < 32).sum())) if len(sides) else None,
        categories=dict(sorted(cats.items(), key=lambda kv: -kv[1])),
        validator_warnings=warnings,
        depth=dict(format="wildtrack_native_centerpad_depth_v2", videos=len(depth),
                   frames_with_depth=sum(d["frames_with_depth"] for d in depth),
                   mean_patch_coverage=float(np.mean([d["mean_patch_coverage"] for d in depth])) if depth else None,
                   mean_pixel_coverage=float(np.mean([d["mean_pixel_coverage"] for d in depth])) if depth else None,
                   image_patches_with_depth=float(np.mean([d["image_patches_with_depth"] for d in depth])) if depth else None,
                   bytes=sum(d["bytes"] for d in depth)),
        per_video=[{k: n[k] for k in ("video_id", "frames", "tracks", "tracks_in_log", "dropped", "unpaired_sweeps",
                                      "warnings", "depth", "seconds")} for n in sorted(ok, key=lambda n: n["video_id"])],
        seconds=time.time() - started)
    (out_dir / "conversion_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_video", "failures", "skipped")}, indent=1))
    print(f"failures: {len(failures)}; skipped: {len(report['skipped'])}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
