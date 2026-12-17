"""Convert EmbodiedScan (ScanNet + 3RScan parts) to WT3D-Video v1 -- every split, one code path.

Input: the official EmbodiedScan v1 infos (``embodiedscan_infos_{train,val}.pkl``: per scan ``sample_idx``,
``cam2img``, ``depth_cam2img``, ``axis_align_matrix``, ``images[{img_path, depth_path, cam2global,
visible_instance_ids}]``, ``instances[{bbox_3d, bbox_label_3d, bbox_id}]``) plus the posed frames of
ScanNet (``scannet/posed_images/<scene>/NNNNN.{jpg,png}``, every 10th 30 Hz frame) and 3RScan
(``3rscan/scans/<uuid>/frame-NNNNNN.{color.jpg,depth.pgm}``). ``--split heldout`` = the 100 benchmark
scans of ``raw/embodiedscan/_receipts/selection.json`` (50 ScanNet + 50 3RScan val rooms, one scan
each); ``--split train`` = every ScanNet / 3RScan scan of the train infos minus the held-out registry.
Matterport3D is not used (its images are not a continuous video). In short:

* Video = one scan; frames = the scan's ``images`` (EmbodiedScan already dropped frames without a valid
  pose) in frame-number order, ``frame_index`` = the number in the file name. ScanNet: raw 30 Hz frame
  number, ``time_base = 'native_fps'``, ``native_fps = 30`` (stored frames 10 apart = 3 fps).
  3RScan: sequence number; no timestamps exist on disk (``_info.txt`` has none, jpg has no EXIF), so
  ``time_base = 'nominal'`` with ``native_fps = 3`` (``NOMINAL_3RSCAN_FPS``; see ``time_note``).
* RGB: ``source.kind = 'frames'``, absolute paths to the original jpgs. 3RScan stores the Tango images
  sideways (camera +x points to world-down in ~92 % of frames, never mostly up); ``source.rotation``
  (degrees clockwise, applied by ``frames.load_frames``) is chosen per scan so that image-down is
  world-down, and K, poses, boxes, 2D boxes, depth and width/height are all expressed in that upright
  frame (ScanNet is already upright: rotation 0).
* K: ``cam2img`` with the principal point shifted by +0.5 px. ScanNet / 3RScan intrinsics are
  OpenCV-calibrated (pixel centres on integers: ScanNet's default depth intrinsics have
  c = ((W-1)/2, (H-1)/2) = (319.5, 239.5); 3RScan's frames are written by OpenCV, see the PGM header),
  WT3D uses continuous pixels with edges on integers.
* 3D boxes: 9-DoF world box [cx, cy, cz, sx, sy, sz, a_z, a_x, a_y] in the axis-aligned z-up world,
  R = Rz(a_z) Rx(a_x) Ry(a_y) (pytorch3d ``euler_angles_to_matrix(·, 'ZXY')``, EmbodiedScan
  ``rotation_3d_in_euler``), corners = c + R ((u - 0.5) ⊙ size), u ∈ {0,1}^3. world_from_camera =
  axis_align_matrix @ cam2global (@ the rotation for upright frames). Moved into each camera and relabelled
  with CA-1M's ``world_box_to_camera`` (local y = box axis closest to gravity, pointing down; then
  dimensions = [W, H, L], local x = L, z = W) -- the same solid, checked corner-set-wise in the tests.
* Classes: EmbodiedScan's 288-class names; architectural surfaces/elements in ``STRUCTURAL`` are dropped.
* Presence: listed in the frame's ``visible_instance_ids`` (indices into ``instances``) -> 1 (if its
  projection meets the image, else -1); not listed and outside the image / behind the camera -> 0;
  not listed and fully occluded according to the sensor depth (CA-1M ``depth_occupancy`` rule) -> 0;
  otherwise -1. No masks or modal boxes: ``bbox2D_tight = -1``; the prompt uses ``bbox2D_trunc``
  (shared rule ``wt3d_prompt_v2``; tracks without an eligible frame keep ``prompt = None``).
  ``visibility`` / ``lidar_pts`` from the sensor depth on its own grid (pixel centres u + 0.5).
* Depth: sensor depth (uint16 mm, 0 = invalid; ScanNet 640x480, 3RScan 224x172) with its own intrinsics
  ``depth_cam2img`` and the colour camera's pose. Every depth pixel is split into a sub-pixel grid
  (``supersample``: ~1.25 samples per RGB pixel, nearest in the depth image), back-projected,
  rotated into the upright camera and z-buffered onto the RGB grid with ``depth.points_to_depth``
  (never resized), then written with ``depth.write_depth_cache``.

Usage (cwd = repo):
  python -I scripts/data_prep/wt3d/convert_embodiedscan.py --split heldout [--root ROOT] [--workers 16]
  python -I scripts/data_prep/wt3d/convert_embodiedscan.py --split train   [--root ROOT] [--workers 16]
  python -I scripts/data_prep/wt3d/convert_embodiedscan.py visual --split heldout [--root ROOT] [--out DIR]
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import importlib.util
import json
import math
import multiprocessing as mp
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[3])
if REPO not in sys.path:  # the script runs with -I
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.wt3d import protocol as PR  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

_ca1m_spec = importlib.util.spec_from_file_location("_wt3d_convert_ca1m", Path(__file__).with_name("convert_ca1m.py"))
CA1M = importlib.util.module_from_spec(_ca1m_spec)
_ca1m_spec.loader.exec_module(CA1M)

DATASET = "embodiedscan"
DATA = str(Path(os.environ.get("WT3D_RAW_ROOT") or ws("data/raw")))   # raw downloads
ES_INFOS = f"{DATA}/embodiedscan/embodiedscan"
SCANNET = f"{DATA}/scannet/posed_images"
RSCAN = f"{DATA}/3rscan/scans"
CONVERTER = "scripts/data_prep/wt3d/convert_embodiedscan.py"
LICENSE = ("EmbodiedScan annotations CC BY-NC-SA 4.0; ScanNet Terms of Use; 3RScan Terms of Use; "
           "non-commercial use only")
SOURCES = ("scannet", "3rscan")
SCANNET_FPS = 30.0
NOMINAL_3RSCAN_FPS = 3.0
TIME_NOTE_3RSCAN = (
    "3RScan sequences carry no timestamps (no _info.txt field, no EXIF; file mtimes are export times). "
    "Nominal 3 fps: the median per-frame camera motion of 3RScan (0.074 m, 7.5 deg per frame over 235 val "
    "scans) matches ScanNet's stored 3 fps frames (0.085 m, 6.1 deg) -> 3.5 fps by translation, 2.5 fps "
    "by rotation; every frame has a Tango depth image and the Tango depth stream runs at ~5 fps (RIO10, "
    "Wald et al. ECCV 2020), an upper bound.")
PIXEL_SHIFT = 0.5   # OpenCV intrinsics (pixel centres on integers) -> WT3D continuous pixels
SUPERSAMPLE_PER_RGB_PX = 1.25
# CA-1M's set + architectural elements of the 288 EmbodiedScan classes (conservative: building surfaces
# and members only; windowsill, stairs, rail, partition, divider, 'structure' are kept as objects).
STRUCTURAL = frozenset(CA1M.STRUCTURAL | {"doorframe", "doorway", "window frame", "roof", "baseboard", "molding",
                                          "beam", "column", "pillar", "arch"})

# rotation (deg clockwise) -> M with p_upright = M @ p_stored (camera coordinates)
ROT_M = {0: np.eye(3), 90: np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]),
         180: np.diag([-1., -1, 1]), 270: np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])}


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
def euler_zxy(angles):
    """pytorch3d ``euler_angles_to_matrix(angles, 'ZXY')`` = Rz(a0) @ Rx(a1) @ Ry(a2)."""
    a, b, c = (float(x) for x in angles)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
    return Rz @ Rx @ Ry


def official_corners(bbox_3d):
    """EmbodiedScan ``EulerInstance3DBoxes.corners`` (origin 0.5) for one 9-DoF box -> [8, 3] (its order)."""
    b = np.asarray(bbox_3d, np.float64)
    unit = np.stack(np.unravel_index(np.arange(8), [2]*3), axis=1).astype(np.float64) - 0.5
    return (unit*b[3:6]) @ euler_zxy(b[6:9]).T + b[:3]


def world_box_to_camera(bbox_3d, world_from_camera):
    """9-DoF world box -> WT3D (center_cam, dimensions [W, H, L], R_cam) via CA-1M's relabelling."""
    b = np.asarray(bbox_3d, np.float64)
    return CA1M.world_box_to_camera(b[:3], b[3:6], euler_zxy(b[6:9]), world_from_camera)


def shift_intrinsics(K, shift=PIXEL_SHIFT):
    K = np.asarray(K, np.float64)[:3, :3].copy()
    K[0, 2] += shift
    K[1, 2] += shift
    return K


def upright_rotation(world_from_camera, world_up=CA1M.WORLD_UP):
    """Rotation (0/90/180/270 deg clockwise) whose image-down axis best matches world-down over all frames.

    Image-down of the rotated image in stored camera axes: 0 -> +y, 90 -> +x, 180 -> -y, 270 -> -x.
    """
    T = np.asarray(world_from_camera, np.float64)
    down = -np.asarray(world_up, np.float64)
    x_dn, y_dn = T[:, :3, 0] @ down, T[:, :3, 1] @ down
    score = {0: y_dn.mean(), 90: x_dn.mean(), 180: -y_dn.mean(), 270: -x_dn.mean()}
    rot = max(score, key=score.get)
    agree = {0: y_dn, 90: x_dn, 180: -y_dn, 270: -x_dn}[rot]
    return rot, dict(score=float(score[rot]), frac_frames_down_gt_0_5=float((agree > 0.5).mean()),
                     frac_frames_up=float((agree < 0).mean()))


def rotate_camera(K, width, height, rotation):
    """Stored pinhole (K in continuous pixels, W, H) -> (K_up, M, W_up, H_up) for a clockwise image rotation.

    Pixels map u' = H - v, v' = u (90); u' = W - u, v' = H - v (180); u' = v, v' = W - u (270), which is
    exactly ``np.rot90(image, k)`` of ``frames.load_frames`` in the edge-at-integer pixel convention.
    """
    K = np.asarray(K, np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if rotation == 0:
        Ku, W, H = K.copy(), width, height
    elif rotation == 90:
        Ku, W, H = np.array([[fy, 0, height - cy], [0, fx, cx], [0, 0, 1]]), height, width
    elif rotation == 180:
        Ku, W, H = np.array([[fx, 0, width - cx], [0, fy, height - cy], [0, 0, 1]]), width, height
    elif rotation == 270:
        Ku, W, H = np.array([[fy, 0, cy], [0, fx, width - cx], [0, 0, 1]]), height, width
    else:
        raise ValueError(f"rotation {rotation}")
    return Ku, ROT_M[rotation].copy(), int(W), int(H)


def supersample_factors(K_rgb_stored, K_depth, per_px=SUPERSAMPLE_PER_RGB_PX):
    """(sy, sx) sub-samples per depth pixel so the samples are >= ``per_px`` per RGB pixel on each axis."""
    sx = max(1, math.ceil(per_px*K_rgb_stored[0, 0]/K_depth[0, 0]))
    sy = max(1, math.ceil(per_px*K_rgb_stored[1, 1]/K_depth[1, 1]))
    return sy, sx


def depth_points(depth_m, K_depth, supersample=(1, 1)):
    """Sensor depth [h, w] (m, NaN/<=0 invalid) -> camera points [P, 3] of the sub-pixel samples.

    Sample k of pixel j sits at u = j + (k + 0.5)/s (K_depth in continuous pixels) and takes the pixel's depth.
    """
    sy, sx = supersample
    z = np.asarray(depth_m, np.float64)
    if sy > 1 or sx > 1:
        z = np.repeat(np.repeat(z, sy, axis=0), sx, axis=1)
    h, w = z.shape
    u = (np.arange(w) + 0.5)/sx
    v = (np.arange(h) + 0.5)/sy
    uu, vv = np.meshgrid(u, v)
    ok = np.isfinite(z) & (z > 0)
    z, uu, vv = z[ok], uu[ok], vv[ok]
    K = np.asarray(K_depth, np.float64)
    return np.stack([(uu - K[0, 2])/K[0, 0]*z, (vv - K[1, 2])/K[1, 1]*z, z], 1)


def register_depth(depth_m, K_depth, M, K_up, hw_up, supersample):
    """Sensor depth (same pose as the stored RGB camera) -> FP32 [H, W] camera-Z of the upright RGB camera."""
    pts = depth_points(depth_m, K_depth, supersample) @ np.asarray(M, np.float64).T
    return D.points_to_depth(pts, K_up, int(hw_up[0]), int(hw_up[1]))


def read_depth_m(path):
    with Image.open(path) as image:
        d = np.asarray(image)
    if d.dtype.kind not in "iu":
        raise ValueError(f"{path}: depth is not an integer image ({d.dtype})")
    m = d.astype(np.float64)/1000.0
    m[d == 0] = np.nan
    return m


# ----------------------------------------------------------------------------------------------
# Reader of one EmbodiedScan scan
# ----------------------------------------------------------------------------------------------
FRAME_RE = {"scannet": re.compile(r"(\d+)\.jpg$"), "3rscan": re.compile(r"frame-(\d+)\.color\.jpg$")}


def scan_id_of(sample_idx):
    source, _, sid = sample_idx.partition("/")
    if source not in SOURCES or not sid:
        raise ValueError(f"not a ScanNet/3RScan sample: {sample_idx}")
    return source, sid


def frame_paths(source, img_path, depth_path, scannet_root=SCANNET, rscan_root=RSCAN):
    """EmbodiedScan relative paths -> absolute (rgb, depth) paths of the frames on disk."""
    if source == "scannet":
        rel = img_path.split("posed_images/", 1)[1]
        drel = depth_path.split("posed_images/", 1)[1]
        return str(Path(scannet_root)/rel), str(Path(scannet_root)/drel)
    _, sid, rest = img_path.split("/", 2)              # 3rscan/<uuid>/sequence/frame-N.color.jpg
    _, dsid, drest = depth_path.split("/", 2)
    return (str(Path(rscan_root)/sid/rest.replace("sequence/", "", 1)),
            str(Path(rscan_root)/dsid/drest.replace("sequence/", "", 1)))


# ----------------------------------------------------------------------------------------------
# Conversion of one scan
# ----------------------------------------------------------------------------------------------
def convert_scan(scan, categories, root, out_dir, split, scannet_root=SCANNET, rscan_root=RSCAN):
    """Convert one EmbodiedScan scan dict; returns a result dict (``skipped`` if no track is ever present)."""
    root, out_dir = Path(root), Path(out_dir)
    t_start = time.time()
    source, sid = scan_id_of(scan["sample_idx"])
    video_id = f"{DATASET}_{sid}"
    cls = {int(v): k for k, v in categories.items()}
    counts = collections.Counter()

    # frames in frame-number order
    rows = []
    for im in scan["images"]:
        m = FRAME_RE[source].search(im["img_path"])
        if m is None:
            raise ValueError(f"{video_id}: cannot parse frame number of {im['img_path']}")
        rgb, dep = frame_paths(source, im["img_path"], im["depth_path"], scannet_root, rscan_root)
        rows.append((int(m.group(1)), rgb, dep, im))
    rows.sort(key=lambda r: r[0])
    frame_index = np.array([r[0] for r in rows], np.int64)
    if len(frame_index) == 0 or (np.diff(frame_index) <= 0).any():
        raise ValueError(f"{video_id}: frame numbers are empty or not unique")
    F = len(rows)

    # cameras
    A = np.asarray(scan["axis_align_matrix"], np.float64)
    T_stored = np.stack([A @ np.asarray(r[3]["cam2global"], np.float64) for r in rows])
    if not np.isfinite(T_stored).all():
        raise ValueError(f"{video_id}: non-finite pose")
    with Image.open(rows[0][1]) as im0:
        width_s, height_s = im0.size
    for r in (rows[len(rows)//2], rows[-1]):
        with Image.open(r[1]) as im:
            if im.size != (width_s, height_s):
                raise ValueError(f"{video_id}: RGB size changes within the scan")
    K_s = shift_intrinsics(scan["cam2img"])
    K_d = shift_intrinsics(scan["depth_cam2img"])
    rotation, rot_stats = upright_rotation(T_stored)
    K, M, W, H = rotate_camera(K_s, width_s, height_s, rotation)
    Tm = np.eye(4)
    Tm[:3, :3] = M.T                                     # p_stored = M^T p_upright
    T = T_stored @ Tm
    supersample = supersample_factors(K_s, K_d)

    # objects (non-structural instances), listing
    instances = scan["instances"]
    objects = [j for j, o in enumerate(instances) if cls[int(o["bbox_label_3d"])] not in STRUCTURAL]
    counts["structural_instances_dropped"] = len(instances) - len(objects)
    col = {j: n for n, j in enumerate(objects)}
    N_all = len(objects)
    listed = np.zeros((F, N_all), bool)
    for f, r in enumerate(rows):
        for j in r[3].get("visible_instance_ids", []):
            j = int(j)
            if not 0 <= j < len(instances):
                raise ValueError(f"{video_id}: visible_instance_ids out of range")
            if j in col:
                listed[f, col[j]] = True
            else:
                counts["listed_structural_skipped"] += 1

    # geometry, 2D boxes, occupancy, presence
    center = np.zeros((F, N_all, 3))
    dims = np.ones((F, N_all, 3))
    Rc = np.broadcast_to(np.eye(3), (F, N_all, 3, 3)).copy()
    proj = np.full((F, N_all, 4), -1.0)
    trunc = np.full((F, N_all, 4), -1.0)
    truncation = np.full((F, N_all), -1.0)
    lidar_pts = np.full((F, N_all), -1, np.int64)
    visibility = np.full((F, N_all), -1.0)
    presence = np.full((F, N_all), S.UNKNOWN, np.int8)
    reasons = np.empty((F, N_all), object)
    agree = []    # listed, in image, depth on >= 50 % of silhouette: fraction of depth pixels on/behind the box
    for f in range(F):
        for n, j in enumerate(objects):
            center[f, n], dims[f, n], Rc[f, n] = world_box_to_camera(instances[j]["bbox_3d"], T[f])
        if N_all:
            p, t, tr = B.box2d_from_3d(center[f], dims[f], Rc[f], K, W, H)
            proj[f], trunc[f], truncation[f] = p, t, tr
        in_image = B.box_present(trunc[f])
        depth = read_depth_m(rows[f][2]) if in_image.any() else None
        for n in range(N_all):
            occ = None
            if in_image[n]:
                # the depth camera = the stored (unrotated) RGB camera: move the box back by M^T
                occ = CA1M.depth_occupancy(K_d, depth, M.T @ center[f, n], dims[f, n], M.T @ Rc[f, n])
                lidar_pts[f, n] = occ["n_inside"]
                visibility[f, n] = CA1M.visibility_from(occ)
                if listed[f, n] and occ["n_valid"] >= CA1M.OCC_MIN_VALID_FRAC*max(occ["n_sil"], 1) and occ["n_sil"]:
                    agree.append((occ["n_inside"] + occ["n_behind"])/occ["n_valid"])
            presence[f, n], reasons[f, n] = CA1M.presence_rule(bool(listed[f, n]), bool(in_image[n]), occ)

    # tracks: objects present at least once; prompts by the shared rule
    dropped = collections.Counter()
    cand = []
    for n in range(N_all):
        if (presence[:, n] == S.PRESENT).any():
            cand.append(n)
        else:
            dropped["never_listed_in_video" if not listed[:, n].any() else "listed_only_outside_image"] += 1
    allrows = np.arange(F)
    base = dict(video_id=video_id, source=source, frames=F, world_objects=N_all, rotation=rotation,
                counts=dict(counts), dropped_tracks=dict(dropped))
    if not cand:
        return dict(base, skipped="no object present in any frame", seconds=time.time() - t_start)
    arrays_c = CA1M._track_arrays(allrows, cand, presence, center, dims, Rc, proj, trunc, truncation, lidar_pts, visibility)
    arrays_c["frame_index"] = frame_index
    prompts = [PR.choose_prompt(arrays_c, c) for c in range(len(cand))]
    dropped["unprompted_" + PR.PROMPT_RULE] = sum(p is None for p in prompts)
    order = sorted(range(len(cand)), key=lambda i: (prompts[i] is None,
                                                    prompts[i]["frame_index"] if prompts[i] else 0, objects[cand[i]]))
    keep = [cand[i] for i in order]
    prompts = [prompts[i] for i in order]
    arrays = CA1M._track_arrays(allrows, keep, presence, center, dims, Rc, proj, trunc, truncation, lidar_pts, visibility)
    fps = SCANNET_FPS if source == "scannet" else NOMINAL_3RSCAN_FPS
    arrays["frame_index"] = frame_index
    arrays["timestamp_s"] = frame_index.astype(np.float64)/fps
    arrays["K"] = K.astype(np.float32)
    arrays["world_from_camera"] = T.astype(np.float32)
    arrays["frame_path"] = np.array([r[1] for r in rows])

    def depth_maps():
        for r in rows:
            yield register_depth(read_depth_m(r[2]), K_d, M, K, (H, W), supersample)

    depth_rel = Path("wt3d_v1")/DATASET/split/"depth"/f"{video_id}.npz"
    sensor = ("ScanNet Structure Sensor depth (posed_images/NNNNN.png, 640x480 uint16 mm, 0 = invalid)"
              if source == "scannet" else "3RScan Tango depth (frame-N.depth.pgm, 224x172 uint16 mm, 0 = invalid)")
    depth_info = D.write_depth_cache(
        root/depth_rel, video_id, frame_index.tolist(), depth_maps(), (H, W),
        source=dict(dataset=DATASET, raw=str(Path(rows[0][2]).parent), sensor=sensor,
                    registration=(f"depth_cam2img (+{PIXEL_SHIFT} px) back-projection of {supersample[0]}x{supersample[1]} "
                                  "sub-pixel samples per depth pixel, same pose as RGB, rotated by "
                                  f"{rotation} deg clockwise, z-buffered onto the RGB grid (depth.points_to_depth)")))
    depth_info["coverage_of_image_support"] = CA1M.image_support_coverage(root/depth_rel, (H, W))

    tracks = []
    for c, (n, pr) in enumerate(zip(keep, prompts)):
        j = objects[n]
        o = instances[j]
        tracks.append(dict(
            track_id=c, category_name=cls[int(o["bbox_label_3d"])],
            prompt=None if pr is None else dict(pr, has_mask=False),
            rigid=True, symmetry=None,
            source_ids=dict(embodiedscan_bbox_id=int(o["bbox_id"]), instance_index=int(j)),
            embodiedscan_box=dict(bbox_3d=[float(v) for v in o["bbox_3d"]], bbox_label_3d=int(o["bbox_label_3d"]))))
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=video_id, dataset=DATASET, split=split,
        license=LICENSE, gt_quality="human",
        source=dict(kind="frames", sample_idx=scan["sample_idx"], scan_source=source,
                    native_fps=fps, time_base="native_fps" if source == "scannet" else "nominal",
                    width=int(W), height=int(H), rotation=int(rotation),
                    stored_width=int(width_s), stored_height=int(height_s),
                    frame_index=("raw 30 Hz ScanNet frame number (posed_images keep every 10th frame; frames without a "
                                 "valid pose are absent)" if source == "scannet" else "3RScan sequence frame number"),
                    time_note=None if source == "scannet" else TIME_NOTE_3RSCAN,
                    rotation_check=rot_stats),
        camera=dict(model="pinhole", undistorted=True, intrinsics="static", pose="world_from_camera",
                    gravity_world=[0.0, 0.0, 1.0],
                    note=(f"K = cam2img with principal point +{PIXEL_SHIFT} px (OpenCV integer pixel centres -> WT3D "
                          "continuous pixels), rotated with the image; world = EmbodiedScan axis-aligned z-up frame, "
                          "world_from_camera = axis_align_matrix @ cam2global @ rotation; no distortion parameters "
                          "are released, images are used as pinhole")),
        modalities=dict(depth=dict(format=depth_info["format"], path=str(depth_rel), sha256=depth_info["sha256"],
                                   source="sensor", mean_coverage=depth_info["mean_coverage"],
                                   frames_with_depth=depth_info["frames_with_depth"])),
        tracks=tracks,
        provenance=dict(
            converter=CONVERTER, git=_git_head(), prompt_rule=PR.PROMPT_RULE,
            inputs=dict(embodiedscan_infos=ES_INFOS, frames=str(Path(rows[0][1]).parent),
                        official_repo="https://github.com/OpenRobotLab/EmbodiedScan"),
            notes=("3D = EmbodiedScan 9-DoF world box (euler ZXY) moved to each camera with CA-1M's axis relabelling; "
                   "presence 1 = in visible_instance_ids, 0 = out of view or fully occluded by sensor depth, -1 = "
                   "otherwise; lidar_pts = sensor-depth pixels inside the box; structural classes dropped: "
                   + ", ".join(sorted(STRUCTURAL)))))
    path = out_dir/"videos"/f"{video_id}.npz"
    info, report = S.write_video(path, meta, arrays, check_files=True, root=root)
    sub = np.ix_(allrows, keep)
    agree = np.asarray(agree)
    return dict(
        base, info=dict(info, path=f"videos/{video_id}.npz"), report=report.to_json(), tracks=len(keep),
        dropped_tracks=dict(dropped), presence=report.stats.get("presence_counts"),
        presence_reasons=dict(collections.Counter(reasons[sub].ravel().tolist())),
        depth=depth_info, supersample=list(supersample), object_frames_listed=int(listed[sub].sum()),
        listed_box_depth_agreement=dict(n=int(len(agree)), median=float(np.median(agree)) if len(agree) else None,
                                        frac_ge_0_5=float((agree >= 0.5).mean()) if len(agree) else None),
        seconds=time.time() - t_start)


_GIT = None


def _git_head():
    global _GIT
    if _GIT is None:
        try:
            _GIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                                  timeout=20).stdout.strip() or "unknown"
        except Exception:  # noqa: BLE001
            _GIT = "unknown"
    return _GIT


def _convert_job(args):
    scan, categories, root, out_dir, split, scannet_root, rscan_root = args
    try:
        return convert_scan(scan, categories, root, out_dir, split, scannet_root, rscan_root)
    except Exception as error:  # report, do not lose the other scans
        import traceback

        return dict(error=repr(error), traceback=traceback.format_exc(), scan=scan.get("sample_idx"))


# ----------------------------------------------------------------------------------------------
# Split selection and driver
# ----------------------------------------------------------------------------------------------
def load_infos(es_root, split):
    info = pickle.load(open(Path(es_root)/f"embodiedscan_infos_{split}.pkl", "rb"))
    return info["metainfo"]["categories"], info["data_list"]


def select_scans(args):
    """(scan dicts, categories, selection record) of a split."""
    from wilddet3d.wt3d import heldout as H

    if args.split == "heldout":
        sel = json.load(open(Path(args.root)/"raw"/DATASET/"_receipts"/"selection.json"))
        wanted = [e["scan"] for src in SOURCES for e in sel["benchmark"][src]]
        categories, data = load_infos(args.es_root, "val")
        by_id = {scan_id_of(s["sample_idx"])[1]: s for s in data if s["sample_idx"].split("/")[0] in SOURCES}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise SystemExit(f"benchmark scans missing from the val infos: {missing[:5]}")
        scans = [by_id[w] for w in wanted]
        record = dict(selection=dict(receipt=str(Path(args.root)/"raw"/DATASET/"_receipts"/"selection.json"),
                                     rule=sel["rule"], scans=len(scans)))
    else:
        categories, data = load_infos(args.es_root, "train")
        pool = [s for s in data if s["sample_idx"].split("/")[0] in SOURCES]
        registry = H.load_registry(Path(args.root)/H.REGISTRY_NAME)
        kept, dropped = H.filter_rows(pool, DATASET, lambda s: scan_id_of(s["sample_idx"])[1], registry)
        scans = kept
        record = dict(selection=dict(
            rule="every ScanNet / 3RScan scan of embodiedscan_infos_train.pkl minus the held-out registry",
            pool=dict(collections.Counter(s["sample_idx"].split("/")[0] for s in pool)),
            kept=dict(collections.Counter(s["sample_idx"].split("/")[0] for s in kept)),
            held_out=sorted(s["sample_idx"] for s in dropped)))
    if args.videos:
        want = set(args.videos)
        scans = [s for s in scans if f"{DATASET}_{scan_id_of(s['sample_idx'])[1]}" in want]
    return scans, categories, record


def cmd_convert(args):
    root = Path(args.root)
    out_dir = root/"wt3d_v1"/DATASET/args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    scans, categories, selection = select_scans(args)
    jobs = [(s, categories, str(root), str(out_dir), args.split, args.scannet_root, args.rscan_root) for s in scans]
    jobs.sort(key=lambda j: -len(j[0]["images"]))   # long scans first
    t0 = time.time()
    results = []
    with mp.get_context("spawn").Pool(max(1, min(args.workers, len(jobs)))) as pool:
        for k, r in enumerate(pool.imap_unordered(_convert_job, jobs, chunksize=1)):
            results.append(r)
            if (k + 1) % 25 == 0 or k + 1 == len(jobs):
                print(f"[{k + 1}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    errors = [r for r in results if "error" in r]
    skipped = [r for r in results if "skipped" in r]
    ok = [r for r in results if "error" not in r and "skipped" not in r]
    for r in errors:
        print("ERROR", r["scan"], r["traceback"], flush=True)
    if not args.videos:
        S.write_index(out_dir, [r["info"] for r in ok])
    warn, pres, reasons, dropped, rot = (collections.Counter() for _ in range(5))
    for r in ok:
        warn.update(r["report"]["warnings"])
        pres.update(r["presence"] or {})
        reasons.update(r["presence_reasons"])
        dropped.update(r["dropped_tracks"])
    for r in ok + skipped:
        rot[f"{r['source']}:{r['rotation']}"] += 1
    nf = max(1, sum(r["frames"] for r in ok))
    by_src = {src: dict(videos=sum(r["source"] == src for r in ok), frames=sum(r["frames"] for r in ok if r["source"] == src),
                        tracks=sum(r["tracks"] for r in ok if r["source"] == src)) for src in SOURCES}
    report = dict(
        dataset=DATASET, split=args.split, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        converter=CONVERTER, git=_git_head(), es_root=args.es_root, **selection, num_scans=len(scans),
        num_videos=len(ok), num_errors=len(errors), errors=[dict(scan=r["scan"], error=r["error"]) for r in errors],
        skipped_scans=[dict(video_id=r["video_id"], reason=r["skipped"], frames=r["frames"]) for r in skipped],
        videos_with_lt_2_frames=sorted(r["video_id"] for r in ok if r["frames"] < 2),
        by_source=by_src, rotations=dict(rot),
        num_tracks=int(sum(r["tracks"] for r in ok)), num_frames=int(sum(r["frames"] for r in ok)),
        num_object_frames=int(sum(r["frames"]*r["tracks"] for r in ok)),
        presence_counts=dict(pres), presence_reasons=dict(reasons),
        presence_rule=("1: listed in visible_instance_ids (projection meets the image); 0: not listed and outside image / "
                       f"behind camera, or fully occluded by sensor depth (valid on >= {CA1M.OCC_MIN_VALID_FRAC:.0%} of "
                       f"silhouette, <= max({CA1M.OCC_MAX_VISIBLE_PX}, {CA1M.OCC_MAX_VISIBLE_FRAC:.0%}) pixels inside/behind "
                       f"box, tau {CA1M.OCC_TAU_M} m); -1: otherwise"),
        structural_classes=sorted(STRUCTURAL),
        validator_warnings=dict(warn), dropped_world_objects=dict(dropped),
        listed_box_depth_agreement_median_of_videos=float(np.median([r["listed_box_depth_agreement"]["median"] for r in ok
                                                                      if r["listed_box_depth_agreement"]["median"] is not None]))
        if ok else None,
        depth=dict(mean_coverage_weighted=float(sum(r["depth"]["mean_coverage"]*r["frames"] for r in ok)/nf),
                   image_support_coverage_weighted=float(sum(r["depth"]["coverage_of_image_support"]["mean"]*r["frames"] for r in ok)/nf),
                   image_support_coverage_by_source={src: float(sum(r["depth"]["coverage_of_image_support"]["mean"]*r["frames"]
                                                                    for r in ok if r["source"] == src)/max(1, by_src[src]["frames"]))
                                                     for src in SOURCES},
                   image_support_coverage_min_frame=float(min((r["depth"]["coverage_of_image_support"]["min"] for r in ok), default=0.)),
                   note="mean_coverage counts the center-pad border as uncovered; image_support_coverage is relative to the image area",
                   frames_with_depth=int(sum(r["depth"]["frames_with_depth"] for r in ok))),
        seconds=time.time() - t0,
        videos=[{k: v for k, v in r.items() if k != "info"} | dict(sha256=r["info"]["sha256"], bytes=r["info"]["bytes"]) for r in ok])
    name = "conversion_report.json" if not args.videos else "conversion_report_partial.json"
    with open(out_dir/name, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("videos", "selection")}, indent=1))
    if errors:
        raise SystemExit(f"{len(errors)} scans failed")


def cmd_visual(args):
    from wilddet3d.eval.track3d import visualize as V

    root = Path(args.root)
    split_dir = root/"wt3d_v1"/DATASET/args.split
    out = Path(args.out) if args.out else split_dir/"_visual"
    out.mkdir(parents=True, exist_ok=True)
    rows_index = S.read_index(split_dir)
    ids = [r["video_id"] for r in rows_index]
    if args.sheets:
        pick = args.sheets
    else:
        sn = [v for v in ids if re.fullmatch(r"embodiedscan_scene\d{4}_\d{2}", v)]
        rs = [v for v in ids if v not in sn]
        pick = sn[:: max(1, len(sn)//2)][:2] + rs[:: max(1, len(rs)//2)][:2]
    written = []
    for vid in pick:
        video = S.read_video(split_dir/"videos"/f"{vid}.npz")
        F = video.num_frames
        rws = sorted(set(np.linspace(0, F - 1, 6).round().astype(int).tolist()))
        sheet = V.contact_sheet(video, rws, root=root, tile_height=360)
        Image.fromarray(sheet).save(out/f"{vid}.jpg", quality=88)
        written.append(str(out/f"{vid}.jpg"))
    print("\n".join(written))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd")
    for q in (p, sub.add_parser("visual")):
        q.add_argument("--split", choices=("heldout", "train"), default="heldout")
        q.add_argument("--root", "--bench", default=str(S.data_root()), help="WT3D data root; output <root>/wt3d_v1/embodiedscan/<split>")
    p.add_argument("--es-root", default=ES_INFOS, help="directory of embodiedscan_infos_{train,val}.pkl")
    p.add_argument("--scannet-root", default=SCANNET, help="ScanNet posed_images directory")
    p.add_argument("--rscan-root", default=RSCAN, help="3RScan scans directory")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--videos", nargs="*", default=None, help="convert only these video ids (partial report)")
    v = sub.choices["visual"]
    v.add_argument("--sheets", nargs="*", default=None)
    v.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if args.cmd == "visual":
        cmd_visual(args)
    else:
        cmd_convert(args)


if __name__ == "__main__":
    main()
