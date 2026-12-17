"""Convert CA-1M (Cubify Anything) captures to WT3D-Video v1 -- every split, one code path.

Input: the slimmed capture directories written by ``scripts/data_prep/ca1m/ca1m_to_video.py``
(``<slim>/<split>/<capture>/{annotations.json, gt_depth.tar, rgb_<k>.mp4}``; labels, cameras and GT
depth byte-identical to the official tars, RGB as H.264 CRF 18). ``--split val`` = the benchmark
(capture list from ``raw/ca1m/_receipts/selection.json``), ``--split train`` = every train capture
not held out by the registry. Every convention is derived and checked in
``raw/ca1m/RAW_FORMAT_NOTES.md`` (numbers in ``raw/ca1m/_checks/ca1m_raw_checks.json``). In short:

* Frames: every released frame (~10 Hz) of the capture's majority orientation; ``frame_index`` =
  ordinal position of the frame in the capture (timestamps sorted), ``timestamp_s`` = (t_ns - t0_ns)
  / 1e9 (device clock), ``time_base = 'sensor'``. RGB: ``source.kind = 'video'`` with
  ``source.segments`` (the capture's mp4 files; a new file starts at every device rotation).
* Camera: ``K = gt/image/K.json`` per frame (the intrinsics the boxes, ``box_2d_proj`` and the
  laser GT depth were rendered with; ``wide/image/K.json`` is ARKit's and is ~12 px off),
  ``world_from_camera = gt/RT.json`` (camera -> laser-scan world, world +z = up).
* 3D boxes: the amodal world box of each object (``world.gt/instances.json``) moved into every
  camera with the inverse pose and relabelled exactly like CA-1M's own per-frame boxes
  (local y = the world box axis closest to gravity, pointing down; for z-up world boxes this is
  ``R_frame = R_cam_world @ P``, ``P = [[1,0,0],[0,0,1],[0,-1,0]]``); then CA-1M's local extents
  (x, y, z) become WildDet3D ``dimensions = [W, H, L] = extents[::-1]`` with ``R_cam`` unchanged
  (WildDet3D local x = L, y = H, z = W). The per-frame "cut" boxes of ``wide/instances.json`` are
  not used as geometry (they are truncated to the visible part of each frame).
* Presence: 1 if CA-1M lists the object in the frame (``wide/instances.json``: its rendering
  pipeline keeps boxes that are visible enough after frustum and occlusion cuts); 0 if not listed
  and the box is outside the image / behind the camera, or fully occluded according to the laser
  GT depth (GT depth valid on >= 50 % of the box silhouette and at most max(2, 2 %) of those pixels
  show a surface inside or behind the box); -1 otherwise (visible but not listed by CA-1M).
* 2D: ``bbox2D_proj / bbox2D_trunc / truncation`` from the stored 3D box with ``boxes.box2d_from_3d``;
  CA-1M has no modal box or mask, so ``bbox2D_tight = -1``. ``visibility`` = unoccluded fraction of the
  box's in-image silhouette measured with laser GT depth (-1 if depth covers < 50 % of it);
  ``lidar_pts`` = number of laser GT-depth pixels (512 x 384 grid) whose surface lies in the box.
* Tracks: every non-structural world object present at least once in the video; prompt by the shared
  rule ``wt3d_prompt_v2`` (prompt box = ``bbox2D_trunc``); tracks without an eligible frame keep
  ``prompt = None`` (training only).
* Depth: laser GT depth ``gt/depth.png`` (uint16 mm, 0 = invalid) registered to the RGB pixels by
  exact 2x nearest upsampling (``gt/depth/K == gt/image/K / 2``). Every frame of every capture has it
  (the slim step keeps no ARKit LiDAR). Written with ``depth.write_depth_cache``.

Usage (cwd = repo):
  python -I scripts/data_prep/wt3d/convert_ca1m.py --split val   [--root ROOT] [--jobs 15] [--videos ID ...]
  python -I scripts/data_prep/wt3d/convert_ca1m.py --split train [--root ROOT] [--jobs 64]
  python -I scripts/data_prep/wt3d/convert_ca1m.py visual --split val [--root ROOT]
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import io
import json
import multiprocessing as mp
import sys
import tarfile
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

DATASET = "ca1m"
SLIM = str(Path(os.environ.get("WT3D_RAW_ROOT") or ws("data/raw"))/"ca1m_video")   # ca1m_to_video.py output
CONVERTER = "scripts/data_prep/wt3d/convert_ca1m.py"
LICENSE = ("CA-1M: CC BY-NC-ND 4.0 (Apple, github.com/apple-aiml-research/ml-cubifyanything "
           "data/LICENSE_DATA); non-commercial, no derivatives")
STRUCTURAL = {"wall", "floor", "ceiling", "door_frame", "door frame"}
NEAR = B.NEAR_PLANE
MAX_FRAMES = 2000
OCC_TAU_M = 0.05
OCC_MIN_VALID_FRAC = 0.5
OCC_MAX_VISIBLE_PX = 2
OCC_MAX_VISIBLE_FRAC = 0.02
WORLD_UP = np.array([0.0, 0.0, 1.0])
REASONS = ("listed", "listed_but_box_outside_image", "out_of_view", "fully_occluded", "visible_not_listed",
           "in_image_no_depth_decision")


# ----------------------------------------------------------------------------------------------
# Reader of the slimmed capture directories (scripts/data_prep/ca1m/ca1m_to_video.py)
# ----------------------------------------------------------------------------------------------
class Capture:
    """One capture: ``annotations.json`` (per-frame K_gt / RT / K_depth / instances, world_instances,
    mp4 segments), ``gt_depth.tar`` (``<i:06d>.png`` = the official ``gt/depth.png``) and ``rgb_<k>.mp4``.

    Frames are keyed by their device timestamp (ns), as in the official tars.
    """

    def __init__(self, capture_dir):
        self.path = Path(capture_dir)
        self.ann = json.load(open(self.path/"annotations.json"))
        self.video_id = str(self.ann["video_id"])
        self.by_ts = {int(f["timestamp"]): f for f in self.ann["frames"]}
        self.timestamps = sorted(self.by_ts)
        if [int(f["index"]) for f in sorted(self.ann["frames"], key=lambda f: int(f["timestamp"]))] != list(range(len(self.timestamps))):
            raise ValueError(f"{capture_dir}: frame index is not the timestamp order")
        self.segments = self.ann["segments"]
        self._depth = None

    def frame(self, ts):
        return self.by_ts[ts]

    def size(self, ts):
        """(width, height) of the RGB frame (as the official ``_wide/image/size``)."""
        seg = self.segments[self.by_ts[ts]["segment"]]
        return (int(seg["width"]), int(seg["height"]))

    def K_gt(self, ts):
        return self.by_ts[ts]["K_gt"]

    def RT(self, ts):
        return self.by_ts[ts]["RT"]

    def K_depth(self, ts):
        return self.by_ts[ts]["K_depth"]

    def instances(self, ts):
        return self.by_ts[ts]["instances"]

    def has_gt_depth(self, ts):
        return bool(self.by_ts[ts].get("has_gt_depth"))

    def gt_depth(self, ts):
        if self._depth is None:
            self._depth = tarfile.open(self.path/"gt_depth.tar", "r:")
        member = self._depth.extractfile(f"{int(self.by_ts[ts]['index']):06d}.png")
        return np.array(Image.open(io.BytesIO(member.read())))

    def world(self):
        return self.ann.get("world_instances") or []


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
def frame_box_to_wt3d(position, scale, R):
    """CA-1M camera-frame box (``position``, ``scale`` = local x/y/z extents, ``R``) -> WT3D fields.

    CA-1M corners = position + R @ (s * scale / 2) (boxes.py GeneralInstance3DBoxes.corners);
    WildDet3D corners = center + R_cam @ (s * [L, H, W] / 2) with dimensions = [W, H, L].
    """
    scale = np.asarray(scale, np.float64)
    return np.asarray(position, np.float64), scale[..., ::-1].copy(), np.asarray(R, np.float64)


def frame_relabel(R_world):
    """Signed permutation Q (det +1) and extent order so that (R_world @ Q)[:, 1] points down.

    The world-box axis most aligned with gravity becomes local y (pointing down), the first of the
    remaining axes stays local x, local z completes a right-handed frame. For CA-1M's z-up world
    boxes this is Q = [[1,0,0],[0,0,1],[0,-1,0]], the relabelling CA-1M applies to every per-frame
    box (verified on all boxes whose per-frame and world corners coincide).
    """
    R_world = np.asarray(R_world, np.float64)
    up = R_world.T @ WORLD_UP  # world up in box-local coordinates
    k = int(np.argmax(np.abs(up)))
    i, j = [a for a in range(3) if a != k]
    Q = np.zeros((3, 3))
    Q[i, 0] = 1.0
    Q[k, 1] = -np.sign(up[k]) or -1.0
    Q[:, 2] = np.cross(Q[:, 0], Q[:, 1])
    return Q, (i, k, j)


def world_box_to_camera(position_w, scale_w, R_w, world_from_camera):
    """World (laser-scan) box -> (center_cam, dimensions [W, H, L], R_cam) in this camera."""
    T = np.asarray(world_from_camera, np.float64)
    Rwc, twc = T[:3, :3], T[:3, 3]
    Q, order = frame_relabel(R_w)
    center = Rwc.T @ (np.asarray(position_w, np.float64) - twc)
    R_frame = Rwc.T @ np.asarray(R_w, np.float64) @ Q
    extents = np.asarray(scale_w, np.float64)[list(order)]
    return frame_box_to_wt3d(center, extents, R_frame)


def ray_box(Kinv, uv, center, R, half):
    """Rays through pixel coordinates uv [P, 2] vs one box -> (hit, z_near, z_far) in camera z."""
    d = np.concatenate([uv, np.ones((len(uv), 1))], 1) @ Kinv.T
    o = -(R.T @ center)
    dl = d @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - o)/dl, (half - o)/dl
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    zero = dl == 0
    if zero.any():
        inside = np.abs(o) <= half
        tmin = np.where(zero, np.where(inside, -np.inf, np.inf), tmin)
        tmax = np.where(zero, np.where(inside, np.inf, -np.inf), tmax)
    near, far = tmin.max(1), tmax.min(1)
    return (near <= far) & (far > NEAR), np.maximum(near, NEAR), far


def depth_occupancy(K_d, depth_m, center, dims, R, tau=OCC_TAU_M):
    """Classify the GT-depth pixels whose ray hits the box (WT3D fields) by the measured depth.

    Pixel centers at (u + 0.5, v + 0.5). Returns counts: n_sil (rays hitting the box, in image),
    n_valid (with depth), n_inside (surface within [z_near - tau, z_far + tau]), n_occluded
    (surface in front of the box), n_behind (surface behind the box: the box is see-through).
    """
    h, w = depth_m.shape
    out = dict(n_sil=0, n_valid=0, n_inside=0, n_occluded=0, n_behind=0)
    corners = B.corners(center, dims, R)
    pts = B._clipped_edge_points(corners, NEAR)
    if not len(pts):
        return out
    uv = B.project(K_d, pts)
    if not np.isfinite(uv).all():
        return out
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int), [w, h])
    if x1 <= x0 or y1 <= y0:
        return out
    xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    xs, ys = xs.ravel(), ys.ravel()
    hit, zn, zf = ray_box(np.linalg.inv(K_d), np.stack([xs + 0.5, ys + 0.5], 1), center, R, np.asarray(dims)[::-1]/2)
    if not hit.any():
        return out
    z = depth_m[ys[hit], xs[hit]]
    zn, zf = zn[hit], zf[hit]
    valid = np.isfinite(z) & (z > 0)
    out.update(n_sil=int(hit.sum()), n_valid=int(valid.sum()),
               n_inside=int((valid & (z >= zn - tau) & (z <= zf + tau)).sum()),
               n_occluded=int((valid & (z < zn - tau)).sum()), n_behind=int((valid & (z > zf + tau)).sum()))
    return out


def visibility_from(occ):
    """Unoccluded fraction of the in-image silhouette from laser depth, or -1 if depth covers < 50 %."""
    if occ is None or occ["n_sil"] == 0 or occ["n_valid"] < OCC_MIN_VALID_FRAC*occ["n_sil"]:
        return -1.0
    return (occ["n_inside"] + occ["n_behind"])/occ["n_valid"]


def presence_rule(listed, in_image, occ):
    """(presence, reason) for one object in one frame; see the module docstring."""
    if listed:
        return (S.PRESENT, "listed") if in_image else (S.UNKNOWN, "listed_but_box_outside_image")
    if not in_image:
        return S.ABSENT, "out_of_view"
    if occ is None or occ["n_sil"] == 0:
        return S.UNKNOWN, "in_image_no_depth_decision"
    visible = occ["n_inside"] + occ["n_behind"]
    if occ["n_valid"] >= OCC_MIN_VALID_FRAC*occ["n_sil"] and visible <= max(OCC_MAX_VISIBLE_PX, OCC_MAX_VISIBLE_FRAC*occ["n_valid"]):
        return S.ABSENT, "fully_occluded"
    if occ["n_valid"] < OCC_MIN_VALID_FRAC*occ["n_sil"]:
        return S.UNKNOWN, "in_image_no_depth_decision"
    return S.UNKNOWN, "visible_not_listed"


def register_depth(depth_png, K_depth, K_rgb, rgb_hw, *, tol_px=1e-3):
    """uint16-mm depth on a grid that is an exact integer downscale of the RGB grid -> FP32 [H, W] m.

    Requires K_rgb[:2] == s * K_depth[:2] with s = W_rgb / W_depth (pixel-edge convention), which
    holds for CA-1M's ``gt/depth`` (s = 2) and ``wide/depth`` (s = 4) grids; then every depth pixel
    covers an s x s block of RGB pixels and nearest upsampling is the exact registration.
    """
    depth = np.asarray(depth_png)
    h, w = rgb_hw
    sy, sx = h/depth.shape[0], w/depth.shape[1]
    if sx != sy or sx != int(sx):
        raise ValueError(f"depth grid {depth.shape} is not an integer downscale of {rgb_hw}")
    s = int(sx)
    if np.abs(np.asarray(K_rgb, np.float64)[:2] - s*np.asarray(K_depth, np.float64)[:2]).max() > tol_px:
        raise ValueError("depth intrinsics are not the RGB intrinsics scaled by the grid ratio")
    meters = depth.astype(np.float32)/1000.0
    meters[depth == 0] = np.nan
    return np.repeat(np.repeat(meters, s, axis=0), s, axis=1)


def image_support_coverage(cache_path, rgb_hw):
    """Valid-depth fraction of the image area (excludes the center-pad border) of a written cache."""
    from wilddet3d.data.native_preprocessing import centerpad_preprocessing, padding_patch_coverage

    support = np.asarray(padding_patch_coverage(centerpad_preprocessing([int(rgb_hw[0]), int(rgb_hw[1])])), np.float64)
    _, _, _, coverage = D.read_depth_cache(cache_path)
    per_frame = coverage.reshape(len(coverage), -1).sum(1)/support.sum()
    return dict(mean=float(per_frame.mean()), p5=float(np.percentile(per_frame, 5)), min=float(per_frame.min()))


def _track_arrays(rows, cols, presence, center, dims, Rc, proj, trunc, truncation, lidar_pts, visibility):
    """Per-track WT3D arrays for frame rows x object columns (frame arrays are added by the caller)."""
    sub = np.ix_(rows, cols)
    arrays = S.empty_track_arrays(len(rows), len(cols))
    arrays["presence"] = presence[sub].astype(np.int8)
    arrays["center_cam"] = center[sub].astype(np.float32)
    arrays["dimensions"] = dims[sub].astype(np.float32)
    arrays["R_cam"] = Rc[sub].astype(np.float32)
    valid = center[sub][..., 2] > 0
    arrays["valid3D"] = valid
    arrays["valid3D_components"] = np.repeat(valid[..., None], 4, -1)
    arrays["box3d_source"] = np.where(valid, S.SOURCE["manual"], S.SOURCE["none"]).astype(np.uint8)
    arrays["behind_camera"] = ~valid
    arrays["bbox2D_proj"] = proj[sub].astype(np.float32)
    arrays["bbox2D_trunc"] = trunc[sub].astype(np.float32)
    arrays["truncation"] = truncation[sub].astype(np.float32)
    arrays["visibility"] = visibility[sub].astype(np.float32)
    arrays["lidar_pts"] = lidar_pts[sub].astype(np.int32)
    return arrays


# ----------------------------------------------------------------------------------------------
# Conversion of one capture
# ----------------------------------------------------------------------------------------------
def _segments(n, max_frames=MAX_FRAMES):
    parts = max(1, -(-n // max_frames))
    bounds = np.linspace(0, n, parts + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


def convert_capture(capture_dir, root, out_dir, split):
    """Convert one capture directory; returns a list of per-video results (one per <= 2000-frame part)."""
    root, out_dir = Path(root), Path(out_dir)
    t_start = time.time()
    cap = Capture(capture_dir)
    vid = cap.video_id
    world = cap.world()
    objects = [w for w in world if w["category"] not in STRUCTURAL]
    # Frames are pre-rotated upright, so a device rotation flips 1024x768 <-> 768x1024 for a few
    # frames; keep the capture's majority orientation (WT3D needs one image size per video).
    sizes = [cap.size(ts) for ts in cap.timestamps]
    majority = collections.Counter(sizes).most_common(1)[0][0]
    ordinal = np.array([i for i, sz in enumerate(sizes) if sz == majority], np.int64)
    ts_capture0 = int(cap.timestamps[0])
    ts_all = np.array([cap.timestamps[i] for i in ordinal], np.int64)
    F_all, N_all = len(ts_all), len(objects)
    obj_col = {w["id"]: n for n, w in enumerate(objects)}
    counts = collections.Counter()
    counts["frames_dropped_minority_orientation"] = len(sizes) - F_all
    W, H = majority

    # per-frame camera and listing
    K = np.zeros((F_all, 3, 3))
    T = np.zeros((F_all, 4, 4))
    listed = np.zeros((F_all, N_all), bool)
    for f, ts in enumerate(ts_all.tolist()):
        if not cap.has_gt_depth(ts):
            raise ValueError(f"{vid} {ts}: no GT depth / pose (the slim format keeps no ARKit fallback)")
        K[f] = cap.K_gt(ts)
        T[f] = cap.RT(ts)
        for inst in cap.instances(ts):
            if inst["id"] in obj_col:
                listed[f, obj_col[inst["id"]]] = True
            elif inst["category"] in STRUCTURAL:
                counts["listed_structural_skipped"] += 1
            else:
                counts["listed_id_not_in_world"] += 1

    # geometry, 2D boxes, occupancy, presence for all frames x objects
    center = np.zeros((F_all, N_all, 3))
    dims = np.zeros((F_all, N_all, 3))
    Rc = np.broadcast_to(np.eye(3), (F_all, N_all, 3, 3)).copy()
    proj = np.full((F_all, N_all, 4), -1.0)
    trunc = np.full((F_all, N_all, 4), -1.0)
    truncation = np.full((F_all, N_all), -1.0)
    lidar_pts = np.full((F_all, N_all), -1, np.int64)
    visibility = np.full((F_all, N_all), -1.0)
    presence = np.full((F_all, N_all), S.UNKNOWN, np.int8)
    reasons = np.empty((F_all, N_all), object)
    for f, ts in enumerate(ts_all.tolist()):
        for n, obj in enumerate(objects):
            center[f, n], dims[f, n], Rc[f, n] = world_box_to_camera(obj["position"], obj["scale"], obj["R"], T[f])
        p, t, tr = B.box2d_from_3d(center[f], dims[f], Rc[f], K[f], W, H)
        proj[f], trunc[f], truncation[f] = p, t, tr
        in_image = B.box_present(t)
        K_d = np.asarray(cap.K_depth(ts), np.float64)
        depth = cap.gt_depth(ts).astype(np.float64)/1000.0
        for n in range(N_all):
            occ = None
            if in_image[n]:
                occ = depth_occupancy(K_d, depth, center[f, n], dims[f, n], Rc[f, n])
                lidar_pts[f, n] = occ["n_inside"]
                visibility[f, n] = visibility_from(occ)
            presence[f, n], reasons[f, n] = presence_rule(bool(listed[f, n]), bool(in_image[n]), occ)

    results = []
    for part, (a, b) in enumerate(_segments(F_all)):
        video_id = f"ca1m_{vid}" if (a, b) == (0, F_all) else f"ca1m_{vid}_part{part}"
        rows = np.arange(a, b)
        F = len(rows)
        dropped = collections.Counter()
        cand = []
        for n, obj in enumerate(objects):
            if not (presence[rows, n] == S.PRESENT).any():
                dropped["never_listed_in_video" if not listed[rows, n].any() else "listed_only_outside_image"] += 1
                continue
            cand.append(n)
        if not cand:
            counts[f"empty_part_{part}"] += 1
            continue
        arrays_c = _track_arrays(rows, cand, presence, center, dims, Rc, proj, trunc, truncation, lidar_pts, visibility)
        arrays_c["frame_index"] = ordinal[rows]
        prompts = [PR.choose_prompt(arrays_c, col) for col in range(len(cand))]   # shared rule wt3d_prompt_v2
        dropped["unprompted_" + PR.PROMPT_RULE] = sum(p is None for p in prompts)
        # canonical track order: prompted tracks by prompt frame, then unprompted; ties by CA-1M id
        order = sorted(range(len(cand)), key=lambda i: (prompts[i] is None,
                                                        prompts[i]["frame_index"] if prompts[i] else 0,
                                                        objects[cand[i]]["id"]))
        keep = [cand[i] for i in order]
        prompts = [prompts[i] for i in order]
        N = len(keep)
        sub = np.ix_(rows, keep)
        arrays = _track_arrays(rows, keep, presence, center, dims, Rc, proj, trunc, truncation, lidar_pts, visibility)
        arrays["frame_index"] = ordinal[rows]
        arrays["timestamp_s"] = (ts_all[rows] - ts_capture0).astype(np.float64)/1e9
        arrays["K"] = K[rows].astype(np.float32)
        arrays["world_from_camera"] = T[rows].astype(np.float32)

        def depth_maps():
            for ts in ts_all[rows]:
                ts = int(ts)
                yield register_depth(cap.gt_depth(ts), cap.K_depth(ts), cap.K_gt(ts), (H, W))

        depth_rel = Path("wt3d_v1")/DATASET/split/"depth"/f"{video_id}.npz"
        depth_info = D.write_depth_cache(
            root/depth_rel, video_id, ordinal[rows].tolist(), depth_maps(), (H, W),
            source=dict(dataset=DATASET, raw=str(cap.path/"gt_depth.tar"),
                        sensor="FARO laser scan rendered to each frame (gt/depth.png, 512x384 uint16 mm, 0 = invalid)",
                        registration="exact integer nearest upsampling: gt/depth/K = gt/image/K / 2"))
        depth_info["coverage_of_image_support"] = image_support_coverage(root/depth_rel, (H, W))
        # mp4 files holding the stored frames (frame_index = capture ordinal = segment start + frame in file)
        used = sorted({int(cap.frame(int(ts))["segment"]) for ts in ts_all[rows]})
        segments = [dict(path=str((cap.path/cap.segments[k]["file"]).resolve()), first_frame=int(cap.segments[k]["start"]),
                         num_frames=int(cap.segments[k]["end"]) - int(cap.segments[k]["start"])) for k in used]

        tracks = []
        for col, (n, pr) in enumerate(zip(keep, prompts)):
            obj = objects[n]
            tracks.append(dict(
                track_id=col, category_name=obj.get("category"), caption=obj.get("caption"),
                prompt=None if pr is None else dict(pr, has_mask=False),
                rigid=True, symmetry=None, source_ids=dict(ca1m_instance_id=obj["id"]),
                ca1m_world_box=dict(position=obj["position"], scale=obj["scale"], R=obj["R"])))
        med_dt = float(np.median(np.diff(ts_all))/1e9) if F_all > 1 else 0.1
        meta = dict(
            schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=video_id, dataset=DATASET, split=split,
            license=LICENSE, gt_quality="human",
            source=dict(kind="video", segments=segments, capture_dir=str(cap.path.resolve()),
                        codec=cap.ann.get("codec"), annotations_sha256=S.sha256_file(cap.path/"annotations.json"),
                        native_fps=round(1.0/med_dt, 4), time_base="sensor", num_native_frames=len(sizes),
                        width=int(W), height=int(H), t0_ns=ts_capture0,
                        part=[int(a), int(b)] if (a, b) != (0, F_all) else None,
                        frame_index="ordinal position of the frame in the capture (timestamps sorted); frames whose "
                                    "orientation differs from the capture's majority are not stored"),
            camera=dict(model="pinhole", undistorted=True, intrinsics="per_frame", pose="world_from_camera",
                        gravity_world=[0.0, 0.0, 1.0],
                        note="K = gt/image/K (registration intrinsics used for boxes and GT depth); no distortion "
                             "parameters are released, images are used as pinhole"),
            modalities=dict(depth=dict(format=depth_info["format"], path=str(depth_rel), sha256=depth_info["sha256"],
                                       source="gt_laser", mean_coverage=depth_info["mean_coverage"],
                                       frames_with_depth=depth_info["frames_with_depth"])),
            tracks=tracks,
            provenance=dict(
                converter=CONVERTER, git=None, prompt_rule=PR.PROMPT_RULE,
                inputs=dict(capture_dir=str(cap.path.resolve()), slim_converter="scripts/data_prep/ca1m/ca1m_to_video.py",
                            official_repo="https://github.com/apple-aiml-research/ml-cubifyanything"),
                notes=("3D = amodal world.gt box moved to each camera with inv(gt/RT) and CA-1M's per-frame axis "
                       "relabelling; presence 1 = listed in wide/instances.json, 0 = out of view or fully occluded "
                       "by laser GT depth, -1 = otherwise; lidar_pts = GT-depth pixels inside the box; see "
                       "raw/ca1m/RAW_FORMAT_NOTES.md")))
        path = out_dir/"videos"/f"{video_id}.npz"
        info, report = S.write_video(path, meta, arrays, check_files=True, root=root)
        reason_counts = collections.Counter(reasons[sub].ravel().tolist())
        results.append(dict(
            info=dict(info, path=f"videos/{video_id}.npz"), report=report.to_json(), video_id=video_id,
            frames=F, tracks=N, world_objects=N_all, dropped_tracks=dict(dropped),
            presence=report.stats.get("presence_counts"), presence_reasons=dict(reason_counts),
            depth=depth_info, counts=dict(counts),
            object_frames_listed=int(listed[sub].sum()), seconds=time.time() - t_start))
    return results


def _convert_job(args):
    capture_dir, root, out_dir, split = args
    try:
        return convert_capture(capture_dir, root, out_dir, split)
    except Exception as error:  # report, do not lose the other captures
        import traceback

        return [dict(error=repr(error), traceback=traceback.format_exc(), capture=str(capture_dir))]


def capture_list(args):
    """Capture ids of a split: the benchmark selection for val, every non-held-out capture for train."""
    slim = Path(args.slim)/args.split
    if args.videos:
        return [str(v) for v in args.videos], {}
    if args.split == "val":
        sel = json.load(open(Path(args.root)/"raw"/DATASET/"_receipts"/"selection.json"))
        return [str(v) for v in sel["video_ids"]], dict(selection=sel["rule"])
    from wilddet3d.wt3d import heldout as H

    available = sorted(d.name for d in slim.iterdir() if (d/"annotations.json").is_file())
    registry = H.load_registry(Path(args.root)/H.REGISTRY_NAME)
    kept, dropped = H.filter_rows([dict(video_id=f"ca1m_{v}") for v in available], DATASET,
                                  lambda r: H.source_id(DATASET, r["video_id"]), registry)
    ids = [r["video_id"][len("ca1m_"):] for r in kept]
    return ids, dict(selection="every slim train capture with annotations, minus the held-out registry "
                                "(ca1m + arkitscenes alias)",
                     empty_captures_skipped=sorted(d.name for d in slim.iterdir() if d.is_dir() and not (d/"annotations.json").is_file()),
                     held_out=sorted(r["video_id"] for r in dropped))


def cmd_convert(args):
    root = Path(args.root)
    out_dir = root/"wt3d_v1"/DATASET/args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    vids, selection = capture_list(args)
    jobs = [(str(Path(args.slim)/args.split/vid), str(root), str(out_dir), args.split) for vid in vids]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.jobs, len(jobs))) as pool:
        results = [r for rs in pool.imap_unordered(_convert_job, jobs, chunksize=1) for r in rs]
    errors = [r for r in results if "error" in r]
    ok = [r for r in results if "error" not in r]
    for r in errors:
        print("ERROR", r["capture"], r["traceback"], flush=True)
    if not args.videos:  # full split: (re)write the index from every converted video
        S.write_index(out_dir, [r["info"] for r in ok])
    warn = collections.Counter()
    pres = collections.Counter()
    reasons = collections.Counter()
    dropped = collections.Counter()
    for r in ok:
        warn.update(r["report"]["warnings"])
        pres.update(r["presence"] or {})
        reasons.update(r["presence_reasons"])
        dropped.update(r["dropped_tracks"])
    report = dict(
        dataset=DATASET, split=args.split, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        converter=CONVERTER, slim=str(Path(args.slim)/args.split), **selection, num_captures=len(vids),
        num_videos=len(ok), num_errors=len(errors), errors=[dict(capture=r["capture"], error=r["error"]) for r in errors],
        num_tracks=int(sum(r["tracks"] for r in ok)), num_frames=int(sum(r["frames"] for r in ok)),
        num_object_frames=int(sum(r["frames"]*r["tracks"] for r in ok)),
        presence_counts=dict(pres), presence_reasons=dict(reasons),
        presence_rule=("1: listed in wide/instances.json; 0: not listed and outside image / behind camera, or fully "
                       f"occluded by laser GT depth (valid on >= {OCC_MIN_VALID_FRAC:.0%} of silhouette, <= "
                       f"max({OCC_MAX_VISIBLE_PX}, {OCC_MAX_VISIBLE_FRAC:.0%}) pixels inside/behind box, tau "
                       f"{OCC_TAU_M} m); -1: otherwise"),
        validator_warnings=dict(warn), dropped_world_objects=dict(dropped),
        depth=dict(mean_coverage_weighted=float(sum(r["depth"]["mean_coverage"]*r["frames"] for r in ok)/max(1, sum(r["frames"] for r in ok))),
                   image_support_coverage_weighted=float(sum(r["depth"]["coverage_of_image_support"]["mean"]*r["frames"] for r in ok)/max(1, sum(r["frames"] for r in ok))),
                   image_support_coverage_min_frame=float(min((r["depth"]["coverage_of_image_support"]["min"] for r in ok), default=0.)),
                   note="mean_coverage counts the center-pad border as uncovered; image_support_coverage is relative to the image area",
                   frames_with_depth=int(sum(r["depth"]["frames_with_depth"] for r in ok))),
        seconds=time.time() - t0,
        videos=[{k: v for k, v in r.items() if k != "info"} | dict(sha256=r["info"]["sha256"], bytes=r["info"]["bytes"]) for r in ok])
    name = "conversion_report.json" if not args.videos else "conversion_report_partial.json"
    with open(out_dir/name, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("videos", "held_out", "empty_captures_skipped")}, indent=1))
    if errors:
        raise SystemExit(f"{len(errors)} captures failed")


def cmd_visual(args):
    from wilddet3d.eval.track3d import visualize as V

    wt3d_root = Path(args.root)
    split_dir = wt3d_root/"wt3d_v1"/DATASET/args.split
    vis_dir = split_dir/"_visual"
    vis_dir.mkdir(exist_ok=True)
    rows_index = S.read_index(split_dir)
    ids = [r["video_id"] for r in rows_index]
    pick = args.sheets or [ids[i] for i in np.linspace(0, len(ids) - 1, 6).round().astype(int)]
    out = []
    for vid in pick:
        video = S.read_video(split_dir/"videos"/f"{vid}.npz")
        F = video.num_frames
        rows = sorted(set(np.linspace(0, F - 1, 6).round().astype(int).tolist()))
        sheet = V.contact_sheet(video, rows, root=wt3d_root, tile_height=360)
        Image.fromarray(sheet).save(vis_dir/f"{vid}.jpg", quality=88)
        out.append(str(vis_dir/f"{vid}.jpg"))
    for vid in args.gifs or [ids[0], ids[len(ids)//2]]:
        video = S.read_video(split_dir/"videos"/f"{vid}.npz")
        F = video.num_frames
        rows = list(range(0, F, max(1, F//48)))[:48]
        V.write_gif(video, vis_dir/f"{vid}.gif", rows, root=wt3d_root, tile_height=300, fps=4)
        out.append(str(vis_dir/f"{vid}.gif"))
    print("\n".join(out))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd")
    for q in (p, sub.add_parser("visual")):
        q.add_argument("--split", choices=("val", "train"), default="val")
        q.add_argument("--root", "--bench", default=str(S.data_root()), help="WT3D data root; output <root>/wt3d_v1/ca1m/<split>")
        q.add_argument("--slim", default=SLIM, help="slimmed capture directories (<slim>/<split>/<capture>)")
    p.add_argument("--jobs", type=int, default=15)
    p.add_argument("--videos", nargs="*", default=None)
    v = sub.choices["visual"]
    v.add_argument("--sheets", nargs="*", default=None)
    v.add_argument("--gifs", nargs="*", default=None)
    args = p.parse_args(argv)
    if args.cmd == "visual":
        cmd_visual(args)
    else:
        cmd_convert(args)


if __name__ == "__main__":
    main()
