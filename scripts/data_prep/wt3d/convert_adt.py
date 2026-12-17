#!/usr/bin/env python
"""Aria Digital Twin (ADT) -> WT3D-Video v1, every split, one code path (docs/WT3D_DATA.md §4).

Input: the per-sequence video directories written by ``scripts/data_prep/adt/adt_raw_to_video.py``
(+ ``add_gt_valid.py``; ``--adt-root``, default ``$WT3D_RAW_ROOT/adt/video/<seq>/``):
``rgb.mp4`` (H.264 CRF 18, 1408x1408, constant 6 fps, decoded frame i = ``annotations['frames'][i]``),
``depth.tar`` / ``seg.tar`` (``<i:06d>.png`` uint16: camera-Z mm, 0 = invalid / local instance index,
0 = none) and ``annotations.json``. ``--split heldout`` = the 22 sequences of
``raw/adt/_receipts/selection.json``; ``--split train`` = every other sequence (all minus
``heldout.filter_rows`` with the registry). Video id = ``adt_<sequence name>``.

* Frames: only frames with ``gt_valid`` (ADT GT covers the middle of each recording; outside it the
  provider returns data from seconds away). ``frame_index`` = mp4 frame index i (so ``load_frames``
  decodes ``source.path`` directly; 30 Hz source frame = 5 i, checked); ``timestamp_s`` = Aria device
  time minus the first stored frame (``time_base='sensor'``), ``source.nominal_fps = 6`` (fixed-rate clip
  sampling; stored frames have gaps where ``gt_valid`` is false).
* Camera: the mp4 is ATEK's linear (pinhole) camera of the fisheye, rotated 90 deg clockwise, with the
  black fisheye border kept; ``K`` = annotations K (projectaria: pixel centres on integers) with
  cx, cy + 0.5 (WT3D pixel edges on integers), static. ``world_from_camera`` = ``T_world_camera`` (OpenCV
  frame of the rotated linear camera; ADT world, Y up, |t| < 4 m so it is not shifted), gravity_world
  = [0, 1, 0].
* 3D boxes (OBJECT instances): object-frame AABB ``[xmin, xmax, ymin, ymax, zmin, zmax]`` moved to the
  camera with ``T_camera_object = inv(T_world_camera) @ T_world_object`` (static: once; dynamic: per
  frame). Axis relabelling (ONCE per object, from its world rotation at the first stored frame, then kept
  on every frame so the box follows the object; before: per frame): local y (H) = the object axis
  closest to world gravity, pointing down; local x (L) = the first remaining object axis (+ direction);
  local z (W) completes a right-handed frame (det +1). ``dimensions = [W, H, L]``. The 8 corners equal
  the official AABB corners as a point set (checked for every object-frame; ``corner_set_max_err_m``).
  ``valid3D`` where the box centre is in front of the camera (else ``behind_camera``), source ``manual``.
* Presence (complete rendered GT): 1 if the object's instance mask has >= ``MIN_MASK_PX`` pixels, else 0
  (out of view, inside the black border, or fully occluded). ``bbox2D_tight`` = half-open mask box,
  masks stored as ``mask_rle`` (the mask pixel counts / boxes equal ``annotations.visible``, checked);
  ``bbox2D_proj / trunc / truncation`` from the 3D box; ``visibility`` unknown (-1).
* HUMAN instances (``Skeleton_*``, a body mesh driven by the body-tracking skeleton, fingers not
  tracked): 2D-only tracks (masks, presence, ``bbox2D_tight``; no 3D, never promptable).
* Tracks: every OBJECT / HUMAN instance present at least once, except environment shells (OBJECT boxes
  that contain the camera centre in every stored frame: ADT's ``ApartmentEnv`` 'shelter' 13x8x10 m and
  ``LiteOffice_Wall_A`` 'wall' room shells -- in all 236 sequences these two and only these); prompt by the shared rule
  ``wt3d_prompt_v2`` (unprompted tracks are kept with ``prompt = None``). ``track_id`` = the ADT local
  instance index (the value in ``seg.tar``).
* Depth: mm -> m, 0 -> NaN, HUMAN pixels -> NaN (their mesh is inaccurate), then
  ``depth.write_depth_cache``. Check: masked depth points of every object-frame lie inside its box
  (+-2 cm) -- reported per split (``depth_in_box``).

Usage (cwd = repo):
  python scripts/data_prep/wt3d/convert_adt.py --split heldout --root ROOT [--workers 16] [--videos SEQ ...]
  python scripts/data_prep/wt3d/convert_adt.py --split train   --root ROOT --workers 16
  python scripts/data_prep/wt3d/convert_adt.py visual --split heldout --root ROOT [--out DIR] [--sheets ID ...]
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[3])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.wt3d import masks as MK  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.wt3d.protocol import apply_prompt_rule, choose_prompt  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

DATASET = "adt"
CONVERTER = "scripts/data_prep/wt3d/convert_adt.py"
ADT_ROOT = str(Path(os.environ.get("WT3D_RAW_ROOT") or ws("data/raw"))/"adt"/"video")   # adt_raw_to_video.py output
LICENSE = ("Aria Digital Twin dataset license (projectaria.com/datasets/adt): non-commercial research, "
           "no redistribution")
NOMINAL_FPS = 6.0
STRIDE_30HZ = 5
MIN_MASK_PX = 1          # presence = 1 from this many mask pixels (rendered GT: any pixel is visible)
DEPTH_TOL_M = 0.02       # depth-in-box check tolerance
DEPTH_CHECK_MIN_PX = 20  # object-frames with fewer valid masked depth pixels are not scored
WORLD_UP = np.array([0.0, 1.0, 0.0])
MAX_WORKERS = 16
SYMMETRY_RE = re.compile(r"\{axis:\s*\[([^\]]*)\],\s*angleDegree:\s*([-0-9.eE+]+)\}")


# ----------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------
def to_wt3d_K(K_official):
    """projectaria K (pixel centres on integers) -> WT3D K (pixel edges on integers): cx, cy + 0.5."""
    K = np.array(K_official, np.float64)
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return K


def h44(T34):
    T = np.eye(4)
    T[:3, :4] = np.asarray(T34, np.float64)
    return T


def parse_symmetry(text):
    """ADT ``rotational_symmetry`` string -> dict or None (no annotated symmetry axis).

    e.g. ``'isAnnotated = true,  axes = [{axis: [0, 1, 0], angleDegree: 180},]'``. Axes are in the ADT
    object frame (the box local frame is a signed permutation of it, see ``relabel``).
    """
    text = str(text)
    annotated = "isAnnotated = true" in text
    axes = [dict(axis_object=[float(v) for v in a.split(",")], angle_deg=float(g)) for a, g in SYMMETRY_RE.findall(text)]
    if not annotated or not axes:
        return None
    return dict(source="ADT rotational_symmetry", raw=text, axes=axes, frame="ADT object frame",
                note="angle_deg 0 is ADT's encoding for a continuous symmetry about the axis (assumed)")


def aabb_corners_object(aabb):
    """[..., 6] = [xmin, xmax, ymin, ymax, zmin, zmax] -> [..., 8, 3] object-frame corners (any order)."""
    a = np.asarray(aabb, np.float64)
    pick = np.array([[x, 2 + y, 4 + z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    return a[..., pick]


def relabel(R_world_object):
    """[..., 3, 3] object->world rotations -> (Q [..., 3, 3], order [..., 3]).

    Q maps WT3D box-local axes to object axes: local y = the object axis k closest to world gravity,
    pointing down (Q[k, 1] = -sign(up_k)); local x = the first remaining object axis i (Q[i, 0] = 1);
    local z = x cross y (det Q = +1). ``order`` = (i, k, j): object-axis index of local x, y, z, so local
    extents (L, H, W) = object extents[order].
    """
    R = np.asarray(R_world_object, np.float64)
    up = np.einsum("...ji,j->...i", R, WORLD_UP)                     # world up in object coordinates
    k = np.argmax(np.abs(up), -1)
    rest = np.array([[1, 2], [0, 2], [0, 1]])[k]
    i, j = rest[..., 0], rest[..., 1]
    Q = np.zeros(R.shape)
    sign = -np.sign(np.take_along_axis(up, k[..., None], -1)[..., 0])   # |up_k| >= 1/sqrt(3): never 0
    np.put_along_axis(Q[..., 0], i[..., None], 1.0, -1)
    np.put_along_axis(Q[..., 1], k[..., None], sign[..., None], -1)
    Q[..., 2] = np.cross(Q[..., 0], Q[..., 1])
    return Q, np.stack([i, k, j], -1)


def aabb_to_wt3d(aabb, T_camera_object, R_world_object):
    """Object-frame AABB + pose -> (center_cam [..., 3], dimensions [W, H, L], R_cam), WildDet3D boxes.

    ``T_camera_object`` [..., 4, 4]; ``R_world_object`` [..., 3, 3] decides the gravity relabelling.
    """
    a = np.asarray(aabb, np.float64)
    lo, hi = a[..., 0::2], a[..., 1::2]
    centre_o, ext = (lo + hi)/2, hi - lo
    T = np.asarray(T_camera_object, np.float64)
    Q, order = relabel(R_world_object)
    center = np.einsum("...ij,...j->...i", T[..., :3, :3], centre_o) + T[..., :3, 3]
    R_cam = T[..., :3, :3] @ Q
    local = np.take_along_axis(np.broadcast_to(ext, order.shape), order, -1)   # (L, H, W)
    return center, local[..., ::-1].copy(), R_cam


def corner_set_error(aabb, T_camera_object, center, dims, R):
    """Max distance between the official AABB corners (T_co @ corners) and WT3D corners, as point sets."""
    T = np.asarray(T_camera_object, np.float64)
    official = np.einsum("...ij,...kj->...ki", T[..., :3, :3], aabb_corners_object(aabb)) + T[..., None, :3, 3]
    ours = B.corners(center, dims, R)
    d = np.linalg.norm(official[..., :, None, :] - ours[..., None, :, :], axis=-1)
    return np.maximum(d.min(-1).max(-1), d.min(-2).max(-1))


def label_runs(seg):
    """Column-major (COCO RLE order) runs of a label image -> {label: (starts, ends)} (label 0 skipped)."""
    flat = np.ascontiguousarray(np.asarray(seg).T).ravel()
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [flat.size]])
    values = flat[starts]
    order = np.argsort(values, kind="stable")
    values, starts, ends = values[order], starts[order], ends[order]
    split = np.flatnonzero(np.diff(values)) + 1
    out = {}
    for v, s, e in zip(np.split(values, split), np.split(starts, split), np.split(ends, split)):
        if len(v) and int(v[0]) != 0:
            out[int(v[0])] = (s, e)
    return out


def masks_from_seg(seg):
    """Label image [H, W] -> {label: (pixel count, half-open box [x0, y0, x1, y1], compressed RLE counts)}.

    Builds every instance's COCO RLE from one pass over the column-major runs (identical to
    ``masks.encode(seg == label)``).
    """
    H, W = seg.shape
    out = {}
    for label, (s, e) in label_runs(seg).items():
        # COCO counts alternate background / foreground run lengths, starting with background
        counts = np.empty(2*len(s) + 1, np.int64)
        counts[0:-1:2] = s - np.concatenate([[0], e[:-1]])
        counts[1::2] = e - s
        counts[-1] = H*W - e[-1]
        if counts[-1] == 0:
            counts = counts[:-1]
        rle = MK.counts_from_rle(dict(size=[H, W], counts=counts.tolist()), H, W)
        cs, ce = s // H, (e - 1) // H
        ys, ye = s % H, (e - 1) % H
        same = cs == ce
        y0 = int(np.where(same, ys, 0).min())
        y1 = int(np.where(same, ye, H - 1).max())
        out[label] = (int((e - s).sum()), [int(cs.min()), y0, int(ce.max()) + 1, y1 + 1], rle)
    return out


def mp4_packets(path):
    import av
    with av.open(str(path)) as container:
        return sum(1 for packet in container.demux(video=0) if packet.size)


def depth_in_box(depth_m, seg, K, labels, center, dims, R, tol=DEPTH_TOL_M):
    """Masked depth points vs boxes: {label: (valid masked depth pixels, of which inside the box +- tol)}.

    ``labels`` maps seg label -> row of ``center`` / ``dims`` / ``R``; pixel centres at (u + 0.5, v + 0.5).
    """
    lut = np.full(int(seg.max()) + 1, -1, np.int64)
    for label, n in labels.items():
        if label < len(lut):
            lut[label] = n
    rows = lut[seg]
    ys, xs = np.nonzero((rows >= 0) & np.isfinite(depth_m))
    n = rows[ys, xs]
    z = depth_m[ys, xs].astype(np.float64)
    center, dims, R = (np.asarray(x, np.float64) for x in (center, dims, R))
    d = ((xs + 0.5 - K[0, 2])/K[0, 0]*z - center[n, 0], (ys + 0.5 - K[1, 2])/K[1, 1]*z - center[n, 1],
         z - center[n, 2])
    half = dims[:, ::-1]/2 + tol                                    # local extents (L, H, W) / 2 per box
    inside = np.ones(len(n), bool)
    for j in range(3):                                              # local_j = (R^T (p - c))_j
        local = R[n, 0, j]*d[0] + R[n, 1, j]*d[1] + R[n, 2, j]*d[2]
        inside &= np.abs(local) <= half[n, j]
    size = len(center)
    total, hit = np.bincount(n, minlength=size), np.bincount(n, weights=inside, minlength=size)
    return {label: (int(total[r]), int(hit[r])) for label, r in labels.items() if total[r]}


def depth_map(depth_mm, seg, human_labels):
    """uint16 mm camera-Z + label image -> FP32 metres, NaN where 0 (invalid) or on a HUMAN instance."""
    depth_mm = np.asarray(depth_mm)
    if depth_mm.dtype != np.uint16 or np.asarray(seg).shape != depth_mm.shape:
        raise ValueError(f"depth {depth_mm.dtype} {depth_mm.shape} / seg {np.asarray(seg).shape}")
    depth = depth_mm.astype(np.float32)/1000.0
    depth[depth_mm == 0] = np.nan
    if len(human_labels):
        depth[np.isin(seg, np.asarray(human_labels))] = np.nan
    return depth


def read_png(tar, name):
    """uint16 / uint8 PNG member of a tar -> array (cv2: ~2x faster than PIL for 16-bit PNG)."""
    import cv2
    data = np.frombuffer(tar.extractfile(name).read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot decode {name}")
    return image


# ----------------------------------------------------------------------------------------------
# One sequence
# ----------------------------------------------------------------------------------------------
class Sequence:
    """One ``adt_raw_to_video.py`` output directory."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        if not (self.path/".ok").is_file():
            raise ValueError(f"{self.path}: no .ok marker (incomplete conversion)")
        self.ann = json.load(open(self.path/"annotations.json"))
        a = self.ann
        if a.get("stride_30hz") != STRIDE_30HZ or float(a.get("fps", 0)) != NOMINAL_FPS:
            raise ValueError(f"{self.name}: expected 6 fps (stride 5), got {a.get('fps')} / {a.get('stride_30hz')}")
        frames = a["frames"]
        if [f["index"] for f in frames] != list(range(len(frames))):
            raise ValueError(f"{self.name}: frame index is not the mp4 order")
        if any(int(f["source_frame_index"]) != STRIDE_30HZ*int(f["index"]) for f in frames):
            raise ValueError(f"{self.name}: source_frame_index != 5 * index")
        if any("gt_valid" not in f for f in frames):
            raise ValueError(f"{self.name}: no gt_valid (run add_gt_valid.py)")
        self.width, self.height = (int(v) for v in a["image_size"])
        self.instances = {int(k): v for k, v in a["instances"].items()}


def convert_sequence(seq_dir, root, out_dir, split):
    """Convert one ADT sequence -> (index row, note)."""
    t_start = time.time()
    root, out_dir = Path(root), Path(out_dir)
    seq = Sequence(seq_dir)
    a, inst = seq.ann, seq.instances
    vid = f"{DATASET}_{seq.name}"
    W, H = seq.width, seq.height
    stored = [f for f in a["frames"] if f["gt_valid"]]
    if not stored:
        return None, dict(video_id=vid, skipped="no gt_valid frame")
    F = len(stored)
    frame_index = np.array([f["index"] for f in stored], np.int64)
    stamps = np.array([int(f["timestamp_ns"]) for f in stored], np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError(f"{vid}: device timestamps not increasing")
    K = to_wt3d_K(a["K"])
    T_wc = np.stack([h44(f["T_world_camera"]) for f in stored])
    T_cw = np.linalg.inv(T_wc)

    labels_all = sorted(inst)
    objects = [k for k in labels_all if inst[k]["instance_type"] == "OBJECT"]
    humans = [k for k in labels_all if inst[k]["instance_type"] == "HUMAN"]
    other = [k for k in labels_all if k not in objects and k not in humans]
    if other:
        raise ValueError(f"{vid}: unknown instance_type {[inst[k]['instance_type'] for k in other]}")
    missing_box = [k for k in objects if "aabb" not in inst[k]]
    if missing_box:
        raise ValueError(f"{vid}: OBJECT instances without aabb: {missing_box[:5]}")
    cols = objects + humans
    col_of = {k: n for n, k in enumerate(cols)}
    No, N = len(objects), len(cols)

    # ---- 3D boxes of all OBJECT instances in all stored frames
    T_wo = np.zeros((F, No, 4, 4))
    for n, k in enumerate(objects):
        if inst[k]["motion_type"] == "STATIC":
            if "T_world_object" not in inst[k]:
                raise ValueError(f"{vid}: static instance {k} without T_world_object")
            T_wo[:, n] = h44(inst[k]["T_world_object"])
        else:
            for t, f in enumerate(stored):
                T = f["dynamic_T_world_object"].get(str(k))
                if T is None:
                    raise ValueError(f"{vid}: dynamic instance {k} has no pose at frame {f['index']}")
                T_wo[t, n] = h44(T)
    aabb = np.array([inst[k]["aabb"] for k in objects], np.float64).reshape(No, 6)
    T_co = T_cw[:, None] @ T_wo
    # axes named once per object, at the first stored frame, and kept (object-fixed; never per frame)
    center_o, dims_o, R_o = aabb_to_wt3d(np.broadcast_to(aabb, (F, No, 6)), T_co,
                                         np.broadcast_to(T_wo[:1, :, :3, :3], (F, No, 3, 3)))
    corner_err = np.zeros((F, No))
    for t0 in range(0, F, 64):   # chunked: the pairwise corner distances are [F, N, 8, 8, 3]
        sl = slice(t0, t0 + 64)
        corner_err[sl] = corner_set_error(aabb[None], T_co[sl], center_o[sl], dims_o[sl], R_o[sl])
    if No and corner_err.max() > 1e-6:
        raise ValueError(f"{vid}: WT3D corners differ from the ADT AABB corners by {corner_err.max():.2e} m")
    # informational: frames where the gravity-closest object axis changes (objects tipped past 45 deg);
    # the stored labels do not switch there
    _, order = relabel(T_wo[..., :3, :3])
    relabel_switches = int((order[1:] != order[:-1]).any(-1).sum()) if F > 1 else 0
    # environment shells (ADT: ApartmentEnv 'shelter', LiteOffice_Wall_A 'wall'): the camera is inside the box
    cam_o = -np.einsum("...ji,...j->...i", T_co[..., :3, :3], T_co[..., :3, 3])   # camera centre, object frame
    shell = np.all((cam_o >= aabb[:, 0::2]) & (cam_o <= aabb[:, 1::2]), -1).all(0) if No else np.zeros(0, bool)

    arrays = S.empty_track_arrays(F, N)
    valid = np.zeros((F, N), bool)
    valid[:, :No] = center_o[..., 2] > 0
    arrays["center_cam"][:, :No] = center_o
    arrays["dimensions"][:, :No] = dims_o
    arrays["R_cam"][:, :No] = R_o
    arrays["valid3D"] = valid
    arrays["valid3D_components"] = np.repeat(valid[..., None], 4, -1)
    arrays["box3d_source"] = np.where(valid, S.SOURCE["manual"], S.SOURCE["none"]).astype(np.uint8)
    arrays["behind_camera"][:, :No] = ~valid[:, :No]
    if No:
        proj, trunc, truncation = B.box2d_from_3d(center_o, dims_o, R_o, K, W, H)
        v = valid[:, :No]
        arrays["bbox2D_proj"][:, :No] = np.where(v[..., None], proj, -1)
        arrays["bbox2D_trunc"][:, :No] = np.where(v[..., None], trunc, -1)
        arrays["truncation"][:, :No] = np.where(v, truncation, -1)

    # ---- masks / presence / tight boxes from seg.tar (checked against annotations.visible)
    mask_px = np.zeros((F, N), np.int64)
    mask_entries = {}
    with tarfile.open(seq.path/"seg.tar") as seg_tar:
        for t, f in enumerate(stored):
            seg = read_png(seg_tar, f"{f['index']:06d}.png")
            if seg.shape != (H, W):
                raise ValueError(f"{vid}: seg frame {f['index']} has shape {seg.shape}")
            found = masks_from_seg(seg)
            expected = {int(k): v for k, v in f["visible"].items()}
            if {k: [c, *b] for k, (c, b, _) in found.items()} != expected:
                raise ValueError(f"{vid}: seg.tar frame {f['index']} disagrees with annotations.visible")
            for k, (count, box, rle) in found.items():
                if k not in col_of:
                    raise ValueError(f"{vid}: seg label {k} is not an instance")
                n = col_of[k]
                mask_px[t, n] = count
                mask_entries[(t, n)] = (box, rle)
    present = mask_px >= MIN_MASK_PX
    arrays["presence"] = np.where(present, S.PRESENT, S.ABSENT).astype(np.int8)
    for (t, n), (box, _) in mask_entries.items():
        if present[t, n]:
            arrays["bbox2D_tight"][t, n] = box

    # ---- tracks: every instance present at least once
    keep = [n for n in range(N) if present[:, n].any() and not (n < No and shell[n])]
    dropped = collections.Counter()
    for n in range(N):
        if n < No and shell[n]:
            dropped["environment_shell"] += 1
        elif n not in keep:
            dropped["never_visible_" + inst[cols[n]]["instance_type"].lower()] += 1
    if not keep:
        return None, dict(video_id=vid, skipped="no instance is ever visible", dropped=dict(dropped))
    arrays["frame_index"] = frame_index
    prompts = {n: choose_prompt(arrays, n) for n in keep}
    keep.sort(key=lambda n: (prompts[n] is None, prompts[n]["frame_index"] if prompts[n] else 0, cols[n]))
    remap = {n: c for c, n in enumerate(keep)}
    arrays = {k: v[:, keep] for k, v in arrays.items() if k != "frame_index"}
    arrays["mask_rle"], arrays["mask_index"] = MK.pack(
        [(t, remap[n], rle) for (t, n), (_, rle) in mask_entries.items() if n in remap and present[t, n]])
    arrays.update(frame_index=frame_index, timestamp_s=(stamps - stamps[0]).astype(np.float64)/1e9,
                  K=K.astype(np.float32), world_from_camera=T_wc.astype(np.float32))

    # ---- depth: mm -> m, invalid / HUMAN pixels -> NaN; depth-in-box check on the way
    obj_cols = {k: col_of[k] for k in objects}
    human_labels = np.array(humans, np.int64)
    check = dict(points=0, inside=0, scored=0, ge99=0, ge90=0, fractions=[], worst=[], tiny=collections.Counter())

    def depth_maps():
        with tarfile.open(seq.path/"depth.tar") as dtar, tarfile.open(seq.path/"seg.tar") as star:
            for t, f in enumerate(stored):
                raw = read_png(dtar, f"{f['index']:06d}.png")
                seg = read_png(star, f"{f['index']:06d}.png")
                if raw.shape != (H, W) or raw.dtype != np.uint16:
                    raise ValueError(f"{vid}: depth frame {f['index']} is {raw.shape} {raw.dtype}")
                depth = depth_map(raw, seg, human_labels)
                labels = {k: obj_cols[k] for k in np.unique(seg).tolist() if k in obj_cols and valid[t, obj_cols[k]]}
                if labels:
                    for k, (n_pts, n_in) in depth_in_box(depth, seg, K, labels, center_o[t], dims_o[t], R_o[t]).items():
                        check["points"] += n_pts
                        check["inside"] += n_in
                        px = int(mask_px[t, obj_cols[k]])
                        if px < 64:   # tiny masks: are they real (depth inside the box)?
                            bucket = "1-4" if px < 5 else "5-19" if px < 20 else "20-63"
                            check["tiny"][bucket + "_masks"] += 1
                            check["tiny"][bucket + "_points"] += n_pts
                            check["tiny"][bucket + "_inside"] += n_in
                        if n_pts >= DEPTH_CHECK_MIN_PX:
                            frac = n_in/n_pts
                            check["scored"] += 1
                            check["ge99"] += frac >= 0.99
                            check["ge90"] += frac >= 0.90
                            check["fractions"].append(frac)
                            if frac < 0.9:
                                check["worst"].append((round(frac, 4), int(f["index"]), k, inst[k]["name"], n_pts))
                yield depth

    depth_rel = Path("wt3d_v1")/DATASET/split/"depth"/f"{vid}.npz"
    depth_info = D.write_depth_cache(
        root/depth_rel, vid, frame_index.tolist(), depth_maps(), (H, W),
        source=dict(dataset=DATASET, raw=str((seq.path/"depth.tar").resolve()),
                    sensor="ADT rendered GT depth (digital twin), uint16 mm camera-Z, 0 = invalid",
                    registration="same pixels as rgb.mp4 (ATEK linear camera, nearest undistortion, rotated 90 deg cw)",
                    invalid="0 (incl. the black fisheye border) and every pixel of a HUMAN instance (seg.tar)"))

    # ---- meta
    tracks = []
    for n in keep:
        k = cols[n]
        info = inst[k]
        is_obj = info["instance_type"] == "OBJECT"
        tracks.append(dict(
            track_id=int(k), category_name=info.get("category"), prompt=None,
            rigid=info.get("rigidity_type") == "RIGID", symmetry=parse_symmetry(info.get("rotational_symmetry")),
            source_ids=dict(adt_id=str(info["adt_id"]), name=info.get("name"), prototype_name=info.get("prototype_name"),
                            adt_local_index=int(k)),
            instance_type=info["instance_type"], motion_type=info.get("motion_type"),
            category_uid=info.get("category_uid"),
            aabb_object=info.get("aabb") if is_obj else None,
            note=None if is_obj else "HUMAN: 2D only (mask from a skeleton-driven body mesh, fingers not tracked); no 3D box"))
    rgb = seq.path/"rgb.mp4"
    packets = mp4_packets(rgb)
    if packets != len(a["frames"]):
        raise ValueError(f"{vid}: rgb.mp4 has {packets} packets for {len(a['frames'])} frames")
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=vid, dataset=DATASET, split=split,
        license=LICENSE, gt_quality="human",
        source=dict(kind="video", path=str(rgb.resolve()), sha256=S.sha256_file(rgb), width=W, height=H,
                    native_fps=NOMINAL_FPS, nominal_fps=NOMINAL_FPS, time_base="sensor", codec=a.get("codec"),
                    num_native_frames=len(a["frames"]), sequence=seq.name, t0_ns=int(stamps[0]),
                    stride_30hz=STRIDE_30HZ,
                    frame_index="mp4 frame index i (6 fps); 30 Hz ADT RGB frame = 5 * frame_index; only gt_valid frames stored",
                    timestamp="Aria device time (annotations timestamp_ns) minus the first stored frame",
                    gt_valid_frames=F, gt_valid_range=a.get("gt_valid_range"),
                    skeleton_variant=a.get("skeleton_variant")),
        camera=dict(model="pinhole", undistorted=True, intrinsics="static", pose="world_from_camera",
                    gravity_world=WORLD_UP.tolist(), world="ADT scene frame (meters, +Y up), not shifted",
                    K_official=a["K"], T_device_camera=a.get("T_device_camera"),
                    note=("ATEK linear camera of the Aria fisheye (fx = fisheye fx), rotated 90 deg cw; black fisheye "
                          "border kept in the image; K = official K with cx, cy + 0.5 (WT3D pixel edges)")),
        tracks=tracks,
        modalities=dict(depth=dict(format=depth_info["format"], path=str(depth_rel), sha256=depth_info["sha256"],
                                   source="adt_rendered_gt", mean_coverage=depth_info["mean_coverage"],
                                   frames_with_depth=depth_info["frames_with_depth"])),
        provenance=dict(
            axis_naming='track_fixed_v1',
            converter=CONVERTER, git=_git_head(), sequence_dir=str(seq.path.resolve()),
            annotations_sha256=S.sha256_file(seq.path/"annotations.json"),
            producer="scripts/data_prep/adt/adt_raw_to_video.py + add_gt_valid.py",
            ok_record=json.loads((seq.path/".ok").read_text()),
            boxes=("T_co = inv(T_world_camera) @ T_world_object; AABB centre/extents in the object frame; local y = "
                   "object axis closest to world gravity (+Y up) pointing down, x = first remaining object axis, "
                   "z = x cross y; dimensions [W, H, L]"),
            presence_rule=f"1 if instance mask >= {MIN_MASK_PX} px (seg.tar), else 0",
            corner_set_max_err_m=float(corner_err.max()) if No else 0.0,
            dynamic_relabel_switches=relabel_switches,
            dropped_tracks=dict(dropped),
            environment_shells=[inst[objects[n]]["name"] for n in range(No) if shell[n]]))
    meta, arrays, unprompted = apply_prompt_rule(meta, arrays)   # wt3d_prompt_v2, unprompted kept
    info, report = S.write_video(out_dir/"videos"/f"{vid}.npz", meta, arrays, check_files=True, root=root)
    pres = arrays["presence"]
    types = [t["instance_type"] for t in meta["tracks"]]
    hum = np.array([t == "HUMAN" for t in types])
    fr = np.array(check["fractions"])
    note = dict(
        video_id=vid, sequence=seq.name, frames=F, frames_total=len(a["frames"]), tracks=len(types),
        object_tracks=int((~hum).sum()), human_tracks=int(hum.sum()),
        prompted=int(sum(t["prompt"] is not None for t in meta["tracks"])), unprompted=len(unprompted),
        dynamic_object_tracks=int(sum(t["motion_type"] == "DYNAMIC" and t["instance_type"] == "OBJECT" for t in meta["tracks"])),
        presence={str(v): int((pres == v).sum()) for v in (1, 0, -1)},
        presence_humans={str(v): int((pres[:, hum] == v).sum()) for v in (1, 0, -1)},
        masks=int(len(arrays["mask_index"])), dropped=dict(dropped), warnings=dict(report.warnings),
        warning_examples=report.examples, stats=report.stats,
        corner_set_max_err_m=float(corner_err.max()) if No else 0.0, dynamic_relabel_switches=relabel_switches,
        depth=dict(mean_coverage=depth_info["mean_coverage"], frames_with_depth=depth_info["frames_with_depth"],
                   bytes=depth_info["bytes"]),
        depth_in_box=dict(points=check["points"], inside=check["inside"], scored_object_frames=check["scored"],
                          ge99=int(check["ge99"]), ge90=int(check["ge90"]),
                          median=float(np.median(fr)) if len(fr) else None,
                          p1=float(np.percentile(fr, 1)) if len(fr) else None,
                          tiny_masks=dict(check["tiny"]), worst=sorted(check["worst"])[:20]),
        bytes=info["bytes"], seconds=round(time.time() - t_start, 1))
    return dict(info, path=f"videos/{vid}.npz"), note


_GIT = None


def _git_head():
    global _GIT
    if _GIT is None:
        try:
            _GIT = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip() + " (+ uncommitted converter)"
        except Exception:
            _GIT = "unknown"
    return _GIT


def _work(args):
    seq_dir, root, out_dir, split = args
    try:
        return seq_dir, convert_sequence(seq_dir, root, out_dir, split), None
    except Exception as error:   # reported; the other sequences continue
        return seq_dir, (None, None), f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=6)}"


# ----------------------------------------------------------------------------------------------
# Split selection, run, report
# ----------------------------------------------------------------------------------------------
def sequence_list(split, adt_root, wt3d_root):
    """(sequence names, selection record) of a split."""
    from wilddet3d.wt3d import heldout as HO
    adt_root, wt3d_root = Path(adt_root), Path(wt3d_root)
    available = sorted(d.name for d in adt_root.iterdir() if (d/"annotations.json").is_file())
    sel = json.loads((wt3d_root/"raw"/DATASET/"_receipts"/"selection.json").read_text())
    heldout = sorted(sel["official_heldout_ids"])
    if split == "heldout":
        missing = sorted(set(heldout) - set(available))
        if missing:
            raise SystemExit(f"held-out sequences missing under {adt_root}: {missing}")
        return heldout, dict(rule=sel["rule"], selection=str(wt3d_root/"raw"/DATASET/"_receipts"/"selection.json"),
                             N=len(available), K=len(heldout))
    registry = HO.load_registry(wt3d_root/HO.REGISTRY_NAME)
    kept, held = HO.filter_rows([dict(video_id=f"{DATASET}_{s}") for s in available], DATASET,
                                lambda r: HO.source_id(DATASET, r["video_id"]), registry)
    names = [r["video_id"][len(DATASET) + 1:] for r in kept]
    stray = sorted(set(names) & set(heldout))
    if stray:
        raise SystemExit(f"registry does not hold out every selected sequence: {stray}")
    return names, dict(rule="every ADT sequence minus the held-out registry", N=len(available), K=len(names),
                       held_out=sorted(r["video_id"] for r in held))


def summarize(notes, rows, failures, selection, args, seconds):
    ok = [n for n in notes if "stats" in n]
    cnt = lambda key: dict(sum((collections.Counter(n.get(key) or {}) for n in ok), collections.Counter()))  # noqa: E731
    dib = [n["depth_in_box"] for n in ok]
    tiny = collections.Counter()
    for d in dib:
        tiny.update(d["tiny_masks"])
    scored = sum(d["scored_object_frames"] for d in dib)
    return dict(
        dataset=DATASET, split=args.split, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        converter=CONVERTER, git=_git_head(), adt_root=str(args.adt_root), selection=selection,
        videos=len(rows), failures=failures, skipped=[n for n in notes if n.get("skipped")],
        frames=sum(n["frames"] for n in ok), frames_total_in_mp4=sum(n["frames_total"] for n in ok),
        tracks=sum(n["tracks"] for n in ok), object_tracks=sum(n["object_tracks"] for n in ok),
        human_tracks=sum(n["human_tracks"] for n in ok), dynamic_object_tracks=sum(n["dynamic_object_tracks"] for n in ok),
        prompted_tracks=sum(n["prompted"] for n in ok), unprompted_tracks=sum(n["unprompted"] for n in ok),
        object_frames_with_3d=sum(n["stats"].get("object_frames_with_3d", 0) for n in ok),
        masks=sum(n["masks"] for n in ok),
        presence_counts=cnt("presence"), presence_counts_humans=cnt("presence_humans"),
        presence_rule=f"1 if instance mask >= {MIN_MASK_PX} px else 0 (rendered GT is complete; no -1)",
        dropped_instances=cnt("dropped"), validator_warnings=cnt("warnings"),
        corner_set_max_err_m=max((n["corner_set_max_err_m"] for n in ok), default=0.0),
        dynamic_relabel_switches=sum(n["dynamic_relabel_switches"] for n in ok),
        depth_in_box=dict(tolerance_m=DEPTH_TOL_M, min_points=DEPTH_CHECK_MIN_PX,
                          points=sum(d["points"] for d in dib), inside=sum(d["inside"] for d in dib),
                          point_fraction_inside=sum(d["inside"] for d in dib)/max(1, sum(d["points"] for d in dib)),
                          scored_object_frames=scored,
                          object_frames_ge99=sum(d["ge99"] for d in dib), object_frames_ge90=sum(d["ge90"] for d in dib),
                          object_frames_ge99_fraction=sum(d["ge99"] for d in dib)/max(1, scored),
                          tiny_masks=dict(tiny),
                          worst=sorted([(w, n["video_id"]) for n in ok for w in n["depth_in_box"]["worst"]])[:30]),
        depth=dict(format="wildtrack_native_centerpad_depth_v2",
                   mean_coverage_weighted=float(sum(n["depth"]["mean_coverage"]*n["frames"] for n in ok)/max(1, sum(n["frames"] for n in ok))),
                   frames_with_depth=sum(n["depth"]["frames_with_depth"] for n in ok),
                   bytes=sum(n["depth"]["bytes"] for n in ok)),
        video_bytes=sum(n["bytes"] for n in ok), seconds=round(seconds, 1),
        seconds_per_video=dict(median=float(np.median([n["seconds"] for n in ok])) if ok else None,
                               max=float(max((n["seconds"] for n in ok), default=0))),
        per_video={n["video_id"]: {k: n[k] for k in ("frames", "tracks", "human_tracks", "prompted", "presence",
                                                     "warnings", "warning_examples", "depth_in_box", "seconds", "bytes")}
                   for n in ok})


def cmd_convert(args):
    root = Path(args.root)
    split_dir = root/"wt3d_v1"/DATASET/args.split
    (split_dir/"videos").mkdir(parents=True, exist_ok=True)
    names, selection = sequence_list(args.split, args.adt_root, args.root)
    if args.videos:
        unknown = sorted(set(args.videos) - set(names))
        if unknown:
            raise SystemExit(f"not in split {args.split}: {unknown}")
        names = list(args.videos)
    jobs = [(str(Path(args.adt_root)/s), str(root), str(split_dir), args.split) for s in names]
    started = time.time()
    rows, notes, failures = [], [], []
    with ProcessPoolExecutor(max(1, min(args.workers, MAX_WORKERS, len(jobs)))) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures)):
            seq_dir, (row, note), error = fut.result()
            if error:
                failures.append(dict(sequence=Path(seq_dir).name, error=error))
                print("FAILED", seq_dir, error, flush=True)
                continue
            notes.append(note)
            if row:
                rows.append(row)
            print(f"{k + 1}/{len(jobs)} {note['video_id']} frames={note.get('frames')} tracks={note.get('tracks')} "
                  f"warnings={note.get('warnings')} {note.get('seconds')}s total={time.time() - started:.0f}s", flush=True)
            free_gb = shutil.disk_usage(root).free/1e9
            if free_gb < args.min_free_gb:
                for f in futures:
                    f.cancel()
                raise SystemExit(f"disk guard: {free_gb:.0f} GB free under {root} (< {args.min_free_gb} GB)")
    if args.videos:   # partial run: merge into the existing index
        old = S.read_index(split_dir) if (split_dir/"index.jsonl").is_file() else []
        new_ids = {r["video_id"] for r in rows}
        rows = [r for r in old if r["video_id"] not in new_ids and (split_dir/r["path"]).is_file()] + rows
    S.write_index(split_dir, rows)
    report = summarize(notes, rows, failures, selection, args, time.time() - started)
    name = "conversion_report_partial.json" if args.videos else "conversion_report.json"
    (split_dir/name).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ("per_video", "selection")}, indent=1))
    return 1 if failures else 0


def cmd_visual(args):
    """Contact sheets (``visualize.contact_sheet``) + mask overlays of a converted split."""
    import cv2

    from wilddet3d.eval.track3d import visualize as V
    from wilddet3d.wt3d.frames import load_frames

    root = Path(args.root)
    split_dir = root/"wt3d_v1"/DATASET/args.split
    out = Path(args.out) if args.out else split_dir/"_visual"
    out.mkdir(parents=True, exist_ok=True)
    ids = [r["video_id"] for r in S.read_index(split_dir)]
    pick = args.sheets or [ids[i] for i in np.linspace(0, len(ids) - 1, 3).round().astype(int)]
    written = []
    for vid in pick:
        video = S.read_video(split_dir/"videos"/f"{vid}.npz")
        F = video.num_frames
        present = (video.arrays["presence"] == S.PRESENT).sum(1)
        rows = sorted(set(np.linspace(0, F - 1, 4).round().astype(int).tolist()) | {int(np.argmax(present))})
        sheet = V.contact_sheet(video, rows, root=root, tile_height=args.tile_height)
        cv2.imwrite(str(out/f"{vid}.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(str(out/f"{vid}.jpg"))
        # masks: every stored mask of these frames tinted with its track colour, mask box in white
        tiles = []
        for row, image in zip(rows, load_frames(video, rows, root=root)):
            canvas = image.astype(np.float32)
            for col, track in enumerate(video.meta["tracks"]):
                m = MK.unpack(video, row, col)
                if m is None:
                    continue
                canvas[m] = 0.45*canvas[m] + 0.55*np.array(V.track_color(track["track_id"]), np.float32)
            canvas = canvas.astype(np.uint8)
            for col in range(video.num_tracks):
                if video.arrays["presence"][row, col] == S.PRESENT:
                    V.draw_box2d(canvas, video.arrays["bbox2D_tight"][row, col], (255, 255, 255), 1)
            tiles.append(cv2.resize(canvas, (args.tile_height, args.tile_height)))
        cv2.imwrite(str(out/f"{vid}_masks.jpg"), np.concatenate(tiles, 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(str(out/f"{vid}_masks.jpg"))
    print("\n".join(written))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    for q in (p, sub.add_parser("visual")):
        q.add_argument("--split", choices=("heldout", "train"), default="heldout")
        q.add_argument("--root", "--bench", default=str(S.data_root()), help="WT3D root; output <root>/wt3d_v1/adt/<split>")
        q.add_argument("--adt-root", default=ADT_ROOT, help="adt_raw_to_video.py output (<adt-root>/<sequence>/)")
    p.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"processes (at most {MAX_WORKERS})")
    p.add_argument("--videos", nargs="*", default=None, help="sequence names (partial run, merged into the index)")
    p.add_argument("--min-free-gb", type=float, default=200.0)
    v = sub.choices["visual"]
    v.add_argument("--sheets", nargs="*", default=None)
    v.add_argument("--out", default=None)
    v.add_argument("--tile-height", type=int, default=480)
    args = p.parse_args(argv)
    return cmd_visual(args) if args.cmd == "visual" else cmd_convert(args)


if __name__ == "__main__":
    raise SystemExit(main())
