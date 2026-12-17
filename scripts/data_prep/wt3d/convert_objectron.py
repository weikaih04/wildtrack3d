"""Objectron (raw public GCS files) -> WT3D-Video v1 (gt_quality = human).

Raw input (``download_objectron.py``; layout and conventions in
``WT3D_ROOT/raw/objectron/RAW_FORMAT_NOTES.md``): ``annotations/<class>/batch-i/j.pbdata``
(Sequence proto), ``videos/<class>/batch-i/j/geometry.pbdata`` (AR metadata, timestamps) and
``videos/<class>/batch-i/j/video.MOV``.

Conventions (each verified numerically in phase 1, see RAW_FORMAT_NOTES.md):
* Image: the decoded, display-rotated portrait frame (1440 x 1920; OpenCV/FFmpeg auto-rotation),
  i.e. the landscape ARKit sensor image rotated 90 deg clockwise. Frame index = decode index =
  ``FrameAnnotation.frame_id`` (checked by image-content epipolar test on all 135 videos).
* Camera: ARKit camera (x right, y up, z back, landscape) -> OpenCV portrait camera with
  ``x_p = y_a, y_p = x_a, z_p = -z_a``; per-frame K from the stored landscape intrinsics:
  ``[[fy, 0, 1440 - cy - 0.5], [0, fx, cx + 0.5], [0, 0, 1]]`` (continuous pixels; equals
  Omni3D's K to 1e-4 and the stored OpenGL projection matrix exactly).
* Box: centre = official keypoint 0; ``dimensions [W, H, L] = Object.scale [sx, sy, sz]``;
  WildDet3D local axes ``x = z_obj, y = -y_obj, z = x_obj`` (Omni3D's own Objectron mapping, all
  513 overlapping Omni3D boxes); rotation = least-squares cuboid through the 8 official corner
  keypoints (exact for rectangular boxes; bike/laptop annotations are sheared parallelepipeds
  and some laptops are left-handed: their local y is negated first, which keeps the corner set).
* Time: ``ARFrame.timestamp`` of geometry.pbdata (annotation timestamps are all 0 and the bike
  videos carry synthetic 25 fps PTS); ``time_base = 'sensor'``.
* Presence: 1 if the box centre is in front of the camera and projects strictly inside the
  image (the official Objectron eval rule, whose ``visibility`` term is 0 in every raw file);
  0 if no part of the box projects into the image (or it is entirely behind the near plane);
  otherwise -1.  Frames with ARKit tracking state != NORMAL are ``ignore``.
* Prompt: shared rule ``wt3d_prompt_v2`` (``protocol.choose_prompt``; no tight boxes, so the
  prompt box is ``bbox2D_trunc``); tracks without an eligible frame are dropped and reported.
* Frames: every ``stride``-th native frame (default 3: 30 fps -> 10 fps), written once as JPEG to
  ``WT3D_ROOT/raw/objectron/frames/<class>/batch-i/j/<frame:06d>.jpg`` (``source.kind = 'frames'``).

Only numpy/scipy/cv2 and ``wilddet3d.eval.track3d`` are used; the three protobuf messages are
read by the small wire-format decoder below (no generated code, no protobuf dependency).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import protocol as P  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402

CONVERTER = 'scripts/data_prep/wt3d/convert_objectron.py'
DATASET = 'objectron'
LICENSE = ('Objectron: Computational Use of Data Agreement v1.0 (C-UDA-1.0), '
           'github.com/google-research-datasets/Objectron')
CLASSES = ('bike', 'book', 'bottle', 'camera', 'cereal_box', 'chair', 'cup', 'laptop', 'shoe')
OMNI3D_NAME = {'bike': 'bicycle', 'book': 'books', 'bottle': 'bottle', 'camera': 'camera',
               'cereal_box': 'cereal box', 'chair': 'chair', 'cup': 'cup', 'laptop': 'laptop',
               'shoe': 'shoes'}
SENSOR_HW = (1440, 1920)          # landscape ARKit image (height, width)
IMAGE_HW = (1920, 1440)           # displayed portrait frame (height, width)
NOMINAL_FPS = 30.0
TRACKING_NORMAL = 3               # ARCamera.TrackingState.NORMAL
JPEG_QUALITY = 95
SHEAR_TOL_DEG = 0.1               # annotation rotation columns deviating more than this are sheared
# ARKit landscape camera -> OpenCV camera of the portrait frame (90 deg clockwise display).
A_P = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
# Objectron local (x, y, z) -> WildDet3D local (x = L, y = H, z = W): x = z_o, y = -y_o, z = x_o.
M_OBJ_TO_WD = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
# Local signs of Objectron keypoints 1..8 (objectron/dataset/box.py UNIT_BOX * 2).
OBJ_SIGNS = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                      [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], np.float64)


# --------------------------------------------------------------------------- protobuf wire format
def _varint(buf, i):
    result = shift = 0
    while True:
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, i
        shift += 7


def _fields(buf):
    """Protobuf message bytes -> {field_number: [(wire_type, value), ...]} (one level)."""
    buf = memoryview(buf)
    out, i, n = {}, 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = bytes(buf[i:i+8]), i+8
        elif wire == 2:
            length, i = _varint(buf, i)
            value, i = buf[i:i+length], i+length
        elif wire == 5:
            value, i = bytes(buf[i:i+4]), i+4
        else:
            raise ValueError(f'unsupported protobuf wire type {wire}')
        if i > n:
            raise ValueError('truncated protobuf message')
        out.setdefault(number, []).append((wire, value))
    return out


def _floats(entries):
    """Repeated float (packed or not) -> list of float."""
    out = []
    for wire, value in entries or ():
        if wire == 2:
            out.extend(struct.unpack(f'<{len(value)//4}f', bytes(value)))
        elif wire == 5:
            out.append(struct.unpack('<f', value)[0])
        else:
            raise ValueError('float field with unexpected wire type')
    return out


def _float(entries, default=0.):
    return struct.unpack('<f', entries[-1][1])[0] if entries else default


def _double(entries, default=0.):
    return struct.unpack('<d', entries[-1][1])[0] if entries else default


def _int(entries, default=0):
    if not entries:
        return default
    value = entries[-1][1]
    return value - (1 << 64) if value >= 1 << 63 else value


def _string(entries):
    return bytes(entries[-1][1]).decode('utf-8') if entries else ''


def parse_camera(buf):
    """ARCamera (a_r_capture_metadata.proto) -> dict of numpy arrays (row-major as stored)."""
    f = _fields(buf)
    return dict(tracking_state=_int(f.get(1), 1),  # proto2 default UNAVAILABLE = 1
                transform=np.array(_floats(f.get(3)), np.float64).reshape(4, 4),
                width=_int(f.get(5)), height=_int(f.get(6)),
                intrinsics=np.array(_floats(f.get(7)), np.float64).reshape(3, 3),
                projection=np.array(_floats(f.get(8)), np.float64).reshape(4, 4),
                view=np.array(_floats(f.get(9)), np.float64).reshape(4, 4))


def _point(buf, n=3):
    f = _fields(buf)
    return [_float(f.get(k + 1)) for k in range(n)]


def parse_object(buf):
    f = _fields(buf)
    keypoints = [_point(v, 3) for _, v in f.get(7, [])]
    return dict(id=_int(f.get(1)), category=_string(f.get(2)), type=_int(f.get(3)),
                rotation=np.array(_floats(f.get(4)), np.float64).reshape(3, 3),
                translation=np.array(_floats(f.get(5)), np.float64),
                scale=np.array(_floats(f.get(6)), np.float64),
                keypoints=np.array(keypoints, np.float64).reshape(-1, 3), method=_int(f.get(8)))


def parse_object_annotation(buf):
    f = _fields(buf)
    ids, p3d, p2d = [], [], []
    for _, kp in f.get(2, []):
        k = _fields(kp)
        ids.append(_int(k.get(1)))
        p3d.append(_point(k[2][-1][1], 3) if 2 in k else [0., 0., 0.])
        p2d.append(_point(k[3][-1][1], 3) if 3 in k else [0., 0., 0.])
    return dict(object_id=_int(f.get(1)), visibility=_float(f.get(3)), keypoint_ids=ids,
                p3d=np.array(p3d, np.float64).reshape(-1, 3), p2d=np.array(p2d, np.float64).reshape(-1, 3))


def parse_frame_annotation(buf):
    f = _fields(buf)
    return dict(frame_id=_int(f.get(1)),
                annotations=[parse_object_annotation(v) for _, v in f.get(2, [])],
                camera=parse_camera(f[3][-1][1]) if 3 in f else None,
                timestamp=_double(f.get(4)),
                plane_center=_floats(f.get(5)), plane_normal=_floats(f.get(6)))


def parse_sequence(data):
    """annotation .pbdata (annotation_data.proto Sequence) -> dict(objects, frames)."""
    f = _fields(data)
    return dict(objects=[parse_object(v) for _, v in f.get(1, [])],
                frames=[parse_frame_annotation(v) for _, v in f.get(2, [])])


def parse_geometry(data):
    """geometry.pbdata = [uint32 LE length][ARFrame] ... -> list of dict(timestamp, camera)."""
    data = memoryview(data)
    out, i = [], 0
    while i < len(data):
        (length,) = struct.unpack('<I', data[i:i+4])
        f = _fields(data[i+4:i+4+length])
        i += 4+length
        out.append(dict(timestamp=_double(f.get(1)),
                        camera=parse_camera(f[4][-1][1]) if 4 in f else None,
                        has_depth=2 in f))
    return out


# --------------------------------------------------------------------------------------- geometry
def portrait_K(K_landscape, sensor_height=SENSOR_HW[0]):
    """Stored landscape intrinsics (pixel centres at integers) -> portrait K (continuous pixels)."""
    K = np.asarray(K_landscape, np.float64)
    fx, fy, cx, cy = K[..., 0, 0], K[..., 1, 1], K[..., 0, 2], K[..., 1, 2]
    out = np.zeros(K.shape)
    out[..., 0, 0], out[..., 0, 2] = fy, sensor_height - cy - .5
    out[..., 1, 1], out[..., 1, 2] = fx, cx + .5
    out[..., 2, 2] = 1.
    return out


def arkit_to_cv(points):
    """ARKit landscape camera points [..., 3] -> OpenCV portrait camera points."""
    return np.asarray(points, np.float64) @ A_P.T


def world_from_camera_cv(transform):
    """ARCamera.transform (world <- ARKit camera, row-major) -> world <- OpenCV portrait camera."""
    T = np.array(transform, np.float64).copy()
    T[..., :3, :3] = T[..., :3, :3] @ A_P
    T[..., 3, :] = (0., 0., 0., 1.)  # stored float32 row is e.g. 0.999999
    return T


def _polar(M):
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def objectron_axes(corners_cv):
    """8 official corners (keypoints 1..8, any frame) -> (unit local axes as columns, extents)."""
    c = np.asarray(corners_cv, np.float64)
    axes = np.stack([c[OBJ_SIGNS[:, d] > 0].mean(0) - c[OBJ_SIGNS[:, d] < 0].mean(0)
                     for d in range(3)], 1)
    extent = np.linalg.norm(axes, axis=0)
    return axes/extent, extent


def fit_box(p3d_arkit, scale):
    """Official 9 keypoints (ARKit camera) + Object.scale -> (center_cam, dims [W,H,L], R_cam, info).

    R_cam is the rotation of the least-squares cuboid (edge lengths = scale) through the 8
    official corners, expressed in WildDet3D local axes; info has the shear angle (deg) of the
    official box, whether its frame was left-handed and the WildDet3D-ordered official corners.
    """
    P = arkit_to_cv(p3d_arkit)
    U, _ = objectron_axes(P[1:])
    improper = bool(np.linalg.det(U) < 0)
    if improper:
        U = U @ np.diag([1., -1., 1.])
    scale = np.asarray(scale, np.float64)
    R_obj = _polar(U @ np.diag(scale**2))
    singular = np.linalg.svd(U, compute_uv=False)
    shear = float(np.degrees(np.arccos(np.clip(np.abs(
        np.array([U[:, 0] @ U[:, 1], U[:, 1] @ U[:, 2], U[:, 0] @ U[:, 2]])), 0, 1)).min()))
    info = dict(improper=improper, shear_deg=90.-shear, condition=float(singular.max()/singular.min()))
    return P[0], scale.copy(), R_obj @ M_OBJ_TO_WD, info


def annotation_shear_deg(rotation):
    """Largest deviation from 90 deg between the columns of an Object.rotation (0 = rectangular)."""
    U = np.asarray(rotation, np.float64)
    U = U/np.linalg.norm(U, axis=0)
    dots = np.abs([U[:, 0] @ U[:, 1], U[:, 1] @ U[:, 2], U[:, 0] @ U[:, 2]])
    return float(90. - np.degrees(np.arccos(np.clip(dots, 0, 1))).min())


def wd_corner_to_keypoint():
    """WildDet3D corner i (``boxes.CORNER_SIGNS`` order) -> Objectron keypoint index (1..8)."""
    out = []
    for s in B.CORNER_SIGNS:
        sx, sy, sz = s[2], -s[1], s[0]           # Objectron local signs of WildDet3D corner
        out.append(1 + 4*int(sx > 0) + 2*int(sy > 0) + int(sz > 0))
    return np.array(out)


def presence_rule(center_cam, bbox_trunc, K, width, height, near=B.NEAR_PLANE):
    """[...]: 1 centre in front and inside the image, 0 nothing in the image, -1 otherwise."""
    center = np.asarray(center_cam, np.float64)
    z = center[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uvw = np.einsum('...ij,...j->...i', np.asarray(K, np.float64), center)
        u, v = uvw[..., 0]/uvw[..., 2], uvw[..., 1]/uvw[..., 2]
    inside = (z > near) & (u > 0) & (u < width) & (v > 0) & (v < height)
    out = np.full(z.shape, S.UNKNOWN, np.int8)
    out[~B.box_present(bbox_trunc)] = S.ABSENT
    out[inside & B.box_present(bbox_trunc)] = S.PRESENT
    return out


# -------------------------------------------------------------------------------------- conversion
def video_id_of(vid):
    cls, batch, j = vid.split('/')
    return f'objectron_{cls}_{batch}_{j}'


def frame_rel(vid, frame_index):
    return f'raw/objectron/frames/{vid}/{frame_index:06d}.jpg'


def _receipt(raw, rel):
    path = raw/'_receipts'/(rel + '.json')
    return json.loads(path.read_text()) if path.exists() else {}


def extract_frames(video_path, keep, out_paths, quality=JPEG_QUALITY):
    """Decode (display-rotated) and write the kept frames; returns (decoded count, (H, W))."""
    todo = {k: p for k, p in zip(keep, out_paths) if not Path(p).exists()}
    cap = cv2.VideoCapture(str(video_path))
    if not todo:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        cap.release()
        return count, frame.shape[:2] if ok else None
    index, shape = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        shape = frame.shape[:2]
        if index in todo:
            path = Path(todo[index])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'.{path.name}.tmp.jpg')
            if not cv2.imwrite(str(tmp), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
                raise IOError(f'cannot write {tmp}')
            tmp.replace(path)
        index += 1
    cap.release()
    return index, shape


def convert(vid, raw, wt3d_root, out_dir, stride=3, extract=True):
    cls = vid.split('/')[0]
    seq = parse_sequence((raw/'annotations'/f'{vid}.pbdata').read_bytes())
    geo = parse_geometry((raw/'videos'/vid/'geometry.pbdata').read_bytes())
    n_native = len(seq['frames'])
    if [fr['frame_id'] for fr in seq['frames']] != list(range(n_native)):
        raise ValueError('frame_id is not the annotation index')
    if len(geo) != n_native:
        raise ValueError(f'{len(geo)} AR frames != {n_native} annotated frames')
    keep = list(range(0, n_native, stride))
    paths = [wt3d_root/frame_rel(vid, k) for k in keep]
    decoded, shape = (extract_frames(raw/'videos'/vid/'video.MOV', keep, paths) if extract
                      else (n_native, IMAGE_HW))
    if decoded != n_native or tuple(shape) != IMAGE_HW:
        raise ValueError(f'video has {decoded} frames of {shape}, expected {n_native} of {IMAGE_HW}')
    H, W = IMAGE_HW
    F, objects = len(keep), seq['objects']
    N = len(objects)
    column = {o['id']: j for j, o in enumerate(objects)}
    arrays = S.empty_track_arrays(F, N)
    K = np.zeros((F, 3, 3))
    pose = np.zeros((F, 4, 4))
    times = np.zeros(F)
    tracking = np.zeros(F, int)
    t0 = geo[0]['timestamp']
    diag = dict(max_corner_err_m={}, p2d_err_px=[], shear_deg={},
                improper={}, ann_vs_geo_camera_max=0.)
    perm = wd_corner_to_keypoint()
    for t, k in enumerate(keep):
        fr, g = seq['frames'][k], geo[k]
        cam = fr['camera']
        diag['ann_vs_geo_camera_max'] = max(diag['ann_vs_geo_camera_max'], float(np.abs(
            cam['transform'] - g['camera']['transform']).max()), float(np.abs(
                cam['intrinsics'] - g['camera']['intrinsics']).max()))
        K[t] = portrait_K(cam['intrinsics'])
        pose[t] = world_from_camera_cv(cam['transform'])
        times[t] = g['timestamp'] - t0
        tracking[t] = cam['tracking_state']
        for ann in fr['annotations']:
            j = column[ann['object_id']]
            if ann['keypoint_ids'] != list(range(9)):
                raise ValueError('expected 9 box keypoints with ids 0..8')
            center, dims, R, info = fit_box(ann['p3d'], objects[j]['scale'])
            arrays['center_cam'][t, j], arrays['dimensions'][t, j], arrays['R_cam'][t, j] = center, dims, R
            arrays['valid3D'][t, j] = True
            arrays['valid3D_components'][t, j] = True
            arrays['box3d_source'][t, j] = S.SOURCE['manual']
            # diagnostics against the official keypoints
            official = arkit_to_cv(ann['p3d'][1:])
            ours = B.corners(center, dims, R)
            # corner correspondence: fixed permutation, or nearest corner for mirrored labels
            match = perm-1 if not info['improper'] else np.linalg.norm(
                ours[:, None]-official[None], axis=-1).argmin(1)
            err = float(np.linalg.norm(ours - official[match], axis=-1).max())
            key = str(objects[j]['id'])
            diag['max_corner_err_m'][key] = max(diag['max_corner_err_m'].get(key, 0.), err)
            diag['shear_deg'][key] = max(diag['shear_deg'].get(key, 0.), info['shear_deg'])
            diag['improper'][key] = info['improper']
            if np.all(official[:, 2] > 0.1):
                uv = B.project(K[t], ours)
                ref = ann['p2d'][1:, :2][match]*[W, H]
                inside = (ref[:, 0] >= 0) & (ref[:, 0] <= W) & (ref[:, 1] >= 0) & (ref[:, 1] <= H)
                if inside.any():
                    diag['p2d_err_px'].append(float(np.abs(uv - ref)[inside].max()))
    valid = arrays['valid3D']
    proj, trunc, truncation = B.box2d_from_3d(arrays['center_cam'], arrays['dimensions'],
                                              arrays['R_cam'], K[:, None], W, H)
    arrays['bbox2D_proj'] = np.where(valid[..., None], proj, -1).astype(np.float32)
    arrays['bbox2D_trunc'] = np.where(valid[..., None], trunc, -1).astype(np.float32)
    arrays['truncation'] = np.where(valid, truncation, -1).astype(np.float32)
    arrays['behind_camera'] = valid & (arrays['center_cam'][..., 2] <= 0)
    presence = presence_rule(arrays['center_cam'], arrays['bbox2D_trunc'], K[:, None], W, H)
    arrays['presence'] = np.where(valid, presence, S.UNKNOWN).astype(np.int8)
    arrays['ignore'] = np.broadcast_to((tracking != TRACKING_NORMAL)[:, None], (F, N)).copy()
    tracks, keep_cols, dropped = [], [], []
    frames_np = np.asarray(keep, np.int64)
    for j, obj in enumerate(objects):
        prompt = P.choose_prompt(dict(arrays, frame_index=frames_np), j)
        if prompt is None:
            ever = bool((arrays['presence'][:, j] == S.PRESENT).any())
            dropped.append(dict(object_id=obj['id'], reason=f'no {P.PROMPT_RULE} prompt frame'
                                + ('' if ever else ' (never present at a stored frame)')))
            continue
        rot = obj['rotation']
        up = rot[:, 1]/np.linalg.norm(rot[:, 1])
        keep_cols.append(j)
        tracks.append(dict(
            track_id=int(obj['id']), category_name=cls.replace('_', ' '), rigid=True, symmetry=None,
            source_ids=dict(objectron_object_id=int(obj['id']), objectron_category=obj['category'],
                            omni3d_category=OMNI3D_NAME[cls]),
            prompt=prompt,
            objectron=dict(box_shear_deg=round(annotation_shear_deg(rot), 4),
                           left_handed_fixed=diag['improper'][str(obj['id'])],
                           max_corner_err_m=float(diag['max_corner_err_m'][str(obj['id'])]),
                           up_axis_tilt_deg=round(float(np.degrees(np.arccos(np.clip(up[1], -1, 1)))), 3),
                           scale_sxsysz=[float(v) for v in obj['scale']])))
    if not keep_cols:
        return None, dict(video_id=video_id_of(vid), skipped='no object present at a stored frame')
    arrays = {k: v[:, keep_cols] for k, v in arrays.items()}
    arrays.update(frame_index=frames_np, timestamp_s=times, K=K.astype(np.float32),
                  world_from_camera=pose.astype(np.float32),
                  frame_path=np.array([frame_rel(vid, k) for k in keep]))
    rel_raw = lambda p: f'raw/objectron/{p}'
    dt = np.diff([g['timestamp'] for g in geo])
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=video_id_of(vid), dataset=DATASET,
        split='test', license=LICENSE, gt_quality='human',
        source=dict(kind='frames', width=W, height=H, native_fps=NOMINAL_FPS, time_base='sensor',
                    num_native_frames=n_native, frame_stride=stride,
                    measured_fps=float(1/np.median(dt)), max_frame_gap_s=float(dt.max()),
                    path=rel_raw(f'videos/{vid}/video.MOV'),
                    sha256=_receipt(raw, f'videos/{vid}/video.MOV').get('sha256'),
                    frame_path_template=f'raw/objectron/frames/{vid}/{{frame_index:06d}}.jpg',
                    frames_note=('decoded with OpenCV (FFmpeg backend, display-matrix auto-rotation), '
                                 f'JPEG quality {JPEG_QUALITY}; frame_index = decode index = '
                                 'FrameAnnotation.frame_id'),
                    timestamps='geometry.pbdata ARFrame.timestamp minus the first frame'),
        camera=dict(model='pinhole', undistorted=True, intrinsics='per_frame', pose='world_from_camera',
                    gravity_world=[0., 1., 0.],
                    note=('ARKit gravity-aligned world (gravity_world is the world UP direction, +y); '
                          'K and pose map to the portrait OpenCV camera: x_p = y_arkit, '
                          'y_p = x_arkit, z_p = -z_arkit')),
        tracks=tracks, modalities={},
        provenance=dict(
            converter=CONVERTER, objectron_id=vid,
            inputs={rel: _receipt(raw, rel).get('sha256') for rel in (
                f'annotations/{vid}.pbdata', f'videos/{vid}/geometry.pbdata', f'videos/{vid}/video.MOV')},
            notes=('box = least-squares cuboid through the official corner keypoints, dims = Object.scale, '
                   'local axes x=z_obj, y=-y_obj, z=x_obj (Omni3D mapping); presence = centre in front and '
                   'inside image / nothing in image / unknown; ignore = ARKit tracking not NORMAL'),
            frames_with_limited_tracking=int((tracking != TRACKING_NORMAL).sum()),
            prompt_rule=P.PROMPT_RULE))
    info, report = S.write_video(out_dir/'videos'/f'{meta["video_id"]}.npz', meta, arrays,
                                 check_files=True, root=wt3d_root)
    p2d = np.array(diag['p2d_err_px'])
    note = dict(video_id=meta['video_id'], objectron_id=vid, warnings=dict(report.warnings), stats=report.stats,
                native_frames=n_native, annotation_shear_deg={str(o['id']): annotation_shear_deg(o['rotation'])
                                                              for o in objects},
                dropped_tracks=dropped, frames_limited_tracking=int((tracking != TRACKING_NORMAL).sum()),
                max_corner_err_m=diag['max_corner_err_m'], shear_deg=diag['shear_deg'], improper=diag['improper'],
                p2d_err_px_max=float(p2d.max()) if len(p2d) else None,
                p2d_err_px_median=float(np.median(p2d)) if len(p2d) else None,
                ann_vs_geo_camera_max=diag['ann_vs_geo_camera_max'],
                any_depth_data=any(g['has_depth'] for g in geo))
    return dict(info, path=f'videos/{meta["video_id"]}.npz'), note


def _work(args):
    vid, raw, wt3d_root, out_dir, stride, extract = args
    try:
        return vid, convert(vid, Path(raw), Path(wt3d_root), Path(out_dir), stride, extract), None
    except Exception as error:  # reported per video; the conversion continues
        return vid, (None, None), f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}'


def render_visuals(out_dir, wt3d_root, ids, gif_ids, rows_per_sheet=6):
    from wilddet3d.eval.track3d import visualize as V
    vis = out_dir/'_visual'
    vis.mkdir(exist_ok=True)
    written = []
    for vid in ids:
        video = S.read_video(out_dir/'videos'/f'{vid}.npz')
        rows = np.unique(np.linspace(0, video.num_frames-1, rows_per_sheet).round().astype(int))
        sheet = V.contact_sheet(video, rows, root=wt3d_root, tile_height=480)
        cv2.imwrite(str(vis/f'{vid}.jpg'), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(str(vis/f'{vid}.jpg'))
    for vid in gif_ids:
        video = S.read_video(out_dir/'videos'/f'{vid}.npz')
        rows = list(range(0, video.num_frames, max(1, video.num_frames//40)))
        V.write_gif(video, vis/f'{vid}.gif', rows, root=wt3d_root, tile_height=360, fps=5)
        written.append(str(vis/f'{vid}.gif'))
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root())
    parser.add_argument('--split', default='test')
    parser.add_argument('--stride', type=int, default=3, help='keep every stride-th native frame (30 fps / 3 = 10 fps)')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--no-extract', action='store_true', help='do not decode video (frames must exist)')
    parser.add_argument('--visual', action='store_true', help='render _visual contact sheets and GIFs')
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16:
        sys.exit('workers must be in [1, 16]')
    raw = args.root/'raw'/DATASET
    out_dir = args.root/'wt3d_v1'/DATASET/args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads((raw/'_receipts'/'selection.json').read_text())
    vids = [vid for cls in CLASSES for _, vid in selection['classes'][cls]['picks']][:args.limit]
    rows, notes, failures = [], [], []
    started = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(_work, (v, str(raw), str(args.root), str(out_dir), args.stride, not args.no_extract))
                for v in vids]
        for k, job in enumerate(as_completed(jobs)):
            vid, (row, note), error = job.result()
            if error:
                failures.append(dict(objectron_id=vid, error=error))
            else:
                notes.append(note)
                if row:
                    rows.append(row)
            if (k+1) % 15 == 0:
                print(f'{k+1}/{len(vids)} videos, {len(failures)} failures, {time.time()-started:.0f}s', flush=True)
    S.write_index(out_dir, rows)
    ok = [n for n in notes if n.get('stats')]
    warnings = {}
    for n in ok:
        for key, value in (n.get('warnings') or {}).items():
            warnings[key] = warnings.get(key, 0) + value
    presence = {k: sum(n['stats'].get('presence_counts', {}).get(k, 0) for n in ok) for k in ('1', '0', '-1')}
    per_class = {}
    for n in ok:
        cls = n['objectron_id'].split('/')[0]
        c = per_class.setdefault(cls, dict(videos=0, tracks=0, frames=0, native_frames=0, max_corner_err_m=0.,
                                           max_corner_err_rectangular_m=0., sheared_tracks=0,
                                           left_handed_tracks=0, p2d_err_px_max=0.))
        c['videos'] += 1
        c['tracks'] += n['stats']['num_tracks']
        c['frames'] += n['stats']['num_frames']
        c['native_frames'] += n['native_frames']
        c['max_corner_err_m'] = max(c['max_corner_err_m'], max(n['max_corner_err_m'].values()))
        rect = [e for k, e in n['max_corner_err_m'].items()
                if n['annotation_shear_deg'][k] < SHEAR_TOL_DEG and not n['improper'][k]]
        c['max_corner_err_rectangular_m'] = max([c['max_corner_err_rectangular_m'], *rect])
        c['sheared_tracks'] += sum(v >= SHEAR_TOL_DEG for v in n['annotation_shear_deg'].values())
        c['left_handed_tracks'] += sum(n['improper'].values())
        c['p2d_err_px_max'] = max(c['p2d_err_px_max'], n['p2d_err_px_max'] or 0.)
    p2d_med = [n['p2d_err_px_median'] for n in ok if n['p2d_err_px_median'] is not None]
    report = dict(
        dataset=DATASET, split=args.split, stride=args.stride, videos=len(rows),
        tracks=sum(r['num_tracks'] for r in rows), frames=sum(r['num_frames'] for r in rows),
        native_frames=sum(n['native_frames'] for n in ok),
        object_frames_with_3d=sum(n['stats'].get('object_frames_with_3d', 0) for n in ok),
        presence_counts=presence, validator_warnings=warnings,
        validator_errors=0 if not failures else 'see failures',
        depth_coverage=None, depth_note='Objectron has no depth: ARKit sparse feature points only (no AVDepthData '
                                        'in any geometry.pbdata frame); no depth modality is written.',
        dropped_tracks=[dict(d, video_id=n['video_id']) for n in ok for d in n['dropped_tracks']],
        skipped=[n for n in notes if n.get('skipped')], failures=failures,
        frames_limited_tracking_ignored=sum(n['frames_limited_tracking'] for n in ok),
        per_class=per_class,
        box_fit=dict(
            note=('max corner error of the converted cuboid vs the official 3D keypoints over tracks whose '
                  'annotation rotation is orthonormal (sheared bike/laptop annotations excluded; cuboid = '
                  'least-squares fit for those)'),
            max_corner_err_m_rectangular=max((c['max_corner_err_rectangular_m'] for c in per_class.values()),
                                             default=None),
            rectangular_err_over_0p1mm=sorted(
                (n['objectron_id'], k, e) for n in ok for k, e in n['max_corner_err_m'].items()
                if e > 1e-4 and n['annotation_shear_deg'][k] < SHEAR_TOL_DEG and not n['improper'][k])),
        p2d_vs_official=dict(
            note=('|projection of converted corners with K - official point_2d| (px) for in-image corners; the '
                  'official 2D keypoints imply a 0.04-0.55% larger focal than the stored intrinsics'),
            max_px=max((n['p2d_err_px_max'] or 0. for n in ok), default=None),
            median_of_video_medians_px=float(np.median(p2d_med)) if p2d_med else None),
        ann_vs_geo_camera_max=max((n['ann_vs_geo_camera_max'] for n in ok), default=None),
        any_depth_data=any(n['any_depth_data'] for n in ok),
        seconds=time.time()-started)
    if args.visual and rows:
        by_cls = {}
        for r in sorted(rows, key=lambda r: r['video_id']):
            cls = r['video_id'][len('objectron_'):].rsplit('_batch-', 1)[0]
            by_cls.setdefault(cls, r['video_id'])
        ids = [by_cls[c] for c in CLASSES if c in by_cls]
        gifs = [by_cls[c] for c in ('chair', 'bike') if c in by_cls]
        report['visuals'] = render_visuals(out_dir, args.root, ids, gifs)
    (out_dir/'conversion_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ('skipped', 'failures', 'dropped_tracks', 'per_class')},
                     indent=1))
    print(f'failures: {len(failures)}; skipped: {len(report["skipped"])}')
    for f in failures[:5]:
        print(f['objectron_id'], f['error'])


if __name__ == '__main__':
    main()
