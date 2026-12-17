#!/usr/bin/env python3
"""HOT3D phase-1 convention checks -> ``WT3D_ROOT/raw/hot3d/_checks`` (overlays + consistency.json).

(a) official chain on the raw fisheye image: model AABB corners (models_info.json) ->
    ``T_world_from_object`` (clip_util.se3_from_dict) -> hand_tracking_toolkit
    ``OVR624CameraModel.world_to_window`` with ``T_world_from_camera``. Box edges are sampled
    densely (straight 3D edges are curved in the fisheye). Dots: official eval-model vertices.
    Thin white: official ``boxes_amodal``.
(b) WT3D chain on the rectified upright pinhole image: our numpy Fisheye624 rectification
    (``hot3d_fisheye``) into the centred pinhole of HOT3D ``AriaDataProvider.get_undistorted_image``
    (f = fisheye f, principal point = image centre), rotated 90 deg clockwise like the official
    ``vis_clips.py``; boxes converted to ``center_cam`` / ``dimensions`` [W, H, L] = [sz, sy, sx] /
    ``R_cam`` and drawn with ``wilddet3d.eval.track3d`` (``boxes.corners`` = corrected WildDet3D
    formula, local x = L, y = H, z = W). Thin boxes: ``bbox2D_tight`` of the warped modal mask.

Every frame of every selected clip feeds ``consistency.json`` / ``instances.npz``.
PYTHONPATH: the repository root; extra packages: trimesh, projectaria_tools.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hot3d_fisheye as hf  # noqa: E402
from wilddet3d.wt3d import boxes as box_ops  # noqa: E402
from wilddet3d.eval.track3d.visualize import draw_box3d, track_color  # noqa: E402

RGB = '214-1'
OVERLAY_SEL_INDEX = (0, 2, 4, 6)     # selection.json entries drawn (4 different participants)
OVERLAY_FRAME = 75
EDGE_SAMPLES = 64
CAM_CHECK_MAX_THETA = np.radians(70)  # camera-model comparisons: corners in front, <= 70 deg off-axis
INSIDE_MARGIN = 16                    # "fully inside the fisheye image" margin (px) for 2D-box checks
MIN_TIGHT_PX = 64                     # proposed presence rule: minimal rectified modal-mask area
STATE = {}


# ----------------------------------------------------------------------------- official code

def official_modules(raw):
    sys.path.insert(0, os.path.join(raw, '_official_code', 'hand_tracking_toolkit'))
    from hand_tracking_toolkit import camera as htt_camera
    from hand_tracking_toolkit import math_utils as htt_math
    return htt_camera, htt_math


def official_se3_from_dict(htt_math, d):
    """hot3d/clips/clip_util.py::se3_from_dict."""
    return htt_math.quat_trans_to_matrix(*d['quaternion_wxyz'], *d['translation_xyz'])


def official_convert_to_pinhole_camera(htt_camera, camera_model, focal_scale=1.0):
    """Logic of hot3d/clips/clip_util.py::convert_to_pinhole_camera."""
    return htt_camera.PinholePlaneCameraModel(
        width=camera_model.width, height=camera_model.height,
        f=[camera_model.f[0]*focal_scale, camera_model.f[1]*focal_scale], c=camera_model.c,
        distort_coeffs=[], T_world_from_eye=camera_model.T_world_from_eye)


def official_warp_image(src_camera, dst_camera, src_image, interpolation=cv2.INTER_LINEAR, depth_check=True):
    """Verbatim copy of hand_tracking_toolkit/dataset.py::warp_image (lines 160-203); importing
    dataset.py itself needs torch + webdataset."""
    W, H = dst_camera.width, dst_camera.height
    px, py = np.meshgrid(np.arange(W), np.arange(H))
    dst_win_pts = np.column_stack((px.flatten(), py.flatten()))
    dst_eye_pts = dst_camera.window_to_eye(dst_win_pts)
    world_pts = dst_camera.eye_to_world(dst_eye_pts)
    src_eye_pts = src_camera.world_to_eye(world_pts)
    src_win_pts = src_camera.eye_to_window(src_eye_pts)
    if depth_check:
        mask = src_eye_pts[:, 2] < 0
        src_win_pts[mask] = -1
    src_win_pts = src_win_pts.astype(np.float32)
    map_x = src_win_pts[:, 0].reshape((H, W))
    map_y = src_win_pts[:, 1].reshape((H, W))
    return cv2.remap(src_image, map_x, map_y, interpolation)


def projectaria_undistort(cam_json, fisheye_img):
    """HOT3D AriaDataProvider.get_undistorted_image: distort_by_calibration(image,
    get_linear_camera_calibration(W, H, f), FISHEYE624 calibration)."""
    from projectaria_tools.core import calibration as pa_cal, sophus
    c = cam_json['calibration']
    T_dc = sophus.SE3.from_matrix(hf.se3_from_dict(c['T_device_from_camera']))
    src = pa_cal.CameraCalibration(c['label'], pa_cal.CameraModelType.FISHEYE624,
                                   np.asarray(c['projection_params'], np.float64), T_dc, c['image_width'],
                                   c['image_height'], None, float(c['max_solid_angle']), c['serial_number'])
    dst = pa_cal.get_linear_camera_calibration(c['image_width'], c['image_height'], float(src.get_focal_lengths()[0]),
                                               c['label'], T_dc)
    return pa_cal.distort_by_calibration(fisheye_img, dst, src)


def decode_rle(data):
    """hot3d/clips/clip_util.py::decode_binary_mask_rle (1-based run starts, row-major)."""
    runs = np.asarray(data['rle'], np.int64)
    mask = np.zeros(data['height']*data['width'], np.uint8)
    for lo, n in zip(runs[0::2]-1, runs[1::2]):
        mask[lo:lo+n] = 1
    return mask.reshape(data['height'], data['width'])


def load_models(raw):
    """Official GLBs loaded like clip_util.load_mesh (no cosmetic subdivision): eval-model
    vertices (overlay dots) and the convex-hull vertices of the full models (2D extents)."""
    import trimesh

    def load(path):
        scene = trimesh.load_mesh(path, process=True, merge_primitives=True, skip_materials=True)
        return scene.dump(concatenate=True) if hasattr(scene, 'dump') else scene
    eval_verts, hull_verts = {}, {}
    for oid in range(1, 34):
        eval_verts[oid] = np.asarray(load(os.path.join(raw, 'object_models_eval', f'obj_{oid:06d}.glb')).vertices, np.float64)
        hull_verts[oid] = np.asarray(load(os.path.join(raw, 'object_models', f'obj_{oid:06d}.glb')).convex_hull.vertices, np.float64)
    return eval_verts, hull_verts


# ----------------------------------------------------------------------------- helpers

def read_member(tar, name):
    return tar.extractfile(name).read()


def frame_jsons(tar, f):
    key = f'{f:06d}'
    return (json.loads(read_member(tar, f'{key}.cameras.json')), json.loads(read_member(tar, f'{key}.objects.json')),
            json.loads(read_member(tar, f'{key}.info.json')))


def inclusive_box(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float64) if len(xs) else None


def off_axis(points):
    return np.arctan2(np.hypot(points[..., 0], points[..., 1]), points[..., 2])


# ----------------------------------------------------------------------------- per clip

def init_worker(raw):
    htt_camera, htt_math = official_modules(raw)
    eval_verts, hull_verts = load_models(raw)
    STATE.update(raw=raw, htt_camera=htt_camera, htt_math=htt_math, eval_verts=eval_verts, hull_verts=hull_verts,
                 info=json.load(open(os.path.join(raw, 'object_models', 'models_info.json'))))


def process_clip(args):  # noqa: C901 -- one linear pass over the clip
    clip, overlay = args
    raw, htt_camera, htt_math = STATE['raw'], STATE['htt_camera'], STATE['htt_math']
    info, eval_verts, hull_verts = STATE['info'], STATE['eval_verts'], STATE['hull_verts']
    tar = tarfile.open(os.path.join(raw, clip['tar']))
    cams0, _, _ = frame_jsons(tar, 0)
    fish0 = hf.Fisheye624.from_calibration(cams0[RGB]['calibration'])
    W, H = fish0.width, fish0.height
    K_off = hf.pinhole_K_centered(fish0)             # planned per-clip static pinhole (frame-0 focal)
    K_up = hf.upright_K(hf.to_wt3d_K(K_off), H)      # WT3D convention, upright image
    maps = hf.rectify_maps(fish0, K_off, W, H)
    rows, notes = [], {}
    calib_drift, timestamps = 0.0, []
    for f in range(150):
        cams, objs, finfo = frame_jsons(tar, f)
        timestamps.append(finfo['image_timestamps_ns'][RGB])
        cam = cams[RGB]
        fish = hf.Fisheye624.from_calibration(cam['calibration'])
        calib_drift = max(calib_drift, float(np.abs(fish.params[:3]-fish0.params[:3]).max()))
        htt_cam = htt_camera.from_json(cam)
        T_cw = hf.inv_se3(hf.se3_from_dict(cam['T_world_from_camera']))
        draw = overlay and f == OVERLAY_FRAME
        if draw:
            fisheye_img = np.array(Image.open(io.BytesIO(read_member(tar, f'{f:06d}.image_{RGB}.jpg'))).convert('RGB'))
            ours = hf.remap(fisheye_img, maps)
            # 1) HOT3D-Clips utility: clip_util.convert_to_pinhole_camera + warp_image vs ours (same K)
            off = official_warp_image(htt_cam, official_convert_to_pinhole_camera(htt_camera, htt_cam), fisheye_img)
            mine = hf.remap(fisheye_img, hf.rectify_maps(fish, hf.pinhole_K_official(fish), W, H))
            d = np.abs(mine.astype(np.int16)-off.astype(np.int16)).max(-1)
            notes['ours_vs_hot3d_clips_warp_image'] = {
                'frame': f, 'pinhole': 'clip_util.convert_to_pinhole_camera (f, fisheye c)',
                'max_abs_diff': int(d.max()), 'mean_abs_diff': float(d.mean()), 'frac_pixels_differ': float((d > 0).mean())}
            # 2) HOT3D API utility: projectaria get_linear_camera_calibration + distort_by_calibration
            try:
                pa = projectaria_undistort(cam, fisheye_img)
                mine = hf.remap(fisheye_img, hf.rectify_maps(fish, hf.pinhole_K_centered(fish), W, H))
                d = np.abs(pa.astype(np.int16)-mine.astype(np.int16)).max(-1)
                theta = off_axis(np.stack(list(np.meshgrid(np.arange(W)-(W-1)/2, np.arange(H)-(H-1)/2)) + [np.full((H, W), fish.f)], -1))
                cone = theta < 0.95*float(cam['calibration']['max_solid_angle'])
                notes['ours_vs_projectaria_distort_by_calibration'] = {
                    'frame': f, 'pinhole': 'get_linear_camera_calibration(W, H, f): centred principal point',
                    'mean_abs_diff_in_cone': float(d[cone].mean()), 'p99_abs_diff_in_cone': float(np.percentile(d[cone], 99)),
                    'max_abs_diff_in_cone': int(d[cone].max()), 'frac_image_outside_cone': float(1-cone.mean()),
                    'note': 'independent bilinear code; projectaria blanks rays beyond max_solid_angle (1 rad)'}
            except Exception as exc:  # noqa: BLE001 -- optional cross-check
                notes['ours_vs_projectaria_distort_by_calibration'] = {'error': f'{type(exc).__name__}: {exc}'}
            panel_a, panel_b, labels_b = fisheye_img.copy(), hf.upright_image(ours), []
        for key in sorted(objs, key=int):
            for inst in objs[key]:
                oid = int(inst['object_bop_id'])
                lo, size = hf.model_aabb(info[str(oid)])
                T_co = T_cw @ hf.se3_from_dict(inst['T_world_from_object'])
                center, dims, R = hf.box_from_model_aabb(lo, size, T_co)
                center_up, R_up = hf.R_UP_FROM_RAW @ center, hf.R_UP_FROM_RAW @ R
                corners_model = hf.aabb_corners_model(lo, size, box_ops.CORNER_SIGNS)
                direct = (T_co[:3, :3] @ corners_model.T).T + T_co[:3, 3]
                lib = box_ops.corners(center, dims, R)
                naive = box_ops.corners(center, size, R)          # dimensions = [size_x, size_y, size_z]: wrong
                # (a) official chain (float32 poses as in clip_util)
                T_wo_off = official_se3_from_dict(htt_math, inst['T_world_from_object'])
                eye = htt_cam.world_to_eye((T_wo_off[:3, :3] @ corners_model.T).T + T_wo_off[:3, 3])
                uv_off = htt_cam.eye_to_window(eye)
                # (b) chain: WT3D upright pinhole pixel -> ray -> fisheye pixel, vs (a)
                corners_up = box_ops.corners(center_up, dims, R_up)
                check = (corners_up[:, 2] > 0.05) & (off_axis(corners_up) <= CAM_CHECK_MAX_THETA)
                cam_err = chain_err = 0.0
                for i in np.flatnonzero(check):
                    uv_up = box_ops.project(K_up, corners_up[i])
                    ray_raw = hf.R_UP_FROM_RAW.T @ np.linalg.solve(K_up, np.array([uv_up[0], uv_up[1], 1.0]))
                    chain_err = max(chain_err, float(np.abs(fish.project(ray_raw)-uv_off[i]).max()))
                    cam_err = max(cam_err, float(np.abs(fish.project(direct[i])-uv_off[i]).max()))
                # 2D extents: full-model hull through the official camera vs official 2D annotations
                v_eye = htt_cam.world_to_eye((T_wo_off[:3, :3] @ hull_verts[oid].T).T + T_wo_off[:3, 3])
                v_front = v_eye[:, 2] > 0.01
                v_uv = htt_cam.eye_to_window(v_eye[v_front]) if v_front.any() else np.zeros((0, 2))
                inside = bool(v_front.all() and len(v_uv) and v_uv.min() > INSIDE_MARGIN and v_uv.max() < W-INSIDE_MARGIN)
                rgb_listed = RGB in inst['visibilities_modeled']
                vp_field = 'visibilities_predicted' in inst
                vis_m = float(inst['visibilities_modeled'].get(RGB, 0.0))
                vis_p = float(inst['visibilities_predicted'].get(RGB, 0.0)) if vp_field else np.nan
                has_masks = RGB in inst.get('masks_modal', {})
                modal = decode_rle(inst['masks_modal'][RGB]) if has_masks else np.zeros((H, W), np.uint8)
                amask = decode_rle(inst['masks_amodal'][RGB]) if has_masks else np.zeros((H, W), np.uint8)
                modal_up = hf.upright_image(hf.remap(modal, maps, nearest=True))
                tight = box_ops.mask_box(modal_up > 0)
                off_amodal = off_mask = off_modal = np.full(4, np.nan)
                if inside and has_masks:
                    proj_edge = np.r_[v_uv.min(0), v_uv.max(0)]      # official coords (pixel centres on integers)
                    mb, sb = inclusive_box(amask), inclusive_box(modal)
                    if mb is not None:
                        off_mask = mb + [-0.5, -0.5, 0.5, 0.5] - proj_edge                       # rendered amodal mask
                        off_amodal = np.asarray(inst['boxes_amodal'][RGB], np.float64) - mb       # boxes_amodal vs mask
                    if sb is not None and min(vis_m, vis_p) >= 0.95 and vis_p <= 1.05:
                        off_modal = sb + [-0.5, -0.5, 0.5, 0.5] - proj_edge                      # SAM2 (image-based)
                _, _, truncation = box_ops.box2d_from_3d(center_up, dims, R_up, K_up, H, W)
                rows.append(dict(
                    clip=clip['clip_id'], frame=f, oid=oid,
                    corner_lib_vs_direct=float(np.abs(lib-direct).max()),
                    corner_naive_vs_direct=float(np.abs(naive-direct).max()),
                    sx=size[0], sy=size[1], sz=size[2], det=float(np.linalg.det(R_up)),
                    ortho=float(np.abs(R_up.T @ R_up-np.eye(3)).max()), cz=float(center_up[2]),
                    min_corner_z=float(corners_up[:, 2].min()), n_cam_checked=int(check.sum()),
                    cam_err=cam_err, chain_err=chain_err,
                    rgb_listed=rgb_listed, vp_field=vp_field, vis_m=vis_m, vis_p=vis_p,
                    modal_px=int(modal.sum()), amodal_px=int(amask.sum()), modal_up_px=int(modal_up.sum()),
                    tight_present=bool(box_ops.box_present(tight)), truncation=float(truncation), inside=inside,
                    off_mask=off_mask, off_amodal=off_amodal, off_modal=off_modal, n_inst_same_id=len(objs[key])))
                if draw:
                    col = track_color(oid)
                    for a, b in box_ops.EDGES:      # (a): densely sampled edges through the fisheye model
                        s = np.linspace(0, 1, EDGE_SAMPLES)[:, None]
                        pts = eye[a]*(1-s) + eye[b]*s
                        pts = pts[pts[:, 2] > 0.02]
                        if len(pts) > 1:
                            uv = htt_cam.eye_to_window(pts)
                            th = 4 if (a, b) in {(4, 5), (5, 6), (6, 7), (7, 4)} else 2
                            cv2.polylines(panel_a, [np.round(uv).astype(np.int32)], False, col, th, cv2.LINE_AA)
                    ev = htt_cam.world_to_eye((T_wo_off[:3, :3] @ eval_verts[oid].T).T + T_wo_off[:3, 3])
                    for p in htt_cam.eye_to_window(ev[ev[:, 2] > 0.01])[:: max(1, len(ev)//400)]:
                        cv2.circle(panel_a, (int(round(p[0])), int(round(p[1]))), 1, col, -1)
                    if RGB in inst['boxes_amodal']:
                        x1, y1, x2, y2 = (int(v) for v in inst['boxes_amodal'][RGB])
                        cv2.rectangle(panel_a, (x1, y1), (x2, y2), (255, 255, 255), 1)
                    draw_box3d(panel_b, center_up, dims, R_up, K_up, col, thickness=3)   # (b): WT3D
                    if box_ops.box_present(tight):
                        x1, y1, x2, y2 = tight
                        cv2.rectangle(panel_b, (int(x1), int(y1)), (int(x2)-1, int(y2)-1), col, 1)
                    uv_c = box_ops.project(K_up, center_up) if center_up[2] > 0.05 else None
                    labels_b.append((inst['object_name'], uv_c, col, min(vis_m, vis_p) if vp_field else float('nan')))
        if draw:
            for name, uv_c, col, vis in labels_b:
                if uv_c is not None and np.all(np.abs(uv_c) < 1e5):
                    org = (int(uv_c[0])+6, int(uv_c[1]))
                    for c, w in (((0, 0, 0), 5), (col, 2)):
                        cv2.putText(panel_b, f'{name} v={vis:.2f}', org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, w, cv2.LINE_AA)
            notes['overlay_panels'] = {'a': hf.upright_image(panel_a), 'b': panel_b}
    ts = np.asarray(timestamps, np.int64)
    notes['timing'] = {'dt_ms_mean': float(np.diff(ts).mean()/1e6), 'dt_ms_min': float(np.diff(ts).min()/1e6),
                       'dt_ms_max': float(np.diff(ts).max()/1e6)}
    notes['calibration_drift_f_c_px'] = calib_drift
    notes['K_up_wt3d'] = K_up.tolist()
    return clip['clip_id'], rows, notes


# ----------------------------------------------------------------------------- main

def save_overlay(path, clip, panels, scale=0.5):
    a = cv2.resize(panels['a'], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b = cv2.resize(panels['b'], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((a.shape[0]+70, a.shape[1]+b.shape[1]+10, 3), 255, np.uint8)
    canvas[70:, :a.shape[1]] = a
    canvas[70:, a.shape[1]+10:] = b
    lines = [(f'HOT3D clip {clip["clip_id"]} ({clip["sequence_id"]}) frame {OVERLAY_FRAME}; both panels shown upright (90 deg cw)', 0.6),
             ('(a) official: model AABB x T_world_from_object -> Fisheye624 (hand_tracking_toolkit); dots = eval-model verts; white = boxes_amodal', 0.42),
             ('(b) WT3D: center_cam, [W,H,L]=[sz,sy,sx], R_cam -> boxes.corners on rectified upright pinhole (f, centred c); thin = bbox2D_tight', 0.42)]
    for i, (text, size) in enumerate(lines):
        cv2.putText(canvas, text, (8, 22+20*i), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)
    Image.fromarray(canvas).save(path, optimize=True)


def summarize(values, qs=(0, 1, 5, 50, 95, 99, 100)):
    v = np.asarray(values, np.float64).ravel()
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {f'p{q}': round(float(np.percentile(v, q)), 6) for q in qs} | {'n': int(len(v))}


def presence_rule(t):
    """The converter's presence rule (convert_hot3d.presence_rule), vectorised over instances."""
    listed, vp = t['rgb_listed'], t['vp_field']
    known = listed & vp
    visib = np.where(known, np.clip(np.minimum(t['vis_m'], np.nan_to_num(t['vis_p'])), 0, 1), 0.0)
    in_view = (t['truncation'] >= 0) & (t['truncation'] < 1)
    m, m_fish = t['modal_up_px'], t['modal_px']
    out = (m == 0) & ~in_view
    present = ~out & known & (visib >= 0.1) & (m >= MIN_TIGHT_PX)
    absent = out | (~present & known & (((m == 0) & (m_fish > 0)) | ((m_fish == 0) & (t['vis_m'] < 0.1))))
    presence = np.full(len(listed), -1, np.int8)
    presence[present] = 1
    presence[absent] = 0
    unknown = presence == -1
    reasons = {'0<visib<0.1_or_small_mask': int((unknown & known & (m_fish > 0)).sum()),
               'sam2_mask_empty_but_render_visible': int((unknown & known & (m_fish == 0)).sum()),
               'rgb_unlisted_but_3d_box_in_view': int((unknown & ~listed).sum()),
               'listed_without_visibilities_predicted': int((unknown & listed & ~vp).sum())}
    return presence, visib, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, help='WT3D_ROOT/raw/hot3d')
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()
    raw = os.path.abspath(args.raw)
    out = os.path.join(raw, '_checks')
    os.makedirs(out, exist_ok=True)
    clips = json.load(open(os.path.join(raw, '_receipts', 'selection.json')))['clips']
    jobs = [(c, i in OVERLAY_SEL_INDEX) for i, c in enumerate(clips)]
    t0 = time.time()
    with Pool(min(args.workers, 16), initializer=init_worker, initargs=(raw,)) as pool:
        results = pool.map(process_clip, jobs, chunksize=1)
    rows, per_clip = [], {}
    for (clip_id, r, notes), (clip, _) in zip(results, jobs):
        rows += r
        if 'overlay_panels' in notes:
            save_overlay(os.path.join(out, f'overlay_clip-{clip_id:06d}_f{OVERLAY_FRAME:03d}.png'), clip,
                         notes.pop('overlay_panels'))
        per_clip[str(clip_id)] = notes
    t = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    presence, visib, reasons = presence_rule(t)
    np.savez_compressed(os.path.join(out, 'instances.npz'), presence=presence, visib=visib, **t)
    asym = np.abs(t['sx']-t['sz']) > 1e-3
    listed, vp = t['rgb_listed'], t['vp_field']
    in_view = (t['truncation'] >= 0) & (t['truncation'] < 1)
    tracks = t['clip']*1000+t['oid']
    report = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'seconds': round(time.time()-t0, 1),
        'num_clips': len(clips), 'num_frames': int(len(np.unique(t['clip']*1000+t['frame']))),
        'num_instances': len(rows), 'num_tracks': int(len(np.unique(tracks))),
        'num_object_ids': int(len(np.unique(t['oid']))), 'max_instances_per_object_id': int(t['n_inst_same_id'].max()),
        'every_track_annotated_in_every_frame': bool(np.all(np.bincount(np.unique(tracks, return_inverse=True)[1]) == 150)),
        'box_convention': {
            'mapping': 'center = R_co (aabb_min + size/2) + t_co; dimensions [W,H,L] = [size_z, size_y, size_x]; '
                       'R_cam = R_co; upright image: R_UP_FROM_RAW @ center, R_UP_FROM_RAW @ R_cam',
            'corner_lib_vs_direct_max_m': float(t['corner_lib_vs_direct'].max()),
            'corner_err_if_dimensions_were_size_xyz_m (sx != sz)': summarize(t['corner_naive_vs_direct'][asym]),
            'det_R_cam': summarize(t['det']), 'orthonormality_max': float(t['ortho'].max()),
            'center_z_m': summarize(t['cz']), 'frac_center_behind_camera': float((t['cz'] <= 0).mean()),
            'frac_any_corner_behind_0.1m': float((t['min_corner_z'] < 0.1).mean())},
        'camera_model': {
            'scope': 'box corners with z > 0.05 m and <= 70 deg off-axis',
            'n_corners': int(t['n_cam_checked'].sum()),
            'numpy_fisheye624_vs_official_chain_px_max': float(t['cam_err'].max()),
            'wt3d_upright_pinhole_back_to_fisheye_vs_official_chain_px_max': float(t['chain_err'].max()),
            'note': 'residual = float32 poses in clip_util.se3_from_dict; random-ray model test: numpy vs '
                    'hand_tracking_toolkit 9e-12 px, vs projectaria_tools 5e-12 px'},
        'gt_2d_agreement (objects fully inside the fisheye image, official integer-centre pixels)': {
            'masks_amodal_bbox_minus_projected_full_model [x1,y1,x2,y2] px': {
                'median': np.nanmedian(np.stack(t['off_mask']), 0).round(3).tolist(), 'abs': summarize(np.abs(np.stack(t['off_mask'])))},
            'sam2_masks_modal_bbox_minus_projected_full_model (visib>=0.95) px': {
                'median': np.nanmedian(np.stack(t['off_modal']), 0).round(3).tolist(), 'abs': summarize(np.abs(np.stack(t['off_modal'])))},
            'boxes_amodal_minus_masks_amodal_inclusive_bbox px': {
                'median': np.nanmedian(np.stack(t['off_amodal']), 0).round(3).tolist(), 'abs': summarize(np.abs(np.stack(t['off_amodal']))),
                'per_clip_median': {str(c): np.nanmedian(np.stack(t['off_amodal'])[t['clip'] == c], 0).round(1).tolist()
                                    for c in np.unique(t['clip'])}}},
        'visibility': {
            'rgb_listed': int(listed.sum()), 'rgb_unlisted': int((~listed).sum()),
            'visibilities_predicted_field_missing': int((~vp).sum()),
            'field_missing_and_rgb_listed': int((~vp & listed).sum()),
            'rgb_unlisted_but_3d_box_in_rectified_view': int((~listed & in_view).sum()),
            'vis_modeled (listed)': summarize(t['vis_m'][listed]),
            'vis_predicted (listed)': summarize(t['vis_p'][listed & vp]),
            'frac_vis_predicted_gt_1 (listed)': float((t['vis_p'][listed & vp] > 1).mean()),
            'visib_fract=min(vm,vp) hist edges': [0, 1e-9, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0001],
            'visib_fract hist (listed)': np.histogram(visib[listed & vp], [0, 1e-9, 0.05, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0001])[0].tolist(),
            'frac_modal_mask_lost_by_rectification (modal>0)': float(((t['modal_px'] > 0) & (t['modal_up_px'] == 0)).sum()/max((t['modal_px'] > 0).sum(), 1)),
            'rectified_over_fisheye_modal_area (modal>0)': summarize(t['modal_up_px'][t['modal_px'] > 0]/np.maximum(t['modal_px'][t['modal_px'] > 0], 1))},
        'proposed_presence_rule': {
            'rule': 'see convert_hot3d.presence_rule (0 out of view; 1 visib>=0.1 & mask>=64 px; 0 mask only outside '
                    'the pinhole FOV or no SAM2 mask & vis_modeled<0.1; else -1)',
            'counts': {'1': int((presence == 1).sum()), '0': int((presence == 0).sum()), '-1': int((presence == -1).sum())},
            'unknown_reasons': reasons,
            'tracks_with_a_present_frame': int(len(np.unique(tracks[presence == 1])))},
        'per_clip': per_clip}
    with open(os.path.join(out, 'consistency.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_clip'}, indent=1))


if __name__ == '__main__':
    main()
