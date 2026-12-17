"""HOT3D-Clips (Aria RGB) -> WT3D-Video v1 (gt_quality = human: optical-mocap 6DoF object GT).

Raw data: ``WT3D_ROOT/raw/hot3d`` (official Hugging Face layout, see its RAW_FORMAT_NOTES.md). Videos
are the clips of ``_receipts/selection.json``: HOT3D-Clips *train* clips, the only split whose
object GT is public (zero-shot use for us). One video = one clip = 150 frames at 30 FPS.

Rectification (derived data, ``WT3D_ROOT/raw/hot3d/rectified/<video_id>/``): every frame's fisheye RGB
is warped with its own FISHEYE624 calibration (bilinear ``cv2.remap``) into one static pinhole per
clip, the camera of HOT3D ``AriaDataProvider.get_undistorted_image`` (projectaria
``get_linear_camera_calibration``: same size, f = frame-0 fisheye focal, principal point at the
image centre, same camera frame), then rotated 90 deg clockwise (``np.rot90(k=3)``, as HOT3D
``clips/vis_clips.py``) so that images are upright. In WT3D pixels (edges on integers)
``K = [[f, 0, H/2], [0, f, W/2], [0, 0, 1]]``; camera frame = ``R_UP_FROM_RAW @`` raw camera frame.

Boxes: model-frame AABB of ``models_info.json`` (meters) x GT pose. ``R_cam = R_up R_co``,
``center_cam = R_up (R_co (aabb_min + size/2) + t_co)``, ``dimensions [W, H, L] = [size_z, size_y,
size_x]`` (WildDet3D local x = L, y = H, z = W; the model axes are kept, they are not gravity
aligned). Every annotated object-frame is ``valid3D`` with ``box3d_source = manual``.

Presence (rectified image; ``visib = min(visibilities_modeled, visibilities_predicted)`` exactly as
the official BOP converter; ``m`` / ``m_fish`` = SAM2 modal-mask area in the rectified / fisheye image):
  0  if m == 0 and the 3D box misses the rectified view (behind the camera / outside the FOV);
  RGB stream not listed (no 2D annotation; mostly hand-held, heavily occluded objects): else -1;
  1  if visib >= 0.1 and m >= 64 px;
  0  if m == 0 < m_fish (visible part outside the pinhole FOV), or m_fish == 0 and
     visibilities_modeled < 0.1 (render and SAM2 agree);
  -1 otherwise: 0 < visib < 0.1, tiny mask, or an empty SAM2 mask while the GT render is visible
     (SAM2 failures, e.g. a clearly visible bowl / dino toy).
``bbox2D_tight`` = half-open box of the rectified modal mask (masks stored as ``mask_rle``). The
official ``boxes_amodal`` is not used: it is offset from the GT-pose projection by up to ~7 px.
Prompt: first frame with presence 1, valid 3D and a tight box (``bbox2D_tight``).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import hot3d_fisheye as hf  # noqa: E402  (numpy-only camera geometry, same directory)
from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import masks as MK  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.wt3d.protocol import apply_prompt_rule  # noqa: E402

CONVERTER = 'scripts/data_prep/wt3d/convert_hot3d.py'
DATASET = 'hot3d'
RGB = '214-1'
NATIVE_FPS = 30.0
MIN_VISIB = 0.1          # BOP's visible-target threshold
MIN_MASK_PX = 64         # minimal rectified modal-mask area for presence = 1
JPEG_QUALITY = 95
RAW_REL = Path('raw')/DATASET
LICENSE = ('HOT3D Dataset License Agreement (Meta, 2024-05-29): sequences and object annotations CC BY-SA; '
           'hand annotations CC BY-NC-SA; 3D object models CC BY-SA with a no-sale clause')


# ----------------------------------------------------------------------------- raw readers

def decode_hot3d_rle(data):
    """HOT3D ``clip_util.decode_binary_mask_rle``: [start (1-based), length, ...], row-major."""
    runs = np.asarray(data['rle'], np.int64)
    mask = np.zeros(int(data['height'])*int(data['width']), bool)
    for lo, n in zip(runs[0::2]-1, runs[1::2]):
        mask[lo:lo+n] = True
    return mask.reshape(int(data['height']), int(data['width']))


def read_clip(tar_path):
    """-> sorted frame ids and {frame_id: (cameras, objects, info)} (JSON only)."""
    out = {}
    with tarfile.open(tar_path) as tar:
        names = set(tar.getnames())
        frames = sorted(int(n.split('.')[0]) for n in names if n.endswith('.info.json'))
        for f in frames:
            key = f'{f:06d}'
            if f'{key}.objects.json' not in names:
                raise ValueError(f'{tar_path}: frame {key} has no objects.json (test clip without public GT?)')
            out[f] = tuple(json.loads(tar.extractfile(f'{key}.{kind}.json').read())
                           for kind in ('cameras', 'objects', 'info'))
    return frames, out


def read_image(tar, frame_id):
    data = tar.extractfile(f'{frame_id:06d}.image_{RGB}.jpg').read()
    return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))


# ----------------------------------------------------------------------------- geometry / rules

def upright_box(T_world_from_camera, T_world_from_object, info_entry):
    """GT pose + models_info entry -> (center_cam, dimensions [W, H, L], R_cam) in the upright
    rectified camera."""
    lo, size = hf.model_aabb(info_entry)
    T_co = hf.inv_se3(T_world_from_camera) @ T_world_from_object
    center, dims, R = hf.box_from_model_aabb(lo, size, T_co)
    return hf.R_UP_FROM_RAW @ center, dims, hf.R_UP_FROM_RAW @ R


def world_from_upright_camera(T_world_from_camera):
    T = np.eye(4)
    T[:3, :3] = hf.R_UP_FROM_RAW.T
    return T_world_from_camera @ T


def presence_rule(listed, vis_modeled, vis_predicted, mask_px_fisheye, mask_px, box_in_view):
    """One object-frame -> (presence, visibility).

    ``vis_predicted`` None = field missing; ``mask_px_fisheye`` / ``mask_px`` = SAM2 modal-mask area
    in the fisheye / rectified image; ``box_in_view`` = the 3D box reaches the rectified image."""
    visib = (float(np.clip(min(vis_modeled, vis_predicted), 0.0, 1.0))
             if listed and vis_predicted is not None else None)
    if mask_px == 0 and not box_in_view:
        return S.ABSENT, 0.0 if visib is None else visib          # outside the rectified view / behind
    if visib is None:
        return S.UNKNOWN, -1.0                                    # no RGB visibility annotation
    if visib >= MIN_VISIB and mask_px >= MIN_MASK_PX:
        return S.PRESENT, visib
    if mask_px == 0 and mask_px_fisheye > 0:
        return S.ABSENT, visib                                    # visible part outside the pinhole FOV
    if mask_px_fisheye == 0 and vis_modeled < MIN_VISIB:
        return S.ABSENT, visib                                    # render and SAM2 agree: not visible
    return S.UNKNOWN, visib    # 0 < visib < 0.1, tiny mask, or SAM2 mask empty while the render is visible


def symmetry_of(info_entry):
    sym = {k: info_entry[k] for k in ('symmetries_discrete', 'symmetries_continuous') if k in info_entry}
    if not sym:
        return None
    sym['frame'] = ('BOP models_info.json, model frame, meters (4x4 row-major for discrete); the box local '
                    'frame is the model frame shifted by model.box_center_in_model_m (same axes)')
    return sym


class Rectifier:
    """Static centred pinhole of one clip (from the frame-0 calibration) + per-frame warp maps."""

    def __init__(self, calib0):
        fish0 = hf.Fisheye624.from_calibration(calib0)
        self.width, self.height = fish0.width, fish0.height
        self.K_official = hf.pinhole_K_centered(fish0)            # raw orientation, integer centres
        self.K = hf.upright_K(hf.to_wt3d_K(self.K_official), self.height)   # upright, WT3D pixels
        u, v = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        self.rays = np.stack([(u-self.K_official[0, 2])/self.K_official[0, 0],
                              (v-self.K_official[1, 2])/self.K_official[1, 1], np.ones_like(u)], -1)
        self._params, self._maps = None, None

    def maps(self, calib):
        params = tuple(calib['projection_params'])
        if params != self._params:
            fish = hf.Fisheye624.from_calibration(calib)
            if (fish.width, fish.height) != (self.width, self.height):
                raise ValueError('image size changed within a clip')
            uv = fish.project(self.rays)
            self._params, self._maps = params, (uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32))
        return self._maps

    def image(self, image, calib):
        return hf.upright_image(hf.remap(image, self.maps(calib)))

    def mask(self, mask, calib):
        return hf.upright_image(hf.remap(mask.astype(np.uint8), self.maps(calib), nearest=True)) > 0


# ----------------------------------------------------------------------------- one clip

def convert_clip(tar_path, clip, models_info, wt3d_root, split, *, tar_sha256=None, write_frames=True,
                 provenance_extra=None):
    """Convert one HOT3D clip; returns (index row, note). Writes frames + the video file."""
    wt3d_root, tar_path = Path(wt3d_root), Path(tar_path)
    clip_id = int(clip['clip_id'])
    vid = f'{DATASET}_{clip_id:06d}'
    frames, ann = read_clip(tar_path)
    F = len(frames)
    rect = Rectifier(ann[frames[0]][0][RGB]['calibration'])
    Wr, Hr = rect.height, rect.width                     # upright image: width = raw height
    frame_dir_rel = RAW_REL/'rectified'/vid
    frame_dir = wt3d_root/frame_dir_rel
    frame_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(k) for f in frames for k in ann[f][1]})
    N = len(ids)
    column = {oid: j for j, oid in enumerate(ids)}
    arrays = S.empty_track_arrays(F, N)
    pose = np.zeros((F, 4, 4))
    stamps = np.zeros(F, np.int64)
    names, uids, mask_entries = {}, {}, []
    listed = np.zeros((F, N), bool)
    mask_px = np.zeros((F, N), np.int64)
    mask_px_fish = np.zeros((F, N), np.int64)
    vis_mod, vis_pred = np.zeros((F, N)), np.full((F, N), np.nan)   # NaN: visibilities_predicted missing
    with tarfile.open(tar_path) as tar:
        for t, f in enumerate(frames):
            cams, objs, info = ann[f]
            cam = cams[RGB]
            stamps[t] = int(info['image_timestamps_ns'][RGB])
            T_wc = hf.se3_from_dict(cam['T_world_from_camera'])
            pose[t] = world_from_upright_camera(T_wc)
            if write_frames:
                Image.fromarray(rect.image(read_image(tar, f), cam['calibration'])).save(
                    frame_dir/f'{f:06d}.jpg', quality=JPEG_QUALITY)
            for key, instances in objs.items():
                if len(instances) != 1:
                    raise ValueError(f'{vid} frame {f}: {len(instances)} instances of object {key}')
                inst = instances[0]
                oid = int(inst['object_bop_id'])
                j = column[oid]
                names[oid], uids[oid] = inst['object_name'], str(inst['object_uid'])
                center, dims, R = upright_box(T_wc, hf.se3_from_dict(inst['T_world_from_object']), models_info[str(oid)])
                arrays['center_cam'][t, j], arrays['dimensions'][t, j], arrays['R_cam'][t, j] = center, dims, R
                arrays['valid3D'][t, j] = True
                arrays['valid3D_components'][t, j] = True
                arrays['box3d_source'][t, j] = S.SOURCE['manual']
                listed[t, j] = RGB in inst['visibilities_modeled']
                if listed[t, j] and RGB in inst.get('masks_modal', {}):
                    m_fish = decode_hot3d_rle(inst['masks_modal'][RGB])
                    mask_px_fish[t, j] = int(m_fish.sum())
                    m = rect.mask(m_fish, cam['calibration'])
                    mask_px[t, j] = int(m.sum())
                    if mask_px[t, j]:
                        arrays['bbox2D_tight'][t, j] = B.mask_box(m)
                        mask_entries.append((t, j, MK.encode(m)))
                vis_mod[t, j] = float(inst['visibilities_modeled'].get(RGB, 0.0))
                if RGB in inst.get('visibilities_predicted', {}):
                    vis_pred[t, j] = float(inst['visibilities_predicted'][RGB])
    K = rect.K
    valid = arrays['valid3D']
    proj, trunc, truncation = B.box2d_from_3d(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'],
                                              K, Wr, Hr)
    arrays['bbox2D_proj'] = np.where(valid[..., None], proj, -1).astype(np.float32)
    arrays['bbox2D_trunc'] = np.where(valid[..., None], trunc, -1).astype(np.float32)
    arrays['truncation'] = np.where(valid, truncation, -1).astype(np.float32)
    arrays['behind_camera'] = valid & (arrays['center_cam'][..., 2] <= 0)
    in_view = valid & B.box_present(arrays['bbox2D_trunc'])
    reasons = {'0<visib<0.1 or small mask': 0, 'sam2_mask_empty_but_render_visible': 0,
               'rgb_not_listed_box_in_view': 0, 'no_visibilities_predicted': 0, 'not_annotated': 0}
    for t in range(F):
        for j in range(N):
            if not valid[t, j]:
                arrays['presence'][t, j], arrays['visibility'][t, j] = S.UNKNOWN, -1.0
                reasons['not_annotated'] += 1
                continue
            vp = None if np.isnan(vis_pred[t, j]) else float(vis_pred[t, j])
            p, vis = presence_rule(bool(listed[t, j]), float(vis_mod[t, j]), vp, int(mask_px_fish[t, j]),
                                   int(mask_px[t, j]), bool(in_view[t, j]))
            arrays['presence'][t, j], arrays['visibility'][t, j] = p, vis
            if p == S.UNKNOWN:
                key = ('rgb_not_listed_box_in_view' if not listed[t, j] else
                       'no_visibilities_predicted' if vp is None else
                       'sam2_mask_empty_but_render_visible' if mask_px_fish[t, j] == 0 else
                       '0<visib<0.1 or small mask')
                reasons[key] += 1
    # Tracks: prompt at the first frame with presence 1, valid 3D and a tight box.
    keep, tracks, dropped = [], [], []
    for j, oid in enumerate(ids):
        ok = np.flatnonzero((arrays['presence'][:, j] == S.PRESENT) & valid[:, j]
                            & B.box_present(arrays['bbox2D_tight'][:, j]))
        if not len(ok):
            dropped.append(dict(object_bop_id=oid, name=names.get(oid), reason='never present with a tight box'))
            continue
        row = int(ok[0])
        entry = models_info[str(oid)]
        lo, size = hf.model_aabb(entry)
        keep.append(j)
        tracks.append(dict(
            track_id=int(oid), category_name=names[oid], rigid=True, symmetry=symmetry_of(entry),
            source_ids=dict(object_bop_id=int(oid), object_uid=uids[oid]),
            model=dict(aabb_min_m=lo.tolist(), aabb_size_m=size.tolist(),
                       box_center_in_model_m=(lo+size/2).tolist(), diameter_m=float(entry['diameter']),
                       dimensions_WHL_m=[float(size[2]), float(size[1]), float(size[0])]),
            prompt=dict(frame_index=int(frames[row]), source='bbox2D_tight', has_mask=True,
                        bbox2D=[float(v) for v in arrays['bbox2D_tight'][row, j]])))
    if not keep:
        return None, dict(video_id=vid, skipped='no object is ever present with a tight box')
    presence_all = arrays['presence'].copy()
    arrays = {k: v[:, keep] for k, v in arrays.items()}
    remap = {j: k for k, j in enumerate(keep)}
    arrays['mask_rle'], arrays['mask_index'] = MK.pack([(t, remap[j], c) for t, j, c in mask_entries if j in remap])
    frame_index = np.asarray(frames, np.int64)
    arrays.update(frame_index=frame_index, timestamp_s=(stamps-stamps[0])*1e-9, K=K.astype(np.float32),
                  world_from_camera=pose.astype(np.float32),
                  frame_path=np.array([str(frame_dir_rel/f'{f:06d}.jpg') for f in frames]))
    first_info = ann[frames[0]][2]
    rectification = dict(
        derived_data=True, method='per-frame FISHEYE624 -> static centred pinhole (cv2.remap bilinear), then 90 deg clockwise',
        reference='HOT3D AriaDataProvider.get_undistorted_image (projectaria get_linear_camera_calibration + '
                  'distort_by_calibration); upright like HOT3D clips/vis_clips.py np.rot90(k=3)',
        fisheye_model='FISHEYE624 [f, cx, cy, k0..k5, p0, p1, s0..s3], per-frame online calibration (cameras.json)',
        pinhole_raw_official=dict(f=float(rect.K_official[0, 0]), cx=float(rect.K_official[0, 2]),
                                  cy=float(rect.K_official[1, 2]), pixel_convention='integer centres'),
        K_upright_wt3d=K.tolist(), R_up_from_raw=hf.R_UP_FROM_RAW.tolist(), image_size_wh=[Wr, Hr],
        mask_interpolation='nearest', jpeg_quality=JPEG_QUALITY, frames_dir=str(frame_dir_rel),
        code=['scripts/data_prep/wt3d/hot3d_fisheye.py', CONVERTER])
    if write_frames:
        (frame_dir/'rectification.json').write_text(json.dumps(dict(video_id=vid, **rectification), indent=1))
    raw_rel = str(RAW_REL/clip['tar'])
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=vid, dataset=DATASET, split=split,
        license=LICENSE, gt_quality='human',
        source=dict(kind='frames', width=int(Wr), height=int(Hr), native_fps=NATIVE_FPS, time_base='sensor',
                    frame_path_template=str(frame_dir_rel/'{frame_index:06d}.jpg'), derived=True,
                    raw=dict(path=raw_rel, sha256=tar_sha256, stream=RGB,
                             image='Aria RGB fisheye 1408x1408, sensor orientation (displayed rotated 90 deg cw)'),
                    hot3d_clip_id=clip_id, sequence_id=first_info['sequence_id'],
                    participant_id=first_info.get('participant_id'), device=first_info['device'],
                    first_timestamp_ns=int(stamps[0]), timestamp_clock='Aria device time (image_timestamps_ns[214-1])'),
        camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='world_from_camera',
                    gravity_world=[0.0, 0.0, 1.0], rectification=rectification,
                    note='world = HOT3D mocap frame (meters, z up for Aria); pose is that of the upright pinhole'),
        tracks=tracks, modalities={},
        provenance=dict(converter=CONVERTER, raw_tar=raw_rel, raw_tar_sha256=tar_sha256,
                        models_info=str(RAW_REL/'object_models'/'models_info.json'),
                        box_mapping='R_cam = R_up R_co; center = R_up (R_co (aabb_min + size/2) + t_co); '
                                    'dimensions [W,H,L] = [size_z, size_y, size_x]',
                        presence_rule=f'0 if no rectified SAM2 mask and the 3D box misses the view; unlisted RGB: else -1; '
                                      f'1 if min(vis_modeled, vis_predicted) >= {MIN_VISIB} and rectified modal mask >= '
                                      f'{MIN_MASK_PX} px; 0 if the mask is only outside the pinhole FOV or (no SAM2 mask and '
                                      f'vis_modeled < {MIN_VISIB}); else -1 (incl. empty SAM2 mask while the render is visible)',
                        not_used='boxes_amodal (offset from the GT-pose projection by up to ~7 px), hands',
                        no_depth='Aria has no depth sensor; HOT3D-Clips ships no depth',
                        dropped_tracks=dropped, **(provenance_extra or {})))
    out = wt3d_root/'wt3d_v1'/DATASET/split/'videos'/f'{vid}.npz'
    meta, arrays, rule_dropped = apply_prompt_rule(meta, arrays, keep_unprompted=False)  # shared rule wt3d_prompt_v2 (benchmark-only dataset)
    if meta is None:
        return None, dict(video_id=vid, skipped='no track satisfies wt3d_prompt_v2')
    info, report = S.write_video(out, meta, arrays, check_files=True, root=wt3d_root)
    note = dict(video_id=vid, warnings=dict(report.warnings), stats=report.stats, dropped_tracks=dropped,
                unknown_reasons=reasons, rgb_listed=int(listed.sum()), object_frames=int(valid.sum()),
                presence_all_tracks={str(k): int((presence_all == k).sum()) for k in (1, 0, -1)})
    return dict(info, path=f'videos/{vid}.npz'), note


# ----------------------------------------------------------------------------- visual checks

def write_visuals(split_dir, wt3d_root, gif_videos=2, sheet_rows=(0, 50, 100, 149)):
    """Contact sheets for every video and GIFs (6 FPS) for the first ``gif_videos`` ones, drawn from
    the converted files alone (rectified frames + K + boxes)."""
    from wilddet3d.eval.track3d import visualize as V

    out = Path(split_dir)/'_visual'
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for k, row in enumerate(S.read_index(split_dir)):
        video = S.read_video(Path(split_dir)/row['path'])
        rows = [r for r in sheet_rows if r < video.num_frames]
        sheet = V.contact_sheet(video, rows, root=wt3d_root)
        Image.fromarray(sheet).save(out/f'{video.video_id}.jpg', quality=90)
        written.append(str(out/f'{video.video_id}.jpg'))
        if k < gif_videos:
            V.write_gif(video, out/f'{video.video_id}.gif', list(range(0, video.num_frames, 5)), root=wt3d_root,
                        tile_height=360, fps=6)
            written.append(str(out/f'{video.video_id}.gif'))
    return written


# ----------------------------------------------------------------------------- main

def _work(args):
    tar_path, clip, models_info, wt3d_root, split, sha, extra = args
    try:
        return clip['clip_id'], convert_clip(tar_path, clip, models_info, wt3d_root, split, tar_sha256=sha,
                                             provenance_extra=extra), None
    except Exception as error:  # reported per clip; the run continues
        return clip['clip_id'], (None, None), f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root())
    parser.add_argument('--split', default='train')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--visual-only', action='store_true', help='only (re)draw <split>/_visual')
    args = parser.parse_args(argv)
    if args.visual_only:
        print('\n'.join(write_visuals(args.root/'wt3d_v1'/DATASET/args.split, args.root)))
        return
    raw = args.root/RAW_REL
    selection = json.loads((raw/'_receipts'/'selection.json').read_text())
    models_info = json.loads((raw/'object_models'/'models_info.json').read_text())
    extra = dict(selection=str(RAW_REL/'_receipts'/'selection.json'), hf_repo=selection['repo'],
                 hf_revision=selection['revision'],
                 models_info_sha256=S.sha256_file(raw/'object_models'/'models_info.json'),
                 split_note='HOT3D-Clips train split (only split with public object GT): zero-shot evaluation')
    out_dir = args.root/'wt3d_v1'/DATASET/args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for clip in selection['clips'][:args.limit]:
        receipt = raw/'_receipts'/(clip['tar']+'.json')
        sha = json.loads(receipt.read_text())['sha256'] if receipt.exists() else None
        jobs.append((raw/clip['tar'], clip, models_info, args.root, args.split, sha, extra))
    rows, notes, failures = [], [], []
    started = time.time()
    with ProcessPoolExecutor(min(args.workers, 16)) as pool:
        for job in as_completed([pool.submit(_work, j) for j in jobs]):
            clip_id, (row, note), error = job.result()
            if error:
                failures.append(dict(clip_id=clip_id, error=error))
                print(f'clip {clip_id} FAILED: {error}', flush=True)
                continue
            notes.append(note)
            if row:
                rows.append(row)
            print(f'clip {clip_id}: {note.get("warnings")} {note.get("stats", {}).get("presence_counts")}', flush=True)
    S.write_index(out_dir, rows)
    warnings, presence, reasons = {}, {'1': 0, '0': 0, '-1': 0}, {}
    for n in notes:
        for key, value in (n.get('warnings') or {}).items():
            warnings[key] = warnings.get(key, 0)+value
        for key, value in (n.get('stats') or {}).get('presence_counts', {}).items():
            presence[key] += value
        for key, value in (n.get('unknown_reasons') or {}).items():
            reasons[key] = reasons.get(key, 0)+value
    report = dict(
        dataset=DATASET, split=args.split, videos=len(rows), tracks=sum(r['num_tracks'] for r in rows),
        frames=sum(r['num_frames'] for r in rows), object_frames=sum(n.get('object_frames', 0) for n in notes),
        object_frames_with_3d=sum((n.get('stats') or {}).get('object_frames_with_3d', 0) for n in notes),
        presence_counts=presence, unknown_reasons=reasons, validator_warnings=warnings,
        dropped_tracks=[dict(video_id=n['video_id'], **d) for n in notes for d in n.get('dropped_tracks', [])],
        skipped=[n for n in notes if n.get('skipped')], failures=failures,
        depth_coverage='none (no depth modality: Aria has no depth sensor)',
        rectified_frames_dir=str(RAW_REL/'rectified'), seconds=round(time.time()-started, 1),
        per_video=sorted(notes, key=lambda n: n['video_id']))
    (out_dir/'conversion_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_video', 'dropped_tracks')}, indent=1))
    if failures:
        sys.exit(1)
    print('\n'.join(write_visuals(out_dir, args.root)), flush=True)


if __name__ == '__main__':
    main()
