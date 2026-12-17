#!/usr/bin/env python
"""DynOPETs (RA-L 2025) -> WT3D-Video v1 (one handheld object per RGB-D video, 15 Hz, 640x480).

Raw layout (WT3D_ROOT/raw/dynopets, see RAW_FORMAT_NOTES.md there):
  <subset>/groundtruth/<seq>.h5      Object_to_camera [F,4,4] (object/CAD frame -> OpenCV camera, m),
                                     frame_tstamps [F] (s), intrinsics [3,3], gripper_to_world [F,4,4]
                                     (mocap marker body -> mocap world), gripper_to_cam_constant [4,4]
  <subset>/<cat>/<seq>/color/NNNN_color.png  RGB; depth/NNNN_depth.png uint16 mm registered to RGB (0 =
                                     invalid); mask/NNNN_mask.png official SAM2 mask (object = gray < 100);
                                     model/Model.obj CAD scan in meters, centred, NOCS-style axes (y up)

Conversion (checked numerically by check_dynopets_raw.py):
  * R_cam = polar(Object_to_camera[:3,:3]): the released rotation blocks drift from orthonormality
    along each sequence (exact at frame 0, up to 0.155 max |R^T R - I|, singular values down to 0.91);
    the nearest rotation is used, the raw value is never scaled into the box.
  * Box = CAD model AABB (centre c, extents (sx, sy, sz) along model x, y, z):
    center_cam = R_cam c + t, dimensions [W, H, L] = [sz, sy, sx], so WildDet3D local x = L = model x,
    y = H = model y (object up), z = W = model z (boxes.corners reproduces T @ AABB corners exactly).
  * K: official intrinsics (pixel centres on integers, cloud_generater.py) -> WT3D pixel-edge
    convention by adding 0.5 to the principal point.
  * world_from_camera = gripper_to_world @ inv(gripper_to_cam_constant) (static background is
    consistent to ~6 mm only with this composition); OptiTrack world, +y up.
  * presence: official mask non-empty -> 1; empty mask and CAD silhouette outside the image -> 0
    (out of view); empty mask, silhouette in view and >= 90 % of its valid sensor-depth pixels at
    least 2 cm in front of the CAD surface -> 0 (occluded); other empty masks -> -1.
  * bbox2D_tight from the official mask; bbox2D_proj/trunc/truncation from the 3D box; masks stored
    as COCO RLE; depth cache wildtrack_native_centerpad_depth_v2 from the registered sensor depth.
  * prompt: shared rule wt3d_prompt_v2 (protocol.choose_prompt); a sequence whose track has no
    eligible frame is dropped (reported as skipped).

Usage: python convert_dynopets.py [--root ROOT] [--workers 8] [--visual]
"""
from __future__ import annotations

import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')  # one thread per worker process (shared CPU node)

import argparse
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import h5py
import numpy as np

from wilddet3d.wt3d import boxes as B
from wilddet3d.wt3d import depth as D
from wilddet3d.wt3d import masks as MK
from wilddet3d.wt3d import protocol as P
from wilddet3d.wt3d import schema as S

DATASET = 'dynopets'
RAW_REL = Path('raw')/DATASET
CONVERTER = 'scripts/data_prep/wt3d/convert_dynopets.py'
NATIVE_FPS = 15.0
SPLITS = {'COPE119': 'cope119_test', 'UOPE56': 'uope56'}
LICENSE = ('DynOPETs: CC BY-NC-SA 4.0 per the official README (the repo LICENSE file holds CC BY 4.0 text; '
           'conflicting, treated as CC BY-NC-SA 4.0); github.com/Launch-on-Titania/DynOPETs')
GT_NOTE = ('official DynOPETs object poses: FoundationPose estimates refined by a global EKF/RTS smoother and '
           'pose-graph optimisation with point tracking (paper III-D); validated against mocap on 10 extra '
           'sequences: mean ATE ~5 mm, RPE < 0.2 deg (supplementary Tables VII-IX)')
SYMMETRIC_CATEGORIES = {'bottle', 'bowl', 'can'}
OCCLUSION_MARGIN_M = 0.02
OCCLUDED_FRACTION = 0.9
MIN_DEPTH_PX = 20


# ----------------------------------------------------------------------------- geometry helpers

def polar(R):
    """Nearest proper rotation (Frobenius) of [..., 3, 3]."""
    R = np.asarray(R, np.float64)
    U, _, Vt = np.linalg.svd(R)
    d = np.ones(R.shape[:-2] + (3,))
    d[..., 2] = np.sign(np.linalg.det(U @ Vt))
    return (U*d[..., None, :]) @ Vt


def orth_error(R):
    R = np.asarray(R, np.float64)
    return np.abs(np.einsum('...ji,...jk->...ik', R, R) - np.eye(3)).max(axis=(-1, -2))


def load_obj(path):
    """Vertices [V,3] (m) and triangles [F,3] (0-based; polygons fan-triangulated) of an OBJ file."""
    verts, faces = [], []
    with open(path) as stream:
        for line in stream:
            if line.startswith('v '):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                idx = [int(tok.split('/')[0]) for tok in line.split()[1:]]
                for k in range(1, len(idx)-1):
                    faces.append([idx[0], idx[k], idx[k+1]])
    V = np.asarray(verts, np.float64).reshape(-1, 3)
    Fc = np.asarray(faces, np.int64).reshape(-1, 3)
    Fc = np.where(Fc > 0, Fc-1, Fc+len(V))
    if not len(V) or not len(Fc) or Fc.min() < 0 or Fc.max() >= len(V):
        raise ValueError(f'bad OBJ {path}')
    return V, Fc


def model_box(V):
    """AABB centre and extents (x, y, z) of model vertices."""
    lo, hi = V.min(0), V.max(0)
    return (lo+hi)/2, hi-lo


def pose_to_box(T_o2c, center_obj, extent_xyz):
    """Official pose(s) [...,4,4] + model AABB -> (center_cam, dimensions [W,H,L], R_cam)."""
    T = np.asarray(T_o2c, np.float64)
    R = polar(T[..., :3, :3])
    center = np.einsum('...ij,j->...i', R, np.asarray(center_obj, np.float64)) + T[..., :3, 3]
    ext = np.asarray(extent_xyz, np.float64)
    dims = np.broadcast_to(np.array([ext[2], ext[1], ext[0]]), center.shape).copy()
    return center, dims, R


def k_wt3d(K_official):
    """Official K (pixel centres on integers) -> WT3D K (pixel edges on integers)."""
    K = np.asarray(K_official, np.float64).copy()
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return K


def world_from_camera(G, X):
    """gripper_to_world [F,4,4] and gripper_to_cam_constant [4,4] -> rigid world_from_camera [F,4,4]."""
    T = np.asarray(G, np.float64) @ np.linalg.inv(np.asarray(X, np.float64))
    T[..., :3, :3] = polar(T[..., :3, :3])
    T[..., 3, :] = (0, 0, 0, 1)
    return T


def render_model(V_cam, Fc, K_official, height, width):
    """Flat-shaded z-buffer of a posed mesh in the official pixel convention (inf = background)."""
    zbuf = np.full((height, width), np.inf)
    if not len(V_cam) or (V_cam[:, 2] <= 1e-3).any():
        return zbuf  # (objects are always 0.6-1.2 m in front of the camera in DynOPETs)
    uv = V_cam @ np.asarray(K_official, np.float64).T
    uv = uv[:, :2]/uv[:, 2:3]
    tri_uv = uv[Fc]
    tri_z = V_cam[Fc, 2].mean(1)
    lo = np.floor(tri_uv.min(1)).astype(int)
    hi = np.ceil(tri_uv.max(1)).astype(int)
    keep = (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] < width) & (lo[:, 1] < height)
    for k in np.flatnonzero(keep):
        x0, y0 = max(lo[k, 0], 0), max(lo[k, 1], 0)
        x1, y1 = min(hi[k, 0], width-1), min(hi[k, 1], height-1)
        if x1 < x0 or y1 < y0:
            continue
        patch = np.zeros((y1-y0+1, x1-x0+1), np.uint8)
        pts = np.round((tri_uv[k]-(x0, y0))*16).astype(np.int32)
        cv2.fillConvexPoly(patch, pts, 1, cv2.LINE_8, 4)
        sub = zbuf[y0:y1+1, x0:x1+1]
        np.minimum(sub, np.where(patch > 0, tri_z[k], np.inf), out=sub)
    return zbuf


def presence_rule(mask_px, cad_depth, sensor_depth):
    """(presence, reason) from the official mask size, CAD z-buffer and sensor depth (meters, 0 = invalid)."""
    if mask_px > 0:
        return S.PRESENT, 'mask'
    sil = np.isfinite(cad_depth)
    if not sil.any():
        return S.ABSENT, 'out_of_view'
    valid = sil & (sensor_depth > 0)
    if valid.sum() >= MIN_DEPTH_PX:
        occluded = sensor_depth[valid] < cad_depth[valid] - OCCLUSION_MARGIN_M
        if occluded.mean() >= OCCLUDED_FRACTION:
            return S.ABSENT, 'occluded'
    return S.UNKNOWN, 'empty_mask_in_view'


def symmetry_of(category):
    if category in SYMMETRIC_CATEGORIES:
        return dict(type='continuous', axis_local='y',
                    note='category prior (shape is rotationally symmetric about the model/box y = H axis); '
                         'DynOPETs does not annotate symmetry; textures may break visual symmetry')
    return None


# ----------------------------------------------------------------------------- one sequence

def sequence_dir(raw, subset, seq):
    return raw/subset/seq.split('_')[0]/seq


def sequence_complete(raw, subset, seq):
    sdir = sequence_dir(raw, subset, seq)
    h5 = raw/subset/'groundtruth'/f'{seq}.h5'
    if not (h5.exists() and (sdir/'model'/'Model.obj').exists()):
        return False
    with h5py.File(h5, 'r') as f:
        n = len(f['Object_to_camera'])
    return all(len(list((sdir/d).glob('*.png'))) == n for d in ('color', 'depth', 'mask'))


def git_head(repo):
    try:
        return subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def convert_sequence(wt3d_root, subset, seq, *, split=None, archive_sha256=None, h5_sha256=None, git=None):
    wt3d_root = Path(wt3d_root)
    raw = wt3d_root/RAW_REL
    split = split or SPLITS[subset]
    sdir = sequence_dir(raw, subset, seq)
    srel = RAW_REL/subset/seq.split('_')[0]/seq
    video_id = f'{DATASET}_{seq}'
    h5_path = raw/subset/'groundtruth'/f'{seq}.h5'
    with h5py.File(h5_path, 'r') as f:
        T_o2c = f['Object_to_camera'][()].astype(np.float64)
        stamps = f['frame_tstamps'][()].astype(np.float64)
        K_off = f['intrinsics'][()].astype(np.float64)
        G = f['gripper_to_world'][()].astype(np.float64)
        X = f['gripper_to_cam_constant'][()].astype(np.float64)
        name = f['sequence_name'][()]
    name = name.decode() if isinstance(name, bytes) else str(name)
    if name != seq:
        raise ValueError(f'h5 sequence_name {name} != {seq}')
    F = len(T_o2c)
    if not (len(stamps) == len(G) == F):
        raise ValueError('h5 arrays disagree in length')
    intr = np.loadtxt(sdir/'intrinsics.txt')
    if not np.allclose(intr[:4], [K_off[0, 0], K_off[1, 1], K_off[0, 2], K_off[1, 2]], atol=1e-3):
        raise ValueError('intrinsics.txt disagrees with the h5 intrinsics')
    height, width = int(intr[6]), int(intr[7])
    K = k_wt3d(K_off)
    V, Fc = load_obj(sdir/'model'/'Model.obj')
    c_obj, ext = model_box(V)
    category = seq.split('_')[0]

    frames = np.arange(F, dtype=np.int64)
    native = np.abs(stamps - frames/NATIVE_FPS).max() < 1e-6
    center, dims, R = pose_to_box(T_o2c, c_obj, ext)
    raw_orth = orth_error(T_o2c[:, :3, :3])
    signs = B.CORNER_SIGNS*ext/2 + c_obj
    raw_corners = np.einsum('fij,kj->fki', T_o2c[:, :3, :3], signs) + T_o2c[:, None, :3, 3]
    raw_vs_polar_mm = np.abs(raw_corners - B.corners(center, dims, R)).max(axis=(1, 2))*1000

    arrays = S.empty_track_arrays(F, 1)
    arrays['center_cam'][:, 0] = center
    arrays['dimensions'][:, 0] = dims
    arrays['R_cam'][:, 0] = R
    finite = np.isfinite(T_o2c).all(axis=(1, 2)) & (center[:, 2] > 0)
    arrays['valid3D'][:, 0] = finite
    arrays['valid3D_components'][:, 0] = finite[:, None]
    arrays['box3d_source'][:, 0] = np.where(finite, S.SOURCE['manual'], S.SOURCE['none'])
    proj, trunc, truncation = B.box2d_from_3d(center, dims, R, K, width, height)
    arrays['bbox2D_proj'][:, 0] = proj
    arrays['bbox2D_trunc'][:, 0] = trunc
    arrays['truncation'][:, 0] = truncation
    arrays['behind_camera'][:, 0] = center[:, 2] <= 0

    mask_entries, depth_maps, reasons = [], [], {}
    mask_px = np.zeros(F, np.int64)
    mask_in_cad = np.full(F, np.nan)
    depth_valid_frac = np.zeros(F)
    for t in range(F):
        gray = cv2.imread(str(sdir/'mask'/f'{t:04d}_mask.png'), cv2.IMREAD_GRAYSCALE)
        dep = cv2.imread(str(sdir/'depth'/f'{t:04d}_depth.png'), cv2.IMREAD_UNCHANGED)
        if gray is None or dep is None or gray.shape != (height, width) or dep.shape != (height, width) \
                or dep.dtype != np.uint16:
            raise ValueError(f'frame {t}: unexpected mask/depth image')
        mask = gray < 100
        depth_m = dep.astype(np.float32)/1000.
        depth_valid_frac[t] = float((dep > 0).mean())
        mask_px[t] = int(mask.sum())
        need_render = mask_px[t] == 0 or t % 5 == 0
        cad = render_model(V @ R[t].T + T_o2c[t, :3, 3], Fc, K_off, height, width) if need_render else None
        if cad is not None and mask_px[t]:
            mask_in_cad[t] = float((mask & np.isfinite(cad)).sum()/mask_px[t])
        p, reason = presence_rule(mask_px[t], cad if cad is not None else np.full((1, 1), np.inf), depth_m)
        reasons[reason] = reasons.get(reason, 0) + 1
        arrays['presence'][t, 0] = p
        if mask_px[t]:
            arrays['bbox2D_tight'][t, 0] = B.mask_box(mask)
            mask_entries.append((t, 0, MK.encode(mask)))
        depth_maps.append(np.where(dep > 0, depth_m, np.nan).astype(np.float32))
    arrays['mask_rle'], arrays['mask_index'] = MK.pack(mask_entries)

    arrays['frame_index'] = frames
    prompt = P.choose_prompt(arrays, 0)
    if prompt is None:
        return None, dict(video_id=video_id, sequence=seq, subset=subset,
                          skipped=f'track dropped: no frame satisfies {P.PROMPT_RULE}')
    prompt['has_mask'] = prompt['source'] == 'bbox2D_tight'

    depth_rel = Path('wt3d_v1')/DATASET/split/'depth'/f'{video_id}.npz'
    depth_source = dict(sensor='Structure Sensor Pro on iPad Pro (paper III-B)',
                        registration='depth warped to the RGB camera by the authors\' SDK-based driver (paper III-C); '
                                     'same 640x480 pixel grid as color, checked: posed CAD surface vs back-projected '
                                     'depth median ~1.7 mm',
                        raw=str(srel/'depth'), encoding='uint16 PNG, millimetres, 0 = invalid')
    dinfo = D.write_depth_cache(wt3d_root/depth_rel, video_id, frames, depth_maps, (height, width), source=depth_source)

    model_rel = srel/'model'/'Model.obj'
    track = dict(
        track_id=0, category_name=None if category == 'others' else category, rigid=True,
        symmetry=symmetry_of(category),
        prompt=prompt,
        source_ids=dict(subset=subset, sequence=seq),
        model=dict(path=str(model_rel), sha256=S.sha256_file(wt3d_root/model_rel), vertices=len(V), triangles=len(Fc),
                   aabb_center_m=c_obj.tolist(), extent_xyz_m=ext.tolist(),
                   dimensions_WHL_m=[float(ext[2]), float(ext[1]), float(ext[0])],
                   axes='NOCS-style canonical frame (paper III-B): y = object up; box local x/y/z = model x/y/z'))
    arrays.update(
        frame_index=frames, timestamp_s=stamps, K=K.astype(np.float32),
        world_from_camera=world_from_camera(G, X).astype(np.float32),
        frame_path=np.array([str(srel/'color'/f'{t:04d}_color.png') for t in range(F)]))
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=video_id, dataset=DATASET, split=split,
        license=LICENSE, gt_quality='human', gt_note=GT_NOTE,
        source=dict(kind='frames', width=width, height=height, native_fps=NATIVE_FPS,
                    time_base='native_fps' if native else 'sensor', num_native_frames=F,
                    frame_path_template=str(srel/'color'/'{frame_index:04d}_color.png'),
                    subset=subset, sequence=seq),
        camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='world_from_camera',
                    gravity_world=[0.0, 1.0, 0.0],
                    K_official=K_off.tolist(), pixel_convention='K = official + 0.5 on the principal point '
                    '(official code puts pixel centres on integers)',
                    note='world = OptiTrack mocap frame (m, +y up: table normal within ~2-3 deg); '
                         'world_from_camera = gripper_to_world @ inv(gripper_to_cam_constant)'),
        tracks=[track],
        modalities=dict(depth=dict(format=dinfo['format'], path=str(depth_rel), sha256=dinfo['sha256'],
                                   mean_coverage=dinfo['mean_coverage'], frames_with_depth=dinfo['frames_with_depth'],
                                   **depth_source),
                        mask=dict(source='official DynOPETs mask PNGs (SAM2, modal/visible part, gray < 100)',
                                  stored='mask_rle/mask_index, every non-empty frame')),
        provenance=dict(
            converter=CONVERTER, git=git, raw_dir=str(srel), groundtruth=str(RAW_REL/subset/'groundtruth'/f'{seq}.h5'),
            groundtruth_sha256=h5_sha256, archive_sha256=archive_sha256,
            box_mapping='R_cam = polar(Object_to_camera[:3,:3]); center_cam = R_cam c_aabb + t; '
                        'dimensions [W,H,L] = [extent_z, extent_y, extent_x] of the CAD model AABB',
            rotation_projection=dict(raw_orth_err_max=float(raw_orth.max()),
                                     raw_orth_err_median=float(np.median(raw_orth)),
                                     raw_vs_polar_corner_mm_max=float(raw_vs_polar_mm.max())),
            presence_rule=('1: official mask non-empty; 0: empty mask and CAD silhouette outside the image, or '
                           f'>= {OCCLUDED_FRACTION:.0%} of the silhouette\'s valid sensor-depth pixels (>= {MIN_DEPTH_PX}) '
                           f'are >= {OCCLUSION_MARGIN_M*100:.0f} cm in front of the CAD surface; -1: other empty masks'),
            visibility='not provided by DynOPETs (stored -1)', prompt_rule=P.PROMPT_RULE))
    out = wt3d_root/'wt3d_v1'/DATASET/split/'videos'/f'{video_id}.npz'
    info, report = S.write_video(out, meta, arrays, check_files=True, root=wt3d_root)
    sampled = mask_in_cad[np.isfinite(mask_in_cad)]
    note = dict(video_id=video_id, sequence=seq, subset=subset, frames=F, warnings=dict(report.warnings),
                stats=report.stats, presence_reasons=reasons, time_base=meta['source']['time_base'],
                prompt_frame=int(prompt['frame_index']), mask_px_median=float(np.median(mask_px)),
                mask_inside_cad_median=float(np.median(sampled)) if len(sampled) else None,
                frames_mask_mostly_outside_cad=int((sampled < 0.5).sum()),
                depth_mean_coverage=dinfo['mean_coverage'], depth_frames=dinfo['frames_with_depth'],
                depth_valid_pixel_frac=float(depth_valid_frac.mean()),
                rotation_raw_orth_err_max=float(raw_orth.max()),
                raw_vs_polar_corner_mm_max=float(raw_vs_polar_mm.max()),
                dimensions_WHL_m=track['model']['dimensions_WHL_m'],
                center_depth_m=[float(center[:, 2].min()), float(center[:, 2].max())])
    return dict(info, path=f'videos/{video_id}.npz'), note


# ----------------------------------------------------------------------------- driver

def _limit_threads():
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def _work(args):
    wt3d_root, subset, seq, split, sha_a, sha_h, git = args
    _limit_threads()
    try:
        return seq, convert_sequence(wt3d_root, subset, seq, split=split, archive_sha256=sha_a, h5_sha256=sha_h,
                                     git=git), None
    except Exception as error:  # reported per sequence; the run continues
        return seq, (None, None), f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}'


def archive_receipts(raw):
    out = {}
    for path in (raw/'_receipts').glob('*__*.tar.gz.json'):
        rec = json.loads(path.read_text())
        for seq in rec.get('extracted', {}):
            out[seq] = rec['sha256']
    return out


def visualize_split(wt3d_root, split_dir, *, sheets=6, gifs=2):
    from wilddet3d.eval.track3d import visualize as V

    vis_dir = split_dir/'_visual'
    vis_dir.mkdir(exist_ok=True)
    rows = S.read_index(split_dir)
    written = []
    for k, row in enumerate(rows[:sheets]):
        video = S.read_video(split_dir/row['path'])
        F = video.num_frames
        picks = sorted({0, F//3, (2*F)//3, F-1})
        sheet = V.contact_sheet(video, picks, root=wt3d_root)
        path = vis_dir/f'{video.video_id}.jpg'
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(str(path))
        if k < gifs:
            gif = vis_dir/f'{video.video_id}.gif'
            V.write_gif(video, gif, list(range(0, F, 6))[:80], root=wt3d_root, tile_height=300, fps=5)
            written.append(str(gif))
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root())
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--only', nargs='*', help='sequence names')
    parser.add_argument('--visual', action='store_true', help='also render _visual sheets and GIFs')
    args = parser.parse_args(argv)
    _limit_threads()
    wt3d_root = args.root
    raw = wt3d_root/RAW_REL
    selection = json.loads((raw/'_receipts'/'selection.json').read_text())
    sha_archive = archive_receipts(raw)
    git = git_head(Path(__file__).resolve().parents[3])
    started = time.time()
    for subset, split in SPLITS.items():
        seqs = [s for s in selection['sequences'][subset] if not args.only or s in args.only]
        ready = [s for s in seqs if sequence_complete(raw, subset, s)]
        pending = [s for s in selection['sequences'][subset] if not sequence_complete(raw, subset, s)]
        out_dir = wt3d_root/'wt3d_v1'/DATASET/split
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for seq in ready:
            rec = raw/'_receipts'/f'{subset}__groundtruth__{seq}.h5.json'
            sha_h = json.loads(rec.read_text())['sha256'] if rec.exists() else None
            jobs.append((wt3d_root, subset, seq, split, sha_archive.get(seq), sha_h, git))
        rows, notes, failures = [], [], []
        if jobs:
            with ProcessPoolExecutor(min(args.workers, 16, len(jobs))) as pool:
                for job in as_completed([pool.submit(_work, j) for j in jobs]):
                    seq, (row, note), error = job.result()
                    if error:
                        failures.append(dict(sequence=seq, error=error))
                        print(f'{seq} FAILED: {error}', flush=True)
                        continue
                    notes.append(note)
                    if row:
                        rows.append(row)
                    print(f'{seq}: {note.get("warnings")} {note.get("presence_reasons")}', flush=True)
        # keep previously converted videos of this split that were not re-run now
        existing = {r['video_id']: r for r in (S.read_index(out_dir) if (out_dir/'index.jsonl').exists() else [])}
        existing.update({r['video_id']: r for r in rows})
        all_rows = [r for vid, r in sorted(existing.items()) if (out_dir/r['path']).exists()]
        S.write_index(out_dir, all_rows)
        old = out_dir/'conversion_report.json'
        old_report = json.loads(old.read_text()) if old.exists() else {}
        old_notes = {n['video_id']: n for n in old_report.get('per_video', [])}
        old_notes.update({n['video_id']: n for n in notes if not n.get('skipped')})
        skipped = {n['video_id']: n for n in old_report.get('skipped', [])}
        skipped.update({n['video_id']: n for n in notes if n.get('skipped')})
        skipped = [n for vid, n in sorted(skipped.items()) if vid not in {r['video_id'] for r in all_rows}]
        notes_all = [old_notes[r['video_id']] for r in all_rows if r['video_id'] in old_notes]
        warnings, presence, reasons = {}, {'1': 0, '0': 0, '-1': 0}, {}
        for n in notes_all:
            for key, value in (n.get('warnings') or {}).items():
                warnings[key] = warnings.get(key, 0) + value
            for key, value in (n.get('stats') or {}).get('presence_counts', {}).items():
                presence[key] += value
            for key, value in (n.get('presence_reasons') or {}).items():
                reasons[key] = reasons.get(key, 0) + value
        cov = [n['depth_mean_coverage'] for n in notes_all]
        report = dict(
            dataset=DATASET, split=split, subset=subset, videos=len(all_rows),
            tracks=sum(r['num_tracks'] for r in all_rows), frames=sum(r['num_frames'] for r in all_rows),
            object_frames_with_3d=sum((n.get('stats') or {}).get('object_frames_with_3d', 0) for n in notes_all),
            presence_counts=presence, presence_reasons=reasons, validator_warnings=warnings,
            depth=dict(format='wildtrack_native_centerpad_depth_v2', videos_with_depth=len(cov),
                       mean_patch_coverage=float(np.mean(cov)) if cov else None,
                       frames_with_depth=sum(n['depth_frames'] for n in notes_all)),
            rotation_projection=dict(raw_orth_err_max=max((n['rotation_raw_orth_err_max'] for n in notes_all), default=None),
                                     raw_vs_polar_corner_mm_max=max((n['raw_vs_polar_corner_mm_max'] for n in notes_all),
                                                                    default=None)),
            selected=len(selection['sequences'][subset]), pending_raw_download=pending,
            failures=failures, skipped=skipped, prompt_rule=P.PROMPT_RULE,
            seconds_this_run=round(time.time()-started, 1),
            per_video=sorted(notes_all, key=lambda n: n['video_id']))
        (out_dir/'conversion_report.json').write_text(json.dumps(report, indent=1) + '\n')
        print(json.dumps({k: v for k, v in report.items() if k not in ('per_video',)}, indent=1), flush=True)
        if args.visual and all_rows:
            print('visual:', visualize_split(wt3d_root, out_dir), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
