#!/usr/bin/env python3
"""nuScenes -> WT3D-Video v1, one video per (scene, camera), gt_quality = human.

Splits (one code path; only the selected scenes and the track rule differ):
* ``mini`` (default; v1.0-mini under WT3D_ROOT/raw/nuscenes): benchmark, the 10 v1.0-mini scenes.
* ``val`` (``--version v1.0-trainval --split val --dataroot DIR``): benchmark, the OFFICIAL val scenes
  (nuscenes-devkit ``splits.create_splits_scenes()['val']``, 150) -- kept for comparison with published
  models; same benchmark track rule as mini; listed as ``official_heldout_ids`` in
  ``raw/nuscenes/_receipts/selection.json`` so the registry excludes them from training.
* ``train`` (``--split train``): the OFFICIAL train scenes (700) minus the registry's held-out nuScenes
  scenes (the 8 v1.0-mini scenes from official train); tracks kept when present in the camera at least
  once, prompts by ``wt3d_prompt_v2`` with unprompted tracks kept, as for every training split.
trainval splits: frame paths are absolute (dataroot outside the WT3D root); ``provenance.axis_naming =
track_fixed_v1`` (the box axes come from the object's yaw-only rotation through one fixed P, so a track
keeps its naming); ``source.official_split``. Full-resolution depth: the ``WT3D_FULL_DEPTH_WRITE*`` env
tee of ``depth.write_depth_cache`` (kind sparse).

Raw layout and conventions: ``WT3D_ROOT/raw/nuscenes/RAW_FORMAT_NOTES.md`` (phase 1, with the numeric
checks in ``_checks/``). Reads the official JSON tables directly (no devkit needed); the real-data
test compares the result against nuscenes-devkit and Omni3D.

Videos   every scene x each of the 6 cameras; ``video_id = nusc_<scene>_<CAMERA>``.
Frames   the 2 Hz keyframes (annotated samples) of that camera. ``frame_index`` = position of the
         keyframe in the scene's ~12 Hz camera chain (sweeps included, so the unannotated 12 Hz
         frames keep their own indices); ``timestamp_s`` = camera timestamp minus the chain's first
         timestamp (``time_base='sensor'``).
Boxes    global sample_annotation -> camera with the ego pose AT THE CAMERA TIMESTAMP (devkit
         ``get_sample_data``; physically correct for per-camera videos and identical to the LiDAR
         depth registration). Omni3D instead used the LIDAR_TOP (sample) ego pose, a median 0.23 m
         / 2.7 px offset for CAM_FRONT in mini; ``--pose-time lidar`` reproduces Omni3D exactly.
         center_cam = R_gc t + t_gc;  R_cam = R_gc R(q) P;  dimensions = [w, h, l]
         with P = [[1,0,0],[0,0,1],[0,-1,0]] (WildDet3D local x=L=+x_nus, y=H=-z_nus, z=W=+y_nus).
Presence 1  annotated AND the near-plane-clipped projection overlaps the image (>= 1 px each side)
            AND visibility token >= 2 (>= 40 %, panorama of 6 cameras) AND lidar+radar points >= 1;
         0  annotated AND the projection misses this image (outside the frustum / behind);
         -1 annotated, in the image but visibility token 1 or no lidar/radar point (could be fully
            occluded here), or not annotated at this keyframe (outside annotation range).
Tracks   instance_token; prompt = first present keyframe with visibility >= 3, truncation <= 0.5
         and visible (truncated) box side >= 10 px; prompt box = ``bbox2D_trunc`` (nuScenes has no
         modal 2D boxes, ``bbox2D_tight`` stays -1). Tracks without such a frame are dropped.
Depth    LIDAR_TOP keyframe of the same sample -> ego(t_lidar) -> global -> ego(t_cam) -> camera,
         z > 1 m, nearest return per pixel (``D.points_to_depth``) -> wildtrack_native_centerpad_depth_v2.

Run:
    python -I scripts/data_prep/wt3d/convert_nuscenes.py [--visualize]
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.wt3d.protocol import apply_prompt_rule  # noqa: E402

CONVERTER = 'scripts/data_prep/wt3d/convert_nuscenes.py'
VERSION = 'v1.0-mini'
SPLIT = 'mini'
CAMERAS = ('CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT')
LICENSE = ('nuScenes Terms of Use (https://www.nuscenes.org/terms-of-use): CC BY-NC-SA 4.0, '
           'non-commercial use only')
P_NUS_FROM_WD = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
VISIBILITY = {'1': 0.2, '2': 0.5, '3': 0.7, '4': 0.9}  # Omni3D's nuScenes mapping (checked in phase 1)
MIN_LIDAR_DEPTH = 1.0  # devkit map_pointcloud_to_image min_dist: drops ego-body / camera-casing returns
PROMPT_MIN_VIS, PROMPT_MAX_TRUNC, PROMPT_MIN_SIDE = 3, 0.5, 10.0
PRESENT_MIN_VIS, IN_IMAGE_MIN_SIDE = 2, 1.0
CATEGORY = {
    'animal': 'animal', 'human.pedestrian.adult': 'pedestrian', 'human.pedestrian.child': 'child',
    'human.pedestrian.construction_worker': 'construction worker',
    'human.pedestrian.personal_mobility': 'personal mobility vehicle',
    'human.pedestrian.police_officer': 'police officer', 'human.pedestrian.stroller': 'stroller',
    'human.pedestrian.wheelchair': 'wheelchair', 'movable_object.barrier': 'barrier',
    'movable_object.debris': 'debris', 'movable_object.pushable_pullable': 'pushable pullable object',
    'movable_object.trafficcone': 'traffic cone', 'static_object.bicycle_rack': 'bicycle rack',
    'vehicle.bicycle': 'bicycle', 'vehicle.bus.bendy': 'bendy bus', 'vehicle.bus.rigid': 'bus',
    'vehicle.car': 'car', 'vehicle.construction': 'construction vehicle',
    'vehicle.emergency.ambulance': 'ambulance', 'vehicle.emergency.police': 'police car',
    'vehicle.motorcycle': 'motorcycle', 'vehicle.trailer': 'trailer', 'vehicle.truck': 'truck'}
NON_RIGID = ('human.', 'animal')


# ----------------------------------------------------------------------------- official splits
def official_scene_splits():
    """{'train': [...700], 'val': [...150], ...} from nuscenes-devkit ``nuscenes/utils/splits.py``, plus the file's
    path and sha256. The file is executed with a stub ``nuscenes`` package: the devkit's package __init__
    imports the map API (cachetools etc., not installed); splits.py only needs the name ``NuScenes``."""
    import hashlib
    import importlib.util
    import types
    devkit = importlib.util.find_spec('nuscenes')   # the installed nuscenes-devkit: located, not imported
    path = Path(list(devkit.submodule_search_locations)[0]) / 'utils' / 'splits.py'
    stub = types.ModuleType('nuscenes')
    stub.NuScenes = object
    saved = sys.modules.get('nuscenes')
    sys.modules['nuscenes'] = stub
    try:
        spec = importlib.util.spec_from_file_location('_nuscenes_splits', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        parts = mod.create_splits_scenes(verbose=False)
    finally:
        if saved is None:
            sys.modules.pop('nuscenes', None)
        else:
            sys.modules['nuscenes'] = saved
    return parts, str(path), hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- raw tables
class Tables:
    """The nuScenes relational tables (JSON) with token lookups."""

    NAMES = ('scene', 'sample', 'sample_data', 'sample_annotation', 'instance', 'category', 'ego_pose',
             'calibrated_sensor', 'sensor', 'log', 'visibility')

    def __init__(self, dataroot, version=VERSION):
        self.dataroot = Path(dataroot)
        self.version = version
        meta = self.dataroot / version
        for name in self.NAMES:
            rows = json.loads((meta / f'{name}.json').read_text())
            setattr(self, name, rows)
            setattr(self, f'_{name}', {r['token']: r for r in rows})
        self.channel = {cs['token']: self.get('sensor', cs['sensor_token'])['channel']
                        for cs in self.calibrated_sensor}
        self.anns_of_sample = collections.defaultdict(list)
        for ann in self.sample_annotation:
            self.anns_of_sample[ann['sample_token']].append(ann)
        self.inst_category = {i['token']: self.get('category', i['category_token'])['name'] for i in self.instance}
        self.sd_of_sample = collections.defaultdict(dict)  # sample -> channel -> keyframe sample_data
        for sd in self.sample_data:
            if sd['is_key_frame']:
                self.sd_of_sample[sd['sample_token']][self.channel[sd['calibrated_sensor_token']]] = sd

    def get(self, table, token):
        return getattr(self, f'_{table}')[token]

    def scene_samples(self, scene):
        out, tok = [], scene['first_sample_token']
        while tok:
            sample = self.get('sample', tok)
            out.append(sample)
            tok = sample['next']
        return out

    def chain(self, sd):
        """Whole per-scene stream of one sensor (keyframes + sweeps) containing ``sd``."""
        while sd['prev']:
            sd = self.get('sample_data', sd['prev'])
        out = [sd]
        while sd['next']:
            sd = self.get('sample_data', sd['next'])
            out.append(sd)
        return out


# ----------------------------------------------------------------------------- geometry
def quat_to_R(q):
    """Unit quaternion [w, x, y, z] (Hamilton, nuScenes/pyquaternion) -> rotation matrix."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def global_to_sensor(ego_pose, calib):
    """(R, t): p_sensor = R p_global + t for the given ego pose and sensor calibration."""
    R_e, t_e = quat_to_R(ego_pose['rotation']), np.asarray(ego_pose['translation'], np.float64)
    R_c, t_c = quat_to_R(calib['rotation']), np.asarray(calib['translation'], np.float64)
    R = R_c.T @ R_e.T
    return R, -R_c.T @ (R_e.T @ t_e + t_c)


def sensor_to_global(ego_pose, calib):
    R_e, t_e = quat_to_R(ego_pose['rotation']), np.asarray(ego_pose['translation'], np.float64)
    R_c, t_c = quat_to_R(calib['rotation']), np.asarray(calib['translation'], np.float64)
    return R_e @ R_c, R_e @ t_c + t_e


def ann_to_wd(ann, R_gc, t_gc):
    """nuScenes sample_annotation (global, size [w,l,h]) -> (center_cam, dimensions [W,H,L], R_cam)."""
    w, l, h = ann['size']
    center = R_gc @ np.asarray(ann['translation'], np.float64) + t_gc
    return center, np.array([w, h, l], np.float64), R_gc @ quat_to_R(ann['rotation']) @ P_NUS_FROM_WD


def presence_code(annotated, trunc_box, visibility_token, n_points):
    """Phase-1 presence rule for one (keyframe, camera, instance)."""
    if not annotated:
        return S.UNKNOWN
    if not B.box_present(trunc_box):
        return S.ABSENT
    if min(trunc_box[2] - trunc_box[0], trunc_box[3] - trunc_box[1]) < IN_IMAGE_MIN_SIDE:
        return S.UNKNOWN  # a sub-pixel sliver: neither visibly present nor provably absent
    if not visibility_token or int(visibility_token) < PRESENT_MIN_VIS or n_points < 1:
        return S.UNKNOWN
    return S.PRESENT


def prompt_ok(presence, valid3d, trunc_box, truncation, visibility_token):
    return bool(presence == S.PRESENT and valid3d and B.box_present(trunc_box)
                and int(visibility_token or 0) >= PROMPT_MIN_VIS and 0 <= truncation <= PROMPT_MAX_TRUNC
                and min(trunc_box[2] - trunc_box[0], trunc_box[3] - trunc_box[1]) >= PROMPT_MIN_SIDE)


def lidar_points_cam(tables, lidar_sd, cam_sd):
    """LIDAR_TOP points (x,y,z of the 5-float records) in the camera frame at camera time."""
    pts = np.fromfile(tables.dataroot / lidar_sd['filename'], dtype=np.float32).reshape(-1, 5)[:, :3]
    R_lg, t_lg = sensor_to_global(tables.get('ego_pose', lidar_sd['ego_pose_token']),
                                  tables.get('calibrated_sensor', lidar_sd['calibrated_sensor_token']))
    R_gc, t_gc = global_to_sensor(tables.get('ego_pose', cam_sd['ego_pose_token']),
                                  tables.get('calibrated_sensor', cam_sd['calibrated_sensor_token']))
    return (pts.astype(np.float64) @ R_lg.T + t_lg) @ R_gc.T + t_gc


# ----------------------------------------------------------------------------- one video
def convert_video(tables, scene, camera, out_dir, *, wt3d_root, selection=None, with_depth=True, pose_time='camera',
                  split=SPLIT, version=VERSION, frame_root=None, official_split=None):
    """Write ``videos/<id>.npz`` (+ ``depth/<id>.npz``); return (index row, note) or (None, note).

    ``split == 'train'``: training rules (tracks present at least once, unprompted kept); ``frame_root``:
    absolute directory the sample_data filenames are relative to (default: WT3D_ROOT-relative raw/nuscenes)."""
    train = split == 'train'
    from wilddet3d.wt3d import depth as D

    vid = f"nusc_{scene['name']}_{camera}"
    samples = tables.scene_samples(scene)
    keys = [tables.sd_of_sample[s['token']][camera] for s in samples]
    chain = tables.chain(keys[0])
    position = {sd['token']: i for i, sd in enumerate(chain)}
    frame_index = np.array([position[sd['token']] for sd in keys], np.int64)
    t0 = chain[0]['timestamp']
    timestamp = np.array([(sd['timestamp'] - t0) / 1e6 for sd in keys], np.float64)
    W, H = int(keys[0]['width']), int(keys[0]['height'])
    calibs = {sd['calibrated_sensor_token'] for sd in keys}
    Ks = np.array([tables.get('calibrated_sensor', sd['calibrated_sensor_token'])['camera_intrinsic'] for sd in keys])
    static_K = len(calibs) == 1
    F = len(keys)
    # Instances annotated anywhere in the scene, in order of first appearance.
    inst_order = []
    for s in samples:
        for ann in tables.anns_of_sample[s['token']]:
            if ann['instance_token'] not in inst_order:
                inst_order.append(ann['instance_token'])
    N = len(inst_order)
    col = {tok: j for j, tok in enumerate(inst_order)}
    arrays = S.empty_track_arrays(F, N)
    annotated = np.zeros((F, N), bool)
    vis_tok = np.zeros((F, N), np.int64)
    n_pts = np.zeros((F, N), np.int64)
    ann_token = np.full((F, N), '', object)
    origin = np.asarray(tables.get('ego_pose', tables.sd_of_sample[samples[0]['token']]['LIDAR_TOP']['ego_pose_token'])
                        ['translation'], np.float64)
    world_from_camera = np.zeros((F, 4, 4))
    for t, (s, sd) in enumerate(zip(samples, keys)):
        cs = tables.get('calibrated_sensor', sd['calibrated_sensor_token'])
        pose_sd = sd if pose_time == 'camera' else tables.sd_of_sample[s['token']]['LIDAR_TOP']
        R_gc, t_gc = global_to_sensor(tables.get('ego_pose', pose_sd['ego_pose_token']), cs)
        world_from_camera[t, :3, :3] = R_gc.T
        world_from_camera[t, :3, 3] = -R_gc.T @ t_gc - origin
        world_from_camera[t, 3, 3] = 1
        for ann in tables.anns_of_sample[s['token']]:
            j = col[ann['instance_token']]
            c, d, R = ann_to_wd(ann, R_gc, t_gc)
            arrays['center_cam'][t, j], arrays['dimensions'][t, j], arrays['R_cam'][t, j] = c, d, R
            annotated[t, j] = True
            vis_tok[t, j] = int(ann['visibility_token'] or 0)
            n_pts[t, j] = ann['num_lidar_pts'] + ann['num_radar_pts']
            arrays['lidar_pts'][t, j] = ann['num_lidar_pts']
            ann_token[t, j] = ann['token']
    # 2D boxes from the float64 boxes (the stored float32 values are recomputed by the validator).
    proj, trunc, truncation = B.box2d_from_3d(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'],
                                              Ks[:, None], W, H)
    corner_z = B.corners(arrays['center_cam'], arrays['dimensions'], arrays['R_cam'])[..., 2]
    arrays['valid3D'] = annotated.copy()
    arrays['valid3D_components'] = np.repeat(annotated[..., None], 4, -1)
    arrays['box3d_source'] = np.where(annotated, S.SOURCE['manual'], S.SOURCE['none']).astype(np.uint8)
    arrays['bbox2D_proj'] = np.where(annotated[..., None], proj, -1).astype(np.float32)
    arrays['bbox2D_trunc'] = np.where(annotated[..., None], trunc, -1).astype(np.float32)
    arrays['truncation'] = np.where(annotated, truncation, -1).astype(np.float32)
    arrays['behind_camera'] = annotated & (corner_z < 0).any(-1)  # Omni3D: a corner is behind the camera
    for t in range(F):
        for j in range(N):
            arrays['presence'][t, j] = presence_code(annotated[t, j], arrays['bbox2D_trunc'][t, j],
                                                     str(vis_tok[t, j]) if vis_tok[t, j] else '', n_pts[t, j])
    in_image = arrays['presence'] != S.ABSENT
    arrays['visibility'] = np.where(annotated & in_image & (vis_tok > 0),
                                    np.vectorize(lambda v: VISIBILITY.get(str(v), -1.), otypes=[float])(vis_tok), -1).astype(np.float32)
    # Tracks: prompt at the first prompt-eligible keyframe.
    keep, tracks, dropped = [], [], collections.Counter()
    for j, inst in enumerate(inst_order):
        if not (arrays['presence'][:, j] == S.PRESENT).any():
            dropped['never_present_in_camera'] += 1
            continue
        cat = tables.inst_category[inst]
        if train:       # training: every track present at least once; the shared rule picks the prompt
            keep.append(j)
            tracks.append(dict(
                track_id=len(tracks), category_name=CATEGORY.get(cat, cat.split('.')[-1]), prompt=None,
                rigid=not cat.startswith(NON_RIGID), symmetry=None,
                source_ids=dict(instance_token=inst, nuscenes_category=cat)))
            continue
        ok = [t for t in range(F) if prompt_ok(arrays['presence'][t, j], arrays['valid3D'][t, j],
                                               arrays['bbox2D_trunc'][t, j], arrays['truncation'][t, j],
                                               vis_tok[t, j])]
        if not ok:
            dropped['no_prompt_eligible_frame'] += 1
            continue
        t = ok[0]
        keep.append(j)
        tracks.append(dict(
            track_id=len(tracks), category_name=CATEGORY.get(cat, cat.split('.')[-1]),
            prompt=dict(frame_index=int(frame_index[t]), source='bbox2D_trunc',
                        bbox2D=[float(v) for v in arrays['bbox2D_trunc'][t, j]]),
            rigid=not cat.startswith(NON_RIGID), symmetry=None,
            source_ids=dict(instance_token=inst, nuscenes_category=cat,
                            prompt_sample_annotation=ann_token[t, j])))
    note = dict(video_id=vid, scene=scene['name'], camera=camera, candidate_instances=N,
                dropped_tracks=dict(dropped))
    if not keep:
        return None, dict(note, skipped='no promptable track')
    arrays = {k: v[:, keep] for k, v in arrays.items()}
    arrays.update(frame_index=frame_index, timestamp_s=timestamp,
                  K=(Ks[0] if static_K else Ks).astype(np.float32),
                  world_from_camera=world_from_camera.astype(np.float32),
                  frame_path=np.array([f'raw/nuscenes/{sd["filename"]}' if frame_root is None
                                       else str(Path(frame_root) / sd['filename']) for sd in keys]))
    modalities, depth_stats = {}, {}
    if with_depth:
        maps, pix = [], []
        for s, sd in zip(samples, keys):
            lidar_sd = tables.sd_of_sample[s['token']]['LIDAR_TOP']
            pts = lidar_points_cam(tables, lidar_sd, sd)
            pts = pts[pts[:, 2] > MIN_LIDAR_DEPTH]
            K = np.asarray(tables.get('calibrated_sensor', sd['calibrated_sensor_token'])['camera_intrinsic'])
            depth = D.points_to_depth(pts, K, H, W)
            maps.append(depth)
            pix.append(float(np.isfinite(depth).mean()))
        rel = Path('wt3d_v1') / 'nuscenes' / split / 'depth' / f'{vid}.npz'
        source = dict(sensor='LIDAR_TOP keyframe sweep of the same sample (32-beam Velodyne, single sweep)',
                      registration='lidar -> ego(t_lidar) -> global -> ego(t_camera) -> camera; camera Z; '
                                   f'z > {MIN_LIDAR_DEPTH} m; nearest return per pixel floor(u), floor(v)',
                      raw_lidar=[tables.sd_of_sample[s['token']]['LIDAR_TOP']['filename'] for s in samples],
                      dt_camera_minus_lidar_ms=[(sd['timestamp'] - tables.sd_of_sample[s['token']]['LIDAR_TOP']
                                                 ['timestamp']) / 1e3 for s, sd in zip(samples, keys)])
        info = D.write_depth_cache(Path(wt3d_root) / rel, vid, frame_index, maps, (H, W), source=source)
        modalities['depth'] = dict(format=info['format'], path=str(rel), sha256=info['sha256'],
                                   sensor='LiDAR (LIDAR_TOP keyframe, projected)', sparse=True,
                                   mean_patch_coverage=info['mean_coverage'],
                                   frames_with_depth=info['frames_with_depth'])
        depth_stats = dict(pixel_coverage_mean=float(np.mean(pix)), patch_coverage_mean=info['mean_coverage'],
                           frames_with_depth=info['frames_with_depth'], frames=F,
                           patches_with_depth_mean=None)
        from wilddet3d.wt3d.depth import read_depth_cache
        _, _, _, cov = read_depth_cache(Path(wt3d_root) / rel)
        depth_stats['patches_with_depth_mean'] = float((cov > 0).mean())
    sel = selection or {}
    scene_sel = next((x for x in sel.get('scenes', []) if x['name'] == scene['name']), {})
    log = tables.get('log', scene['log_token'])
    meta = dict(
        schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id=vid, dataset='nuscenes', split=split,
        license=LICENSE, gt_quality='human',
        source=dict(kind='frames', width=W, height=H, native_fps=12.0, time_base='sensor',
                    num_native_frames=len(chain), frame_path_template=None,
                    frame_index='position of the keyframe in the per-scene camera chain (keyframes + 12 Hz sweeps)',
                    timestamp_origin_us=int(t0), stored_frames='2 Hz keyframes (annotated samples) only',
                    scene=scene['name'], scene_token=scene['token'], camera=camera, location=log['location'],
                    description=scene['description'],
                    **({'official_split': official_split} if split != SPLIT else {})),
        camera=dict(model='pinhole', undistorted=True, intrinsics='static' if static_K else 'per_frame',
                    pose='world_from_camera', gravity_world=[0.0, 0.0, 1.0],
                    world=('nuScenes global (map) frame of the log translated by -world_origin_global, z up; '
                           'gravity_world is the world up direction (design doc §2.2)'),
                    world_origin_global=origin.tolist(),
                    box_pose_time=pose_time),
        tracks=tracks, modalities=modalities,
        provenance=dict(
            converter=CONVERTER, git=_git_head(), raw_root='raw/nuscenes' if frame_root is None else str(frame_root),
            version=version, **({'axis_naming': 'track_fixed_v1'} if split != SPLIT else {}),
            scene_mini_split=scene_sel.get('mini_split'), scene_trainval_split=scene_sel.get('trainval_split'),
            omni3d_split_of_cam_front_keyframes=scene_sel.get('omni3d_split_of_cam_front_keyframes'),
            seen_by_wilddet3d_training=bool(camera == 'CAM_FRONT'
                                            and scene_sel.get('cam_front_keyframes_in_wilddet3d_training')),
            box_convention='center_cam=R_gc t+t_gc; R_cam=R_gc R(q) [[1,0,0],[0,0,1],[0,-1,0]]; dims=[w,h,l]',
            box_pose_time=('ego pose at the camera timestamp (devkit get_sample_data)' if pose_time == 'camera'
                           else 'ego pose at the LIDAR_TOP keyframe (Omni3D convention)'),
            presence_rule=f'1: annotated & projection overlaps image (>= {IN_IMAGE_MIN_SIDE} px) & visibility >= '
                          f'{PRESENT_MIN_VIS} & lidar+radar >= 1; 0: annotated & outside image; -1 otherwise',
            prompt_rule=f'first present keyframe with visibility >= {PROMPT_MIN_VIS}, truncation <= '
                        f'{PROMPT_MAX_TRUNC}, bbox2D_trunc side >= {PROMPT_MIN_SIDE} px; prompt = bbox2D_trunc',
            visibility_map=VISIBILITY, notes='bbox2D_tight unavailable (nuScenes boxes are 3D only)'))
    out_dir = Path(out_dir)
    # shared rule wt3d_prompt_v2: the benchmark drops unprompted tracks; training keeps them (prompt = None)
    meta, arrays, rule_dropped = apply_prompt_rule(meta, arrays, keep_unprompted=train)
    if meta is None:
        return None, dict(video_id=vid, skipped='no track satisfies wt3d_prompt_v2')
    info, report = S.write_video(out_dir / 'videos' / f'{vid}.npz', meta, arrays, check_files=True, root=wt3d_root)
    note.update(warnings=dict(report.warnings), stats=report.stats, depth=depth_stats, tracks=len(tracks),
                categories=dict(collections.Counter(t['category_name'] for t in tracks)))
    return dict(info, path=f'videos/{vid}.npz'), note


_GIT = None


def _git_head():
    global _GIT
    if _GIT is None:
        try:
            _GIT = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True,
                                  text=True, check=True).stdout.strip() + ' (+ uncommitted converter)'
        except Exception:
            _GIT = 'unknown'
    return _GIT


_TABLES = None


def _work(args):
    global _TABLES
    dataroot, scene_token, camera, out_dir, wt3d_root, selection, with_depth, *extra = args
    kw = extra[0] if extra else {}
    try:
        if _TABLES is None:
            import torch  # depth pooling uses torch; one thread per worker process
            torch.set_num_threads(1)
            _TABLES = Tables(dataroot, kw.get('version', VERSION))
        scene = _TABLES.get('scene', scene_token)
        return camera, convert_video(_TABLES, scene, camera, out_dir, wt3d_root=wt3d_root, selection=selection,
                                     with_depth=with_depth, **kw), None
    except Exception as error:
        return camera, (None, None), f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}'


# ----------------------------------------------------------------------------- visuals
def visualize(split_dir, wt3d_root, ids_sheet, ids_gif):
    import cv2

    from wilddet3d.eval.track3d import visualize as V

    out = Path(split_dir) / '_visual'
    out.mkdir(exist_ok=True)
    written = []
    for vid in ids_sheet:
        video = S.read_video(Path(split_dir) / 'videos' / f'{vid}.npz')
        F = video.num_frames
        rows = sorted({int(round(x)) for x in np.linspace(0, F - 1, 6)})
        sheet = V.contact_sheet(video, rows, root=wt3d_root, tile_height=360)
        path = out / f'{vid}.jpg'
        cv2.imwrite(str(path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        written.append(path.name)
    for vid in ids_gif:
        video = S.read_video(Path(split_dir) / 'videos' / f'{vid}.npz')
        path = out / f'{vid}.gif'
        V.write_gif(video, path, list(range(video.num_frames)), root=wt3d_root, tile_height=300, fps=2)
        written.append(path.name)
    return written


# ----------------------------------------------------------------------------- main
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root())
    parser.add_argument('--cameras', nargs='*', default=list(CAMERAS))
    parser.add_argument('--scenes', nargs='*', default=None)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--no-depth', action='store_true')
    parser.add_argument('--visualize', action='store_true', help='only (re)draw _visual/ from converted files')
    parser.add_argument('--version', default=VERSION, help='v1.0-mini (benchmark, default) or v1.0-trainval')
    parser.add_argument('--split', default=SPLIT, choices=('mini', 'val', 'train'))
    parser.add_argument('--dataroot', type=Path, default=None,
                        help='nuScenes dataroot (<version>/ + samples/); default <root>/raw/nuscenes')
    parser.add_argument('--registry', type=Path, default=None,
                        help='heldout registry for --split train (default <root>/heldout_registry.json)')
    args = parser.parse_args(argv)
    split = args.split
    dataroot = args.dataroot or args.root / 'raw' / 'nuscenes'
    split_dir = args.root / 'wt3d_v1' / 'nuscenes' / split
    sheets = ['nusc_scene-0103_CAM_FRONT', 'nusc_scene-0916_CAM_BACK', 'nusc_scene-0553_CAM_FRONT_RIGHT',
              'nusc_scene-0061_CAM_BACK_LEFT', 'nusc_scene-1077_CAM_FRONT_LEFT', 'nusc_scene-0655_CAM_BACK_RIGHT']
    gifs = ['nusc_scene-0103_CAM_FRONT', 'nusc_scene-0916_CAM_BACK_RIGHT']
    if split != SPLIT:
        sheets = gifs = []
    if args.visualize:
        print(visualize(split_dir, args.root, sheets, gifs))
        return
    split_dir.mkdir(parents=True, exist_ok=True)
    sel_path = dataroot / '_receipts' / 'selection.json'
    selection = json.loads(sel_path.read_text()) if sel_path.exists() else None
    tables = Tables(dataroot, args.version)
    scenes = sorted(tables.scene, key=lambda s: s['name'])
    train_selection, kw, official = None, {}, {}
    if split != SPLIT:
        from wilddet3d.wt3d import heldout as H
        parts, _, _ = official_scene_splits()
        official = {name: part for part in ('train', 'val') for name in parts[part]}
        scenes = [s for s in scenes if official.get(s['name']) == split]
        if split == 'train':
            reg_path = args.registry or args.root / 'heldout_registry.json'
            excluded = set(H.excluded_ids(H.load_registry(reg_path), 'nuscenes'))
            dropped_scenes = sorted(s['name'] for s in scenes if s['name'] in excluded)
            scenes = [s for s in scenes if s['name'] not in excluded]
            train_selection = dict(rule='official nuScenes train scenes (nuscenes-devkit splits.create_splits_scenes) '
                                        'minus the registry held-out nuScenes scenes (benchmark mini + official val)',
                                   registry=str(reg_path), excluded_scenes=dropped_scenes, scenes=len(scenes))
        else:
            train_selection = dict(rule='official nuScenes val scenes (nuscenes-devkit splits.create_splits_scenes'
                                        "()['val']); benchmark, recorded in raw/nuscenes/_receipts/selection.json "
                                        'official_heldout_ids', scenes=len(scenes))
        selection = None
        kw = dict(split=split, version=args.version, frame_root=str(dataroot))
    if args.scenes:
        scenes = [s for s in scenes if s['name'] in args.scenes]
    jobs = [(str(dataroot), s['token'], c, str(split_dir), str(args.root), selection, not args.no_depth,
             dict(kw, official_split=official.get(s['name'])) if kw else {})
            for s in scenes for c in sorted(args.cameras)]
    started = time.time()
    rows, notes, failures = [], [], []
    with ProcessPoolExecutor(min(args.workers, 16 if split == SPLIT else 32)) as pool:
        futures = [pool.submit(_work, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures)):
            camera, (row, note), error = fut.result()
            if error:
                failures.append(error)
                print('FAILED', error, flush=True)
                continue
            notes.append(note)
            if row:
                rows.append(row)
            print(f'{k + 1}/{len(jobs)} {note["video_id"]} tracks={note.get("tracks")} '
                  f'{time.time() - started:.0f}s', flush=True)
    S.write_index(split_dir, rows)
    warnings, presence, cats, dropped = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    per_cam = collections.defaultdict(lambda: collections.Counter())
    for n in notes:
        warnings.update(n.get('warnings') or {})
        presence.update(n.get('stats', {}).get('presence_counts', {}))
        cats.update(n.get('categories') or {})
        dropped.update(n.get('dropped_tracks') or {})
        if n.get('tracks'):
            per_cam[n['camera']].update(videos=1, tracks=n['tracks'])
    dep = [n['depth'] for n in notes if n.get('depth')]
    report = dict(
        dataset='nuscenes', split=split, version=args.version, videos=len(rows), failures=failures,
        **({'selection': train_selection} if train_selection else {}),
        skipped=[n for n in notes if n.get('skipped')],
        tracks=sum(r['num_tracks'] for r in rows), frames=sum(r['num_frames'] for r in rows),
        object_frames_with_3d=sum(n.get('stats', {}).get('object_frames_with_3d', 0) for n in notes),
        presence_counts=dict(presence), dropped_tracks=dict(dropped), tracks_by_category=dict(cats.most_common()),
        per_camera={c: dict(v) for c, v in sorted(per_cam.items())},
        validator_warnings=dict(warnings),
        depth=dict(videos=len(dep), frames=sum(d['frames'] for d in dep),
                   frames_with_depth=sum(d['frames_with_depth'] for d in dep),
                   pixel_coverage_mean=float(np.mean([d['pixel_coverage_mean'] for d in dep])) if dep else None,
                   patch_coverage_mean=float(np.mean([d['patch_coverage_mean'] for d in dep])) if dep else None,
                   patches_with_depth_mean=float(np.mean([d['patches_with_depth_mean'] for d in dep])) if dep else None),
        rules=dict(box_pose_time='camera (ego pose at the camera timestamp)',
                   presence=f'1: annotated & projection overlaps image (>= {IN_IMAGE_MIN_SIDE} px) & visibility '
                            f'token >= {PRESENT_MIN_VIS} & lidar+radar >= 1; 0: annotated & outside image; -1 otherwise',
                   prompt=f'first present keyframe, visibility >= {PROMPT_MIN_VIS}, truncation <= {PROMPT_MAX_TRUNC}, '
                          f'bbox2D_trunc side >= {PROMPT_MIN_SIDE} px'),
        per_video={n['video_id']: {k: n.get(k) for k in ('tracks', 'candidate_instances', 'dropped_tracks',
                                                          'warnings', 'depth')} for n in notes},
        seconds=time.time() - started, converter=CONVERTER, git=_git_head())
    (split_dir / 'conversion_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ('per_video', 'skipped', 'failures')}, indent=1))
    print(f'failures: {len(failures)}; skipped: {len(report["skipped"])}')
    if sheets or gifs:
        print(visualize(split_dir, args.root, sheets, gifs))


if __name__ == '__main__':
    main()
