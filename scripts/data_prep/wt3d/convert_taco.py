"""TACO -> WT3D-Video v1 (training split): the egocentric view, and the 12 allocentric views after undistortion.

Input: the slim store ``$WT3D_RAW_ROOT/hoi/taco/slim`` (``scripts/data_prep/hoi/taco/
export_taco_slim.py``; README there). 2,317 tool-use sequences, 30 fps, two objects (tool, target).

* 3D: ``anno.npz T_world_from_obj`` [2, N, 4, 4] (object -> world, metres; rows follow ``obj_roles``),
  mocap GT -> ``manual``. Box = AABB of ``_objects/<id>_cm.obj`` x 0.01 (meshes are in cm).
  Category names: meta ``triplet`` = '(action, tool, target)'.
* gravity: TACO's world +z is up -- the table plane fitted (RANSAC, 1 cm) to egocentric depth in world
  coordinates over 15 sequences has its normal 2.0 deg from +z (per-sequence spread 0.5-3.5 deg), the
  allocentric cameras sit ~0.9 m above the table (world z 1.49 vs table 0.55) looking down.
* ``--views ego`` (default): ``rgb_ego.mp4`` (1008x568, pinhole: TACO gives no ego distortion),
  ``T_cam_from_world_ego`` per frame (head-mounted, moving). Only sequences whose ego video has one frame
  per pose row (``meta.ego.frames_aligned``; 2,251 of 2,317 -- the other 60 lost frames, 6 have no ego).
  Ego depth (TACO uint16 / 4000 m, registered to the ego colour camera by the release) on the 2 fps grid,
  logu16 at the mp4 size -> hard-linked. TACO has no ego masks -> masks None (in-view boxes present).
* ``--views alloc``: the 12 static allocentric cameras (``x_cam = R x_world + T``). Their videos keep
  TACO's lens distortion, so ``undistort_taco_alloc.py`` writes undistorted copies (and masks) first;
  this converter reads those (``--undistorted``) with the new pinhole K stored there.

  python convert_taco.py [--views ego|alloc] [--root ROOT] [--workers 16] [--only <seq> ...]
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posevideo_common as C  # noqa: E402

DATASET, SPLIT = 'taco', 'train'
SLIM = C.HOI_SLIM/'taco'/'slim'
UNDISTORTED = C.HOI_SLIM/'taco'/'undistorted'
CONVERTER = 'scripts/data_prep/wt3d/convert_taco.py'
LICENSE = 'TACO (CC BY 4.0)'
GRAVITY = dict(method='dataset world frame (+z up)',
               evidence='table plane fitted to egocentric depth in world coordinates: normal 2.0 deg from +z over '
                        '15 sequences (convert_taco.py docstring)')


@functools.lru_cache(maxsize=None)
def aabb(oid):
    import trimesh
    mesh = trimesh.load(SLIM/'_objects'/f'{oid}_cm.obj', force='mesh', process=False)
    return np.asarray(mesh.bounds[0], float)*0.01, np.asarray(mesh.bounds[1], float)*0.01


@functools.lru_cache(maxsize=None)
def flags():
    return json.loads((SLIM/'_flags.json').read_text())


@functools.lru_cache(maxsize=None)
def object_names(seq):
    """Names from meta ``triplet`` '(action, tool, target)' (actions may contain '-', e.g. stir-fry)."""
    triplet = json.loads((SLIM/seq/'meta.json').read_text())['triplet']
    action, tool, target = [x.strip() for x in triplet.strip('()').split(',')]
    return dict(tool=tool.replace('_', ' '), target=target.replace('_', ' '), action=action.replace('_', ' '))


def tracks_for(seq, a, T_cw):
    """Tracks of one view from object->world poses and world->camera [N,4,4]."""
    names = object_names(seq)
    tracks = []
    for i, (oid, role) in enumerate(zip(a['obj_ids'], a['obj_roles'])):
        oid, role = str(oid), str(role)
        lo, hi = aabb(oid)
        T_co = T_cw @ a['T_world_from_obj'][i].astype(np.float64)
        valid = np.isfinite(T_co).all((1, 2)) & (np.abs(a['T_world_from_obj'][i][:, :3, :3]).sum((1, 2)) > 0)
        tracks.append(C.Track(category_name=names[role], R_co=np.nan_to_num(T_co[:, :3, :3]),
                              t_co=np.nan_to_num(T_co[:, :3, 3]), lo=lo, hi=hi, valid=valid, source='manual',
                              source_ids=dict(object_id=oid, role=role, action=names['action'], mask_label=
                                              {'tool': 3, 'target': 4}[role])))
    return tracks


def ego_views(seq):
    d = SLIM/seq
    meta = json.loads((d/'meta.json').read_text())
    vid = f'taco_{seq}_ego'
    ego = meta.get('ego')
    if not ego:
        return [(vid, 'no egocentric video')]
    if not ego.get('frames_aligned'):
        return [(vid, f"ego video {ego['video_frames']} frames vs {meta['n_frames']} poses (frames lost)")]
    a = np.load(d/'anno.npz')
    T_cw = a['T_cam_from_world_ego'].astype(np.float64)
    N = int(meta['n_frames'])
    h, w = ego['hw']
    grid = [int(f) for f in ego.get('depth_frames', [])]
    return [C.View(
        dataset=DATASET, split=SPLIT, video_id=vid, rgb=d/'rgb_ego.mp4', width=int(w), height=int(h),
        native_fps=float(meta['fps']), frame_index=np.arange(N), K=np.asarray(ego['K'], np.float64),
        tracks=tracks_for(seq, a, T_cw), license=LICENSE, gt_quality='human',
        world_from_camera=np.linalg.inv(T_cw), gravity_up_world=np.array([0., 0., 1.]), gravity_source=GRAVITY,
        mask_rows=None, masks=None,
        depth_rows=[f for f in grid if (d/'depth_ego'/f'{f}.png').exists()],
        depth_png=lambda row: d/'depth_ego'/f'{row}.png',
        depth_note=dict(sensor='TACO egocentric depth (uint16 / 4000 m), registered to the ego colour camera by the release',
                        raw=f'{d}/depth_ego/<frame>.png', source_hw=ego.get('depth_source_hw'),
                        encoding='wt3d_full_depth_logu16_v1, codes rounded to multiples of 16',
                        registration='nearest-resized from the released depth size to the stored ego video size'),
        source_extra=dict(sequence=seq, camera='ego', triplet=meta.get('triplet'), source_hw=ego.get('source_hw')),
        camera_extra=dict(note='head-mounted egocentric camera, world_from_camera per frame; TACO world +z up'),
        provenance_extra=dict(slim=str(d)))]


def alloc_views(unit):
    """12 allocentric views from the undistorted copies (undistort_taco_alloc.py). unit = '<seq>@alloc'."""
    from PIL import Image
    seq = unit.split('@')[0]
    d, u = SLIM/seq, UNDISTORTED/seq
    meta = json.loads((d/'meta.json').read_text())
    N = int(meta['n_frames'])
    if seq in flags().get('alloc_video_longer_than_poses', {}):
        return [(f'taco_{seq}_{s}', 'allocentric videos longer than the pose arrays (frame offset unknown)')
                for s in meta['views']]
    a = np.load(d/'anno.npz')
    views = []
    for serial, v in meta['views'].items():
        vid = f'taco_{seq}_{serial}'
        info_path = u/f'undistort_{serial}.json'
        if not info_path.exists():
            views.append((vid, 'no undistorted video'))
            continue
        info = json.loads(info_path.read_text())
        if info.get('skipped'):
            views.append((vid, f"camera not undistorted: {info['skipped']}"))
            continue
        if int(info['video_frames']) != N:
            views.append((vid, f"video {info['video_frames']} frames vs {N} poses"))
            continue
        R, T = a[f'R_{serial}'].astype(np.float64), a[f'T_{serial}'].astype(np.float64).reshape(3)
        T_cw1 = np.eye(4)
        T_cw1[:3, :3], T_cw1[:3, 3] = R, T
        T_cw = np.repeat(T_cw1[None], N, 0)
        h, w = info['hw']
        mask_frames = [int(f) for f in info.get('mask_frames', [])]

        role_labels = [{'tool': 3, 'target': 4}[str(r)] for r in a['obj_roles']]

        def masks(row, serial=serial, role_labels=role_labels):
            m = np.asarray(Image.open(u/f'mask_{serial}'/f'{row}.png'))
            return {j: m == lab for j, lab in enumerate(role_labels)}
        views.append(C.View(
            dataset=DATASET, split=SPLIT, video_id=vid, rgb=u/f'rgb_{serial}.mp4', width=int(w), height=int(h),
            native_fps=float(meta['fps']), frame_index=np.arange(N), K=np.asarray(info['K_new'], np.float64),
            tracks=tracks_for(seq, a, T_cw), license=LICENSE, gt_quality='human',
            world_from_camera=np.linalg.inv(T_cw), gravity_up_world=np.array([0., 0., 1.]), gravity_source=GRAVITY,
            mask_rows=mask_frames, masks=masks,
            mask_note='TACO automatic segmentation (3 = tool, 4 = target; checked against projected meshes) every 5th '
                      'frame, undistorted with the video (nearest)',
            source_extra=dict(sequence=seq, camera=serial, triplet=meta.get('triplet'),
                              undistortion=dict(K_distorted=v['K'], dist=v['dist'], K_new=info['K_new'],
                                                note=info.get('note'), slim_video=str(d/f'rgb_{serial}.mp4'))),
            camera_extra=dict(note='static allocentric camera (x_cam = R x_world + T); TACO world +z up; video '
                                   'undistorted by undistort_taco_alloc.py'),
            provenance_extra=dict(slim=str(d), undistorted=str(u))))
    return views


def main(argv=None):
    global UNDISTORTED
    p = C.base_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                    DATASET)
    p.add_argument('--views', choices=('ego', 'alloc'), default='ego')
    p.add_argument('--undistorted', type=Path, default=Path(str(UNDISTORTED)), help='undistort_taco_alloc.py output')
    args = p.parse_args(argv)
    UNDISTORTED = args.undistorted  # noqa: F841 (read by alloc_views in the forked workers)
    units = sorted(x.name for x in SLIM.iterdir() if x.is_dir() and '__' in x.name)
    if args.only:
        units = [u for u in units if u in set(args.only)]
    if args.limit:
        units = units[:args.limit]
    make = ego_views if args.views == 'ego' else alloc_views
    if args.views == 'alloc':          # own unit keys: ego and alloc runs write notes into the same split
        units = [f'{u}@alloc' for u in units]
    rule = ('egocentric view of every sequence whose ego video has one frame per pose row' if args.views == 'ego' else
            'the 12 undistorted allocentric views of every sequence whose videos match the pose arrays')
    C.run(DATASET, SPLIT, units, make, root=args.root,
          workers=args.workers, full_depth_root=None if args.no_full_depth else args.full_depth_root,
          converter=CONVERTER, selection=dict(rule=rule + '; no TACO id in the registry'),
          resume=not args.no_resume)


if __name__ == '__main__':
    main()
