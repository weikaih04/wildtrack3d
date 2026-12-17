"""OakInk2 -> WT3D-Video v1 (training split), one video per camera (3 allocentric + egocentric).

Input: the slim store ``$WT3D_RAW_ROOT/hoi/oakink2/slim`` (``scripts/data_prep/hoi/oakink2/
export_oakink2_slim.py``; README there). 627 sequences, 848x480 native RGB, 30 fps, objects posed by
mocap at 120 Hz.

* 3D: ``anno.npz`` ``T_world_from_obj`` [O, M, 4, 4] at the mocap frames ``mocap_frame_ids``; video
  frame i shows mocap frame ``image_frame_ids[i]`` (frames without that mocap frame: no 3D);
  object -> camera = ``T_cam_from_world_<view>[i]`` @ T_world_from_obj. Box = AABB of
  ``_objects/<obj_id>/model.obj`` (metres). Mocap GT -> ``manual``, gt_quality ``human``.
* camera: per-frame ``K_<view>`` and ``T_cam_from_world_<view>`` (the egocentric camera moves);
  world_from_camera = inv(T_cam_from_world).
* gravity: the mocap world is +y up -- the table top is the plane y ~ 0: the lowest mesh vertex of
  83 objects at rest (27 sequences, ~1.0 x 0.5 m of table) fits a plane 0.18 deg from horizontal
  (y = -0.0031 x + 0.0006 z - 0.0036), and the level allocentric_left camera's up is (0.13, 0.99, 0.03).
* no masks and no depth in the release: an in-view box is ``presence = 1`` (2D = truncated projection).

  python convert_oakink2.py [--root ROOT] [--workers 20] [--only <seq> ...]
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

DATASET, SPLIT = 'oakink2', 'train'
SLIM = C.HOI_SLIM/'oakink2'/'slim'
CONVERTER = 'scripts/data_prep/wt3d/convert_oakink2.py'
LICENSE = 'OakInk2 (CC BY-SA 4.0)'
VIEWS = ('allocentric_top', 'allocentric_left', 'allocentric_right', 'egocentric')
GRAVITY_UP = np.array([0., 1., 0.])
GRAVITY_SOURCE = dict(method='OakInk2 mocap world +y (table plane y ~ 0)',
                      evidence=('lowest mesh vertex of 83 resting objects in 27 sequences: plane 0.18 deg from '
                                'horizontal, y = -0.0031 x + 0.0006 z - 0.0036; level allocentric_left camera up '
                                '(0.13, 0.99, 0.03)'))


@functools.lru_cache(maxsize=None)
def aabb(oid):
    import trimesh
    mesh = trimesh.load(SLIM/'_objects'/oid/'model.obj', force='mesh', process=False)
    return np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)


@functools.lru_cache(maxsize=None)
def names():
    return json.loads((SLIM/'_objects'/'obj_desc.json').read_text())


def safe_id(seq):
    """WT3D video ids allow [A-Za-z0-9._-]: OakInk2's '++' separator -> '--' (the original is in source.sequence)."""
    return seq.replace('+', '-')


def make_views(seq):
    d = SLIM/seq
    meta = json.loads((d/'meta.json').read_text())
    a = np.load(d/'anno.npz')
    img_ids, mocap_ids = a['image_frame_ids'].astype(np.int64), a['mocap_frame_ids'].astype(np.int64)
    pos = {int(f): k for k, f in enumerate(mocap_ids)}
    m_idx = np.array([pos.get(int(f), -1) for f in img_ids])
    has = m_idx >= 0
    T_wo = a['T_world_from_obj'].astype(np.float64)[:, np.maximum(m_idx, 0)]      # [O, F, 4, 4]
    N = len(img_ids)
    views = []
    for view in VIEWS:
        vid = f'{DATASET}_{safe_id(seq)}_{view}'
        info = meta['views'].get(view)
        if info is None or f'T_cam_from_world_{view}' not in a.files:
            views.append((vid, 'view missing'))
            continue
        if int(info['video_frames']) != N:
            views.append((vid, f'video has {info["video_frames"]} frames, annotations {N}'))
            continue
        Tcw = a[f'T_cam_from_world_{view}'].astype(np.float64)
        K = a[f'K_{view}'].astype(np.float64)
        cam_ok = np.isfinite(Tcw).all((1, 2)) & np.isfinite(K).all((1, 2))
        Tcw_safe = np.where(cam_ok[:, None, None], Tcw, np.eye(4))
        K_safe = np.where(cam_ok[:, None, None], K, K[np.argmax(cam_ok)])
        static_K = bool(np.abs(K_safe - K_safe[0]).max() < 1e-9)
        tracks = []
        for o, oid in enumerate(a['obj_ids']):
            oid = str(oid)
            lo, hi = aabb(oid)
            Tco = Tcw_safe @ T_wo[o]
            valid = has & cam_ok & np.isfinite(T_wo[o]).all((1, 2))
            desc = names().get(oid, {})
            tracks.append(C.Track(category_name=desc.get('obj_name'), R_co=Tco[:, :3, :3], t_co=Tco[:, :3, 3],
                                  lo=lo, hi=hi, valid=valid, source='manual',
                                  source_ids=dict(obj_id=oid, obj_name_zh=desc.get('obj_name_zh'),
                                                  mesh=f'_objects/{oid}/model.obj')))
        views.append(C.View(
            dataset=DATASET, split=SPLIT, video_id=vid, rgb=d/f'rgb_{view}.mp4', width=int(info['hw'][1]),
            height=int(info['hw'][0]), native_fps=float(meta['fps']), frame_index=np.arange(N),
            K=K_safe[0] if static_K else K_safe, tracks=tracks, license=LICENSE, gt_quality='human',
            world_from_camera=np.linalg.inv(Tcw_safe), gravity_up_world=GRAVITY_UP, gravity_source=GRAVITY_SOURCE,
            camera_valid=cam_ok,
            source_extra=dict(sequence=seq, view=view, serial=info.get('serial'),
                              task_description=meta.get('task_description'),
                              image_frame_ids='anno.npz image_frame_ids (mocap frame shown by each video frame)'),
            camera_extra=dict(note='world = OakInk2 mocap world (+y up); egocentric camera moves, allocentric static'),
            provenance_extra=dict(slim=str(d), video_frames_without_mocap=int((~has).sum()),
                                  frames_without_camera=int((~cam_ok).sum()))))
    return views


def main(argv=None):
    p = C.base_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                    DATASET)
    args = p.parse_args(argv)
    units = sorted(x.name for x in SLIM.iterdir() if x.is_dir() and not x.name.startswith('_'))
    if args.only:
        units = [u for u in units if u in set(args.only)]
    if args.limit:
        units = units[:args.limit]
    C.run(DATASET, SPLIT, units, make_views, root=args.root, workers=args.workers,
          full_depth_root=None, converter=CONVERTER,
          selection=dict(rule='every sequence of the release (HF kelvin34501/OakInk-v2); no OakInk2 id in the registry'),
          resume=not args.no_resume)


if __name__ == '__main__':
    main()
