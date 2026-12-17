"""FORM-HOI -> WT3D-Video v1 (training split), one video per camera (left image of each stereo rig).

Input: the slim store ``$WT3D_RAW_ROOT/hoi/form_hoi/slim`` (``scripts/data_prep/hoi/form_hoi/
export_form_hoi_slim.py``; README there). 4,135 sequences x 4 static rigs (front / back / left / right),
30 fps, RGB 1008x756 (rectified left image), one object per sequence.

* 3D: ``poses.npy[t]`` = object -> world (metres); world = the front rig's left camera;
  object -> camera = inv(T_world_from_cam) @ poses[t]. Box = AABB of the sequence's mesh
  (``meta.object_mesh.path``, ``output_aligned.glb``, metric). The poses are the release's pipeline
  pseudo-GT (tracking + QC) -> ``measured``, gt_quality ``pseudo``. Frames with
  ``pose_valid_mask == False`` or inside ``failure_segments.json`` (half-open ranges) have no 3D and
  are ``ignore``.
* gravity: ``ground_plane.json`` plane [A,B,C,D] in world (Ax+By+Cz+D=0, RANSAC on the stereo points);
  up = the unit normal oriented to the side of the cameras (all four camera centres have
  n.x + D > 0 -- checked per sequence, the sequence fails otherwise).
* masks: ``mask_<cam>/<f>.png`` (object, 0/255, 1008x756) on the 2 fps grid (f % 15 == 0).
* depth: ``depth_<cam>/<f>.png`` FoundationStereo camera Z, logu16 at the native 768x576 (K_depth =
  the source K at half size); nearest (pixel-centre) resize to the RGB's 1008x756 (exact 1.3125 scale,
  so the K's agree: (cx_d + .5) * 1.3125 - .5 == cx) -> written to the full-depth store.

  python convert_form_hoi.py [--root ROOT] [--workers 20] [--only <sequence_id> ...]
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

DATASET, SPLIT = 'form_hoi', 'train'
SLIM = C.HOI_SLIM/'form_hoi'/'slim'
CONVERTER = 'scripts/data_prep/wt3d/convert_form_hoi.py'
LICENSE = 'FORM-HOI (nvidia/form-hoi, CC BY 4.0)'
CAMS = ('front', 'back', 'left', 'right')


@functools.lru_cache(maxsize=None)
def mesh_bounds(rel):
    import trimesh
    mesh = trimesh.load(SLIM/rel, force='mesh', process=False)
    return np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)


@functools.lru_cache(maxsize=None)
def symmetry(rel):
    path = (SLIM/rel).parent/'output_symmetry.json'
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    disc = [np.round(np.asarray(m, float), 6).tolist() for m in s.get('symmetries_discrete') or []]
    cont = s.get('symmetries_continuous') or []
    if not disc and not cont:
        return None
    return dict(source='output_symmetry.json (object frame; 4x4 row-major)', discrete=disc, continuous=cont)


def read_yaml(path):
    import yaml
    return yaml.safe_load(path.read_text())


def failure_frames(d, T):
    bad = np.zeros(T, bool)
    path = d/'failure_segments.json'
    if path.exists():
        for seg in json.loads(path.read_text()):
            bad[max(0, int(seg['start_frame'])):min(T, int(seg['end_frame']))] = True
    return bad


def resize_index(n_out, n_in):
    """Pixel-centre nearest: output pixel u (centre u+.5) -> input index floor((u+.5) * n_in / n_out)."""
    return np.minimum(((np.arange(n_out) + 0.5) * n_in / n_out).astype(np.int64), n_in - 1)


def make_views(sid):
    from PIL import Image
    from wilddet3d.wt3d import full_depth as FD
    d = SLIM/sid
    meta = json.loads((d/'meta.json').read_text())
    T = int(meta['n_frames'])
    poses = np.load(d/'poses.npy').astype(np.float64)
    pv = np.load(d/'pose_valid_mask.npy').astype(bool)
    if len(poses) != T or len(pv) != T:
        return [(f'{DATASET}_{sid}_{c}', f'poses {len(poses)} / valid {len(pv)} != {T} frames') for c in CAMS]
    failed = failure_frames(d, T)
    valid = pv & ~failed & np.isfinite(poses).all((1, 2))
    plane = np.asarray(json.loads((d/'ground_plane.json').read_text())['plane'], float)
    n = plane[:3] / np.linalg.norm(plane[:3])
    D_ = plane[3] / np.linalg.norm(plane[:3])
    centres = {c: np.asarray(meta['cameras'][c]['T_world_from_cam'], float)[:3, 3] for c in meta['cameras']}
    side = {c: float(n @ x + D_) for c, x in centres.items()}
    if all(v < 0 for v in side.values()):
        n, D_ = -n, -D_
        side = {c: -v for c, v in side.items()}
    if not all(v > 0 for v in side.values()):
        return [(f'{DATASET}_{sid}_{c}', f'cameras on both sides of the ground plane: {side}') for c in CAMS]
    gravity_source = dict(method='FORM-HOI ground_plane.json (RANSAC plane of the stereo points), normal oriented '
                                 'to the cameras', camera_heights_m={c: round(v, 3) for c, v in side.items()})
    lo, hi = mesh_bounds(meta['object_mesh']['path'])
    hm = read_yaml(d/'hoi_metadata.yaml') if (d/'hoi_metadata.yaml').exists() else {}
    obj = (hm.get('object') or {})
    name = str(meta.get('object_id') or obj.get('id')).replace('_', ' ')
    views = []
    for cam in CAMS:
        c = meta['cameras'].get(cam)
        vid = f'{DATASET}_{sid}_{cam}'
        if c is None:
            views.append((vid, 'camera missing'))
            continue
        if int(c['video_frames']) != T:
            views.append((vid, f'video has {c["video_frames"]} frames, poses {T}'))
            continue
        Twc = np.asarray(c['T_world_from_cam'], float)
        Tco = np.linalg.inv(Twc)[None] @ poses
        h, w = c['hw']
        dh, dw = c['depth_hw']
        Kd, K = np.asarray(c['K_depth'], float), np.asarray(c['K'], float)
        sx, sy = w / dw, h / dh
        k_err = max(abs((Kd[0, 2] + .5) * sx - .5 - K[0, 2]), abs((Kd[1, 2] + .5) * sy - .5 - K[1, 2]),
                    abs(Kd[0, 0] * sx - K[0, 0]), abs(Kd[1, 1] * sy - K[1, 1]))
        if k_err > 1e-2:
            views.append((vid, f'K_depth is not K at the depth size (max error {k_err:.3g} px)'))
            continue
        iy, ix = resize_index(h, dh), resize_index(w, dw)
        grid = [int(f) for f in c['depth_frames']]
        track = C.Track(category_name=name, R_co=Tco[:, :3, :3], t_co=Tco[:, :3, 3], lo=lo, hi=hi, valid=valid,
                        source='measured', ignore=~valid,
                        source_ids=dict(object_id=meta.get('object_id'), object_prompt=obj.get('prompt'),
                                        mesh=meta['object_mesh']['path'], mesh_sha256=meta['object_mesh'].get('sha256'),
                                        person_id=meta.get('person_id')),
                        symmetry=symmetry(meta['object_mesh']['path']))

        def masks(row, cam=cam):
            m = np.asarray(Image.open(d/f'mask_{cam}'/f'{row}.png')) > 0
            return {0: m}

        def depth(row, cam=cam, iy=iy, ix=ix):
            q = FD.read_png(d/f'depth_{cam}'/f'{row}.png')
            z = FD.decode(q)[iy][:, ix].astype(np.float32)
            z[q[iy][:, ix] == 0] = np.nan
            return z
        views.append(C.View(
            dataset=DATASET, split=SPLIT, video_id=vid, rgb=d/f'rgb_{cam}.mp4', width=int(w), height=int(h),
            native_fps=float(meta['fps']), frame_index=np.arange(T), K=K, tracks=[track], license=LICENSE,
            gt_quality='pseudo', world_from_camera=np.repeat(Twc[None], T, 0), gravity_up_world=n,
            gravity_source=gravity_source,
            mask_rows=[f for f in grid if (d/f'mask_{cam}'/f'{f}.png').exists()], masks=masks,
            mask_note='FORM-HOI object mask (release), nearest-resized to the stored RGB, on the 2 fps grid',
            depth_rows=[f for f in grid if (d/f'depth_{cam}'/f'{f}.png').exists()], depth=depth,
            depth_note=dict(sensor='FoundationStereo (release), camera Z', raw=f'{d}/depth_{cam}/<frame>.png',
                            encoding='slim: wt3d_full_depth_logu16_v1 at 768x576, codes rounded to multiples of 16',
                            registration='same rectified left camera at half the source size; pixel-centre nearest '
                                         f'resize x{sx:.4f} to the stored RGB (K agree to {k_err:.1e} px)'),
            source_extra=dict(sequence=sid, camera=cam, rectified_left=True, action=meta.get('action'),
                              person_id=meta.get('person_id')),
            camera_extra=dict(note='world = the front rig left camera (its T_world_from_cam is identity); static rigs'),
            provenance_extra=dict(slim=str(d), pose_valid_frames=int(pv.sum()),
                                  failure_segment_frames=int(failed.sum()))))
    return views


def main(argv=None):
    p = C.base_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter),
                    DATASET)
    args = p.parse_args(argv)
    units = sorted(x.name for x in SLIM.iterdir() if x.is_dir() and not x.name.startswith('_') and (x/'.done').exists())
    if args.only:
        units = [u for u in units if u in set(args.only)]
    if args.limit:
        units = units[:args.limit]
    C.run(DATASET, SPLIT, units, make_views, root=args.root, workers=args.workers,
          full_depth_root=None if args.no_full_depth else args.full_depth_root, converter=CONVERTER,
          selection=dict(rule='every exported sequence of the release (no official split; held-out-object sequences '
                              'are not in the release); no FORM-HOI id in the registry'),
          resume=not args.no_resume)


if __name__ == '__main__':
    main()
