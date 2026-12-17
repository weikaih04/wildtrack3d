"""Phase-1 convention checks for raw Objectron (writes WT3D_ROOT/raw/objectron/_checks/).

1. Overlays (raw MOV frames, display-rotated): (a) the official 2D keypoints exactly as the
   official ``objectron/dataset/graphics.py`` draws them (normalized point_2d * [w, h], box.py
   EDGES) in green; (b) the converted WildDet3D box (``convert_objectron.fit_box`` ->
   ``boxes.corners`` -> projected with the portrait K) in magenta; (c) Omni3D's own Objectron
   box (``Objectron_test.json``) in yellow on frames that Omni3D contains (every 100th frame).
2. Numeric check over every native frame of every selected video: corner error of the converted
   cuboid vs the official 3D keypoints, the same with the *raw* (unorthonormalized) mapped
   annotation matrix (proves the axis mapping independently of the cuboid fit), pixel error vs
   the official 2D keypoints, proper-rotation check -> ``_checks/phase1_numeric.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import convert_objectron as C  # noqa: E402
from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402
from wilddet3d.eval.track3d import visualize as V  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

OBJ_EDGES = ([1, 5], [2, 6], [3, 7], [4, 8], [1, 3], [5, 7], [2, 4], [6, 8], [1, 2], [3, 4], [5, 6], [7, 8])
OMNI = Path(ws('data/wilddet3d_full/omni3d/annotations/Objectron_test.json'))   # optional: Omni3D's own Objectron boxes
OVERLAY_VIDEOS = ('cup/batch-1/1', 'chair/batch-15/2', 'shoe/batch-13/0', 'laptop/batch-0/12', 'bike/batch-4/38',
                  'cereal_box/batch-30/5')


def read_frames(path, wanted):
    cap, out, i = cv2.VideoCapture(str(path)), {}, 0
    while len(out) < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = frame[..., ::-1].copy()
        i += 1
    cap.release()
    return out


def frame_errors(seq, k):
    """Per object of native frame k -> (3D cuboid err, 3D raw-mapping err, 2D err px, proper)."""
    fr = seq['frames'][k]
    K = C.portrait_K(fr['camera']['intrinsics'])
    perm = C.wd_corner_to_keypoint()
    out = []
    for ann in fr['annotations']:
        obj = next(o for o in seq['objects'] if o['id'] == ann['object_id'])
        center, dims, R, info = C.fit_box(ann['p3d'], obj['scale'])
        official = C.arkit_to_cv(ann['p3d'][1:])
        ours = B.corners(center, dims, R)
        match = perm-1 if not info['improper'] else np.linalg.norm(ours[:, None]-official[None], axis=-1).argmin(1)
        err3d = float(np.linalg.norm(ours - official[match], axis=-1).max())
        # raw mapping: the annotation's own (possibly sheared / left-handed) matrix, WildDet3D formula
        view = np.linalg.inv(fr['camera']['transform'])
        raw = C.A_P @ view[:3, :3] @ obj['rotation'] @ C.M_OBJ_TO_WD
        raw_corners = B.corners(center, dims, raw)
        err_raw = float(np.linalg.norm(raw_corners - official[perm-1], axis=-1).max())
        err2d = None
        if (official[:, 2] > 0.1).all():
            uv = B.project(K, ours)
            ref = ann['p2d'][1:, :2][match]*[1440, 1920]
            inside = (ref[:, 0] >= 0) & (ref[:, 0] <= 1440) & (ref[:, 1] >= 0) & (ref[:, 1] <= 1920)
            if inside.any():
                err2d = float(np.abs(uv - ref)[inside].max())
        out.append(dict(object_id=ann['object_id'], err3d=err3d, err_raw=err_raw, err2d=err2d,
                        proper=bool(B.rotation_is_proper(R, 1e-6)), shear=info['shear_deg'],
                        improper=info['improper']))
    return out


def numeric(vid, raw):
    seq = C.parse_sequence((raw/'annotations'/f'{vid}.pbdata').read_bytes())
    rows = [dict(e, frame=k) for k in range(len(seq['frames'])) for e in frame_errors(seq, k)]
    sheared = {o['id'] for o in seq['objects']
               if C.annotation_shear_deg(o['rotation']) >= C.SHEAR_TOL_DEG or np.linalg.det(o['rotation']) < 0}
    rect = [r for r in rows if r['object_id'] not in sheared]
    e2 = [r['err2d'] for r in rows if r['err2d'] is not None]
    return dict(video=vid, frames=len(seq['frames']), object_frames=len(rows),
                rect_object_frames=len(rect),
                max_err3d_rect_m=max((r['err3d'] for r in rect), default=None),
                max_err3d_sheared_m=max((r['err3d'] for r in rows if r['object_id'] in sheared), default=None),
                max_err_raw_mapping_m=max(r['err_raw'] for r in rows),
                max_err2d_px=max(e2) if e2 else None, median_err2d_px=float(np.median(e2)) if e2 else None,
                max_err2d_rect_px=max((r['err2d'] for r in rect if r['err2d'] is not None), default=None),
                all_proper=all(r['proper'] for r in rows), sheared_objects=sorted(sheared))


def overlay(vid, raw, omni):
    seq = C.parse_sequence((raw/'annotations'/f'{vid}.pbdata').read_bytes())
    n = len(seq['frames'])
    rots = [np.linalg.inv(f['camera']['transform'])[:3, :3] for f in seq['frames']]
    speed = [np.degrees(np.arccos(np.clip((np.trace(rots[i+1] @ rots[i].T)-1)/2, -1, 1))) for i in range(n-1)]
    fast = int(np.argmax(speed[5:n-6]))+5
    wanted = sorted({0, n//2, fast})
    images = read_frames(raw/'videos'/vid/'video.MOV', set(wanted))
    tiles, stats = [], []
    for k in wanted:
        fr, img = seq['frames'][k], images[k]
        h, w = img.shape[:2]
        K = C.portrait_K(fr['camera']['intrinsics'])
        errs = frame_errors(seq, k)
        for ann in fr['annotations']:
            pts = (ann['p2d'][:, :2]*[w, h]).astype(int)  # official graphics.py drawing
            for a, b in OBJ_EDGES:
                cv2.line(img, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 9, cv2.LINE_AA)
            for p in pts[1:]:
                cv2.circle(img, tuple(p), 12, (0, 255, 0), -1)
            obj = next(o for o in seq['objects'] if o['id'] == ann['object_id'])
            center, dims, R, _ = C.fit_box(ann['p3d'], obj['scale'])
            V.draw_box3d(img, center, dims, R, K, (255, 0, 255), 3)
        key = f'{vid.split("/")[0]}_batch_{vid.split("/")[1][6:]}_{vid.split("/")[2]}_{k:07d}.jpg'
        if key in omni:
            for ann in omni[key]['anns']:
                V.draw_box3d(img, ann['center_cam'], ann['dimensions'], ann['R_cam'], np.array(omni[key]['K']),
                             (255, 255, 0), 2)
        e2 = [e['err2d'] for e in errs if e['err2d'] is not None]
        label = (f'{vid} frame {k}: max|ours-official 2D| {max(e2) if e2 else float("nan"):.2f}px, '
                 f'3D corner err {max(e["err3d"] for e in errs)*1000:.3f}mm' + (' +Omni3D' if key in omni else ''))
        V.put_text(img, label, (12, 44), (255, 255, 255), 1.1)
        V.put_text(img, 'green: official 2D keypoints | magenta: converted WildDet3D box + K | yellow: Omni3D',
                   (12, 90), (255, 255, 255), 0.9)
        tiles.append(cv2.resize(img, (720, 960), interpolation=cv2.INTER_AREA))
        stats.append(dict(frame=k, max_err2d_px=max(e2) if e2 else None,
                          max_err3d_m=max(e['err3d'] for e in errs), omni3d=key in omni))
    out = raw/'_checks'/f'overlay_{vid.replace("/", "_")}.png'
    cv2.imwrite(str(out), np.concatenate(tiles, 1)[..., ::-1])
    return dict(video=vid, png=str(out), frames=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', '--bench', type=Path, default=S.data_root())
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    raw = args.root/'raw'/'objectron'
    (raw/'_checks').mkdir(exist_ok=True)
    selection = json.loads((raw/'_receipts'/'selection.json').read_text())
    vids = [vid for cls in C.CLASSES for _, vid in selection['classes'][cls]['picks']]
    omni = {}
    if OMNI.exists():
        data = json.loads(OMNI.read_text())
        by_id = {}
        for a in data['annotations']:
            by_id.setdefault(a['image_id'], []).append(a)
        for im in data['images']:
            omni[im['file_path'].split('/')[-1]] = dict(K=im['K'], anns=by_id.get(im['id'], []))
    overlays = [overlay(v, raw, omni) for v in OVERLAY_VIDEOS]
    with ProcessPoolExecutor(min(16, args.workers)) as pool:
        per_video = list(pool.map(numeric, vids, [raw]*len(vids)))
    rect = [v['max_err3d_rect_m'] for v in per_video if v['max_err3d_rect_m'] is not None]
    summary = dict(
        videos=len(per_video), native_frames=sum(v['frames'] for v in per_video),
        object_frames=sum(v['object_frames'] for v in per_video),
        max_err3d_rectangular_m=max(rect),
        rectangular_videos_err3d_over_0p1mm=[(v['video'], v['max_err3d_rect_m']) for v in per_video
                                              if (v['max_err3d_rect_m'] or 0) > 1e-4],
        max_err2d_px_rectangular=max(v['max_err2d_rect_px'] for v in per_video if v['max_err2d_rect_px'] is not None),
        max_err_raw_mapping_m=max(v['max_err_raw_mapping_m'] for v in per_video),
        max_err3d_sheared_m=max((v['max_err3d_sheared_m'] or 0.) for v in per_video),
        max_err2d_px=max(v['max_err2d_px'] for v in per_video if v['max_err2d_px'] is not None),
        median_of_video_median_err2d_px=float(np.median([v['median_err2d_px'] for v in per_video
                                                          if v['median_err2d_px'] is not None])),
        all_rotations_proper=all(v['all_proper'] for v in per_video),
        sheared_or_left_handed_objects=sum(len(v['sheared_objects']) for v in per_video))
    (raw/'_checks'/'phase1_numeric.json').write_text(json.dumps(dict(summary=summary, overlays=overlays,
                                                                     per_video=per_video), indent=1))
    print(json.dumps(summary, indent=1))
    for o in overlays:
        print(o['png'], o['frames'])


if __name__ == '__main__':
    main()
