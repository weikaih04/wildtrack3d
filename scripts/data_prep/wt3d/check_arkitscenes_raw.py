"""Phase-1 convention checks for ARKitScenes (writes WT3D_ROOT/raw/arkitscenes/_checks/).

For each chosen video/frame:
  (a) left panel: the raw vga_wide frame in sensor orientation with the GT boxes drawn the OFFICIAL way
      (box_utils.compute_box_3d world corners -> lowres_wide.traj world->camera -> pinhole K);
  (b) right panel: the upright frame (np.rot90 k) with the same boxes converted to WildDet3D
      center_cam / dimensions [W,H,L] / R_cam and drawn with the WildDet3D corner formula
      (wilddet3d.wt3d.boxes.corners); the two corner sets must agree to < 1e-4 m.
Also: Omni3D ARKitScenes_test numeric comparison on overlapping frames, LiDAR depth overlays, and the
mesh->RGB intrinsics alignment figure (from the probe's saved score maps). Results -> _checks/checks.json.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('convert_arkitscenes', HERE/'convert_arkitscenes.py')
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)
from wilddet3d.wt3d import boxes as B  # noqa: E402  (path set up by convert_arkitscenes)
from wilddet3d.eval.track3d import visualize as V  # noqa: E402
from wilddet3d.paths import ws  # noqa: E402

WT3D_ROOT = C.S.data_root()
RAW = WT3D_ROOT/'raw'/'arkitscenes'
OUT = RAW/'_checks'
OMNI = Path(ws('data/wilddet3d_full/omni3d/annotations/ARKitScenes_test.json'))
OFFICIAL_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
VIDEOS = {  # video -> why it is shown
    '41069021': 'sky Up, overlaps Omni3D test',
    '41254246': 'sky Left -> k=3 (90 deg clockwise)',
    '42898822': 'sky Down -> k=2; Omni3D boxes are in the k=2 frame although its src_90_rotate says 0',
    '42899685': 'metadata says Down but every pose is upright (k=0): metadata trap',
}


def set_distance(a, b):
    return float(max(np.abs(a[:, None]-b[None]).max(-1).min(1).max(), np.abs(b[:, None]-a[None]).max(-1).min(1).max()))


def load_video(vid):
    F3 = RAW/'3dod'/'Validation'/vid
    frames_dir = F3/f'{vid}_frames'
    RV = RAW/'raw'/'Validation'/vid
    _, objects = C.load_annotation(F3/f'{vid}_3dod_annotation.json')
    ts, R_all, t_all = C.parse_traj(frames_dir/'lowres_wide.traj')
    k = int(np.argmax(np.bincount(C.decide_pose_k(R_all), minlength=4)))
    vga = sorted(os.listdir(RV/'vga_wide'))
    rows = C.select_frames(vga, vid, ts)
    return dict(vid=vid, F3=F3, frames_dir=frames_dir, RV=RV, objects=objects, ts=ts, R=R_all, t=t_all, k=k,
                rows=rows, K=C.nominal_vga_K(frames_dir))


def pick_row(v, quantile=0.5):
    """An exact-timestamp frame near the given quantile with the most boxes in front of the camera."""
    exact = [r for r in v['rows'] if r['exact']]
    centre = int(quantile*len(exact))
    best, best_n = None, -1
    for r in exact[max(0, centre-40):centre+40:4]:
        R_cw, t_cw = v['R'][r['traj_row']], v['t'][r['traj_row']]
        n = 0
        for o in v['objects']:
            c, d, Rm = C.obb_to_wt3d(o['centroid'], o['lengths'], o['axes'], R_cw, t_cw)
            proj, trunc, _ = B.box2d_from_3d(c, d, Rm, v['K'], 640, 480)
            n += int(B.box_present(trunc) and c[2] > 0.5)
        if n > best_n:
            best, best_n = r, n
    return best


def draw_official(image, v, row):
    R_cw, t_cw = v['R'][row['traj_row']], v['t'][row['traj_row']]
    out = image.copy()
    for j, o in enumerate(v['objects']):
        X = (R_cw @ C.official_corners(o['lengths'], o['centroid'], o['axes']).T + t_cw[:, None]).T
        for a, b in OFFICIAL_EDGES:
            seg = V._clip_segment(X[a], X[b], 0.1)
            if seg is None:
                continue
            uv = B.project(v['K'], np.stack(seg))
            if np.abs(uv).max() > 1e5:
                continue
            p, q = (tuple(int(round(x)) for x in pt) for pt in uv)
            cv2.line(out, p, q, (0, 255, 0), 2, cv2.LINE_AA)
    V.put_text(out, f'{v["vid"]} raw sensor orientation - OFFICIAL convention', (6, 18), scale=0.45)
    return out


def draw_converted(image_up, v, row):
    R_cw, t_cw = v['R'][row['traj_row']], v['t'][row['traj_row']]
    Q = C.rot_cam(v['k'])
    K_up = C.rot_K(v['K'], v['k'], 640, 480)
    out = image_up.copy()
    max_diff = 0.
    for j, o in enumerate(v['objects']):
        c, d, Rm = C.obb_to_wt3d(o['centroid'], o['lengths'], o['axes'], R_cw, t_cw, Q)
        ours = B.corners(c, d, Rm)
        official = (Q @ (R_cw @ C.official_corners(o['lengths'], o['centroid'], o['axes']).T + t_cw[:, None])).T
        max_diff = max(max_diff, set_distance(ours, official))
        V.draw_box3d(out, c, d, Rm, K_up, V.track_color(j), 2)
        if c[2] > 0.3:
            uv = B.project(K_up, c[None])[0]
            if 0 <= uv[0] < out.shape[1] and 0 <= uv[1] < out.shape[0]:
                V.put_text(out, f'{j} {o["label"]}', uv, V.track_color(j), scale=0.4)
    V.put_text(out, f'upright k={v["k"]}: WildDet3D center/dims/R_cam', (6, 18), scale=0.45)
    return out, max_diff


def depth_panel(image, v, row):
    if not (v['RV']/'lowres_depth').is_dir() or not (RAW/'_receipts'/f'raw__Validation__{v["vid"]}__confidence.zip.json').exists():
        return None
    names = sorted(os.listdir(v['RV']/'lowres_depth'))
    dts = np.array([C.stamp(n, v['vid']) for n in names])
    dl, _ = C.low_depth(v['RV'], v['vid'], row['t'], dts, names)
    if dl is None:
        return None
    up = C.upsample_depth(dl)
    valid = np.isfinite(up)
    top = float(np.nanpercentile(up, 98))
    colored = cv2.applyColorMap((255*(1-np.clip(np.nan_to_num(up)/top, 0, 1))).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    out = image.copy()
    out[valid] = (0.45*out[valid] + 0.55*colored[valid]).astype(np.uint8)
    out = draw_official(out, v, row)
    V.put_text(out, f'LiDAR lowres_depth @t (conf>=1) x2.5 nearest, 0-{top:.1f} m, valid {valid.mean():.0%}', (6, 470), scale=0.42)
    return out


def side_by_side(a, b):
    h = max(a.shape[0], b.shape[0])
    pad = lambda x: np.pad(x, ((0, h-x.shape[0]), (0, 8), (0, 0)))
    return np.concatenate([pad(a), b if b.shape[0] == h else np.pad(b, ((0, h-b.shape[0]), (0, 0), (0, 0)))], 1)


_OMNI = {}


def _omni():
    if 'data' not in _OMNI:
        _OMNI['data'] = json.load(open(OMNI))
    return _OMNI['data']


def omni3d_comparison(v):
    """Our conversion vs Omni3D's at the same timestamps (Omni3D: 1920x1440 'wide' frames, upright)."""
    O = _omni()
    ims = {im['id']: im for im in O['images'] if im['file_path'].split('/')[2] == v['vid']}
    if not ims:
        return None
    errs, n, unmatched = [], 0, 0
    for a in O['annotations']:
        im = ims.get(a['image_id'])
        if im is None:
            continue
        t = float(os.path.basename(im['file_path']).split('_')[0])
        i = int(np.argmin(np.abs(v['ts']-t)))
        cands = [o for o in v['objects'] if np.allclose(sorted(o['lengths']), sorted(a['dimensions']), atol=1e-6)]
        if len(cands) != 1:
            unmatched += 1
            continue
        o = cands[0]
        k = int(C.decide_pose_k(v['R'][i]))
        c, d, Rm = C.obb_to_wt3d(o['centroid'], o['lengths'], o['axes'], v['R'][i], v['t'][i], C.rot_cam(k))
        errs.append([np.abs(c-a['center_cam']).max(), np.abs(d-a['dimensions']).max(), np.abs(Rm-np.array(a['R_cam'])).max(),
                     np.abs(B.corners(c, d, Rm)-np.array(a['bbox3D_cam'])).max()])
        n += 1
    e = np.array(errs)
    K0 = np.array(next(iter(ims.values()))['K'])
    return dict(frames=len(ims), boxes=n, unmatched_ambiguous_dims=unmatched, max_center_err_m=float(e[:, 0].max()), max_dims_err_m=float(e[:, 1].max()),
                max_R_err=float(e[:, 2].max()), max_ordered_corner_err_m=float(e[:, 3].max()),
                omni3d_stream='1920x1440 wide frames, upright rotated, one constant K per video',
                omni3d_K_first=[K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]],
                our_K_at_1920=[float(3*v['K'][0, 0]), float(3*v['K'][1, 1]), float(3*v['K'][0, 2]), float(3*v['K'][1, 2])])


def alignment_figure(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files = sorted(Path(ws('outputs/track3d_acq_arkitscenes/scratch')).glob('meshalign_*.npz'))
    rows = []
    for f in files:
        txt = f.with_suffix('.txt')
        if not txt.exists() or not txt.read_text().strip().startswith('{'):
            continue
        rows.append((np.load(f), json.loads(txt.read_text().strip().splitlines()[-1])))
    if not rows:
        return None
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2*len(rows), 3.4))
    for ax, (m, info) in zip(np.atleast_1d(axes), rows):
        g = m['grid']
        ax.imshow(m['S_vga'].T, origin='lower', extent=[g[0], g[-1], g[0], g[-1]], cmap='viridis')
        ax.plot(0, 0, 'wo', ms=7, label='per-frame vga K')
        ax.plot(*info['nominal_minus_vga_c'], 'r^', ms=8, label='3DOD K (used)')
        ax.plot(*info['best_shift_fvga'], 'kx', ms=9, mew=2, label='best')
        ax.set_title(f"{info['video']}\nvga {info['score_at_Kvga']:.2f} / 3DOD {info['score_at_nominal_c_fvga']:.2f} / best {info['score_best_fvga']:.2f}", fontsize=8)
        ax.set_xlabel('dx [px]')
    np.atleast_1d(axes)[0].set_ylabel('dy [px]')
    np.atleast_1d(axes)[0].legend(fontsize=6, loc='lower left')
    fig.suptitle('mesh occlusion boundaries vs RGB gradient: mean |grad| along boundaries for principal-point shifts', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    return [info for _, info in rows]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = dict(videos={})
    for vid, why in VIDEOS.items():
        v = load_video(vid)
        row = pick_row(v)
        img = cv2.imread(str(v['RV']/'vga_wide'/row['name']))[..., ::-1]
        left = draw_official(img, v, row)
        right, diff = draw_converted(np.ascontiguousarray(np.rot90(img, v['k'])), v, row)
        assert diff < 1e-4, f'{vid}: official vs converted corners differ by {diff} m'
        cv2.imwrite(str(OUT/f'overlay_{vid}.png'), side_by_side(left, right)[..., ::-1])
        dp = depth_panel(img, v, row)
        if dp is not None:
            cv2.imwrite(str(OUT/f'depth_{vid}.png'), dp[..., ::-1])
        results['videos'][vid] = dict(why=why, frame=row['name'], k=v['k'], max_corner_set_diff_m=diff,
                                      boxes=len(v['objects']), omni3d=omni3d_comparison(v))
        print(vid, json.dumps(results['videos'][vid]), flush=True)
    # Omni3D numeric comparison on every selected video that has Omni3D test frames.
    selection = json.load(open(RAW/'_receipts'/'selection.json'))
    allv = {}
    for entry in selection['videos']:
        if entry['omni3d_test_frames']:
            allv[entry['video_id']] = omni3d_comparison(load_video(entry['video_id']))
    keys = ('max_center_err_m', 'max_dims_err_m', 'max_R_err', 'max_ordered_corner_err_m')
    results['omni3d_all'] = dict(videos=len(allv), frames=sum(v['frames'] for v in allv.values()),
                                 boxes=sum(v['boxes'] for v in allv.values()),
                                 **{k: max(v[k] for v in allv.values()) for k in keys}, per_video=allv)
    print('omni3d all', json.dumps({k: v for k, v in results['omni3d_all'].items() if k != 'per_video'}), flush=True)
    results['mesh_rgb_alignment'] = alignment_figure(OUT/'intrinsics_mesh_rgb_alignment.png')
    (OUT/'checks.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    sys.exit(main())
