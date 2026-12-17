#!/usr/bin/env python
"""Phase-1 checks of raw DynOPETs: prove the pose / box / depth / camera conventions numerically.

For each downloaded sequence (``WT3D_ROOT/raw/dynopets/<subset>/<cat>/<seq>``) this script

1. builds the oriented 3D box from the CAD model AABB and the official pose ``Object_to_camera``
   (``groundtruth/<seq>.h5``) exactly as the official code applies it (``T_o2c @ [p, 1]``,
   ``visulization_tools/render_utils.py::draw_axis_on_image``), and again with the WildDet3D formula
   ``wilddet3d.wt3d.boxes.corners(center_cam, [W, H, L], R_cam)`` after conversion
   (local x = L = model x extent, y = H = model y extent, z = W = model z extent), asserting that
   both give the same 8 corners in the same order;
2. renders the CAD mesh silhouette with the pose and measures IoU against the official mask
   (``gray < 100`` is the object, ``cloud_generater.py``), for the raw (non-orthonormal) rotation
   block and for its nearest rotation (polar factor);
3. back-projects sensor depth inside the mask and measures its distance to the posed CAD surface
   (depth registration + pose accuracy), in the official pixel convention and in the WT3D one;
4. tests which composition of ``gripper_to_world`` and ``gripper_to_cam_constant`` gives a
   world-from-camera pose under which the static background is consistent across frames;
5. writes overlays to ``WT3D_ROOT/raw/dynopets/_checks/`` and a JSON summary.

Run: python check_dynopets_raw.py --root WT3D_ROOT/raw/dynopets [--seqs can_21 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial import cKDTree

from wilddet3d.wt3d import boxes as box_ops

SIGNS = box_ops.CORNER_SIGNS
H_IMG, W_IMG = 480, 640


def polar(R):
    """Nearest rotation (Frobenius) of [..., 3, 3] via SVD, det +1."""
    U, _, Vt = np.linalg.svd(R)
    D = np.ones(R.shape[:-2] + (3,))
    D[..., 2] = np.sign(np.linalg.det(U @ Vt))
    return (U*D[..., None, :]) @ Vt


def load_obj(path):
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('v '):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                idx = [int(tok.split('/')[0]) for tok in line.split()[1:]]
                for k in range(1, len(idx)-1):  # fan triangulation (faces are triangles here)
                    faces.append([idx[0], idx[k], idx[k+1]])
    faces = np.asarray(faces, np.int64)
    return np.asarray(verts, np.float64), np.where(faces > 0, faces-1, faces+len(verts))


def sample_surface(V, Fc, n=60000, seed=0):
    rng = np.random.default_rng(seed)
    tri = V[Fc]
    area = 0.5*np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    pick = rng.choice(len(Fc), n, p=area/area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1-s, s*(1-r2), s*r2], 1)
    return np.einsum('nk,nkd->nd', w, tri[pick])


def project_official(K, P):
    """Official projection (pixel centers on integers): u = fx x/z + cx."""
    uv = P @ K.T
    return uv[:, :2]/uv[:, 2:3]


def silhouette(V_cam, Fc, K):
    """Rasterized silhouette in the official pixel convention (pixel (r, c) has center (c, r))."""
    mask = np.zeros((H_IMG, W_IMG), np.uint8)
    if (V_cam[:, 2] <= 1e-3).any():
        return mask.astype(bool)
    uv = project_official(K, V_cam)
    pts = np.round(uv*16).astype(np.int32)  # 4 fractional bits
    for tri in Fc:
        cv2.fillConvexPoly(mask, pts[tri], 1, lineType=cv2.LINE_8, shift=4)
    return mask.astype(bool)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum()/u) if u else float('nan')


def backproject(depth_m, mask, K, offset=0.0):
    """Pixels -> camera points. offset=0: official (center at integer); 0.5 with WT3D K (+0.5)."""
    rows, cols = np.nonzero(mask & (depth_m > 0))
    z = depth_m[rows, cols]
    u, v = cols + offset, rows + offset
    x = (u - K[0, 2])*z/K[0, 0]
    y = (v - K[1, 2])*z/K[1, 1]
    return np.stack([x, y, z], 1)


def box_from_model(V):
    lo, hi = V.min(0), V.max(0)
    return (lo+hi)/2, hi-lo


def to_wilddet(T, c_obj, ext):
    """Official pose + model AABB -> (center_cam, dimensions [W, H, L], R_cam)."""
    R = polar(T[:3, :3])
    center = R @ c_obj + T[:3, 3]
    dims = np.array([ext[2], ext[1], ext[0]])  # W = z extent, H = y extent, L = x extent
    return center, dims, R


def official_corners(T, c_obj, ext, use_polar):
    P = c_obj + SIGNS*ext/2  # object-frame AABB corners in bbox3D_cam sign order
    R = polar(T[:3, :3]) if use_polar else T[:3, :3]
    return P @ R.T + T[:3, 3]


def draw_poly_edges(img, uv, color, thick):
    for a, b in box_ops.EDGES:
        p = tuple(int(round(x)) for x in uv[a])
        q = tuple(int(round(x)) for x in uv[b])
        cv2.line(img, p, q, color, thick, cv2.LINE_AA)


def camera_pose_test(G, X, depths, masks, K, pairs):
    """Median |dz| of static background reprojected between frame pairs for each composition."""
    cands = {'G @ inv(X)': lambda g: g @ np.linalg.inv(X), 'G @ X': lambda g: g @ X,
             'G (no hand-eye)': lambda g: g}
    out = {}
    for name, f in cands.items():
        res = []
        for i, j in pairs:
            Twc_i, Twc_j = f(G[i]), f(G[j])
            bg = (~masks[i]) & (depths[i] > 0)
            P = backproject(depths[i], bg, K)[::7]
            Pw = P @ Twc_i[:3, :3].T + Twc_i[:3, 3]
            Tcw_j = np.linalg.inv(Twc_j)
            Pj = Pw @ Tcw_j[:3, :3].T + Tcw_j[:3, 3]
            Pj = Pj[Pj[:, 2] > 0.1]
            uv = project_official(K, Pj)
            c, r = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ok = (c >= 0) & (c < W_IMG) & (r >= 0) & (r < H_IMG)
            dz = depths[j][r[ok], c[ok]] - Pj[ok, 2]
            good = depths[j][r[ok], c[ok]] > 0
            res.append(np.abs(dz[good]))
        allres = np.concatenate(res)
        out[name] = dict(median_abs_dz_mm=float(np.median(allres)*1000),
                         frac_within_2cm=float((allres < 0.02).mean()), n=int(len(allres)))
    return out


def check_sequence(root, subset, seq, out_dir, frames_to_draw):
    cat = seq.split('_')[0]
    sdir = root/subset/cat/seq
    with h5py.File(root/subset/'groundtruth'/f'{seq}.h5', 'r') as f:
        T_all = f['Object_to_camera'][()].astype(np.float64)
        G = f['gripper_to_world'][()].astype(np.float64)
        X = f['gripper_to_cam_constant'][()].astype(np.float64)
        K = f['intrinsics'][()].astype(np.float64)
        ts = f['frame_tstamps'][()]
    intr = np.loadtxt(sdir/'intrinsics.txt')
    assert np.allclose(intr[:4], [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], atol=1e-3), (intr, K)
    assert int(intr[6]) == H_IMG and int(intr[7]) == W_IMG
    n = len(T_all)
    colors = sorted((sdir/'color').glob('*_color.png'))
    assert len(colors) == n == len(list((sdir/'depth').glob('*.png'))) == len(list((sdir/'mask').glob('*.png'))), \
        (len(colors), n)
    assert all(p.name == f'{i:04d}_color.png' for i, p in enumerate(colors))
    V, Fc = load_obj(sdir/'model'/'Model.obj')
    c_obj, ext = box_from_model(V)
    surf = sample_surface(V, Fc)
    tree = cKDTree(surf)
    K_wt3d = K.copy()
    K_wt3d[0, 2] += 0.5
    K_wt3d[1, 2] += 0.5

    per_frame = []
    max_corner_err = 0.
    for i in range(n):
        T = T_all[i]
        center, dims, R = to_wilddet(T, c_obj, ext)
        wd = box_ops.corners(center, dims, R)
        off = official_corners(T, c_obj, ext, use_polar=True)
        err = float(np.abs(wd-off).max())
        max_corner_err = max(max_corner_err, err)
        off_raw = official_corners(T, c_obj, ext, use_polar=False)
        g = cv2.imread(str(sdir/'mask'/f'{i:04d}_mask.png'), cv2.IMREAD_GRAYSCALE)
        m = g < 100
        sil = silhouette(V @ R.T + T[:3, 3], Fc, K)
        rec = dict(frame=i, corner_err_m=err, raw_vs_polar_corner_mm=float(np.abs(off_raw-off).max()*1000),
                   orth_err=float(np.abs(T[:3, :3].T @ T[:3, :3]-np.eye(3)).max()),
                   mask_px=int(m.sum()), sil_px=int(sil.sum()), iou_polar=iou(m, sil))
        if i in frames_to_draw or i % 10 == 0:
            sil_raw = silhouette(V @ T[:3, :3].T + T[:3, 3], Fc, K)
            rec['iou_raw'] = iou(m, sil_raw)
            d = cv2.imread(str(sdir/'depth'/f'{i:04d}_depth.png'), cv2.IMREAD_UNCHANGED).astype(np.float64)/1000.
            inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            for name, Kx, offset in (('official', K, 0.0), ('wt3d', K_wt3d, 0.5)):
                P = backproject(d, inner, Kx, offset)
                if len(P) > 50:
                    Po = (P - T[:3, 3]) @ R  # camera -> object frame with the proper rotation
                    dist, _ = tree.query(Po)
                    rec[f'depth_to_cad_mm_{name}'] = float(np.median(dist)*1000)
                    rec[f'depth_to_cad_p90_mm_{name}'] = float(np.percentile(dist, 90)*1000)
            rec['depth_valid_frac_in_mask'] = float((d[m] > 0).mean()) if m.any() else float('nan')
        per_frame.append(rec)
        if i in frames_to_draw:
            img = cv2.imread(str(colors[i]))
            vis = img.copy()
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (255, 255, 255), 1)
            cnts, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 0), 1)
            draw_poly_edges(vis, project_official(K, off_raw), (0, 0, 255), 3)  # official convention, raw T
            # converted WildDet3D box, drawn in WT3D pixel convention (K + 0.5) -> shift back by 0.5
            uv_wd = box_ops.project(K_wt3d, wd) - 0.5
            draw_poly_edges(vis, uv_wd, (255, 255, 0), 1)
            # official axes (x red, y green, z blue), 5 cm, from the object origin
            ax = np.array([[0, 0, 0], [.05, 0, 0], [0, .05, 0], [0, 0, .05]]) @ T[:3, :3].T + T[:3, 3]
            a2 = project_official(K, ax)
            for k, col in ((1, (0, 0, 255)), (2, (0, 255, 0)), (3, (255, 0, 0))):
                cv2.line(vis, tuple(int(round(x)) for x in a2[0]), tuple(int(round(x)) for x in a2[k]), col, 2,
                         cv2.LINE_AA)
            lines = [f'{seq} frame {i} t={ts[i]:.3f}s  W,H,L={dims[0]*100:.1f},{dims[1]*100:.1f},{dims[2]*100:.1f}cm',
                     f'corner |official - wilddet3d| = {err:.1e} m   raw-vs-polar {rec["raw_vs_polar_corner_mm"]:.1f} mm',
                     f'IoU(mask, CAD silhouette) polar {rec["iou_polar"]:.3f} raw {rec.get("iou_raw", float("nan")):.3f}',
                     f'depth->CAD median {rec.get("depth_to_cad_mm_official", float("nan")):.1f} mm (official px), '
                     f'{rec.get("depth_to_cad_mm_wt3d", float("nan")):.1f} mm (wt3d px)']
            for k, text in enumerate(lines):
                y = 16 + 16*k
                cv2.putText(vis, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            legend = 'red: official T_o2c@AABB  cyan: WildDet3D corners()  green: CAD silhouette  white: official mask'
            cv2.putText(vis, legend, (6, H_IMG-8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, legend, (6, H_IMG-8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out_dir/f'{seq}_f{i:04d}.png'), vis)
    assert max_corner_err < 1e-9, max_corner_err

    # Camera pose composition test on frame pairs 1 s apart.
    sample = list(range(0, n-15, max(1, (n-15)//12)))[:12]
    pairs = [(i, i+15) for i in sample]
    need = sorted({k for p in pairs for k in p})
    depths, masks = {}, {}
    for k in need:
        depths[k] = cv2.imread(str(sdir/'depth'/f'{k:04d}_depth.png'), cv2.IMREAD_UNCHANGED).astype(np.float64)/1000.
        m = cv2.imread(str(sdir/'mask'/f'{k:04d}_mask.png'), cv2.IMREAD_GRAYSCALE) < 100
        masks[k] = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    pose_test = camera_pose_test(G, X, depths, masks, K, pairs)
    Twc = G @ np.linalg.inv(X)
    T_o2w = np.einsum('nij,njk->nik', Twc, T_all)
    obj_motion = np.linalg.norm(T_o2w[:, :3, 3]-T_o2w[0, :3, 3], axis=1)
    cam_motion = np.linalg.norm(Twc[:, :3, 3]-Twc[0, :3, 3], axis=1)
    # Gravity: normal of the dominant background plane (table) in the world frame.
    k0 = need[0]
    bg = (~masks[k0]) & (depths[k0] > 0)
    P = backproject(depths[k0], bg, K)[::5]
    Pw = P @ Twc[k0, :3, :3].T + Twc[k0, :3, 3]
    rng = np.random.default_rng(0)
    best = (0, None)
    for _ in range(300):
        s = Pw[rng.choice(len(Pw), 3, replace=False)]
        nrm = np.cross(s[1]-s[0], s[2]-s[0])
        if np.linalg.norm(nrm) < 1e-9:
            continue
        nrm /= np.linalg.norm(nrm)
        inl = np.abs((Pw-s[0]) @ nrm) < 0.01
        if inl.sum() > best[0]:
            best = (int(inl.sum()), nrm)
    plane_normal = best[1]*np.sign(best[1][np.argmax(np.abs(best[1]))])

    pf = per_frame
    iou_p = np.array([r['iou_polar'] for r in pf if r['mask_px'] > 0])
    sub = [r for r in pf if 'iou_raw' in r and r['mask_px'] > 0]
    summary = dict(
        sequence=seq, subset=subset, frames=n, K=K.tolist(), model_vertices=len(V), model_faces=len(Fc),
        model_aabb_center_m=c_obj.tolist(), model_extent_xyz_m=ext.tolist(),
        dimensions_WHL_m=[ext[2], ext[1], ext[0]],
        max_corner_err_official_vs_wilddet3d_m=max_corner_err,
        empty_mask_frames=[r['frame'] for r in pf if r['mask_px'] == 0],
        mask_px_min_median=[int(min(r['mask_px'] for r in pf)), float(np.median([r['mask_px'] for r in pf]))],
        iou_polar_all_frames=dict(median=float(np.median(iou_p)), p10=float(np.percentile(iou_p, 10)),
                                  min=float(iou_p.min())),
        iou_raw_vs_polar_sampled=dict(raw_median=float(np.median([r['iou_raw'] for r in sub])),
                                      polar_median=float(np.median([r['iou_polar'] for r in sub])),
                                      n=len(sub)),
        orth_err_max=float(max(r['orth_err'] for r in pf)),
        raw_vs_polar_corner_mm_max=float(max(r['raw_vs_polar_corner_mm'] for r in pf)),
        depth_to_cad_mm_official_median=float(np.nanmedian([r.get('depth_to_cad_mm_official', np.nan) for r in sub])),
        depth_to_cad_mm_wt3d_median=float(np.nanmedian([r.get('depth_to_cad_mm_wt3d', np.nan) for r in sub])),
        depth_valid_frac_in_mask_median=float(np.nanmedian([r.get('depth_valid_frac_in_mask', np.nan) for r in sub])),
        camera_pose_test=pose_test,
        object_motion_in_world_m=dict(max=float(obj_motion.max()), median=float(np.median(obj_motion))),
        camera_motion_m=dict(max=float(cam_motion.max())),
        table_plane_normal_world=plane_normal.tolist(), table_plane_inliers=best[0],
        center_depth_m=[float(T_all[:, 2, 3].min()), float(T_all[:, 2, 3].max())],
    )
    return summary, per_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--seqs', nargs='*', default=None)
    p.add_argument('--draw', type=int, default=4, help='overlays per sequence')
    args = p.parse_args()
    root = Path(args.root)
    out_dir = root/'_checks'
    out_dir.mkdir(exist_ok=True)
    found = []
    for subset in ('COPE119', 'UOPE56'):
        for sdir in sorted((root/subset).glob('*/*_[0-9][0-9]')):
            if (sdir/'model'/'Model.obj').exists() and (args.seqs is None or sdir.name in args.seqs):
                found.append((subset, sdir.name))
    results = {}
    for subset, seq in found:
        n = len(list((root/subset/seq.split('_')[0]/seq/'color').glob('*.png')))
        draw = sorted({0, n//3, (2*n)//3, n-1}) if args.draw >= 4 else [0, n//2, n-1][:args.draw]
        summary, per_frame = check_sequence(root, subset, seq, out_dir, set(draw))
        results[seq] = summary
        (out_dir/f'{seq}_per_frame.json').write_text(json.dumps(per_frame) + '\n')
        print(json.dumps(summary, indent=1), flush=True)
    (out_dir/'checks_summary.json').write_text(json.dumps(results, indent=1) + '\n')
    print('checked', len(results), 'sequences', file=sys.stderr)


if __name__ == '__main__':
    main()
