#!/usr/bin/env python
"""Numerical + visual checks of HOI4D raw conventions and registration (WT3D_ROOT/raw/hoi4d).

Official conventions used directly (HOI4D-Instructions README ``read_rtd``; hoi4d/objtracking
``process_data.py``):
  * box: center{x,y,z} (m, camera frame), rotation{x,y,z} -> scipy ``from_euler('XYZ', ...)``,
    dimensions [length, width, height] = full extents along the box-local x, y, z axes;
  * K = camera_params/<camera>/intrin.npy (float64; Open3D convention, pixel centres on integers);
  * depth = align_depth/depth_video.avi (FFV1 gray16le, millimetres, 0 = invalid);
  * masks = 2Dseg/{mask|shift_mask}/<frame:05d>.png, object = palette label 1 = RGB (128, 0, 0).

Measurements per sequence on frames 0, 30, ..., 270. Every translation t is reported in the converter's
convention ``RGB pixel = other pixel + t``:
  depth -> RGB (registration of the depth video to the released RGB; the masks live in the RGB):
    A  object-mask boundary (minus a band around the hand) vs depth discontinuities, chamfer search +-40 px;
    B  normalised cross-correlation of the depth log-gradient with the grey-level gradient in a 512 px
       window around the object (cv2.matchTemplate), +-32 px;
    estimates on the search border are discarded; per sequence: median, MAD and count of A and B.
  box -> RGB: posed CAD silhouette (intrin.npy, official pose; pixel = floor(uv + 0.5) for Open3D pixel
    centres) vs the official mask, coarse-to-fine IoU search +-160 px; plus the silhouette size.
  mask -> RGB edges (+-8 px) and the box axis assignment (masked depth points inside the box).
Writes <out>/registration.json (default <raw-root>/_checks; consumed by convert_hoi4d.registration_plan) and overlays
_checks/<id>_f<frame>.jpg: box with intrin.npy in red, with the final converter K in green, mask in
yellow, registered depth discontinuities in cyan.

Usage: python check_hoi4d_raw.py [--root ROOT] [--workers 8] [--only SEQ ...]
       python check_hoi4d_raw.py --raw-root RAW --out DIR --sequences all   (one measurement over val + train;
           RAW = the training copy completed by scripts/data_prep/hoi4d/extract_hoi4d_annotations.py)
"""
from __future__ import annotations

import os

for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import importlib.util
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

WT3D_ROOT = Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d')
CATS = {'C1': 'ToyCar', 'C2': 'Mug', 'C5': 'Bottle', 'C7': 'Bowl', 'C12': 'Kettle', 'C13': 'Knife', 'C20': 'Chair'}
FRAMES = tuple(range(0, 300, 30))
DEPTH_RADIUS = 40
BOX_RADIUS = 160
WINDOW = 512
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def objpose(raw, seq, t):
    d = raw/'HOI4D_annotations'/seq/'objpose'
    for name in (f'{t}.json', f'{t:05d}.json'):
        if (d/name).exists():
            return json.loads((d/name).read_text())
    raise FileNotFoundError(f'{seq} objpose {t}')


def official_box(o):
    c = np.array([o['center'][k] for k in 'xyz'], float)
    R = Rotation.from_euler('XYZ', [o['rotation'][k] for k in 'xyz']).as_matrix()
    lwh = np.array([o['dimensions'][k] for k in ('length', 'width', 'height')], float)
    return c, R, lwh


def official_masks(raw, seq, t):
    """(object mask, other labelled pixels e.g. hands) or (None, None)."""
    for sub in ('shift_mask', 'mask'):
        p = raw/'HOI4D_annotations'/seq/'2Dseg'/sub/f'{t:05d}.png'
        if p.exists():
            a = cv2.imread(str(p), cv2.IMREAD_COLOR)
            obj = (a[..., 2] == 128) & (a[..., 1] == 0) & (a[..., 0] == 0)
            return obj, (a.sum(-1) > 0) & ~obj
    return None, None


def decode(path, idx, fmt):
    out = {}
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(c.streams.video[0])):
            if i in idx:
                out[i] = fr.to_ndarray(format=fmt)
            if i >= max(idx):
                break
    return out


def load_obj_vertices(path):
    return np.array([[float(x) for x in line.split()[1:4]] for line in open(path) if line.startswith('v ')])


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum()/u) if u else 0.


def translate(mask, dx, dy):
    H, W = mask.shape
    return cv2.warpAffine(mask.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H),
                          flags=cv2.INTER_NEAREST) > 0


def depth_edges(D):
    """Depth discontinuities: neighbouring valid pixels differing by > max(30 mm, 5 %)."""
    D = np.asarray(D, np.float32)
    e = np.zeros(D.shape, bool)
    for a, b, sl in ((D[:, :-1], D[:, 1:], (slice(None), slice(0, -1))), (D[:-1], D[1:], (slice(0, -1), slice(None)))):
        e[sl] |= (a > 0) & (b > 0) & (np.abs(a-b) > np.maximum(30, 0.05*np.minimum(a, b)))
    return e


def chamfer_shift(points, edges, radius):
    """Translation (dx, dy) of ``points`` minimising the truncated mean distance to ``edges``."""
    dt = np.minimum(cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5), 4.)
    ys, xs = points
    H, W = edges.shape
    best = None
    for dy in range(-radius, radius+1):
        y = ys+dy
        oky = (y >= 0) & (y < H)
        for dx in range(-radius, radius+1):
            x = xs+dx
            ok = oky & (x >= 0) & (x < W)
            if ok.sum() < 0.5*len(xs):
                continue
            s = float(dt[y[ok], x[ok]].mean())
            if best is None or s < best[2]:
                best = (dx, dy, s)
    return best


def estimate_A(mask, other, depth_mm, radius=DEPTH_RADIUS):
    """depth->RGB t from the mask boundary (RGB) vs depth edges; None if unusable or on the border."""
    if mask.sum() < 500:
        return None
    mb = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    near = cv2.dilate(other.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    pts = np.nonzero(mb & ~near)
    if len(pts[0]) < 100:
        return None
    dx, dy, _ = chamfer_shift(pts, depth_edges(depth_mm), radius)
    if max(abs(dx), abs(dy)) >= radius:
        return None
    return [-dx, -dy]  # mask (RGB) moved by -t lands on the depth edges


def estimate_B(gray, depth_mm, mask, radius=DEPTH_RADIUS, window=WINDOW):
    """depth->RGB t maximising the NCC of depth log-gradient and grey gradient around the object."""
    if mask.sum() < 500:
        return None
    H, W = gray.shape
    ys, xs = np.nonzero(mask)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    y0 = int(np.clip(cy - window//2, radius, H - window - radius))
    x0 = int(np.clip(cx - window//2, radius, W - window - radius))
    D = depth_mm.astype(np.float32)
    L = cv2.GaussianBlur(np.log(np.maximum(D, 1.)), (5, 5), 1.5)
    dm = np.minimum(np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)), 1.)
    dm[~(cv2.erode((D > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)] = 0
    g = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.5)
    gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    gm = np.minimum(gm, np.percentile(gm, 99))
    tpl = dm[y0:y0+window, x0:x0+window]
    img = gm[y0-radius:y0+window+radius, x0-radius:x0+window+radius]
    if tpl.std() < 1e-6:
        return None
    res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    dx, dy = int(ix) - radius, int(iy) - radius  # depth (x, y) <-> RGB (x + dx, y + dy)
    if max(abs(dx), abs(dy)) >= radius:
        return None
    return [dx, dy]


def silhouette(V, c, R, K, shape, shift=(0, 0)):
    """Posed CAD silhouette; Open3D pixel centres -> the pixel holding uv is floor(uv + 0.5)."""
    H, W = shape
    Pc = V @ R.T + c
    Pc = Pc[Pc[:, 2] > 0.05]
    uv = Pc @ K.T
    uv = uv[:, :2]/uv[:, 2:] + np.asarray(shift, float)
    px = np.floor(uv + 0.5).astype(int)
    ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    sil = np.zeros((H, W), np.uint8)
    sil[px[ok, 1], px[ok, 0]] = 1
    return cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0


def best_translation(src, dst, radius=BOX_RADIUS):
    """(dx, dy, iou) moving ``src`` onto ``dst`` (coarse 1/4-resolution search, then +-4 px at full res)."""
    H, W = src.shape
    s4 = cv2.resize(src.astype(np.uint8), (W//4, H//4), interpolation=cv2.INTER_AREA) > 0
    d4 = cv2.resize(dst.astype(np.uint8), (W//4, H//4), interpolation=cv2.INTER_AREA) > 0
    r = radius//4
    coarse = max(((dx, dy) for dx in range(-r, r+1) for dy in range(-r, r+1)),
                 key=lambda s: iou(translate(s4, *s), d4))
    fine = [(4*coarse[0]+dx, 4*coarse[1]+dy) for dx in range(-4, 5) for dy in range(-4, 5)]
    scores = {s: iou(translate(src, *s), dst) for s in fine}
    best = max(scores, key=scores.get)
    return best[0], best[1], scores[best]


def edge_translation(src_edges, dst_edges, radius):
    """(dx, dy, score): translation of src edge pixels maximising the fraction within 2 px of dst edges."""
    dt = cv2.distanceTransform((~dst_edges).astype(np.uint8), cv2.DIST_L2, 3)
    ys, xs = np.nonzero(src_edges)
    if len(ys) > 4000:
        keep = np.random.default_rng(0).choice(len(ys), 4000, replace=False)
        ys, xs = ys[keep], xs[keep]
    H, W = dst_edges.shape
    best = (0, 0, -1.)
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            x, y = xs+dx, ys+dy
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            if ok.any():
                s = float((dt[y[ok], x[ok]] <= 2).mean())
                if s > best[2]:
                    best = (dx, dy, s)
    return best


def robust(values):
    a = np.asarray(values, float).reshape(-1, 2)
    if not len(a):
        return dict(median=None, mad=None, n=0)
    med = np.median(a, 0)
    return dict(median=med.tolist(), mad=np.median(np.abs(a - med), 0).tolist(), n=int(len(a)))


def check_sequence(raw, seq, frames=FRAMES):
    cam, cat, n = seq.split('/')[0], seq.split('/')[2], int(seq.split('/')[3][1:])
    K = np.load(raw/'camera_params'/cam/'intrin.npy').astype(np.float64)
    depth = decode(raw/'HOI4D_depth_video'/seq/'align_depth'/'depth_video.avi', frames, 'gray16le')
    gray = decode(raw/'HOI4D_release'/seq/'align_rgb'/'image.mp4', frames, 'gray')
    cad_path = raw/'HOI4D_CAD_Model_for_release'/'rigid'/CATS[cat]/f'{n:03d}.obj'
    V = load_obj_vertices(cad_path) if cad_path.exists() else None
    if V is not None:
        V = V[::max(1, len(V)//30000)]
    per_frame, est_a, est_b, box = [], [], [], []
    for t in frames:
        mask, other = official_masks(raw, seq, t)
        rec = dict(frame=t, mask_px=int(mask.sum()) if mask is not None else None)
        if mask is None or mask.sum() < 500:
            per_frame.append(rec)
            continue
        c, R, lwh = official_box(objpose(raw, seq, t)['dataList'][0])
        D = depth[t]
        rec['A'] = estimate_A(mask, other, D)
        rec['B'] = estimate_B(gray[t], D, mask)
        est_a += [rec['A']] if rec['A'] else []
        est_b += [rec['B']] if rec['B'] else []
        Dm = D.astype(np.float64)/1000.
        v, u = np.nonzero(mask & (Dm > 0))
        z = Dm[v, u]
        P = np.stack([(u-K[0, 2])*z/K[0, 0], (v-K[1, 2])*z/K[1, 1], z], 1)
        L = (P-c) @ R
        rec['inside_box_by_axis_assignment'] = {
            ''.join('lwh'[i] for i in p): float(np.all(np.abs(L) <= lwh[list(p)]/2 + 0.01, 1).mean())
            for p in itertools.permutations(range(3))}
        if V is not None:
            sil = silhouette(V, c, R, K, mask.shape)
            if sil.sum() > 200:
                dx, dy, best = best_translation(sil, mask)
                rec.update(box_to_mask=[dx, dy], box_iou_best=best, box_iou_zero=iou(sil, mask),
                           box_size_px=float(np.sqrt(sil.sum())))
                box.append(rec)
        g = cv2.Canny(cv2.GaussianBlur(gray[t], (5, 5), 0), 40, 120) > 0
        mb = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        rec['mask_to_rgb'] = list(edge_translation(mb, g, 8))[:2]
        per_frame.append(rec)
    summary = dict(sequence=seq, camera=cam, category=cat, instance=n, frames=per_frame,
                   depth_to_rgb=robust(est_a + est_b), depth_to_rgb_A=robust(est_a), depth_to_rgb_B=robust(est_b),
                   box_to_rgb=robust([r['box_to_mask'] for r in box]),
                   box_size_px=float(np.median([r['box_size_px'] for r in box])) if box else None,
                   box_iou_best=float(np.median([r['box_iou_best'] for r in box])) if box else None,
                   mask_to_rgb=robust([r['mask_to_rgb'] for r in per_frame if 'mask_to_rgb' in r]))
    perm = [r['inside_box_by_axis_assignment'] for r in per_frame if 'inside_box_by_axis_assignment' in r]
    summary['inside_box_median'] = {k: float(np.median([p[k] for p in perm])) for k in perm[0]} if perm else None
    return summary


def _work(args):
    raw, seq = args
    cv2.setNumThreads(1)
    try:
        return check_sequence(raw, seq)
    except Exception as error:  # noqa: BLE001
        import traceback
        return dict(sequence=seq, camera=seq.split('/')[0], error=f'{type(error).__name__}: {error}\n{traceback.format_exc(limit=3)}')


def _converter():
    spec = importlib.util.spec_from_file_location('convert_hoi4d', Path(__file__).with_name('convert_hoi4d.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw_box(img, c, R, lwh, K, color, shift=(0, 0)):
    corners = c + (SIGNS*lwh/2) @ R.T
    if (corners[:, 2] <= 0.05).any():
        return
    uv = corners @ K.T
    uv = uv[:, :2]/uv[:, 2:] + np.asarray(shift, float)
    for a, b in EDGES:
        cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), color, 2, cv2.LINE_AA)


def overlay(raw, seq, t, shift, out_path, note=''):
    cam = seq.split('/')[0]
    K = np.load(raw/'camera_params'/cam/'intrin.npy').astype(np.float64)
    rgb = decode(raw/'HOI4D_release'/seq/'align_rgb'/'image.mp4', [t], 'bgr24')[t]
    D = decode(raw/'HOI4D_depth_video'/seq/'align_depth'/'depth_video.avi', [t], 'gray16le')[t]
    img = np.ascontiguousarray(rgb)
    de = translate(depth_edges(D), *shift)
    img[cv2.dilate(de.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0] = (255, 255, 0)
    mask, _ = official_masks(raw, seq, t)
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnt, -1, (0, 255, 255), 2)
    c, R, lwh = official_box(objpose(raw, seq, t)['dataList'][0])
    draw_box(img, c, R, lwh, K, (0, 0, 255))
    draw_box(img, c, R, lwh, K, (0, 200, 0), shift=shift)
    cv2.putText(img, f'{seq} f{t}  red: intrin.npy  green: final K (RGB = depth + {list(shift)}) {note}',
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(img, 'yellow: official mask   cyan: depth discontinuities after registration', (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), cv2.resize(img, (1440, 810)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _download_module():
    spec = importlib.util.spec_from_file_location('download_hoi4d', Path(__file__).with_name('download_hoi4d.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sequence_list(wt3d_root, which):
    """Sequences to measure: 'val' (selection.json), 'train' (download_hoi4d.train_partition) or 'all' (both)."""
    val = json.loads((Path(wt3d_root)/'raw'/'hoi4d'/'_receipts'/'selection.json').read_text())['sequences']
    if which == 'val':
        return list(val)
    DL = _download_module()
    train = DL.train_partition(*DL.official_lists(wt3d_root))
    return list(train) if which == 'train' else sorted(set(val) | set(train))


def _overlay_job(job):
    cv2.setNumThreads(1)
    raw, s, shift, out_path, note = job
    try:
        overlay(raw, s, 150, shift, out_path, note=note)
        return None
    except Exception as error:  # noqa: BLE001
        return f'{s}: {type(error).__name__}: {error}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', '--bench', type=Path, default=WT3D_ROOT, help='WT3D root (selection.json, official lists)')
    ap.add_argument('--raw-root', type=Path, default=None,
                    help='HOI4D raw data in the official layout (default WT3D_ROOT/raw/hoi4d)')
    ap.add_argument('--out', type=Path, default=None, help='output directory (default <raw-root>/_checks)')
    ap.add_argument('--sequences', choices=('val', 'train', 'all'), default='val',
                    help='val = selection.json, train = download_hoi4d.train_partition, all = both')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--overlays-only', action='store_true')
    args = ap.parse_args(argv)
    raw = args.raw_root or args.root/'raw'/'hoi4d'
    out_dir = args.out or raw/'_checks'
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.overlays_only:
        seqs = sequence_list(args.root, args.sequences)
        seqs = [s for s in seqs if not args.only or s in args.only]
        results = []
        with ProcessPoolExecutor(args.workers) as pool:
            for r in pool.map(_work, [(raw, s) for s in seqs]):
                results.append(r)
                print(r['sequence'], r.get('error') or (r['depth_to_rgb'], r['box_to_rgb']['median'], r['box_size_px']),
                      flush=True)
        perm = [r['inside_box_median'] for r in results if r.get('inside_box_median')]
        report = dict(frames=list(FRAMES), convention='t: RGB pixel = depth (or box-projection) pixel + t',
                      raw_root=str(raw), sequence_set=args.sequences if not args.only else 'only',
                      estimators=dict(A='mask boundary vs depth edges, chamfer, +-40 px',
                                      B='depth log-gradient vs grey gradient NCC, 512 px window, +-40 px',
                                      box='posed CAD silhouette (intrin.npy) vs official mask IoU, +-160 px'),
                      inside_box_by_axis_assignment_median={k: float(np.median([p[k] for p in perm])) for k in perm[0]}
                      if perm else None,
                      sequences=sorted(results, key=lambda r: r['sequence']))
        (out_dir/'registration.json').write_text(json.dumps(report, indent=1) + '\n')
    C = _converter()
    report = json.loads((out_dir/'registration.json').read_text())
    plan = C.registration_plan(report)
    (out_dir/'registration_plan.json').write_text(json.dumps(plan, indent=1, default=list) + '\n')
    print(json.dumps({k: v for k, v in plan.items() if k not in ('sequences', 'sessions')}, indent=1, default=list))
    for old in out_dir.glob('*.jpg'):
        old.unlink()
    picks = []
    by_cam = {}
    for s in sorted(plan['sequences']):
        by_cam.setdefault(s.split('/')[0], []).append(s)
    for cam, ss in by_cam.items():
        kept = [s for s in ss if plan['sequences'][s]['status'] == 'keep']
        picks += kept[::max(1, len(kept)//2)][:2]
    picks += [s for s, p in plan['sequences'].items() if p['status'] != 'keep' or p['shift_source'] == 'session']
    jobs = []
    for s in picks:
        p = plan['sequences'][s]
        jobs.append((raw, s, tuple(p['shift']), out_dir/f'{s.replace("/", "-")}_f150.jpg',
                     f"[{p['status']}{', session shift' if p['shift_source'] == 'session' else ''}]"))
    with ProcessPoolExecutor(max(1, min(args.workers, len(jobs)))) as pool:
        failed = [e for e in pool.map(_overlay_job, jobs) if e]
    print('overlays', len(picks) - len(failed), 'failed', failed)
    return 0


if __name__ == '__main__':
    sys.exit(main())
