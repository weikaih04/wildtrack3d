"""Undistort TACO's allocentric slim videos (and masks) so they fit WT3D's pinhole contract.

TACO ships one OpenCV model (k1, k2, p1, p2, k3) per allocentric camera (the same 12 calibrations for every
sequence). The slim videos keep the distortion. Checked on the stored resolution (``valid_radius``):

* 8 long-focal cameras (fx ~2,350-2,530 px at 1008 wide, normalised corner radius 0.27-0.31): the radial
  model is monotonic and within 1 % of identity over most of the image (max displacement 2-69 px); two
  of them (22139910, 22139911) leave the valid range (d r_d / d r < 0.8 or |r_d/r - 1| > 25 %) just
  before the corners, so their new K is zoomed until the image corners stay inside 0.95 x that radius.
* 4 wide cameras (21218078, 22139906, 22139908, 22139914; fx ~570-620 px, corner radius 1.05-1.13): the
  fitted polynomial is valid only to r = 0.34-0.63 (|r_d/r - 1| up to 80x at the corners -- an
  over-fitted k3 outside the calibration target), so most of the image cannot be undistorted: skipped.

Output per sequence (``<out>/<seq>/``): ``rgb_<serial>.mp4`` (remap bilinear, every frame, H.264 CRF 18
veryfast, yuv420p, same size), ``mask_<serial>/<f>.png`` (TACO labels remapped nearest from the
1024x750 mask grid), ``undistort_<serial>.json`` (K_new in OpenCV pixel-centre convention, hw,
video_frames, mask_frames; or ``skipped`` with the reason).

  python undistort_taco_alloc.py [--out DIR] [--workers 16] [--only <seq> ...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

RAW_ROOT = Path(os.environ.get('WT3D_RAW_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'raw')   # raw downloads and slim stores
SLIM = RAW_ROOT/'hoi'/'taco'/'slim'
OUT = RAW_ROOT/'hoi'/'taco'/'undistorted'
MARGIN = 0.95
DERIV_MIN, RATIO_MAX = 0.8, 0.25


def valid_radius(dist, r_hi=1.5):
    """Largest normalised radius r* up to which the radial model is monotonic (d r_d/dr >= 0.8) and |r_d/r - 1| <= 0.25."""
    k1, k2, _, _, k3 = dist
    rr = np.linspace(1e-4, r_hi, 6000)
    f = 1 + k1*rr**2 + k2*rr**4 + k3*rr**6
    der = np.gradient(rr*f, rr)
    bad = (der < DERIV_MIN) | (np.abs(f - 1) > RATIO_MAX)
    return float(rr[np.argmax(bad)]) if bad.any() else float(r_hi)


def corner_radius(K, w, h):
    xs = np.array([-0.5, w - 0.5]) - K[0, 2]
    ys = np.array([-0.5, h - 0.5]) - K[1, 2]
    return float(np.hypot(np.abs(xs).max()/K[0, 0], np.abs(ys).max()/K[1, 1]))


def plan(K, dist, w, h):
    """-> (K_new, note) or (None, reason): keep K where the model is valid to the corners, else zoom."""
    K = np.asarray(K, np.float64)
    rv, rc = valid_radius(dist), corner_radius(K, w, h)
    if rv >= rc:
        return K.copy(), dict(valid_radius=rv, corner_radius=rc, zoom=1.0)
    zoom = rc / (MARGIN*rv)
    if zoom > 1.25:
        return None, dict(valid_radius=rv, corner_radius=rc, reason=f'distortion model valid only to r={rv:.2f} of '
                          f'corner radius {rc:.2f} (zoom {zoom:.2f} > 1.25)')
    Kn = K.copy()
    Kn[0, 0] *= zoom
    Kn[1, 1] *= zoom
    return Kn, dict(valid_radius=rv, corner_radius=rc, zoom=zoom)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def undistort_view(seq, serial, v, out_dir):
    import av
    import cv2
    from PIL import Image
    h, w = v['hw']
    info_path = out_dir/f'undistort_{serial}.json'
    Kn, note = plan(v['K'], v['dist'], w, h)
    if Kn is None:
        info_path.write_text(json.dumps(dict(serial=serial, skipped=note['reason'], **note)))
        return 'skipped'
    K, dist = np.asarray(v['K'], np.float64), np.asarray(v['dist'], np.float64)
    mx, my = cv2.initUndistortRectifyMap(K, dist, None, Kn, (w, h), cv2.CV_32FC1)
    tmp = out_dir/f'.rgb_{serial}.{os.getpid()}.mp4'
    cmd = [ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
           '-r', '30', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
           '-threads', '2', '-movflags', '+faststart', str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        with av.open(str(SLIM/seq/f'rgb_{serial}.mp4')) as container:
            for frame in container.decode(video=0):
                img = frame.to_ndarray(format='rgb24')
                if img.shape[:2] != (h, w):
                    raise ValueError(f'frame {img.shape} != {(h, w)}')
                proc.stdin.write(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).tobytes())
                n += 1
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg exit {proc.returncode}')
    if n != int(v['video_frames']):
        raise ValueError(f'decoded {n} frames, meta says {v["video_frames"]}')
    os.replace(tmp, out_dir/f'rgb_{serial}.mp4')
    # masks: output video pixel -> distorted video pixel (mx, my) -> mask pixel (pixel-centre scaling)
    mh, mw = v['mask_hw']
    sx, sy = mw / w, mh / h
    qx, qy = ((mx + 0.5)*sx - 0.5).astype(np.float32), ((my + 0.5)*sy - 0.5).astype(np.float32)
    mdir = out_dir/f'mask_{serial}'
    mdir.mkdir(exist_ok=True)
    frames = []
    for f in v.get('mask_frames', []):
        src = SLIM/seq/f'mask_{serial}'/f'{f}.png'
        if not src.exists():
            continue
        m = np.asarray(Image.open(src))
        if m.shape != (mh, mw):
            raise ValueError(f'mask {m.shape} != {(mh, mw)}')
        Image.fromarray(cv2.remap(m, qx, qy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)).save(mdir/f'{f}.png')
        frames.append(int(f))
    info_path.write_text(json.dumps(dict(serial=serial, K=K.tolist(), dist=dist.tolist(), K_new=Kn.tolist(), hw=[h, w],
                                         video_frames=n, mask_frames=frames, mask_hw_source=[mh, mw], **note,
                                         note='cv2.initUndistortRectifyMap(K, dist, None, K_new) on the stored video '
                                              'pixels (OpenCV pixel-centre convention), bilinear; masks nearest')))
    return 'ok'


def run_seq(seq):
    import cv2
    cv2.setNumThreads(1)
    meta = json.loads((SLIM/seq/'meta.json').read_text())
    out_dir = OUT/seq
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for serial, v in meta['views'].items():
        if (out_dir/f'undistort_{serial}.json').exists():
            res[serial] = 'done'
            continue
        try:
            res[serial] = undistort_view(seq, serial, v, out_dir)
        except Exception as e:  # noqa: BLE001
            res[serial] = f'error {type(e).__name__}: {e} {traceback.format_exc(limit=3)}'
    return seq, res


def main(argv=None):
    global OUT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--only', nargs='*')
    args = p.parse_args(argv)
    OUT = args.out
    flags = json.loads((SLIM/'_flags.json').read_text())
    bad = set(flags.get('alloc_video_longer_than_poses', {}))
    seqs = sorted(x.name for x in SLIM.iterdir() if x.is_dir() and '__' in x.name and x.name not in bad)
    if args.only:
        seqs = [s for s in seqs if s in set(args.only)]
    OUT.mkdir(parents=True, exist_ok=True)
    from multiprocessing import get_context
    t0, errors = time.time(), 0
    with get_context('fork').Pool(args.workers) as pool, open(OUT/'_progress.jsonl', 'a') as log:
        for k, (seq, res) in enumerate(pool.imap_unordered(run_seq, seqs)):
            errors += sum(str(r).startswith('error') for r in res.values())
            log.write(json.dumps(dict(seq=seq, views=res)) + '\n')
            log.flush()
            if (k + 1) % 50 == 0:
                print(json.dumps(dict(t=round(time.time()-t0), done=k+1, of=len(seqs), errors=errors)), flush=True)
    print(json.dumps(dict(done=len(seqs), errors=errors, seconds=round(time.time()-t0))), flush=True)


if __name__ == '__main__':
    sys.exit(main())
