"""Export selected DROID episodes as compact per-episode tars (numpy, h5py, PyAV and
imageio-ffmpeg only).

Per episode (``<eid>/`` inside ``<out>/<eid>.tar``), for each camera ``wrist``/``ext1``/``ext2``:

- ``rgb_<cam>.mp4``: the LEFT half of the side-by-side stereo mp4 (the rectified-left view that the
  FoundationStereo depth, the step2a intrinsics and the 3D track use), every frame, resized with area filtering
  so the long side is <= 1008 (the model input; never upscaled) and both sides are even (yuv420p), H.264 CRF 18.
- ``depth_<cam>/<frame>.png``: FoundationStereo depth on the 2 fps grid (frame % 7 == 0 at 15 fps), resized
  to the same size as the mp4 with nearest sampling at pixel centres, as ``wt3d_full_depth_logu16_v1`` codes
  (0 = invalid) rounded to multiples of QUANT (relative step 0.28%; the stereo error is > 1%). The loader
  decodes them unchanged.

Plus ``track.json.gz`` (the step3a2_video_track_v2 record, unchanged), ``trajectory.npz`` (left/right
camera extrinsics, capture timestamps and robot state from ``trajectory.h5``), ``metadata.json`` (DROID's),
``cameras.json`` / ``intrinsics.json`` (the share_export records) and ``meta.json`` (geometry: source and
stored size, per-axis scale, source and stored K, frame counts, depth frames and valid fractions).

Frame i of every camera's mp4/depth and row i of the trajectory arrays is the same time step (the track
pipeline's convention: ``n_frames = min(len(rgb_wrist), len(rgb_ext1), len(rgb_ext2), len(trajectory))``).
Wrist-sensor-flipped episodes (``track.wrist_sensor_flipped``) use the ``_right`` wrist extrinsics times Rz180.

    python export_droid_slim.py JOBS OUT [--workers 96] [--limit N]
"""
import argparse, glob, gzip, io, json, math, os, struct, subprocess, sys, tarfile, tempfile, time, zlib
from multiprocessing import Pool

import numpy as np
import h5py
import av
import imageio_ffmpeg

X = os.environ.get('WT3D_RAW_ROOT') or os.path.join(os.environ.get('WT3D_WORKSPACE') or os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))), 'data', 'raw')   # DROID raw + pipeline outputs
TRACK = f'{X}/droid_pipeline/output/step3a2_video_track_v2'
DEPTH = f'{X}/droid_pipeline/output/step2a_depth'
RAW = f'{X}/droid/droid_raw/1.0.1'
FF = imageio_ffmpeg.get_ffmpeg_exe()
FORMAT = 'wt3d_full_depth_logu16_v1'
D_MIN, D_MAX = 0.01, 1000.
LOG_RANGE = math.log(D_MAX / D_MIN)
MAX_SIDE, STRIDE, QUANT, CRF = 1008, 7, 16, 18
CAMS = ('wrist', 'ext1', 'ext2')


def encode(d):
    d = np.asarray(d, np.float64)
    valid = np.isfinite(d) & (d > 0)
    q = np.zeros(d.shape, np.uint16)
    x = np.log(np.clip(d[valid], D_MIN, D_MAX) / D_MIN) / LOG_RANGE * 65535
    q[valid] = np.clip(np.rint(x), 1, 65535).astype(np.uint16)
    return q


def quantize(q):
    """Round valid codes to multiples of QUANT, staying valid (>= QUANT) and inside uint16."""
    out = q.astype(np.int32)
    v = out > 0
    out[v] = np.clip((out[v] + QUANT // 2) // QUANT * QUANT, QUANT, 65535 // QUANT * QUANT)
    return out.astype(np.uint16)


def png16(q):
    """Minimal PNG: 16-bit greyscale, filter 2 (Up) on every row, zlib level 6."""
    q = np.ascontiguousarray(q)
    h, w = q.shape
    raw = q.astype('>u2').view(np.uint8).reshape(h, 2*w)
    rows = np.empty((h, 1 + 2*w), np.uint8)
    rows[:, 0] = 2
    rows[0, 1:] = raw[0]
    rows[1:, 1:] = raw[1:] - raw[:-1]

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, 0, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows.tobytes(), 6)) + chunk(b'IEND', b''))


def stored_hw(h, w):
    s = min(1.0, MAX_SIDE / max(h, w))
    return 2 * round(h * s / 2), 2 * round(w * s / 2)


def scale_K(K, sx, sy):
    K = np.array(K, np.float64)
    return [[K[0, 0]*sx, 0., (K[0, 2]+.5)*sx-.5], [0., K[1, 1]*sy, (K[1, 2]+.5)*sy-.5], [0., 0., 1.]]


def video_frames(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        return sum(1 for p in c.demux(s) if p.size), s.width, s.height


def export(args):
    job, out = args
    eid = job['eid']
    dst = os.path.join(out, eid + '.tar')
    if os.path.exists(dst):
        return dict(eid=eid, skipped=True)
    t0 = time.time()
    epdir = os.path.join(RAW, job['scene'])
    meta_raw = json.load(open(glob.glob(f'{epdir}/metadata_*.json')[0]))
    track_bytes = open(f'{TRACK}/{eid}_video_track.json', 'rb').read()
    serials = job['serials']
    files, cams = {}, {}
    with tempfile.TemporaryDirectory(dir=os.path.join(os.path.dirname(os.path.abspath(out)), 'scratch')) as tmp, h5py.File(f'{DEPTH}/{eid}_depth.h5') as dh:
        for cam in CAMS:
            src = f'{epdir}/recordings/MP4/{serials[cam]}-stereo.mp4'
            n_src, sw, sh = video_frames(src)
            if sw <= 2 * sh:
                raise ValueError(f'{cam}: {sw}x{sh} is not side-by-side stereo')
            dep = dh[cam]['depth']
            H, W = dep.shape[1:]
            if (sh, sw // 2) != (H, W):
                raise ValueError(f'{cam}: video left half {sh}x{sw//2} != depth {H}x{W}')
            h2, w2 = stored_hw(H, W)
            sx, sy = w2 / W, h2 / H
            o = os.path.join(tmp, f'rgb_{cam}.mp4')
            vf = f'crop={W}:{H}:0:0' + (f',scale={w2}:{h2}:flags=area' if (h2, w2) != (H, W) else '')
            subprocess.run([FF, '-y', '-loglevel', 'error', '-i', src, '-vf', vf, '-fps_mode', 'passthrough', '-c:v', 'libx264',
                            '-preset', 'medium',
                            '-crf', str(CRF), '-pix_fmt', 'yuv420p', '-threads', '2', '-an', o], check=True)
            n_out, ow, oh = video_frames(o)
            if (oh, ow) != (h2, w2) or n_out != n_src:
                raise ValueError(f'{cam}: encoded {n_out} frames {oh}x{ow}, expected {n_src} {h2}x{w2}')
            files[f'rgb_{cam}.mp4'] = open(o, 'rb').read()
            yi = np.minimum(((np.arange(h2) + .5) / sy).astype(np.int64), H - 1)
            xi = np.minimum(((np.arange(w2) + .5) / sx).astype(np.int64), W - 1)
            frames, valid = list(range(0, dep.shape[0], STRIDE)), []
            for f in frames:
                mm = dep[f][yi][:, xi]
                q = quantize(encode(np.where(mm > 0, mm.astype(np.float64) / 1000., 0.)))
                files[f'depth_{cam}/{f}.png'] = png16(q)
                valid.append(round(float((q > 0).mean()), 6))
            K = np.array(dh[cam]['intrinsic'])
            cams[cam] = dict(serial=serials[cam], source_hw=[H, W], hw=[h2, w2], scale_xy=[sx, sy],
                             K_source=K.tolist(), K=scale_K(K, sx, sy), video_frames=n_out,
                             depth_frames=frames, depth_total_frames=int(dep.shape[0]), depth_valid_fraction=valid)
        with h5py.File(f'{epdir}/trajectory.h5') as th:
            arrays = {}
            for s in serials.values():
                for side in ('left', 'right'):
                    arrays[f'camera_extrinsics/{s}_{side}'] = th[f'observation/camera_extrinsics/{s}_{side}'][:]
                k = f'observation/timestamp/cameras/{s}_estimated_capture'
                if k in th:
                    arrays[f'timestamp/{s}_estimated_capture'] = th[k][:]
            if 'observation/robot_state' in th:
                for k, v in th['observation/robot_state'].items():
                    if isinstance(v, h5py.Dataset):
                        arrays[f'robot_state/{k}'] = v[:]
        buf = io.BytesIO(); np.savez_compressed(buf, **arrays); files['trajectory.npz'] = buf.getvalue()
        traj_len = int(arrays[f'camera_extrinsics/{serials["wrist"]}_left'].shape[0])
    track = json.loads(track_bytes)
    files['track.json.gz'] = gzip.compress(track_bytes, 6, mtime=0)
    files['metadata.json'] = json.dumps(meta_raw).encode()
    files['cameras.json'] = json.dumps(job['cameras']).encode()
    files['intrinsics.json'] = json.dumps(job['intrinsics']).encode()
    meta = dict(eid=eid, scene=job['scene'], object_name=job['object_name'], n_frames=track['n_frames'],
                tracked_frames=job['tracked'], step2b_final_loss=job['loss'], trajectory_length=traj_len,
                wrist_sensor_flipped=bool(track.get('wrist_sensor_flipped')), cameras=cams, fps=15,
                depth=dict(format=FORMAT, encoding=dict(d_min=D_MIN, d_max=D_MAX, zero='invalid', quant_step=QUANT),
                           units='camera_z_meters', source='FoundationStereo uint16 mm (step2a_depth)',
                           stride=STRIDE, resize='nearest at pixel centres'),
                video=dict(codec='h264', crf=CRF, view='stereo left half', resize='area', max_side=MAX_SIDE))
    files['meta.json'] = json.dumps(meta, sort_keys=True).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(f'{eid}/{name}'); info.size = len(files[name]); info.mtime = 0
            tar.addfile(info, io.BytesIO(files[name]))
    tmpf = dst + f'.{os.getpid()}.tmp'
    with open(tmpf, 'wb') as f:
        f.write(buf.getvalue())
    os.replace(tmpf, dst)
    return dict(eid=eid, bytes=buf.tell(), seconds=round(time.time() - t0, 1),
                depth_frames=sum(len(c['depth_frames']) for c in cams.values()))


def safe(args):
    try:
        return export(args)
    except Exception as e:  # noqa: BLE001  (logged per episode; the run continues)
        return dict(eid=args[0]['eid'], error=f'{type(e).__name__}: {e}'[:400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs'); ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=96); ap.add_argument('--limit', type=int)
    ap.add_argument('--eids', nargs='*')
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    if a.eids:
        jobs = [j for j in jobs if j['eid'] in set(a.eids)]
    jobs = jobs[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'scratch'), exist_ok=True)
    log = open(os.path.join(a.out, 'progress.jsonl'), 'a')
    done = fail = 0
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(safe, [(j, a.out) for j in jobs], chunksize=1):
            log.write(json.dumps(r) + '\n'); log.flush()
            done += 1; fail += 'error' in r
    print(json.dumps(dict(done=done, failed=fail)))


if __name__ == '__main__':
    main()
