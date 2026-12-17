"""Stream FORM-HOI (HF ``nvidia/form-hoi``, CC BY 4.0) into a compact per-sequence store.

Each worker downloads one uncompressed sequence tar to local scratch (size + sha256 checked against
``manifest/archives.parquet``), extracts only the members we keep, writes the slim sequence and deletes the raw.

Per sequence ``<out>/<sequence_id>/``, for each camera ``front``/``back``/``left``/``right`` (the LEFT image of each
rectified stereo pair; the right images are not shipped by the release anyway):

- ``rgb_<cam>.mp4``: every frame, area-resized so the long side is <= 1008 (1536x1152 -> 1008x756), H.264 CRF 18.
- ``depth_<cam>/<frame>.png``: on the 2 fps grid (frame % 15 == 0 at 30 fps). Source = FoundationStereo depth at
  768x576 (half resolution, stored as uint16 inverse depth ``v = 65535/(z+1)``, see v2d_common/datatypes.py),
  decoded to camera-Z metres and re-encoded as ``wt3d_full_depth_logu16_v1`` codes rounded to multiples of 16.
  Kept at its native 768x576 (smaller than the RGB), with its own ``K_depth``.
- ``mask_<cam>/<frame>.png``: object mask (0/255) on the same 2 fps grid, nearest-resized to the stored RGB size.

Plus ``poses.npy`` (T,4,4 object->world, world = front-left camera), ``pose_valid_mask.npy``, ``edex`` (calibration,
camera->world 3x4), ``ground_plane.json``, ``failure_segments.json``, ``interaction_trim.json``,
``hoi_metadata.yaml``, ``soma_params.npz``, ``revalidation/*.json`` when present, and ``meta.json`` (per camera:
source_hw, hw, scale_xy, K_source, K, depth_hw, K_depth, T_world_from_cam, frame counts, depth frames, valid
fractions; the object mesh reference). Object meshes are deduplicated by sha256 under ``<out>/_objects/<object_id>/
<sha12>/`` (68 unique meshes over 4,135 sequences). Dropped: mhr_mesh_mv.pt, mhr_params_mv.pt, tiled overlay,
human masks, USD files, metrics/.

    python export_form_hoi_slim.py ARCHIVES_PARQUET OUT SCRATCH [--workers 16] [--limit N] [--min-free-gb 800]
"""
import argparse, hashlib, io, json, math, os, shutil, subprocess, sys, tarfile, time
from multiprocessing import Pool
from types import SimpleNamespace

import av
import cv2
import h5py
import imageio_ffmpeg
import numpy as np
import pandas as pd

URL = 'https://huggingface.co/datasets/nvidia/form-hoi/resolve/main/'
FF = imageio_ffmpeg.get_ffmpeg_exe()
FORMAT = 'wt3d_full_depth_logu16_v1'
D_MIN, D_MAX = 0.01, 1000.
LOG_RANGE = math.log(D_MAX / D_MIN)
MAX_SIDE, QUANT, CRF, FPS = 1008, 16, 18, 30
STRIDE = 15                                    # 2 fps at 30 fps
CAMS = ('front', 'back', 'left', 'right')
EDEX_INDEX = {'front': 0, 'back': 2, 'left': 4, 'right': 6}   # edex 'sequence' order: <cam>/left, <cam>/right, ...
KEEP = ('poses.npy', 'pose_valid_mask.npy', 'edex', 'ground_plane.json', 'failure_segments.json',
        'interaction_trim.json', 'hoi_metadata.yaml', 'soma_params.npz')


def encode(d):
    d = np.asarray(d, np.float64)
    valid = np.isfinite(d) & (d > 0)
    q = np.zeros(d.shape, np.uint16)
    x = np.log(np.clip(d[valid], D_MIN, D_MAX) / D_MIN) / LOG_RANGE * 65535
    q[valid] = np.clip(np.rint(x), 1, 65535).astype(np.uint16)
    return q


def quantize(q):
    out = q.astype(np.int32)
    v = out > 0
    out[v] = np.clip((out[v] + QUANT // 2) // QUANT * QUANT, QUANT, 65535 // QUANT * QUANT)
    return out.astype(np.uint16)


def png16(q):
    """16-bit greyscale PNG via cv2 (zlib); same pixels as the DROID writer."""
    ok, buf = cv2.imencode('.png', np.ascontiguousarray(q), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    assert ok
    return buf.tobytes()


def stored_hw(h, w):
    s = min(1.0, MAX_SIDE / max(h, w))
    return 2 * round(h * s / 2), 2 * round(w * s / 2)


def scale_K(K, sx, sy):
    K = np.array(K, np.float64)
    return [[K[0, 0]*sx, 0., (K[0, 2]+.5)*sx-.5], [0., K[1, 1]*sy, (K[1, 2]+.5)*sy-.5], [0., 0., 1.]]


def inv_depth_to_m(v):
    """FORM-HOI depth: uint16 v = 65535/(z+1); v=0 -> infinity, v=65535 -> 0 m. Both treated as invalid."""
    v = v.astype(np.float64)
    z = np.zeros_like(v)
    ok = (v > 0) & (v < 65535)
    z[ok] = 65535.0 / v[ok] - 1.0
    return z


def n_packets(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        return sum(1 for p in c.demux(s) if p.size), s.width, s.height


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def fetch(row, scratch):
    dst = os.path.join(scratch, row.sequence_id + '.tar')
    for attempt in range(6):
        if not (os.path.exists(dst) and os.path.getsize(dst) == row.archive_size):
            subprocess.run(['curl', '-sSL', '--retry', '5', '--retry-delay', '10', '-C', '-', '-o', dst,
                            URL + row.archive_path], check=False)
        if os.path.exists(dst) and os.path.getsize(dst) > row.archive_size:
            os.remove(dst)
            continue
        if os.path.exists(dst) and os.path.getsize(dst) == row.archive_size:
            if sha256(dst) == row.archive_sha256:
                return dst
            os.remove(dst)
        time.sleep(30 * (attempt + 1))
    raise IOError(f'download failed after retries: {row.archive_path}')


def export(args):
    row, out, scratch, min_free_gb = args
    sid = row.sequence_id
    final = os.path.join(out, sid)
    if os.path.exists(os.path.join(final, '.done')):
        return dict(sid=sid, skipped=True)
    while shutil.disk_usage(out).free / 1e9 < min_free_gb:
        time.sleep(600)
    t0 = time.time()
    tar_path = fetch(row, scratch)
    work = os.path.join(scratch, sid + '.work')
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        with tarfile.open(tar_path) as tar:
            wanted = [m for m in tar.getmembers() if m.isfile() and not any(
                s in m.name for s in ('/mhr_', '/tiled_hoi_overlay', '/human_masks/', '.usd', '/metrics/'))]
            tar.extractall(work, members=wanted, filter='data')
        src = os.path.join(work, sid)
        tmp = final + '.tmp'
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        edex = json.load(open(f'{src}/edex'))
        cams_edex = edex[0]['cameras']
        poses = np.load(f'{src}/poses.npy')
        T = int(poses.shape[0])
        cams = {}
        for cam in CAMS:
            stem = f'{cam}_stereo_camera_left'
            ce = cams_edex[EDEX_INDEX[cam]]
            seq_name = edex[1]['sequence'][EDEX_INDEX[cam]]
            if not seq_name.startswith(f'images/{cam}_stereo_camera/left/'):
                raise ValueError(f'edex order mismatch: {seq_name}')
            vid = f'{src}/videos/{stem}.mp4'
            n_src, W, H = n_packets(vid)
            h2, w2 = stored_hw(H, W)
            sx, sy = w2 / W, h2 / H
            o = f'{tmp}/rgb_{cam}.mp4'
            subprocess.run([FF, '-y', '-loglevel', 'error', '-i', vid, '-vf', f'scale={w2}:{h2}:flags=area',
                            '-fps_mode', 'passthrough', '-c:v', 'libx264', '-preset', 'medium', '-crf', str(CRF),
                            '-pix_fmt', 'yuv420p', '-threads', '2', '-an', o], check=True)
            n_out, ow, oh = n_packets(o)
            if (oh, ow) != (h2, w2) or n_out != n_src:
                raise ValueError(f'{cam}: encoded {n_out} frames {oh}x{ow}, expected {n_src} {h2}x{w2}')
            # depth: decode the FFV1 stream once, keep the 2 fps grid
            mkv = [f for f in os.listdir(f'{src}/depth') if f.startswith(stem) and f.endswith('.mkv')][0]
            frames = list(range(0, T, STRIDE))
            want = set(frames)
            os.makedirs(f'{tmp}/depth_{cam}')
            os.makedirs(f'{tmp}/mask_{cam}')
            valid, dhw, n_depth = [], None, 0
            with av.open(f'{src}/depth/{mkv}') as c:
                for i, fr in enumerate(c.decode(video=0)):
                    n_depth += 1
                    if i in want:
                        v = fr.to_ndarray()
                        if v.dtype != np.uint16:
                            raise ValueError(f'{cam}: depth dtype {v.dtype}')
                        dhw = v.shape
                        q = quantize(encode(inv_depth_to_m(v)))
                        open(f'{tmp}/depth_{cam}/{i}.png', 'wb').write(png16(q))
                        valid.append(round(float((q > 0).mean()), 6))
            if n_depth != T:
                raise ValueError(f'{cam}: {n_depth} depth frames != {T} poses')
            mvalid = []
            with h5py.File(f'{src}/object_masks/{stem}.h5') as mh:
                md = mh['frames']
                if md.shape[0] != T:
                    raise ValueError(f'{cam}: {md.shape[0]} mask frames != {T}')
                for f in frames:
                    m = (md[f] > 0).astype(np.uint8) * 255
                    m = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(f'{tmp}/mask_{cam}/{f}.png', m, [cv2.IMWRITE_PNG_COMPRESSION, 9, cv2.IMWRITE_PNG_BILEVEL, 1])
                    mvalid.append(round(float((m > 0).mean()), 6))
            K = np.array(ce['intrinsics']['projection'], np.float64)[:, :3]
            dh, dw = dhw
            Tw = np.eye(4); Tw[:3] = np.array(ce['transform'], np.float64)
            cams[cam] = dict(source_hw=[H, W], hw=[h2, w2], scale_xy=[sx, sy], K_source=K.tolist(),
                             K=scale_K(K, sx, sy), depth_hw=[dh, dw], K_depth=scale_K(K, dw / W, dh / H),
                             T_world_from_cam=Tw.tolist(), video_frames=n_out, depth_frames=frames,
                             depth_valid_fraction=valid, mask_fraction=mvalid,
                             rectification=ce['intrinsics'].get('rectification'))
        for name in KEEP:
            shutil.copy2(f'{src}/{name}', f'{tmp}/{name}')
        if os.path.isdir(f'{src}/revalidation'):
            shutil.copytree(f'{src}/revalidation', f'{tmp}/revalidation')
        # object mesh, deduplicated by content
        import yaml  # noqa: E402
        md = yaml.safe_load(open(f'{src}/hoi_metadata.yaml'))
        obj_id = md['object']['id']
        glb = f'{src}/object_mesh/output_aligned.glb'
        gsha = sha256(glb)
        odir = os.path.join(out, '_objects', obj_id, gsha[:12])
        if not os.path.exists(os.path.join(odir, '.done')):
            otmp = odir + f'.tmp{os.getpid()}'
            shutil.rmtree(otmp, ignore_errors=True)
            shutil.copytree(f'{src}/object_mesh', otmp)
            open(os.path.join(otmp, '.done'), 'w').write(gsha)
            try:
                os.makedirs(os.path.dirname(odir), exist_ok=True)
                os.rename(otmp, odir)
            except OSError:                              # another worker won the race
                shutil.rmtree(otmp, ignore_errors=True)
        sym = json.load(open(f'{src}/object_mesh/output_symmetry.json'))
        meta = dict(sequence_id=sid, object_id=obj_id, person_id=str(md['person']['id']),
                    action=md.get('action_desc'), n_frames=T, fps=FPS, cameras=cams,
                    pose_valid_frames=int(np.load(f'{src}/pose_valid_mask.npy').sum()),
                    object_mesh=dict(path=f'_objects/{obj_id}/{gsha[:12]}/output_aligned.glb', sha256=gsha,
                                     obb_extents=sym.get('obb_extents')),
                    conventions=dict(poses='poses.npy[t] = T_world_from_object (4x4, metres); world = front '
                                     'stereo LEFT camera (its edex transform is identity)',
                                     extrinsics='T_world_from_cam (edex transform = camera->rig), OpenCV axes',
                                     K='pinhole on the stored RGB, cx\'=(cx+.5)*sx-.5', depth='camera Z metres',
                                     frames='frame i is the same instant for all cameras, poses, depth, masks'),
                    depth=dict(format=FORMAT, encoding=dict(d_min=D_MIN, d_max=D_MAX, zero='invalid', quant_step=QUANT),
                               units='camera_z_meters', source='FoundationStereo, uint16 inverse depth 65535/(z+1)',
                               stride=STRIDE, resize='none (native 768x576)'),
                    video=dict(codec='h264', crf=CRF, view='stereo left (rectified)', resize='area', max_side=MAX_SIDE),
                    source=dict(archive=row.archive_path, sha256=row.archive_sha256, bytes=int(row.archive_size)))
        json.dump(meta, open(f'{tmp}/meta.json', 'w'), sort_keys=True)
        check(tmp, meta)
        shutil.rmtree(final, ignore_errors=True)
        os.rename(tmp, final)
        open(os.path.join(final, '.done'), 'w').write('ok')
        size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(final) for f in fs)
        return dict(sid=sid, bytes=size, frames=T, seconds=round(time.time() - t0, 1))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if os.path.exists(tar_path):
            os.remove(tar_path)


def check(d, meta):
    for cam, c in meta['cameras'].items():
        for f in c['depth_frames']:
            for k in (f'depth_{cam}/{f}.png', f'mask_{cam}/{f}.png'):
                if not os.path.isfile(os.path.join(d, k)):
                    raise ValueError(f'missing {k}')
        if c['video_frames'] != meta['n_frames']:
            raise ValueError(f'{cam}: video {c["video_frames"]} != poses {meta["n_frames"]}')
    for k in KEEP:
        if not os.path.isfile(os.path.join(d, k)):
            raise ValueError(f'missing {k}')


def safe(args):
    try:
        return export(args)
    except Exception as e:  # noqa: BLE001  (logged per sequence; the run continues)
        return dict(sid=args[0].sequence_id, error=f'{type(e).__name__}: {e}'[:400])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archives'); ap.add_argument('out'); ap.add_argument('scratch')
    ap.add_argument('--workers', type=int, default=16); ap.add_argument('--limit', type=int)
    ap.add_argument('--sids', nargs='*'); ap.add_argument('--min-free-gb', type=float, default=800)
    a = ap.parse_args()
    rows = pd.read_parquet(a.archives)
    if a.sids:
        rows = rows[rows.sequence_id.isin(a.sids)]
    rows = [SimpleNamespace(**r) for r in rows.to_dict('records')][:a.limit]
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.scratch, exist_ok=True)
    log = open(os.path.join(a.out, 'progress.jsonl'), 'a')
    done = fail = 0
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(safe, [(r, a.out, a.scratch, a.min_free_gb) for r in rows], chunksize=1):
            log.write(json.dumps(r) + '\n'); log.flush()
            done += 1; fail += 'error' in r
            if done % 50 == 0:
                print(json.dumps(dict(t=time.strftime('%H:%M:%S'), done=done, failed=fail)), flush=True)
    print(json.dumps(dict(done=done, failed=fail)), flush=True)


if __name__ == '__main__':
    main()
