"""Stream TACO V1 (HF leolyliu/TACO, CC BY 4.0) into a compact per-sequence store, fetching single members of the
per-camera zips with HTTP range requests (index from index_taco.py) instead of downloading the archives.

Per sequence ``<out>/<triplet>__<seq>/`` (triplet "(dust, roller, pan)" -> "dust-roller-pan"):
- ``rgb_<serial>.mp4`` x12 allocentric views (marker-removed video when TACO has one, else the original; recorded
  in meta), ``rgb_ego.mp4`` egocentric: every frame, area resize to long side <= 1008 (even sides), libx264 CRF 18,
  passthrough timing; frame count checked against the source. Videos keep the source lens distortion
  (allocentric ``dist`` in meta, OpenCV 5-coeff model, valid unchanged with the scaled K).
- ``depth_ego/<frame>.png``: egocentric depth (registered to the ego colour camera; uint16 at 0.25 mm per the TACO
  README) on the 2 fps grid (frame % 15 == 0), nearest-resized to the stored ego size, wt3d_full_depth_logu16_v1
  codes quantized to multiples of 16 (0 = invalid).
- ``mask_<serial>/<frame>.png``: TACO's automatic 2D segmentation (uint8: 0 bg, 1/2 hands, 3 tool, 4 target),
  every 5th frame at the source mask size (1024x750), stored losslessly.
- ``anno.npz``: ``T_world_from_obj`` [2,N,4,4] (tool, target; meters; meshes ``_objects/<id>_cm.obj`` are in cm
  -> multiply vertices by 0.01), ``obj_ids``, ``obj_roles``, ``K_ego``/``T_cam_from_world_ego`` [N,4,4],
  per-view ``K_<serial>``, ``R_<serial>``, ``T_<serial>`` (world->camera), ``dist_<serial>``, MANO
  ``mano_{left,right}_pose`` [N,48] / ``_trans`` [N,3] / ``_betas`` [10].
- ``meta.json``: views, hw, scale, K / K_source, frame counts, depth frames, mask frames, conventions.

    python export_taco_slim.py INDEX.pkl OUT SCRATCH [--workers 20] [--limit N] [--seqs ...]
"""
import argparse, io, json, os, pickle, shutil, subprocess, sys, time, zipfile
from multiprocessing import Pool

import numpy as np
import cv2
import av
import imageio_ffmpeg

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'droid', 'slim'))
import httpzip  # noqa: E402
from export_droid_slim import encode, quantize, png16, stored_hw, scale_K  # noqa: E402

B = 'https://huggingface.co/datasets/leolyliu/TACO/resolve/main/'
FF = imageio_ffmpeg.get_ffmpeg_exe()
SERIALS = ('21218078', '22070938', '22139905', '22139906', '22139908', '22139909', '22139910', '22139911',
           '22139913', '22139914', '22139916', '22139946')
CRF, DEPTH_SCALE, DEPTH_STRIDE, MASK_STRIDE = 18, 4000.0, 15, 5
PRESET = 'veryfast'  # medium is ~7x slower; the first exported sequences were encoded with medium
MIN_FREE_GB = 800


class Info:
    def __init__(self, d):
        self.__dict__.update(d)
        self.filename = d['name']


def seq_key(name):
    p = name.split('/')
    for i, x in enumerate(p):
        if x.startswith('('):
            return p[i] + '/' + p[i + 1]


def build_jobs(index):
    by = {}
    for z, members in index.items():
        for m in members:
            k = seq_key(m['name'])
            if k:
                by.setdefault(k, {}).setdefault(z, []).append(m)
    return by


def fetch(z, m):
    return httpzip.member_bytes(B + z, Info(m))


def n_frames(path):
    with av.open(path) as c:
        return sum(1 for p in c.demux(c.streams.video[0]) if p.size)


def transcode(src_bytes, work, dst):
    src = os.path.join(work, 'src_' + os.path.basename(dst))
    open(src, 'wb').write(src_bytes)
    with av.open(src) as c:
        s = c.streams.video[0]
        W, H = s.width, s.height
    n_src = n_frames(src)
    h2, w2 = stored_hw(H, W)
    vf = f'scale={w2}:{h2}:flags=area' if (h2, w2) != (H, W) else 'null'
    subprocess.run([FF, '-y', '-loglevel', 'error', '-i', src, '-vf', vf, '-fps_mode', 'passthrough', '-c:v', 'libx264',
                    '-preset', PRESET, '-crf', str(CRF), '-pix_fmt', 'yuv420p', '-threads', '2', '-an', dst], check=True)
    os.remove(src)
    n = n_frames(dst)
    if n != n_src:
        raise ValueError(f'{os.path.basename(dst)}: encoded {n} frames, source {n_src}')
    return dict(source_hw=[H, W], hw=[h2, w2], scale_xy=[w2 / W, h2 / H], video_frames=n)


def npy(b):
    return np.load(io.BytesIO(b), allow_pickle=False)


def pkl(b):
    import torch  # noqa: F401  (pickles hold torch tensors)
    return pickle.loads(b)


def export(args):
    key, members, out = args[0], args[1], args[2]
    scratch = args[3]
    trip, name = key.split('/')
    sid = trip.strip('()').replace(', ', '-').replace(' ', '_') + '__' + name
    dst = os.path.join(out, sid)
    if os.path.exists(os.path.join(dst, '.done')):
        return dict(seq=sid, skipped=True)
    while shutil.disk_usage(out).free / 1e9 < MIN_FREE_GB:
        time.sleep(600)
    t0 = time.time()
    work = os.path.join(scratch, sid)
    tmp = dst + '.tmp'
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); os.makedirs(work, exist_ok=True)
    try:
        get = lambda z, suffix: next(m for m in members.get(z, []) if m['name'].endswith(suffix))
        cal = json.loads(fetch('Allocentric_Camera_Parameters.zip', get('Allocentric_Camera_Parameters.zip', 'calibration.json')))
        poses, ids, roles = [], [], []
        for m in sorted(members['Object_Poses.zip'], key=lambda m: m['name']):
            fn = os.path.basename(m['name'])[:-4]           # tool_164 / target_057
            role, oid = fn.split('_')
            roles.append(role); ids.append(oid); poses.append(npy(fetch('Object_Poses.zip', m)).astype(np.float64))
        N = poses[0].shape[0]
        arr = dict(T_world_from_obj=np.stack(poses), obj_ids=np.array(ids), obj_roles=np.array(roles))
        views = {}
        for s in SERIALS:
            mr = members.get(f'Marker_Removed_Allocentric_RGB_Videos/{s}.zip')
            z = f'Marker_Removed_Allocentric_RGB_Videos/{s}.zip' if mr else f'Allocentric_RGB_Videos/{s}.zip'
            info = transcode(fetch(z, members[z][0]), work, os.path.join(tmp, f'rgb_{s}.mp4'))
            c = cal[s]
            W0, H0 = c['imgSize']
            if [H0, W0] != info['source_hw']:
                raise ValueError(f'{s}: calibration imgSize {W0}x{H0} != video {info["source_hw"]}')
            K0 = np.array(c['K'], np.float64).reshape(3, 3)
            sx, sy = info['scale_xy']
            arr[f'K_{s}'] = np.array(scale_K(K0, sx, sy)); arr[f'R_{s}'] = np.array(c['R'], np.float64).reshape(3, 3)
            arr[f'T_{s}'] = np.array(c['T'], np.float64); arr[f'dist_{s}'] = np.array(c['distCoeff'], np.float64)
            info.update(K_source=K0.tolist(), K=arr[f'K_{s}'].tolist(), dist=c['distCoeff'], marker_removed=bool(mr))
            if info['video_frames'] != N:
                info['frame_count_mismatch'] = [info['video_frames'], N]
            mk = [m for m in members.get('2D_Segmentation.zip', []) if os.path.basename(m['name']) == f'{s}_masks.npy']
            if mk:
                M = npy(fetch('2D_Segmentation.zip', mk[0]))
                os.makedirs(os.path.join(tmp, f'mask_{s}'))
                frames = [i * MASK_STRIDE for i in range(M.shape[0])]
                for i, f in enumerate(frames):
                    cv2.imwrite(os.path.join(tmp, f'mask_{s}', f'{f}.png'), M[i], [cv2.IMWRITE_PNG_COMPRESSION, 6])
                info.update(mask_frames=frames, mask_hw=list(M.shape[1:]))
            views[s] = info
        ego = None
        if 'Egocentric_RGB_Videos.zip' in members:
            ego = transcode(fetch('Egocentric_RGB_Videos.zip', members['Egocentric_RGB_Videos.zip'][0]), work,
                            os.path.join(tmp, 'rgb_ego.mp4'))
            Ke0 = np.loadtxt(io.BytesIO(fetch('Egocentric_Camera_Parameters.zip', get('Egocentric_Camera_Parameters.zip', 'egocentric_intrinsic.txt'))))
            sx, sy = ego['scale_xy']
            arr['K_ego'] = np.array(scale_K(Ke0, sx, sy))
            arr['T_cam_from_world_ego'] = npy(fetch('Egocentric_Camera_Parameters.zip', get('Egocentric_Camera_Parameters.zip', 'egocentric_frame_extrinsic.npy'))).astype(np.float64)
            ego.update(K_source=Ke0.tolist(), K=arr['K_ego'].tolist(),
                       frames_aligned=bool(ego['video_frames'] == N == len(arr['T_cam_from_world_ego'])),
                       n_extrinsics=int(len(arr['T_cam_from_world_ego'])))  # TACO's toolkit skips ego when frames were lost
            if 'Egocentric_Depth_Videos.zip' in members:
                p = os.path.join(work, 'depth.avi')
                open(p, 'wb').write(fetch('Egocentric_Depth_Videos.zip', members['Egocentric_Depth_Videos.zip'][0]))
                h2, w2 = ego['hw']
                os.makedirs(os.path.join(tmp, 'depth_ego'))
                frames, valid, k = [], [], 0
                with av.open(p) as c:
                    for k, fr in enumerate(c.decode(video=0)):
                        if k % DEPTH_STRIDE:
                            continue
                        D = fr.to_ndarray()
                        H, W = D.shape
                        yi = np.minimum(((np.arange(h2) + .5) * H / h2).astype(np.int64), H - 1)
                        xi = np.minimum(((np.arange(w2) + .5) * W / w2).astype(np.int64), W - 1)
                        d = D[yi][:, xi].astype(np.float64)
                        q = quantize(encode(np.where(d > 0, d / DEPTH_SCALE, 0.)))
                        open(os.path.join(tmp, 'depth_ego', f'{k}.png'), 'wb').write(png16(q))
                        frames.append(k); valid.append(round(float((q > 0).mean()), 6))
                os.remove(p)
                ego.update(depth_frames=frames, depth_valid_fraction=valid, depth_source_hw=[H, W])
        for side in ('left', 'right'):
            hp = pkl(fetch('Hand_Poses.zip', get('Hand_Poses.zip', f'{side}_hand.pkl')))
            ks = sorted(hp)
            arr[f'mano_{side}_pose'] = np.stack([np.asarray(hp[k]['hand_pose']).reshape(-1) for k in ks]).astype(np.float32)
            arr[f'mano_{side}_trans'] = np.stack([np.asarray(hp[k]['hand_trans']).reshape(-1) for k in ks]).astype(np.float32)
            arr[f'mano_{side}_betas'] = np.asarray(pkl(fetch('Hand_Poses.zip', get('Hand_Poses.zip', f'{side}_hand_shape.pkl')))['hand_shape']).reshape(-1).astype(np.float32)
        np.savez_compressed(os.path.join(tmp, 'anno.npz'), **arr)
        meta = dict(seq=sid, triplet=trip, sequence=name, dataset='TACO', source='HF leolyliu/TACO (V1)', license='CC BY 4.0',
                    fps=30, n_frames=N, objects=dict(zip(roles, ids)), views=views, ego=ego,
                    depth=dict(format='wt3d_full_depth_logu16_v1', encoding=dict(d_min=0.01, d_max=1000., zero='invalid', quant_step=16),
                               units='camera_z_meters', source='TACO egocentric depth uint16 / 4000', stride=DEPTH_STRIDE,
                               resize='nearest at pixel centres') if ego and 'depth_frames' in ego else None,
                    masks=dict(labels={0: 'background', 1: 'hand', 2: 'hand', 3: 'tool', 4: 'target'}, stride=MASK_STRIDE,
                               note='automatic TACO segmentation; 3/4 verified against projected meshes, hand sides unverified'),
                    video=dict(codec='h264', crf=CRF, preset=PRESET, resize='area', max_side=1008, distortion='kept (see dist)'),
                    conventions=dict(T_world_from_obj='object->world, meters; mesh vertices in cm (x0.01)',
                                     R_T='allocentric world->camera: x_cam = R x_world + T (OpenCV camera)',
                                     T_cam_from_world_ego='egocentric world->camera per frame',
                                     frames='video frame i = pose row i for every camera (30 fps)'))
        with open(os.path.join(tmp, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=1)
        open(os.path.join(tmp, '.done'), 'w').close()
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
        size = sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(dst) for x in fs)
        return dict(seq=sid, frames=N, bytes=size, seconds=round(time.time() - t0, 1),
                    marker_removed=sum(v['marker_removed'] for v in views.values()))
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)


def safe(args):
    try:
        return export(args)
    except Exception as e:  # noqa: BLE001
        return dict(seq=args[0], error=f'{type(e).__name__}: {e}'[:400])


def setup_objects(index, out):
    d = os.path.join(out, '_objects')
    if os.path.exists(os.path.join(d, '.done')):
        return
    os.makedirs(d, exist_ok=True)
    for m in index['Object_Models.zip']:
        open(os.path.join(d, os.path.basename(m['name'])), 'wb').write(fetch('Object_Models.zip', m))
    open(os.path.join(d, '.done'), 'w').close()


def main():
    global MIN_FREE_GB
    ap = argparse.ArgumentParser()
    ap.add_argument('index'); ap.add_argument('out'); ap.add_argument('scratch')
    ap.add_argument('--workers', type=int, default=20); ap.add_argument('--limit', type=int)
    ap.add_argument('--seqs', nargs='*'); ap.add_argument('--min-free-gb', type=float, default=800)
    a = ap.parse_args()
    MIN_FREE_GB = a.min_free_gb
    index = pickle.load(open(a.index, 'rb'))
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.scratch, exist_ok=True)
    setup_objects(index, a.out)
    by = build_jobs(index)
    keys = sorted(k for k in by if 'Object_Poses.zip' in by[k])
    if a.seqs:
        keys = [k for k in keys if k in set(a.seqs) or k.split('/')[1] in set(a.seqs)]
    keys = keys[:a.limit]
    log = open(os.path.join(a.out, '_progress.jsonl'), 'a')
    done = fail = 0
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(safe, [(k, by[k], a.out, a.scratch) for k in keys], chunksize=1):
            log.write(json.dumps(r) + '\n'); log.flush()
            done += 1; fail += 'error' in r
            print(json.dumps(r), flush=True)
    print(json.dumps(dict(done=done, failed=fail)))


if __name__ == '__main__':
    main()
