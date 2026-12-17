"""Check SAIL-VOS 3D box tracks (sailvos_boxes.py) against the per-frame minimum-area-rectangle baseline.

For every object (every --stride-th frame): fraction of consecutive steps whose box rotation jumps by more than 45 deg
(what the clip_start rotation policy marks invalid), registration rate, and for people the angle between the box's
facing line and the direction of straight walking (pelvis moving 2-12 cm / frame, direction stable within 15 deg over
+-6 frames).

usage: python check_box_tracks.py --root <SAILVOS3D_OUT> [--kinds Ped Vehicle Prop] [--max-props 3000] --procs 64
"""
import argparse, json, os, sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sailvos_boxes as sb  # noqa: E402


def rot_step_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def job(a):
    root, split, vid, obj, stride = a
    mdir = os.path.join(root, 'mesh', split, vid, obj)
    fids = sorted(int(f[:6]) for f in os.listdir(mdir)); fids = [f for f in fids if f % stride == 0]
    cams = {}
    for f in fids:
        p = os.path.join(root, 'sailvos3d', vid, 'camera', f'{f:06d}.yaml')
        if os.path.exists(p):
            cams[f] = np.array(yaml.safe_load(open(p))['Rt'])
    fids = [f for f in fids if f in cams]
    if len(fids) < 2:
        return None
    person = '_Ped_' in obj
    try:
        frames = sb.load_object_frames(mdir, fids, cams.get, person=person)
        tr, info = (sb.person_track if person else sb.rigid_track)(frames)
    except Exception as e:
        return dict(obj=obj, vid=vid, error=repr(e))
    base = [sb.box_at_yaw(f['V'], sb.min_area_yaw(f['V']))[1] if f is not None else None for f in frames]
    out = dict(vid=vid, obj=obj, kind=obj.split('_')[1], n=len(fids), info=info, steps=0, jump=0, jump_base=0)
    for i in range(len(fids) - 1):
        if fids[i + 1] - fids[i] != stride or tr[i] is None or tr[i + 1] is None:
            continue
        out['steps'] += 1
        out['jump'] += rot_step_deg(tr[i]['R'], tr[i + 1]['R']) > 45
        out['jump_base'] += rot_step_deg(base[i], base[i + 1]) > 45
    if person:
        pel = {i: np.median(sb._band(f['S'], 0.45, 0.55)[:, :2], 0) for i, f in enumerate(frames)
               if f is not None and np.ptp(f['S'][:, 2]) > 1.3}
        k = 6 // stride or 1; ang = []
        for i in pel:
            if i - k in pel and i + k in pel and tr[i]['registered']:
                d1, d2 = pel[i] - pel[i - k], pel[i + k] - pel[i]
                n1, n2 = np.linalg.norm(d1) / (k * stride), np.linalg.norm(d2) / (k * stride)
                if 0.02 < n1 < 0.12 and 0.02 < n2 < 0.12 and d1 @ d2 / (n1 * n2 * (k * stride) ** 2) > np.cos(np.radians(15)):
                    u = d1 + d2; u /= np.linalg.norm(u); fx = tr[i]['R'][:2, 0]
                    ang.append(float(np.degrees(np.arccos(np.clip(u @ fx / np.linalg.norm(fx), -1, 1)))))
        out['walk_angle'] = ang
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--kinds', nargs='+', default=['Ped', 'Vehicle', 'Prop'])
    ap.add_argument('--max-props', type=int, default=3000); ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--procs', type=int, default=64); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    jobs, props = [], []
    for split in ('train', 'val'):
        for vid in sorted(os.listdir(os.path.join(a.root, 'mesh', split))):
            for obj in sorted(os.listdir(os.path.join(a.root, 'mesh', split, vid))):
                kind = obj.split('_')[1]
                if kind in a.kinds:
                    (props if kind == 'Prop' else jobs).append((a.root, split, vid, obj, a.stride))
    rng = np.random.default_rng(0)
    jobs += [props[i] for i in sorted(rng.permutation(len(props))[:a.max_props])]
    from multiprocessing import Pool
    with Pool(a.procs) as pool:
        res = [r for r in pool.imap_unordered(job, jobs, chunksize=1) if r]
    summary = {'errors': sum('error' in r for r in res)}
    res = [r for r in res if 'error' not in r]
    for kind in a.kinds:
        R = [r for r in res if r['kind'] == kind]
        if not R:
            continue
        st = sum(r['steps'] for r in R)
        s = dict(objects=len(R), steps=st, jump45=sum(r['jump'] for r in R) / max(st, 1),
                 jump45_minrect_baseline=sum(r['jump_base'] for r in R) / max(st, 1),
                 registered_frames=float(np.mean([r['info'].get('registered', 0) for r in R])))
        if kind != 'Ped':
            s['residual_cm_median'] = float(np.median([r['info']['residual_cm'] for r in R if r['info'].get('residual_cm') is not None]))
        else:
            W = [r for r in R if len(r['walk_angle']) >= 3]
            ax = [min(x, 180 - x) for r in W for x in r['walk_angle']]
            sg = [np.mean(np.array(r['walk_angle']) < 90) for r in W]
            s.update(walkers=len(W), facing_line_vs_walk_deg_p50_p75_p90=np.percentile(ax, [50, 75, 90]).round(1).tolist(),
                     front_correct_walkers=float(np.mean([x > 0.5 for x in sg])),
                     front_correct_walkers_confident=float(np.mean([x > 0.5 for x, r in zip(sg, W) if r['info']['facing'] == 'vote'])),
                     facing_unknown=float(np.mean([r['info']['facing'] == 'unknown' for r in R])),
                     standing_frames=float(np.mean([r['info']['standing'] for r in R])))
        summary[kind] = s
    print(json.dumps(summary, indent=1))
    if a.out:
        json.dump(dict(summary=summary, objects=res), open(a.out, 'w'), default=float)


if __name__ == '__main__':
    main()
