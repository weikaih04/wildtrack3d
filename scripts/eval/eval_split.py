"""Rotation-aware evaluation on a WT3D-Video split (fixed first clip per video, no augmentation).

Usage: eval_split.py CKPT SPLIT LIMIT OUT_JSON
  SPLIT: WT3D split directory, absolute or relative to $WT3D_ROOT/wt3d_v1 (default root data/wt3d),
         e.g. sav/heldout, ca1m/val, waymo/val. Clips come from WT3DClipDataset, the training reader.

For every visible measured object-frame with valid 3D rotation:
  rot_raw      geodesic(pred, GT label)
  rot_geo      min over the 4 height-axis equivalences (true geometric error)
  per clip/object: chosen k = argmin_k sum_t geodesic(pred_t, GT_t·Ry(k·90°))
  switched     frames whose own best k differs from the clip choice (inconsistent representative)
  jumps        adjacent predicted steps > 45°
Also center/depth error (m) and size relative error (dims matched to the per-frame best k).
"""
import json, sys
from pathlib import Path
import numpy as np, torch

import os
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO/'third_party/sam3')]
WT3D_ROOT = Path(os.environ.get('WT3D_ROOT') or os.path.join(os.environ.get('WT3D_WORKSPACE') or str(Path(__file__).resolve().parents[2]), 'data/wt3d'))
from tools.evaluate_video_training import load_model, format_predictions
from wilddet3d.data.rotation_continuity import EQUIVALENCES, quat_to_matrix, geodesic_deg
from wilddet3d.data.wt3d_clip import WT3DClipDataset
import wilddet3d.training.native_mask_build as _nmb
_build = _nmb.build_native_mask_router
def _build_compat(*a, **k):
    # Checkpoints trained before the compile_backbone switch lack this (False) field.
    router = _build(*a, **k)
    if router.initialization.get('compile_backbone') is False:
        router.initialization.pop('compile_backbone')
    return router
_nmb.build_native_mask_router = _build_compat

def split_dir(split):
    return Path(split) if Path(split).is_absolute() else WT3D_ROOT/'wt3d_v1'/split


def eval_dataset(split):
    """Fixed first clip per video (8 frames at 2 fps), no augmentation; EVAL_REQUIRE_3D=0 keeps 2D-only clips."""
    return WT3DClipDataset([split_dir(split)], WT3D_ROOT, clip_length=8, sampling_fps=2, random_start=False,
                           depth_dropout=False, photometric=False,
                           require_3d=os.environ.get('EVAL_REQUIRE_3D', '1') == '1', skip_invalid=True)


def evaluate(ckpt, split, limit, device='cuda'):
    model, data, _, prov = load_model(ckpt, device)
    ds = eval_dataset(split)
    acc = {k: [] for k in ('center', 'depth', 'size_rel', 'rot_raw', 'rot_geo')}
    clips = objs = choice_nonzero = switched = considered = jumps = steps = 0
    import random
    from torch.utils.data import DataLoader, Subset
    order = list(range(len(ds))); random.Random(0).shuffle(order)
    loader = DataLoader(Subset(ds, order[:limit]), batch_size=None, num_workers=12, collate_fn=lambda x: x)
    failures = 0
    for s in loader:
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in s['inputs'].items()}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            frames = model(task='video_3d', inputs=[inputs])['clips'][0]
        pred = format_predictions(s, frames); tg = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in s['targets'].items()}
        keep = tg['visibility_known'] & tg['visible'] & tg['has_measurement']
        comp = tg['valid3d_components']; rv = tg['rotation_valid']
        clips += 1
        for j in range(len(s['inputs']['object_ids'])):
            ts = [t for t in range(len(frames)) if pred['frames'][t]['head_executed'] and keep[t, j] and comp[t, j].all() and rv[t, j]]
            if not ts: continue
            objs += 1
            P = [np.asarray(pred['frames'][t]['boxes3d'][j]) for t in ts]; G = [tg['boxes3d_cam'][t, j].astype(np.float64) for t in ts]
            Rp = [quat_to_matrix(p[6:]) for p in P]; Rg = [quat_to_matrix(g[6:]) for g in G]
            per = np.array([[geodesic_deg(rp, rg @ E) for E in EQUIVALENCES] for rp, rg in zip(Rp, Rg)])   # [T,4]
            k_clip = int(per.sum(0).argmin()); choice_nonzero += k_clip != 0
            switched += int((per.argmin(1) != k_clip).sum()); considered += len(ts)
            for t, p, g, row in zip(ts, P, G, per):
                acc['center'].append(np.linalg.norm(p[:3]-g[:3])); acc['depth'].append(abs(p[2]-g[2]))
                kb = int(row.argmin()); gd = g[3:6][[1, 0, 2]] if kb % 2 else g[3:6]
                acc['size_rel'].append(np.mean(np.abs(p[3:6]-gd)/gd))
                acc['rot_raw'].append(row[0]); acc['rot_geo'].append(row.min())
            for a, b in zip(Rp, Rp[1:]):
                steps += 1; jumps += geodesic_deg(a, b) > 45
    out = {k: dict(mean=float(np.mean(v)), median=float(np.median(v))) for k, v in acc.items()}
    out.update(clips=clips, objects=objs, object_frames=considered,
               clip_choice_not_loader_label=choice_nonzero, frames_switching_representative=switched,
               switch_fraction=switched/max(considered, 1), predicted_steps=steps, predicted_jumps_gt45=jumps,
               global_step=prov['global_step'], checkpoint=str(ckpt), split=str(split_dir(split)),
               load_failures=failures, skipped=len(ds.skipped))
    return out

if __name__ == '__main__':
    ck, split, limit, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    result = evaluate(ck, split, limit)
    print(json.dumps(result, indent=1), flush=True)
    Path(out).write_text(json.dumps(result, indent=1))
