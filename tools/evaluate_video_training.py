"""Fixed-clip evaluation of a complete Lightning WildTrack checkpoint.

Metrics are object-frame weighted errors against pseudo labels. The initial
prompt frame is excluded only from 2D IoU; measured visible 3D includes it.
"""
import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import torch

ABLATIONS = ('correct_depth', 'missing_depth', 'shuffled_depth')
METRICS = ('visible_iou_2d', 'measured_visible_center_error_m', 'measured_visible_depth_error_m')


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def current_source_digest():
    from configs.training.video_3d import source_digest
    return source_digest()


def checkpoint_configs(checkpoint):
    saved = checkpoint.get('wildtrack_training', {})
    # v2 adds explicit loader progress for exact resume. Inference needs no
    # loader cursor, so complete v1 model/config archives remain evaluable.
    if saved.get('version') not in (1, 2) or not isinstance(saved.get('runtime'), dict):
        raise ValueError('evaluation requires complete WildTrack checkpoint metadata/runtime')
    metadata = saved.get('metadata', {})
    try:
        model = json.loads(metadata['model_config_json'])
        loader = json.loads(metadata['data_config_json'])['train_dataloader']
        if not isinstance(model['class_path'], str) or loader['class_path'] != 'wilddet3d.training.data.build_task_loaders':
            raise ValueError('unsupported model/data configuration')
        data = loader['init_args']
        # WT3D-Video training (wt3d_splits + wt3d_root) or the legacy SA-V manifest reader.
        if data.get('wt3d_splits'):
            if not all(isinstance(p, str) for p in data['wt3d_splits']) or not isinstance(data.get('wt3d_root'), str):
                raise ValueError('invalid dataset wt3d_splits/wt3d_root')
        else:
            for key in ('manifest', 'rgb_root', 'cache_root'):
                if not isinstance(data[key], str):
                    raise ValueError(f'invalid dataset {key}')
        for key in ('seed', 'clip_length', 'sampling_fps'):
            if key in metadata and data.get(key) != metadata[key]:
                raise ValueError(f'{key} differs between dataset config and checkpoint metadata')
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('missing or malformed serialized model/data configuration') from exc
    return saved, model, data


def load_model(checkpoint_path, device='cpu'):
    from ml_collections import ConfigDict
    from vis4d.config import instantiate_classes

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    saved, configuration, data = checkpoint_configs(checkpoint)
    model = instantiate_classes(ConfigDict(configuration))
    runtime = saved['runtime']
    for key in ('initialization', 'phase'):
        if key not in runtime or getattr(model, key, None) != runtime[key]:
            raise ValueError(f'checkpoint runtime {key} differs from instantiated model')
    coder = getattr(getattr(model, 'video_model', None), 'box_coder', None)
    if not runtime.get('model_coder') or runtime.get('loss_coder') != runtime['model_coder']:
        raise ValueError('checkpoint requires consistent model/loss coder metadata')
    if {key: getattr(coder, key, None) for key in runtime['model_coder']} != runtime['model_coder']:
        raise ValueError('instantiated model coder differs from checkpoint')
    state = {key[6:]: value for key, value in checkpoint.get('state_dict', {}).items() if key.startswith('model.')}
    if not state:
        raise ValueError('Lightning checkpoint contains no model.* state')
    model.load_state_dict(state, strict=True)
    current = current_source_digest()
    notices = []
    if current != saved['metadata'].get('source_sha256'):
        notices.append('Evaluation source digest differs from training checkpoint; runtime initialization still matched.')
        warnings.warn(notices[-1], UserWarning)
    provenance = dict(checkpoint=str(Path(checkpoint_path).resolve()), checkpoint_sha256=file_digest(checkpoint_path),
                      global_step=checkpoint.get('global_step'), checkpoint_source_sha256=saved['metadata'].get('source_sha256'),
                      evaluation_source_sha256=current, runtime=runtime, warnings=notices)
    return model.to(device).eval(), data, saved['metadata'], provenance


def depth_ablation(sample, mode, seed=0):
    if mode not in ABLATIONS:
        raise ValueError('unknown depth ablation')
    inputs = dict(sample['inputs'])
    depth, coverage = inputs['depth_patches'].clone(), inputs['depth_coverage'].clone()
    if mode == 'missing_depth':
        depth.fill_(-1)
        coverage.zero_()
    elif mode == 'shuffled_depth':
        generator = torch.Generator().manual_seed(seed)
        for t in range(len(depth)):
            flat = depth[t].flatten()
            valid = torch.nonzero(coverage[t].flatten() > 0).flatten()
            order = torch.randperm(len(valid), generator=generator).to(valid.device)
            flat[valid] = flat[valid[order]].clone()
    inputs.update(depth_patches=depth, depth_coverage=coverage)
    return dict(sample, inputs=inputs)


def _numpy(value):
    return value.detach().float().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def format_predictions(sample, frames):
    inputs = sample['inputs']
    if len(frames) != len(inputs['images']):
        raise ValueError('prediction frame count differs from clip')
    records, objects = [], len(inputs['object_ids'])
    for t, frame in enumerate(frames):
        boxes = _numpy(frame['boxes2d'])
        if boxes.shape != (objects, 4) or not np.isfinite(boxes).all() or np.any(boxes[:, 2:] < boxes[:, :2]):
            raise ValueError('malformed predicted 2D boxes')
        row = dict(source_frame_index=int(inputs['source_frame_indices'][t]), timestamp_s=float(inputs['timestamps_s'][t]),
                   boxes2d=boxes.tolist(), head_executed=bool(frame['head_executed']))
        if row['head_executed']:
            boxes3d = _numpy(frame['boxes3d'])  # Renderer requires boxes3d, not diagnostics' boxes3d_cam.
            if boxes3d.shape != (objects, 10) or not np.isfinite(boxes3d).all() or np.any(boxes3d[:, 2:6] <= 0):
                raise ValueError('malformed predicted metric 3D boxes')
            row['boxes3d'] = boxes3d.tolist()
        records.append(row)
    return dict(video_id=sample['meta']['video_id'], object_ids=list(inputs['object_ids']), frames=records)


def metric_totals(sample, predictions):
    inputs, target = sample['inputs'], {key: _numpy(value) for key, value in sample['targets'].items()}
    if predictions['object_ids'] != list(inputs['object_ids']) or len(predictions['frames']) != len(inputs['images']):
        raise ValueError('metric prediction identities/frame count differ')
    sums, counts = dict.fromkeys(METRICS, 0.), dict.fromkeys(METRICS, 0)
    known_visible = target['visibility_known'].astype(bool) & target['visible'].astype(bool)
    for t, frame in enumerate(predictions['frames']):
        if frame['source_frame_index'] != int(inputs['source_frame_indices'][t]) or frame['timestamp_s'] != float(inputs['timestamps_s'][t]):
            raise ValueError('metric source frame/PTS mismatch')
        if t > 0:
            h, w = inputs['images'].shape[-2:]
            a, b = np.asarray(frame['boxes2d'])*[w, h, w, h], target['boxes2d_xyxy_px'][t]
            intersection = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:])-np.maximum(a[:, :2], b[:, :2])).prod(-1)
            union = np.maximum(a[:, 2:]-a[:, :2], 0).prod(-1)+np.maximum(b[:, 2:]-b[:, :2], 0).prod(-1)-intersection
            keep = known_visible[t] & target['box2d_valid'][t].astype(bool)
            sums[METRICS[0]] += float((intersection/np.maximum(union, 1e-12))[keep].sum())
            counts[METRICS[0]] += int(keep.sum())
        eligible = known_visible[t] & target['has_measurement'][t].astype(bool)
        valid = target['valid3d_components'][t].astype(bool)
        if not frame['head_executed']:
            if np.any(eligible[:, None] & valid[:, :2]):
                raise ValueError('3D head missing for eligible measured visible targets')
            continue
        predicted, truth = np.asarray(frame['boxes3d']), target['boxes3d_cam'][t]
        for metric, component, error in ((METRICS[1], 0, np.linalg.norm(predicted[:, :3]-truth[:, :3], axis=-1)),
                                         (METRICS[2], 1, np.abs(predicted[:, 2]-truth[:, 2]))):
            keep = eligible & valid[:, component]
            sums[metric] += float(error[keep].sum())
            counts[metric] += int(keep.sum())
    return {key: dict(sum=sums[key], count=counts[key], mean=sums[key]/counts[key] if counts[key] else None) for key in METRICS}


def evaluate_clips(model, dataset, output, *, limit=2, device='cpu', precision='bf16', render=False, seed=0):
    model.eval()
    output = Path(output)
    aggregates = {mode: {key: dict(sum=0., count=0) for key in METRICS} for mode in ABLATIONS}
    for index in range(min(limit, len(dataset))):
        sample = dataset[index]
        for mode in ABLATIONS:
            variant = depth_ablation(sample, mode, seed+index)
            connected = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in variant['inputs'].items()}
            with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
                frames = model(task='video_3d', inputs=[connected])['clips'][0]
            predictions = format_predictions(sample, frames)
            metrics = metric_totals(sample, predictions)
            folder = output/mode/f'clip_{index:04d}'
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'predictions.json').write_text(json.dumps(dict(predictions, metrics=metrics, ablation=mode), allow_nan=False, indent=2)+'\n')
            if render:
                from tools.visualize_video_training import render_clip
                render_clip(variant, folder, predictions=predictions, write_video=True)
            for key, values in metrics.items():
                for field in ('sum', 'count'):
                    aggregates[mode][key][field] += values[field]
    for metrics in aggregates.values():
        for values in metrics.values():
            values['mean'] = values['sum']/values['count'] if values['count'] else None
    return aggregates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--manifest'); parser.add_argument('--limit', type=int, default=2)
    parser.add_argument('--device', default='cuda'); parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--render', action='store_true'); parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    model, data, metadata, provenance = load_model(args.checkpoint, args.device)
    if data.get('wt3d_splits') and not args.manifest:
        parser.error('WT3D-trained checkpoint: pass --manifest, or evaluate with scripts/eval/eval_split.py / the track3d benchmark')
    from wilddet3d.data.legacy.sav_video import SavVideoDataset
    data = {key: data[key] for key in ('manifest', 'rgb_root', 'cache_root', 'clip_length', 'max_objects', 'seed', 'sampling_fps') if key in data}
    if args.manifest:
        data['manifest'] = args.manifest
    dataset = SavVideoDataset(**data, random_start=False, depth_dropout=False, photometric=False)
    if dataset.manifest_sha256 != metadata.get('manifest_sha256'):
        provenance['warnings'].append('Evaluation manifest differs from the training manifest.')
        warnings.warn(provenance['warnings'][-1], UserWarning)
    metrics = evaluate_clips(model, dataset, args.output, limit=args.limit, device=args.device,
                             precision=args.precision, render=args.render, seed=args.seed)
    summary = dict(provenance=provenance, dataset=data, manifest_sha256=dataset.manifest_sha256,
                   clips=min(args.limit, len(dataset)), precision=args.precision, metrics=metrics,
                   aggregation='sum/count over eligible object-frames across clips; no mean of clip means',
                   label_scope='measured visible pseudo labels; not independent 3D ground truth',
                   frame_policy='2D excludes initial prompt frame; 3D includes it; predicted presence never filters metrics',
                   shuffle_policy='independent deterministic permutation of positive-coverage depth cells per frame; coverage, missing cells and padding unchanged',
                   eval_policy='fresh state per clip/ablation; model.eval; no augmentation, depth dropout or random slot assignment')
    Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output)/'evaluation.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')
    print(json.dumps(metrics, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
