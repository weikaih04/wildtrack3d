"""Small rank-zero artifacts for fixed-clip debugging, not benchmark scores."""
import json
from pathlib import Path

import torch
from vis4d.engine.callbacks import Callback


def summarize_predictions(output, batch):
    clips = []
    for frames, sample in zip(output['clips'], batch['clips']):
        targets, inputs = sample['targets'], sample['inputs']
        frames_summary = []
        for t, frame in enumerate(frames):
            entry = dict(source_frame_index=int(inputs['source_frame_indices'][t]),
                         timestamp_s=float(inputs['timestamps_s'][t]),
                         boxes2d=frame['boxes2d'].detach().float().cpu().tolist(),
                         object_score_logits=frame['object_score_logits'].detach().float().cpu().tolist(),
                         head_executed=bool(frame['head_executed']))
            if t > 0:
                valid = targets['box2d_valid'][t] & targets['visible'][t]
                a = frame['boxes2d'].detach().float()*inputs['images'].shape[-1]
                b = targets['boxes2d_xyxy_px'][t].float()
                inter = (torch.minimum(a[:, 2:], b[:, 2:])-torch.maximum(a[:, :2], b[:, :2])).clamp_min(0).prod(-1)
                union = (a[:, 2:]-a[:, :2]).clamp_min(0).prod(-1)+(b[:, 2:]-b[:, :2]).clamp_min(0).prod(-1)-inter
                entry['visible_iou'] = (inter[valid]/union[valid].clamp_min(1e-12)).cpu().tolist()
            if frame['head_executed']:
                boxes = frame['boxes3d'].detach().float()
                valid = targets['valid3d_components'][t, :, 0] & targets['has_measurement'][t]
                entry['boxes3d_cam'] = boxes.cpu().tolist()
                entry['measured_center_error_m'] = (boxes[valid, :3]-targets['boxes3d_cam'][t, valid, :3]).norm(dim=-1).cpu().tolist()
            frames_summary.append(entry)
        clips.append(dict(video_id=sample['meta']['video_id'], object_ids=inputs['object_ids'], frames=frames_summary))
    return clips


class VideoDiagnosticsCallback(Callback):
    def __init__(self, every=20):
        super().__init__()
        if every < 1:
            raise ValueError('diagnostic interval must be positive')
        self.every = every

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_rank != 0 or (trainer.global_step-1) % self.every:
            return
        metrics = {key: float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)
                   for key, value in outputs['metrics'].items()}
        record = dict(step=trainer.global_step, epoch=trainer.current_epoch, task=batch['task'],
                      metrics=metrics, learning_rates=[g['lr'] for g in trainer.optimizers[0].param_groups])
        root = Path(getattr(trainer, 'output_dir', trainer.default_root_dir))
        root.mkdir(parents=True, exist_ok=True)
        with (root/'training_metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(record, allow_nan=False)+'\n')
        if batch['task'] == 'video_3d':
            payload = dict(step=trainer.global_step, scope='training_batch_before_optimizer_update',
                           clips=summarize_predictions(outputs['predictions'], batch))
            # Bounded storage: retain first and latest, not every full prediction.
            if not (root/'first_predictions.json').exists():
                (root/'first_predictions.json').write_text(json.dumps(payload, allow_nan=False))
            (root/'last_predictions.json').write_text(json.dumps(payload, allow_nan=False))
