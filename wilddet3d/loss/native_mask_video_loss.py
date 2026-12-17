"""Shared WildDet video loss with optional native sparse mask retention."""
import math
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from wilddet3d.tracking.native_mask_tracker import upsample_multimasks

from .video_3d_loss import Video3DLoss


class NativeMaskVideoLoss(Video3DLoss):
    def __init__(self, *, mask_weight=0., rotation_policy='clip_start', **kwargs):
        super().__init__(rotation_policy=rotation_policy, **kwargs)
        if not math.isfinite(mask_weight) or not 0 <= mask_weight:
            raise ValueError('mask_weight must be nonnegative')
        self.mask_weight = float(mask_weight)
        from training.loss_fns import MultiStepMultiMasksAndIous
        self.native_mask_loss = MultiStepMultiMasksAndIous(
            weight_dict={'loss_mask': 20., 'loss_dice': 1., 'loss_iou': 1., 'loss_class': 0.},
            supervise_all_iou=True, iou_use_l1_loss=True, pred_obj_scores=True)

    def export_loss_spec(self):
        return {**super().export_loss_spec(), 'mask_weight': self.mask_weight,
                'mask_criterion': 'native_focal20_dice1_iou1_no_duplicate_presence'}

    def _recomputed_core_loss(self, lows, ious, scores, target, size, objects):
        selected = {'multistep_pred_multimasks_high_res': [upsample_multimasks(low, size) for low in lows],
                    'multistep_pred_ious': ious, 'multistep_object_score_logits': scores}
        return self.native_mask_loss._forward(selected, target, objects)['core_loss']

    def forward(self, output, batch):
        total, metrics = super().forward(output, batch)
        if not self.mask_weight:
            return total, metrics
        # One fixed collective for all clips/ranks, including all-missing ranks.
        # Full equal-length/fully-labeled clips recover native normalization.
        counts = total.new_zeros(2, dtype=torch.float32)
        for sample in batch['clips']:
            valid = sample['targets'].get('mask_valid')
            if valid is None:
                raise ValueError('mask retention requires explicit mask_valid targets')
            counts[0] += valid.sum()/len(valid)
            counts[1] += 1
        if dist.is_initialized():
            dist.all_reduce(counts)
        objects = (counts[0]/counts[1].clamp_min(1)).clamp_min(1).item()
        mask_total = output['zero_anchor']*0
        for frames, sample in zip(output['clips'], batch['clips']):
            for t, frame in enumerate(frames):
                keep = sample['targets']['mask_valid'][t]
                if not keep.any():
                    continue
                native = frame['native_output']
                target = sample['targets']['masks'][t, keep]
                if 'multistep_pred_multimasks_high_res' not in native:
                    # UNIFIED_MASK_LOSS_RECOMPUTE: the tracker dropped the full-resolution logits (exactly the bilinear
                    # upsampling of the kept low-res ones); upsample + loss run inside a checkpoint so only the low-res
                    # logits stay alive until backward. Same ops, same values.
                    mask_total = mask_total + checkpoint(self._recomputed_core_loss,
                        [value[keep] for value in native['multistep_pred_multimasks']],
                        [value[keep] for value in native['multistep_pred_ious']],
                        [value[keep] for value in native['multistep_object_score_logits']],
                        target, native['multistep_high_res_size'], objects, use_reentrant=False)
                    continue
                selected = {name: [value[keep] for value in native[name]] for name in
                    ('multistep_pred_multimasks_high_res', 'multistep_pred_ious', 'multistep_object_score_logits')}
                # Reuse native kernels without calling its variable-frame collectives.
                terms = self.native_mask_loss._forward(selected, target, objects)
                mask_total = mask_total + terms['core_loss']
        # A rank may hold zero clips (it still joins the collective above).
        mask_total = mask_total/max(len(batch['clips']), 1)
        total = total + self.mask_weight*mask_total
        metrics.update({'native_mask/core_loss': mask_total.detach().item(), 'loss': total.detach().item()})
        return total, metrics
