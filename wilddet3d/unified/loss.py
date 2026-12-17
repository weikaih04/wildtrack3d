"""Unified S1 loss = WildDet3D detector loss + SAM3 detector mask loss + V2 tracker loss."""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn


TRACKER_LOGGED = ('loss_delta_2d', 'loss_depth', 'loss_dim', 'loss_rot')


class UnifiedS1Loss(nn.Module):
    def __init__(self, detector_loss, tracker_loss, *, tracker_weight=1.0, mask_weight=200.0, dice_weight=10.0,
                 dense_depth_weight=1.0, dense_depth_min_coverage=0.5, dense_depth_max=100.0):
        super().__init__()
        self.dense_depth_weight = float(dense_depth_weight)
        self.dense_depth_min_coverage, self.dense_depth_max = float(dense_depth_min_coverage), float(dense_depth_max)
        self.detector_loss, self.tracker_loss = detector_loss, tracker_loss
        self.tracker_weight = float(tracker_weight)
        self.mask_weights = dict(loss_mask=float(mask_weight), loss_dice=float(dice_weight))
        self.last_tracker_metrics = {}

    def detector_mask_loss(self, out, batch):
        """SAM3 `Masks` (focal + dice, SAM3 weights 200 / 10) on matched o2o queries whose
        target has a GT mask; normalized by the global count of such targets (min 1)."""
        from sam3.train.loss.loss_fns import Masks
        pred = out.det_masks
        zero = out.det.pred_logits.sum() * 0
        valid = batch.gt_mask_valid
        indices = out.det.indices
        count = zero.new_zeros(())
        if pred is not None and valid is not None and indices is not None:
            valid = valid.to(pred.device)
            count = valid[indices[2]].sum().float() if indices[2] is not None else valid.sum().float()
        if dist.is_available() and dist.is_initialized():
            count = count.detach().clone()
            dist.all_reduce(count)
        if pred is None or valid is None or indices is None or not bool(valid.any()):
            return {k: zero + (pred.sum() * 0 if pred is not None else 0) for k in self.mask_weights}
        terms = Masks(weight_dict=self.mask_weights).get_loss(
            dict(pred_masks=pred), dict(masks=batch.gt_masks.to(pred.device).float(), is_valid_mask=valid),
            indices, count.clamp_min(1))
        return {k: self.mask_weights[k] * v for k, v in terms.items()}

    def dense_depth_loss(self, dense):
        """L1 between predicted and GT log depth (metres) on patches with GT coverage >=
        min_coverage and depth <= max, averaged over the global count of such patches."""
        pred, target, coverage = dense
        valid = (coverage >= self.dense_depth_min_coverage) & (target > 0) & (target <= self.dense_depth_max)
        err = (pred.float() - target.float().clamp_min(1e-3).log()).abs()
        total = torch.where(valid, err, torch.zeros_like(err)).sum()
        count = valid.sum().float()
        if dist.is_available() and dist.is_initialized():
            count = count.detach().clone()
            dist.all_reduce(count)
            count = count / dist.get_world_size()   # DDP averages gradients over ranks
        return self.dense_depth_weight * total / count.clamp_min(1) + pred.sum() * 0

    def forward(self, out, batch):
        losses = dict(self.detector_loss(out.det, batch))
        for name, value in self.detector_mask_loss(out, batch).items():
            losses[f'det_{name}'] = value
        # Called on every rank (possibly with zero clips): the video loss all-reduces its counts.
        total, metrics = self.tracker_loss(out.tracker, out.tracker_batch)
        losses['loss_tracker'] = self.tracker_weight * total
        if getattr(out, 'dense_depth', None) is not None:
            losses['loss_dense_depth'] = self.dense_depth_loss(out.dense_depth)
        self.last_tracker_metrics = {f'tracker/{k}': v for k, v in metrics.items()}
        for name in TRACKER_LOGGED:      # logged only (exclude_attributes in the config), not part of the total
            if name in metrics:
                losses[f'metric_trk_{name}'] = metrics[name].detach()
        return losses
