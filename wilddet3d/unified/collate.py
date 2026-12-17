"""WildDet3D collation plus per-image tracker prompt-frame objects (unified S1).

The detector batch is built by the unchanged WildDet3DCollator. In addition, every
kept image gets `tracker_objects`: up to `max_objects` GT objects that have a 3D
box, one prompt type per image (the tracker takes one prompt kind per call):
box (noised like the detector's geometry prompts) or, when GT masks exist, 1-3
positive points sampled from each mask. Targets use the video clip schema (T=1) so
the V2 NativeMaskVideoLoss supervises the tracker branch unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from wilddet3d.connector import WildDet3DCollator, noise_box, sample_points_from_mask


MASK_TARGET_SIZE = 288   # SAM3.1 segmentation head output (1008 / 14 * 4)


def _np(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


class UnifiedCollator:
    def __init__(self, detector_collator: WildDet3DCollator, *, max_objects=16, p_points=0.25, p_masks=0.25,
                 points_range=(1, 3), box_noise_tiers=((0.5, 0.0), (0.4, 0.1), (0.1, 0.2)), seed=0, tracker=True):
        self.detector = detector_collator
        self.tracker = bool(tracker)   # False: no tracker prompt-frame objects (detector-only training)
        self.max_objects, self.p_points, self.points_range = int(max_objects), float(p_points), points_range
        self.p_masks = float(p_masks)
        self.box_noise_tiers = box_noise_tiers
        self.rng = np.random.default_rng(seed)

    def _noise_std(self):
        u, acc = self.rng.random(), 0.
        for prob, std in self.box_noise_tiers:
            acc += prob
            if u < acc:
                return std
        return self.box_noise_tiers[-1][1]

    def objects(self, sample, image_hw):
        H, W = image_hw
        boxes2d, boxes3d = sample.get('boxes2d'), sample.get('boxes3d')
        if boxes2d is None or boxes3d is None or not len(boxes2d):
            return None
        b2, b3 = _np(boxes2d).astype(np.float32), _np(boxes3d).astype(np.float32)[:, :10]
        if len(b2) != len(b3):
            raise ValueError('boxes2d and boxes3d must correspond one-to-one')
        ok = (np.isfinite(b2).all(1) & (b2[:, 2] > b2[:, 0] + 1) & (b2[:, 3] > b2[:, 1] + 1)
              & np.isfinite(b3).all(1) & (b3[:, 2] > 0) & (b3[:, 3:6] > 0).all(1))
        index = np.flatnonzero(ok)
        if not len(index):
            return None
        if len(index) > self.max_objects:
            index = np.sort(self.rng.choice(index, self.max_objects, replace=False))
        b2 = np.clip(b2[index], 0, [W, H, W, H]).astype(np.float32)
        b3 = b3[index]
        masks = sample.get('masks2d')
        masks = None if masks is None else _np(masks)[index].astype(bool)
        if masks is not None and (masks.shape[1:] != (H, W) or not masks.any((1, 2)).all()):
            masks = None
        n = len(index)
        prompt_points = prompt_masks = mask_boxes = None
        # Pose samples (wilddet3d/unified/pose_train.py) are always mask-prompted, like the benchmark protocol.
        sym = sample.get('sym_rotations')
        u = self.p_points if sym is not None else self.rng.random()
        if masks is not None and self.p_points <= u < self.p_points + self.p_masks:
            # Mask prompt (SAM3.1 detector -> tracker hand-off). The tracker outputs the prompt
            # mask itself, so these objects carry no mask target; the anchor is the mask's box.
            prompt_masks = torch.from_numpy(masks)[:, None]
            ys, xs = masks.any(2), masks.any(1)
            mask_boxes = np.stack([xs.argmax(1), ys.argmax(1), W - xs[:, ::-1].argmax(1),
                                   H - ys[:, ::-1].argmax(1)], 1).astype(np.float32)
        elif masks is not None and u < self.p_points:
            k = int(self.rng.integers(self.points_range[0], self.points_range[1] + 1))
            pts = np.stack([sample_points_from_mask(m.astype(np.uint8), k, 'random_mask') for m in masks])
            prompt_points = dict(point_coords=torch.from_numpy(pts[..., :2].astype(np.float32)),
                                 point_labels=torch.from_numpy(pts[..., 2].astype(np.int64)))
        prompt_boxes = np.stack([noise_box(b, (H, W), self._noise_std()) for b in b2]).astype(np.float32)
        # >= 1 px wide and inside the image: a box at the right/bottom edge would otherwise
        # get x2 = W + 1 (> 1 normalised), which the tracker rejects.
        prompt_boxes[:, :2] = np.clip(prompt_boxes[:, :2], 0, [W - 1, H - 1])
        prompt_boxes[:, 2:] = np.minimum(np.maximum(prompt_boxes[:, 2:], prompt_boxes[:, :2] + 1), [W, H])
        scale = np.array([W, H, W, H], np.float32)
        true = lambda shape: torch.ones(shape, dtype=torch.bool)
        targets = dict(
            boxes2d_xyxy_px=torch.from_numpy(b2)[None], box2d_valid=true((1, n)), visibility_known=true((1, n)),
            visible=true((1, n)), boxes3d_cam=torch.from_numpy(b3)[None], valid3d_components=true((1, n, 4)),
            has_measurement=true((1, n)), rotation_valid=true((1, n)), segment_id=torch.zeros(1, n, dtype=torch.long),
            masks=(torch.from_numpy(masks)[None] if masks is not None else torch.zeros(1, n, H, W, dtype=torch.bool)),
            mask_valid=torch.full((1, n), masks is not None and prompt_masks is None, dtype=torch.bool))
        if sym is not None:
            # Rotation loss = min over the object's symmetry rotations (Video3DLoss, clip_start).
            targets['sym_rotations'] = torch.as_tensor(_np(sym)[index], dtype=torch.float32)[None]
            targets['rotation_valid'] = torch.as_tensor(_np(sample['rotation_supervised'])[index], dtype=torch.bool)[None]
        return dict(boxes_norm=torch.from_numpy(b2 / scale), prompt_boxes_norm=torch.from_numpy(prompt_boxes / scale),
                    prompt_points=prompt_points, prompt_masks=prompt_masks,
                    mask_boxes_norm=None if mask_boxes is None else torch.from_numpy(mask_boxes / scale),
                    targets=targets)

    def __call__(self, batch):
        kept = [b for b in batch if b.get('boxes2d') is not None and len(b['boxes2d']) > 0] \
            if self.detector.filter_empty_boxes else list(batch)
        out = self.detector(batch)
        if len(kept) and out.images.shape[0] != len(kept):
            raise ValueError('detector collator kept a different image set')
        H, W = out.images.shape[-2:]
        out.tracker_objects = [self.objects(sample, (H, W)) for sample in kept] if len(kept) and self.tracker else []
        out.gt_masks, out.gt_mask_valid = self.detector_masks(out, kept, (H, W))
        return out

    @staticmethod
    def detector_masks(out, kept, image_hw, size=MASK_TARGET_SIZE):
        """Detector mask targets packed in SAM3 target order (prompt by prompt), area-downsampled."""
        sources = getattr(out, 'gt_sources', None)
        if not sources:
            return None, None
        masks, valid = [], []
        cache = {}
        for img, indices in sources:
            for j in indices:
                m = kept[img].get('masks2d')
                if m is None or j >= len(m):
                    masks.append(None)
                    valid.append(False)
                    continue
                key = (img, j)
                if key not in cache:
                    t = torch.as_tensor(_np(m[j])).float()
                    if t.shape != tuple(image_hw):
                        raise ValueError('detector mask targets must be in padded input pixels')
                    small = torch.nn.functional.interpolate(t[None, None], size=(size, size), mode='area')[0, 0]
                    cache[key] = (small >= 0.5).to(torch.uint8)
                masks.append(cache[key])
                valid.append(bool(cache[key].any()))
        if not any(valid):
            return None, None
        zero = torch.zeros(size, size, dtype=torch.uint8)
        return torch.stack([zero if m is None else m for m in masks]), torch.tensor(valid)


_TRAIN_COLLATOR = None


def unified_train_collate_fn(batch, **kwargs):
    """Stage-3 WildDet3D prompt modes (text / box / mask-sampled points) + tracker objects."""
    global _TRAIN_COLLATOR
    if _TRAIN_COLLATOR is None:
        import os
        detector = WildDet3DCollator(
            max_prompts_per_image=10, use_text_prompts=True, use_geometry_prompts=True,
            text_only_prob=0.5, use_label_prob=1 / 3,
            box_noise_tiers=[(0.5, 0.0), (0.4, 0.1), (0.1, 0.2)],
            include_negatives=True, max_negatives_per_image=5,
            use_point_prompts=True, point_mode_prob=0.3, num_positive_points=(1, 3),
            point_sample_mode="random_box")
        # Distinct tracker-prompt streams per dataloader worker / rank.
        info = __import__('torch').utils.data.get_worker_info()
        seed = int(os.environ.get('RANK', '0')) * 1000 + (info.id if info is not None else 0)
        _TRAIN_COLLATOR = UnifiedCollator(detector, seed=seed, tracker=os.environ.get('UNIFIED_TRACKER', '1') != '0')
    return _TRAIN_COLLATOR(batch)
