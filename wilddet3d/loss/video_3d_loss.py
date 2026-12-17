"""Identity-aligned video losses with explicit sparse supervision contracts.

Image loss is unchanged. Video 3D targets mix detached GT/predicted 2D anchors
with probability 0.5; this is a target-only policy, never memory teacher forcing.
Box regression follows WildDet's coordinate sums / visible 2D target count.
Quality calls the original WildDet implementation, including its legacy IoU.
Presence follows the pinned SAM training adapter's sum-over-time BCE / objects.
One fixed collective also handles empty ranks and ragged sparse supervision.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from wilddet3d.head.coder_3d import Det3DCoder
from wilddet3d.loss.wilddet3d_loss import WildDet3DLoss, WildDet3DLossConfig
from sam3.model.box_ops import box_xyxy_to_cxcywh, fast_diag_generalized_box_iou, matched_box_regression_terms
from .box3d_functional import box3d_regression_terms, auxiliary_loss_terms
from wilddet3d.data.rotation_continuity import equivalent_boxes
from wilddet3d.ops.rotation import matrix_to_rotation_6d, rotation_6d_to_matrix
from vis4d.op.geometry.rotation import quaternion_to_matrix


DEFAULT_VIDEO_CODER_SPEC = dict(
    center_scale=10.0, depth_scale=2.0, dim_scale=2.0,
    orientation="rotation_6d", ambiguous_rotation=False, canonical_rotation=True,
)
LOSS_NAMES = (
    "loss_bbox", "loss_giou", "loss_presence", "loss_delta_2d",
    "loss_depth", "loss_dim", "loss_rot", "loss_3d_quality", "loss_rel_motion",
)


def export_coder_spec(coder: Det3DCoder | None = None) -> dict:
    """Serializable coder behavior; these attributes are not model weights."""
    return {key: getattr(coder, key) if coder is not None else value
            for key, value in DEFAULT_VIDEO_CODER_SPEC.items()}


def _finite(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"non-finite video prediction: {name}")


def _shape(value: Tensor, expected: tuple, name: str) -> None:
    if not isinstance(value, Tensor) or tuple(value.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}")


def _aligned_giou(boxes: Tensor, targets: Tensor) -> Tensor:
    """Compatibility alias to the same GIoU kernel used by SAM/WildDet."""
    return fast_diag_generalized_box_iou(boxes, targets)


class Video3DLoss(nn.Module):
    """Forward returns ``(total_for_backward, detached_global_metrics)``.

    ``measured_only`` selects smoothed targets at measurement anchor frames;
    it does not substitute the raw pre-smoothing measurements.
    Missing/malformed target components are masked before unsafe geometry.
    Non-finite predictions fail instead of allowing the model to evade loss.
    """

    def __init__(
        self, *, coder_spec: Mapping | None = None,
        bbox_weight: float = 5.0, giou_weight: float = 2.0,
        presence_weight: float = 1.0, delta_2d_weight: float = 1.0,
        depth_weight: float = 1.0, dim_weight: float = 1.0,
        rot_weight: float = 1.0, quality_weight: float = 20.0,
        quality_alpha: float = 0.25, quality_min_target: float = 0.01,
        quality_pos_weight: float = 5.0, quality_gamma: float = 2.0,
        quality_depth_weight: float = 0.7, quality_iou_weight: float = 0.3,
        anchor_gt_probability: float = 0.5,
        measured_only: bool = True, fail_on_empty: bool = True,
        auxiliary_layers: int = 0, auxiliary_weight: float = 1.0,
        rotation_policy: str = 'per_frame',
        rel_motion_weight: float = 0.0, rel_motion_strides: tuple = (1, 2, 4),
    ) -> None:
        super().__init__()
        # 'per_frame': coder folds every target (legacy). 'clip_start': loader folded the
        # clip's first frame once (rotation_continuity); dims+rotation use a clip-level
        # min over the 4 height-axis equivalences and rotation_valid gates loss_rot.
        if rotation_policy not in ('per_frame', 'clip_start'):
            raise ValueError('rotation_policy must be per_frame or clip_start')
        self.rotation_policy = rotation_policy
        if not isinstance(auxiliary_layers, int) or auxiliary_layers < 0:
            raise ValueError('auxiliary_layers must be a nonnegative integer')
        if not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
            raise ValueError('auxiliary_weight must be finite and nonnegative')
        self.auxiliary_layers, self.auxiliary_weight = auxiliary_layers, auxiliary_weight
        spec = export_coder_spec()
        if coder_spec is not None:
            unknown = set(coder_spec) - set(spec)
            if unknown:
                raise ValueError(f"unknown video coder options: {sorted(unknown)}")
            spec.update(coder_spec)
        if spec["orientation"] != "rotation_6d":
            raise ValueError("video regression requires the 12D rotation_6d coder")
        for key in ("center_scale", "depth_scale", "dim_scale"):
            if not math.isfinite(spec[key]) or spec[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        self.box_coder = Det3DCoder(**spec)
        self.weights = (bbox_weight, giou_weight, presence_weight, delta_2d_weight,
                        depth_weight, dim_weight, rot_weight, quality_weight, rel_motion_weight)
        # Relative-motion loss (Time3D / 6-PACK style, camera frame, no ego pose): for frame pairs
        # (t, t-k) of one object, the predicted change of projected center, log depth and rotation
        # (R_t R_{t-k}^T, 6D) must match the GT change. Needs rotation_policy='clip_start' (continuous
        # in-clip rotation); R_t R_{t-k}^T is invariant to the clip's equivalent-box representative.
        self.rel_motion_strides = tuple(int(k) for k in rel_motion_strides)
        if rel_motion_weight > 0 and (rotation_policy != 'clip_start' or not self.rel_motion_strides
                                      or min(self.rel_motion_strides) < 1):
            raise ValueError('relative motion loss needs clip_start rotations and positive strides')
        if any(not math.isfinite(w) or w < 0 for w in self.weights):
            raise ValueError("loss weights must be finite and nonnegative")
        if not 0 <= quality_alpha < 1 or quality_min_target != 0.01:
            raise ValueError("invalid depth quality target parameters")
        if not math.isfinite(anchor_gt_probability) or not 0 <= anchor_gt_probability <= 1:
            raise ValueError('anchor_gt_probability must be between zero and one')
        if any(not math.isfinite(x) or x < 0 for x in
               (quality_pos_weight, quality_gamma, quality_depth_weight, quality_iou_weight)):
            raise ValueError('quality weights/gamma must be finite and nonnegative')
        if not math.isclose(quality_depth_weight + quality_iou_weight, 1.):
            raise ValueError('quality depth/IoU weights must sum to one')
        self.quality_alpha = quality_alpha
        self.quality_min_target = quality_min_target
        self.anchor_gt_probability = anchor_gt_probability
        self.legacy_quality = WildDet3DLoss(
            config=WildDet3DLossConfig(use_o2m=False, use_3d_conf=True, use_presence=True,
                alpha=quality_alpha, pos_weight=quality_pos_weight, gamma=quality_gamma,
                conf_depth_weight=quality_depth_weight, conf_iou_3d_weight=quality_iou_weight),
            box_coder=self.box_coder)
        self.measured_only = measured_only
        self.fail_on_empty = fail_on_empty

    def export_coder_spec(self) -> dict:
        return export_coder_spec(self.box_coder)

    def export_loss_spec(self) -> dict:
        cfg = self.legacy_quality.config
        return dict(version=3, rotation_policy=self.rotation_policy, auxiliary_layers=self.auxiliary_layers, auxiliary_weight=self.auxiliary_weight, anchor_gt_probability=self.anchor_gt_probability,
                    anchor_scope='3d_target_only_object_frame', bbox_coordinates='normalized_cxcywh',
                    regression_normalization='global_visible_2d_object_frames',
                    presence_normalization='sam_adapter_sum_time_over_known_objects',
                    quality_normalization='global_eligible_queries', quality_iou='wilddet_legacy_unmodified',
                    quality_alpha=cfg.alpha, quality_pos_weight=cfg.pos_weight,
                    quality_gamma=cfg.gamma, quality_depth_weight=cfg.conf_depth_weight,
                    quality_iou_weight=cfg.conf_iou_3d_weight, weights=list(self.weights),
                    measured_only=self.measured_only, rel_motion_strides=list(self.rel_motion_strides),
                    rel_motion='l1_encoded_delta(center_px/center_scale, log_depth*depth_scale, rot6d(R_t R_t-k^T))')

    def _select_anchors(self, predicted: Tensor, target: Tensor, eligible: Tensor):
        """Use the checkpointed Torch RNG; never expose GT to model/memory.

        p=0 and p=1 consume no RNG. Evaluation always uses prediction anchors.
        Only eligible 3D-center cases consume randomness and enter the ratio.
        """
        selected = torch.zeros_like(eligible, dtype=torch.bool)
        p = self.anchor_gt_probability if self.training else 0.
        if p == 1:
            selected = eligible.clone()
        elif p > 0 and bool(eligible.any()):
            selected[eligible] = torch.rand(int(eligible.sum()), device=predicted.device) < p
        anchors = torch.where(selected[:, None], target.detach(), predicted.detach())
        return anchors, selected

    def _quality_sum(self, boxes, reg, logits, raw, positive, negative, k, image_hw):
        """Original positive/negative quality formula with explicit ignore slots.

        Visible missing-3D and unknown visibility are excluded, not negatives.
        Empty-positive frames retain eligible denominator slots but no gradient,
        matching WildDet's empty-prompt gate. IoU always decodes actual predicted
        boxes, independently of the sampled regression-target anchor.
        """
        keep = positive | negative
        count = keep.sum()
        if not bool(positive.any()):
            return None, count
        pos = torch.nonzero(positive[keep], as_tuple=False).flatten()
        indices = (torch.zeros_like(pos), pos, torch.arange(len(pos), device=pos.device))
        value = self.legacy_quality._loss_3d_classification(
            logits[keep][None], boxes[keep][None], reg[keep][None], indices,
            dict(boxes_3d=raw[positive].detach(), num_boxes=pos.new_tensor([len(pos)])),
            k[None], pos.new_tensor(float(len(pos)), dtype=torch.float32), image_hw)
        return value * count, count

    def _encoded_targets(self, boxes_px: Tensor, raw: Tensor, requested: Tensor,
                         intrinsics: Tensor) -> tuple[Tensor, Tensor]:
        """Return safe FP32 encoding and dependency-aware group masks."""
        raw = raw.detach().float()
        requested = requested.bool()
        z_ok = torch.isfinite(raw[:, 2]) & (raw[:, 2] > 0)
        center_ok = torch.isfinite(raw[:, :3]).all(-1) & z_ok
        dims_ok = torch.isfinite(raw[:, 3:6]).all(-1) & (raw[:, 3:6] > 0).all(-1)
        if self.box_coder.angular_dims:   # the size target is dims * f / z
            dims_ok = dims_ok & z_ok
        q_norm = torch.linalg.vector_norm(raw[:, 6:], dim=-1)
        q_ok = torch.isfinite(raw[:, 6:]).all(-1) & torch.isfinite(q_norm) & (q_norm > 1e-8)
        rot_ok = q_ok & (dims_ok if self.box_coder.canonical_rotation else True)
        valid = requested & torch.stack((center_ok, z_ok, dims_ok, rot_ok), dim=-1)

        safe = torch.zeros_like(raw)
        safe[:, 2] = torch.where(valid[:, 0] | valid[:, 1], raw[:, 2], 1.0)
        safe[:, :2] = torch.where(valid[:, 0:1], raw[:, :2], 0.0)
        need_dims = valid[:, 2] | (valid[:, 3] & self.box_coder.canonical_rotation)
        safe[:, 3:6] = torch.where(need_dims[:, None], raw[:, 3:6], 1.0)
        identity = raw.new_tensor([1.0, 0.0, 0.0, 0.0]).expand(len(raw), -1)
        safe_q = torch.where(valid[:, 3:4], raw[:, 6:], identity)
        safe[:, 6:] = F.normalize(safe_q, dim=-1)
        encoded, _ = self.box_coder.encode(boxes_px.detach(), safe, intrinsics,
                                           canonicalize=False if self.rotation_policy == 'clip_start' else None)
        _finite(encoded, "safe encoded targets")
        return encoded.detach(), valid

    def _motion_state(self, reg: Tensor, anchors_px: Tensor, gt: Mapping, t: int, k: Tensor, valid: Tensor):
        """Per object at frame t, in the encoded units of the per-frame loss: projected center
        (pixels / center_scale) from the detached predicted 2D anchor, log depth * depth_scale and
        the camera-frame rotation matrix; GT the same from boxes3d_cam. Masks: center / depth /
        rotation valid (rotation also needs rotation_valid)."""
        coder = self.box_coder
        raw = gt["boxes3d_cam"][t].detach().float()
        anchor_center = (anchors_px[:, :2] + anchors_px[:, 2:]) / 2
        uv_pred = (anchor_center + reg[:, :2] * coder.center_scale) / coder.center_scale
        z_gt = torch.where(valid[:, 0] | valid[:, 1], raw[:, 2], torch.ones_like(raw[:, 2])).clamp_min(1e-3)
        xyz = torch.where(valid[:, 0:1], raw[:, :3], raw.new_tensor([0., 0., 1.]))
        uv_gt = torch.stack([k[0, 0] * xyz[:, 0] / xyz[:, 2] + k[0, 2],
                             k[1, 1] * xyz[:, 1] / xyz[:, 2] + k[1, 2]], -1) / coder.center_scale
        identity = raw.new_tensor([1., 0., 0., 0.]).expand(len(raw), -1)
        q = F.normalize(torch.where(valid[:, 3:4], raw[:, 6:], identity), dim=-1)
        from vis4d.op.geometry.rotation import quaternion_to_matrix
        return dict(uv=(uv_pred, uv_gt), logz=(reg[:, 2], torch.log(z_gt) * coder.depth_scale),
                    rot=(rotation_6d_to_matrix(reg[:, 6:]), quaternion_to_matrix(q)),
                    mask=(valid[:, 0], valid[:, 1], valid[:, 3] & gt["rotation_valid"][t].bool()))

    def _relative_motion_terms(self, motion: Mapping):
        """[(per-object L1 of (pred change - GT change), object mask)] over frame pairs (t, t-k)."""
        out = []
        for t in sorted(motion):
            for stride in self.rel_motion_strides:
                if t - stride not in motion:
                    continue
                a, b = motion[t], motion[t - stride]
                parts, masks = [], []
                for name, i in (("uv", 0), ("logz", 1)):
                    (pa, ga), (pb, gb) = a[name], b[name]
                    m = a["mask"][i] & b["mask"][i]
                    diff = (pa - pb) - (ga - gb)
                    parts.append(torch.where(m.view(-1, *([1] * (diff.dim() - 1))), diff, 0 * diff)
                                 .abs().reshape(len(m), -1).sum(-1))
                    masks.append(m)
                (ra, rga), (rb, rgb) = a["rot"], b["rot"]
                m = a["mask"][2] & b["mask"][2]
                diff = matrix_to_rotation_6d(ra @ rb.transpose(-1, -2)) - matrix_to_rotation_6d(rga @ rgb.transpose(-1, -2))
                parts.append(torch.where(m[:, None], diff, 0 * diff).abs().sum(-1))
                masks.append(m)
                mask = masks[0] | masks[1] | masks[2]
                out.append((sum(parts), mask))
        return out

    def forward(self, output: Mapping, batch: Mapping) -> tuple[Tensor, dict[str, Tensor]]:
        total, metrics = self._forward_stage(output, batch)
        if self.training and self.auxiliary_weight:
            for stage in range(self.auxiliary_layers):
                clips = []
                for frames in output['clips']:
                    if any(len(frame.get('aux_outputs', [])) != self.auxiliary_layers for frame in frames):
                        raise ValueError('Configured auxiliary stages differ from decoder outputs')
                    clips.append([frame['aux_outputs'][stage] for frame in frames])
                aux_total, aux_metrics = self._forward_stage(dict(output, clips=clips), batch)
                total = total + self.auxiliary_weight * aux_total
                metrics.update(auxiliary_loss_terms(aux_metrics, stage))
                # Counts/normalizers describe data and must not scale with the loss weight.
                metrics.update(auxiliary_loss_terms(
                    {k: v for k, v in aux_metrics.items() if k in LOSS_NAMES or k == 'total_loss'},
                    stage, self.auxiliary_weight))
        metrics['final_total_loss'] = metrics['total_loss']
        metrics['total_loss'] = metrics['final_total_loss'] + sum(
            metrics.get(f'd{i}.total_loss', 0) for i in range(self.auxiliary_layers))
        return total, metrics

    def _forward_stage(self, output: Mapping, batch: Mapping) -> tuple[Tensor, dict[str, Tensor]]:
        if output.get("task") != "video_3d" or batch.get("task") != "video_3d":
            raise ValueError("Video3DLoss requires task='video_3d'")
        zero = output["zero_anchor"]
        if not isinstance(zero, Tensor) or zero.numel() != 1:
            raise ValueError("zero_anchor must be a scalar tensor connected to model output")
        _finite(zero, "zero_anchor")
        # Multiplication enforces zero even if an integration caller supplies a
        # nonzero anchor; this tensor must originate inside the DDP forward.
        zero = zero.float().reshape(()) * 0.0
        device = zero.device
        if len(output["clips"]) != len(batch["clips"]):
            raise ValueError("output/batch clip count mismatch")

        with torch.autocast(device_type=device.type, enabled=False):
            sums = [zero for _ in LOSS_NAMES]
            denominators = zero.new_zeros(len(LOSS_NAMES))
            contributing = zero.new_zeros(len(LOSS_NAMES))
            object_frames = zero.new_zeros(len(LOSS_NAMES))
            invalid_components = zero.new_zeros(4)
            anchor_counts = zero.new_zeros(2)  # teacher, self; supervised center cases
            for clip_index, (frames, clip) in enumerate(zip(output["clips"], batch["clips"])):
                inputs, targets = clip["inputs"], clip["targets"]
                t_count = inputs["images"].shape[0]
                h, w = inputs["images"].shape[-2:]
                if len(frames) != t_count:
                    raise ValueError(f"clip {clip_index}: time dimension mismatch")
                o_count = inputs["initial_boxes"].shape[0]
                pixel_factor = zero.new_tensor([w, h, w, h])
                gt = {key: value.to(device) if isinstance(value, Tensor) else value
                      for key, value in targets.items()}
                for key in ("box2d_valid", "visibility_known", "visible"):
                    _shape(gt[key], (t_count, o_count), key)
                _shape(gt["boxes2d_xyxy_px"], (t_count, o_count, 4), "boxes2d_xyxy_px")
                _shape(gt["boxes3d_cam"], (t_count, o_count, 10), "boxes3d_cam")
                _shape(gt["valid3d_components"], (t_count, o_count, 4), "valid3d_components")
                if self.measured_only:
                    _shape(gt["has_measurement"], (t_count, o_count), "has_measurement")
                if self.rotation_policy == 'clip_start':
                    _shape(gt.get("rotation_valid"), (t_count, o_count), "rotation_valid")
                deferred = []  # clip_start: per-frame [4,O] dim/rot terms resolved per clip
                motion = {}    # t -> per-object predicted/GT motion state (relative motion loss)
                camera_valid = inputs["camera_valid"].to(device).bool()
                intrinsics = inputs["intrinsics"].to(device).float()
                _shape(camera_valid, (t_count,), "camera_valid")
                _shape(intrinsics, (t_count, 3, 3), "intrinsics")
                clip_sums = [zero for _ in LOSS_NAMES]
                clip_counts = zero.new_zeros(len(LOSS_NAMES))

                def add(index: int, per_object: Tensor, mask: Tensor) -> None:
                    # Index before reduction; invalid targets never enter BCE/L1.
                    if bool(mask.any()):
                        values = per_object[mask]
                        _finite(values, LOSS_NAMES[index])
                        clip_sums[index] = clip_sums[index] + values.sum()
                        clip_counts[index] += mask.sum()

                for t, frame in enumerate(frames):
                    boxes = frame["boxes2d"].float()
                    presence = frame["object_score_logits"].float()
                    _shape(boxes, (o_count, 4), "boxes2d")
                    _shape(presence, (o_count, 1), "object_score_logits")
                    _finite(boxes, f"clip={clip_index} t={t} boxes2d")
                    _finite(presence, f"clip={clip_index} t={t} presence")
                    if bool((boxes[:, 2:] < boxes[:, :2]).any()):
                        raise ValueError("predicted xyxy box has reversed corners")
                    # The box the 3D head was decoded from (the predicted mask's box for the unified
                    # tracker); trackers without `anchor2d` decode from their 2D box head (deprecated).
                    anchor_boxes = frame.get("anchor2d", boxes).float().detach()
                    _shape(anchor_boxes, (o_count, 4), "anchor2d")
                    known = gt["visibility_known"][t].bool()
                    visible = gt["visible"][t].bool()
                    target_boxes = gt["boxes2d_xyxy_px"][t].float().detach() / pixel_factor
                    target_ok = torch.isfinite(target_boxes).all(-1) & (
                        target_boxes[:, 2:] > target_boxes[:, :2]).all(-1)
                    box_mask = gt["box2d_valid"][t].bool() & known & visible & target_ok
                    safe_boxes = torch.where(target_ok[:, None], target_boxes, anchor_boxes)
                    if t > 0:
                        # Exclude absent/malformed targets before GIoU: zero-area
                        # placeholders must not create NaNs in masked gradients.
                        filler = boxes.new_tensor([0., 0., 1., 1.])
                        selected_boxes = torch.where(box_mask[:, None], boxes, filler)
                        selected_targets = torch.where(box_mask[:, None], safe_boxes, filler)
                        l1, giou = matched_box_regression_terms(
                            box_xyxy_to_cxcywh(selected_boxes), box_xyxy_to_cxcywh(selected_targets),
                            selected_boxes, selected_targets)
                        add(0, l1.sum(-1), box_mask)
                        add(1, giou, box_mask)
                        denominators[:2] += box_mask.sum()
                    # Pinned SAM training adapter supervises object score on
                    # every frame, including the prompt frame; sums over time.
                    add(2, F.binary_cross_entropy_with_logits(
                        presence[:, 0], visible.float(), reduction="none"), known)
                    denominators[2] += known.sum() / t_count

                    head_executed = bool(frame["head_executed"])
                    if not head_executed:
                        continue
                    if not bool(camera_valid[t]):
                        raise ValueError("3D head executed with camera_valid=False")
                    k = intrinsics[t]
                    if (not bool(torch.isfinite(k).all()) or k[0, 0] <= 0 or k[1, 1] <= 0
                            or not torch.allclose(k[2], k.new_tensor([0., 0., 1.]), atol=1e-6, rtol=0)
                            or k[0, 1].abs() > 1e-6 or k[1, 0].abs() > 1e-6):
                        raise ValueError("3D head requires finite positive zero-skew pinhole K")
                    reg = frame["regression3d"].float()
                    quality = frame["quality3d_logits"].float()
                    decoded = frame["boxes3d"].float()
                    _shape(reg, (o_count, 12), "regression3d")
                    _shape(quality, (o_count, 1), "quality3d_logits")
                    _shape(decoded, (o_count, 10), "boxes3d")
                    for value, name in ((reg, "regression3d"), (quality, "quality3d_logits"),
                                        (decoded, "boxes3d")):
                        _finite(value, f"clip={clip_index} t={t} {name}")
                    requested = gt["valid3d_components"][t].bool()
                    observed = box_mask
                    if self.measured_only:
                        observed = observed & gt["has_measurement"][t].bool()
                    # Validate components before drawing a branch: missing
                    # center labels do not perturb the anchor RNG stream.
                    _, preliminary_valid = self._encoded_targets(
                        anchor_boxes * pixel_factor, gt["boxes3d_cam"][t], requested, k)
                    eligible = observed & preliminary_valid[:, 0]
                    anchors, teacher = self._select_anchors(anchor_boxes, safe_boxes, eligible)
                    anchor_counts[0] += teacher.sum()
                    anchor_counts[1] += (eligible & ~teacher).sum()
                    encoded, valid = self._encoded_targets(
                        anchors * pixel_factor, gt["boxes3d_cam"][t], requested, k)
                    invalid_components += (requested & ~valid).sum(0)
                    valid = valid & observed[:, None]
                    # Match WildDet num_boxes: missing 3D gives zero numerator,
                    # but still counts as a valid visible 2D target.
                    denominators[3:7] += box_mask.sum()
                    terms = box3d_regression_terms(reg, encoded)
                    if self.weights[8] > 0:
                        motion[t] = self._motion_state(reg, anchor_boxes * pixel_factor, gt, t, k, valid)
                    if self.rotation_policy == 'clip_start' and "sym_rotations" in gt:
                        # Category-level pose (wilddet3d/unified/pose_train.py): the target rotation is the
                        # object's canonical pose up to its own symmetry group (right multipliers S, [O,K,3,3]);
                        # dims do not change. Same 6D encoding as Det3DCoder.encode (canonicalize=False).
                        for group in (0, 1, 2):
                            add(3 + group, terms[LOSS_NAMES[3 + group]], valid[:, group])
                        sym = gt["sym_rotations"][t].float()
                        quat = F.normalize(torch.where(valid[:, 3:4], gt["boxes3d_cam"][t][:, 6:].float(),
                                                       sym.new_tensor([1., 0., 0., 0.])), dim=-1)
                        rot = quaternion_to_matrix(quat)[:, None] @ sym
                        rot6d = matrix_to_rotation_6d(rot.reshape(-1, 3, 3)).reshape(*sym.shape[:2], 6)
                        rot_terms = (reg[:, None, 6:] - rot6d).abs().sum(-1).T          # [K, O]
                        deferred.append((torch.zeros_like(rot_terms), rot_terms, valid[:, 2] & False,
                                         valid[:, 3] & gt["rotation_valid"][t].bool()))
                    elif self.rotation_policy == 'clip_start':
                        for group in (0, 1):  # center/depth do not depend on the representative
                            add(3 + group, terms[LOSS_NAMES[3 + group]], valid[:, group])
                        candidates = [terms] + [box3d_regression_terms(reg, self._encoded_targets(
                            anchors * pixel_factor, equivalent_boxes(gt["boxes3d_cam"][t].float(), j),
                            requested, k)[0]) for j in (1, 2, 3)]
                        deferred.append((torch.stack([c["loss_dim"] for c in candidates]),
                                         torch.stack([c["loss_rot"] for c in candidates]),
                                         valid[:, 2], valid[:, 3] & gt["rotation_valid"][t].bool()))
                    else:
                        for group, name in enumerate(LOSS_NAMES[3:7]):
                            add(3 + group, terms[name], valid[:, group])
                    if self.weights[7] > 0:
                        value, count = self._quality_sum(
                            anchor_boxes, reg, quality, gt['boxes3d_cam'][t].float(),
                            valid.all(-1), known & ~visible, k, (h, w))
                        denominators[7] += count
                        if value is not None:
                            _finite(value, 'legacy 3D quality')
                            clip_sums[7] = clip_sums[7] + value
                            clip_counts[7] += count

                if motion:
                    for value, mask in self._relative_motion_terms(motion):
                        add(8, value, mask)
                        denominators[8] += mask.sum()
                if deferred:
                    # One representative per object for the whole clip: continuity is
                    # required, but which of the 4 equivalent labels is not penalized.
                    dim_w, rot_w = self.weights[5], self.weights[6]
                    cost = sum(dim_w * d * md[None] + rot_w * r * mr[None] for d, r, md, mr in deferred)
                    choice = cost.detach().argmin(0)[None]
                    for d, r, md, mr in deferred:
                        add(5, d.gather(0, choice)[0], md)
                        add(6, r.gather(0, choice)[0], mr)
                for group in range(len(LOSS_NAMES)):
                    sums[group] = sums[group] + clip_sums[group]
                contributing += (clip_counts > 0).float()
                object_frames += clip_counts

            differentiable_sums = torch.stack(sums)
            # Counts and logging numerators share one fixed collective. Empty
            # ranks participate in exactly the same way as supervised ranks.
            stats = torch.cat((denominators, differentiable_sums.detach(), object_frames,
                               invalid_components, contributing, anchor_counts)).to(torch.float64)
            world_size = 1
            if dist.is_available() and dist.is_initialized():
                world_size = dist.get_world_size()
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            n = len(LOSS_NAMES)
            counts, global_sums, global_objects = stats[:n], stats[n:2*n], stats[2*n:3*n]
            weights = zero.new_tensor(self.weights)
            if self.fail_on_empty and not bool(((global_objects > 0) & (weights > 0)).any()):
                raise RuntimeError("video batch has no globally valid supervision in an enabled loss group")
            # WildDet/SAM clamp their rank-averaged target count to at least 1.
            # Query mean is instead an ordinary global mean over retained slots.
            divisors = counts.clamp_min(world_size)
            divisors[7] = counts[7].clamp_min(1)
            # Do not multiply inactive prediction branches by zero: AdamW would
            # still update their momentum/decay after receiving a zero gradient.
            # Avoid selecting from torch.stack(sums), which also backpropagates
            # zero tensors into unselected inputs of the stack.
            total = zero
            for i, weight in enumerate(self.weights):
                if weight > 0 and bool(global_objects[i] > 0):
                    total = total + sums[i] * (weight * world_size / divisors[i].to(zero.dtype))
            _finite(total, "total loss")
            means = global_sums / divisors
            metrics = {name: means[i].float().detach() for i, name in enumerate(LOSS_NAMES)}
            metrics.update({f"contributing_clips/{name}": stats[3*n+4+i].detach() for i, name in enumerate(LOSS_NAMES)})
            metrics.update({f"normalizer/{name}": divisors[i].detach() for i, name in enumerate(LOSS_NAMES)})
            metrics.update({f"object_frames/{name}": global_objects[i].detach() for i, name in enumerate(LOSS_NAMES)})
            metrics.update({f"invalid_target_components/{name}": stats[3*n+i].detach()
                            for i, name in enumerate(("center", "depth", "size", "rotation"))})
            metrics["total_loss"] = (means * weights.double()).sum().float().detach()
            teachers, selves = stats[-2:]
            metrics.update(anchor_teacher_count=teachers.detach(), anchor_self_count=selves.detach(),
                           anchor_teacher_fraction=(teachers/(teachers+selves).clamp_min(1)).detach())
            return total, metrics
