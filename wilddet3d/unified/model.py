"""WildTrack3D unified S1 model: SAM3.1 detector + tracker prompt frame + one shared 3D lift.

Per batch: one ViT/tri-neck pass (SharedVision) feeds
  - the SAM3.1 detector (WildDet3D grounding: text / box / point prompts), and
  - the tracker's prompt frame for each image with `tracker_objects`;
one Boxer encoding per image (ViT trunk + patch depth + rays) is read by both
branches' per-object queries (UnifiedLift3D).

Training returns UnifiedOut(det=WildDet3DOut, tracker=dict(task='video_3d', clips, zero_anchor),
tracker_batch=dict(task='video_3d', clips)) for UnifiedS1Loss. Eval returns WildDet3D's Det3DOut.
"""
from __future__ import annotations

import os
from typing import NamedTuple

import torch
import torch.utils.checkpoint

from wilddet3d.data_types import WildDet3DOut
from wilddet3d.model import WildDet3D
from .depth_input import pool_depth, missing_depth, depth_input_dropout, jitter_focal
from .lift3d import UnifiedLift3D
from .shared_vision import SharedVision
from .tracker_branch import UnifiedTrackerBranch


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    return value


def _checkpoint_block(block):
    """Run `block` under non-reentrant activation checkpointing whenever gradients are recorded (instance-level
    forward, so module names / state-dict keys are unchanged; idempotent)."""
    if getattr(block, '_unified_ckpt', False):
        return
    inner = block.forward

    def forward(*args, **kwargs):
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(inner, *args, use_reentrant=False, **kwargs)
        return inner(*args, **kwargs)

    block.forward = forward
    block._unified_ckpt = True


S1_FROZEN_TRACKER_MODULES = (
    'maskmem_backbone', 'transformer', 'sam_mask_decoder', 'obj_ptr_proj', 'obj_ptr_tpos_proj',
    'no_obj_ptr_linear', 'box_head', 'box_norm', 'maskmem_tpos_enc', 'no_obj_embed_spatial',
    'output_valid_embed', 'output_invalid_embed', 'interactive_obj_ptr_proj')
# Not frozen: interactive_mask_downsample (mask prompts feed the decoder token -> 3D loss).


EVAL_DEPTH_MODES = ('rgb', 'depth', 'depth_dc', 'depth_lb')   # LingBot-Depth completed / refined test depth
LINGBOT_EVAL_DEPTH_MODES = ('rgb', 'depth')   # depth_backend='lingbot': LingBot itself reads the test depth


class UnifiedOut(NamedTuple):
    det: WildDet3DOut
    tracker: dict | None
    tracker_batch: dict | None
    det_masks: torch.Tensor | None = None   # SAM3.1 seg head o2o masks [N_prompts, S, h, w]
    # Dense depth head: (pred log depth, GT patch depth before input dropout, GT coverage), [B,1,72,72]
    dense_depth: tuple | None = None


class UnifiedS1(WildDet3D):
    def __init__(self, detector, tracker, *, lift=None, backbone_train_blocks=4, use_presence_score=True,
                 depth_policy=(0.7, 0.2), focal_jitter=(0.0, 0.15), seed=0, eval_depth_modes=None,
                 **wilddet_kwargs):
        lift = lift or UnifiedLift3D()
        super().__init__(sam3_model=detector, bbox3d_head=lift.head, box_coder=lift.box_coder,
                         geometry_backend=None, use_presence_score=use_presence_score, **wilddet_kwargs)
        # Single owners: lift (Boxer + 3D head) under `lift`, tracker (ViT, necks, heads) under
        # `track.tracker`; WildDet3D's `bbox3d_head` and SharedVision keep plain references.
        del self._modules['bbox3d_head']
        object.__setattr__(self, 'bbox3d_head', lift.head)
        self.lift = lift
        self.track = UnifiedTrackerBranch(tracker, lift)
        self.vision = SharedVision(tracker)
        self.track.native_frozen = False
        self.depth_policy, self.focal_jitter = depth_policy, focal_jitter
        # Evaluation: None -> one Det3DOut using batch.depth_input (inference API). A tuple of
        # EVAL_DEPTH_MODES -> {mode: Det3DOut fields}: 2D grounding runs once, the 3D lift once
        # per mode ('rgb': no depth input, 'depth': the test set's depth maps as input).
        self.depth_backend = getattr(lift, 'kind', 'boxer')
        allowed = EVAL_DEPTH_MODES if self.depth_backend == 'boxer' else LINGBOT_EVAL_DEPTH_MODES
        if eval_depth_modes is not None and not set(eval_depth_modes) <= set(allowed):
            raise ValueError(f'eval_depth_modes must be a subset of {allowed}')
        self.eval_depth_modes = tuple(eval_depth_modes) if eval_depth_modes else None
        self.generator = torch.Generator().manual_seed(seed)
        self.configure_trainable(backbone_train_blocks)

    # ------------------------------------------------------------------ setup
    def configure_trainable(self, backbone_train_blocks):
        """ViT: last N blocks; detector heads, tracker heads, lift: trainable; text encoder frozen."""
        self.requires_grad_(True)
        trunk = self.vision.trunk
        trunk.requires_grad_(False)
        if backbone_train_blocks:
            for block in trunk.blocks[-backbone_train_blocks:]:
                block.requires_grad_(True)
            # UNIFIED_VIT_BLOCK_CKPT=1 (memory only): recompute the trainable ViT blocks in the backward
            # pass (non-reentrant, RNG state preserved) instead of keeping their activations. The trunk's own
            # checkpointing never runs here: vitdet.py takes its `x = blk(x)` branch during S2 training (measured,
            # 14.5 GiB of block activations for a 16-frame clip). Same operations in the same module mode, so outputs and
            # gradients match the default; default off.
            if os.environ.get('UNIFIED_VIT_BLOCK_CKPT') == '1':
                for block in trunk.blocks[-backbone_train_blocks:]:
                    _checkpoint_block(block)
                print(f'[Unified] activation checkpointing of the last {backbone_train_blocks} ViT blocks')
        self.sam3.backbone.language_backbone.requires_grad_(False)
        # S1 trains the tracker's prompt frame only. Its temporal modules receive no gradient on a
        # one-frame clip (memory encoder output, memory attention, propagation decoder, pointer
        # projections, frame-0 box head are unsupervised); keep them frozen so DDP's unused-
        # parameter search and AdamW do not carry them. S2 trains them.
        tracker = self.track.tracker
        for name in S1_FROZEN_TRACKER_MODULES:
            module = getattr(tracker, name, None)
            if isinstance(module, torch.nn.Module):
                module.requires_grad_(False)
            elif isinstance(module, torch.nn.Parameter):
                module.requires_grad_(False)
        tracker.backbone.vision_backbone.propagation_convs.requires_grad_(False)
        if getattr(self.sam3.segmentation_head, 'semantic_seg_head', None) is not None:
            self.sam3.segmentation_head.semantic_seg_head.requires_grad_(False)   # not trained (SAM3 PCS only)
        if getattr(self.lift, 'kind', 'boxer') == 'lingbot' and not self.lift.lingbot_train:
            self.lift.backend.requires_grad_(False)    # frozen LingBot-Depth (WildDet3D detaches it too)
        # UNIFIED_LINGBOT_FULL_CKPT=1 (memory only): with lingbot_train, `self.requires_grad_(True)`
        # above leaves ALL LingBot encoder blocks trainable (the backend's encoder_freeze_blocks is overridden; that is
        # the s2_final recipe and stays), but UNIFIED_LINGBOT_BLOCK_CKPT only recomputes blocks 21-23. This recomputes
        # every trainable encoder block plus the neck and the depth head in the backward pass (non-reentrant, RNG kept;
        # the decoder has GroupNorm only, no BatchNorm / dropout). Measured on a 16-frame clip: 26.8 GiB of LingBot
        # activations live at the end of the forward. Same operations, so outputs and gradients match; default off.
        if (os.environ.get('UNIFIED_LINGBOT_FULL_CKPT') == '1' and getattr(self.lift, 'kind', 'boxer') == 'lingbot'
                and self.lift.lingbot_train):
            backend = self.lift.backend
            n = 0
            for block in backend.encoder.backbone.blocks:
                if type(block).__name__ != '_CheckpointingWrapper' and any(p.requires_grad for p in block.parameters()):
                    _checkpoint_block(block); n += 1
            for name in ('neck', 'depth_head'):
                _checkpoint_block(getattr(backend, name))
            print(f'[Unified] activation checkpointing of {n} more LingBot encoder blocks, the neck and the depth head')
        self.backbone_train_blocks = int(backbone_train_blocks)

    # ------------------------------------------------------------------ helpers
    def _depth_and_rays(self, batch, B, device, eval_mode=None):
        if self.training:
            depth_full = batch.depth_gt
        elif eval_mode is None:
            depth_full = batch.depth_input
        elif eval_mode == 'depth_dc':
            depth_full = None
            if batch.depth_gt is not None:
                # measured patches keep their measured mean; patches without any measurement get
                # the pooled LingBot completion
                measured, coverage = pool_depth(batch.depth_gt)
                filled, filled_cov = pool_depth(self._completer(device).complete(
                    batch.images, batch.depth_gt, batch.padding))
                depth = torch.where(coverage > 0, measured, filled)
                return depth, batch.intrinsics.float()
        elif eval_mode == 'depth_lb':     # every pixel of an image with depth: LingBot-Depth refinement
            depth_full = None if batch.depth_gt is None else self._completer(device).complete(
                batch.images, batch.depth_gt, batch.padding, keep_measured=False)
        else:
            depth_full = {'rgb': None, 'depth': batch.depth_gt}[eval_mode]
        if depth_full is None:
            depth = missing_depth(B, device)
            coverage = torch.zeros_like(depth)
        else:
            depth, coverage = pool_depth(depth_full)
        K = batch.intrinsics.float()
        self._depth_target = (depth, coverage)
        if self.training:
            depth, _ = depth_input_dropout(depth, coverage, self.generator,
                                           p_none=self.depth_policy[0], p_masked=self.depth_policy[1])
            if self.focal_jitter[0] > 0:   # off by default: unvalidated GeoCalib robustness
                K = jitter_focal(K, self.generator, probability=self.focal_jitter[0], scale=self.focal_jitter[1])
        return depth, K

    def _completer(self, device):
        if getattr(self, '_lingbot', None) is None:   # not a submodule: no state-dict / DDP entry
            from .depth_completion import LingbotCompleter
            object.__setattr__(self, '_lingbot', LingbotCompleter(device))
        return self._lingbot

    def _detector_3d(self, encoding, img_ids, queries, boxes_xyxy, hw, masks=None):
        N, S, C = queries.shape
        H, W = hw
        index = img_ids[:, None].expand(N, S).reshape(-1)
        boxes_px = (boxes_xyxy.detach().float() * boxes_xyxy.new_tensor([W, H, W, H])).reshape(-1, 4)
        extra = {}
        wants = getattr(self.lift, 'wants_masks', None)
        if masks is not None and wants is not None and wants('detector'):     # seg-head masks [N,S,h,w]
            extra = dict(masks=masks.reshape(N * S, *masks.shape[-2:]))
        reg, quality = self.lift.lift(encoding, index, boxes_px, queries.reshape(-1, C), hw, 'detector', **extra)
        return reg.view(N, S, -1), quality.view(N, S, 1)

    def _tracker_branch(self, batch, images, features, encoding):
        clips, inputs = [], []
        objects = batch.tracker_objects or []
        for i, obj in enumerate(objects):
            if obj is None or not len(obj['boxes_norm']):
                continue
            obj = _to_device(obj, images.device)
            n = len(obj['boxes_norm'])
            state = self.track.new_state(n, images.device, num_frames=1)
            self.track.lift_context = (encoding, i)
            points, masks = obj.get('prompt_points'), obj.get('prompt_masks')
            boxes = obj['mask_boxes_norm'] if masks is not None else (None if points is not None
                                                                     else obj['prompt_boxes_norm'])
            frame = self.track.step(
                images[i:i+1], state, initial_boxes=boxes, prompt_points=points, prompt_masks=masks,
                intrinsics=batch.intrinsics[i:i+1].float(),
                camera_valid=torch.tensor(True), encoded=(images[i:i+1], features.tracker_features(i)))
            self.track.lift_context = None
            clips.append([frame])
            inputs.append(dict(inputs=dict(images=images[i:i+1], initial_boxes=obj['boxes_norm'],
                                           camera_valid=torch.ones(1, dtype=torch.bool, device=images.device),
                                           intrinsics=batch.intrinsics[i:i+1].float()),
                               targets=obj['targets']))
        # Always return the (possibly empty) branch: the tracker loss runs fixed collectives
        # on every rank, so a rank without tracker objects must still call it.
        zero = self.lift.zero_anchor() if hasattr(self.lift, 'zero_anchor') else encoding.tokens.reshape(-1)[0] * 0
        return dict(task='video_3d', clips=clips, zero_anchor=zero), dict(task='video_3d', clips=inputs)

    # ------------------------------------------------------------------ forward
    def forward(self, batch, targets=None):
        if self.sam3.training != self.training:
            self.sam3.train(self.training)
        B = batch.images.shape[0]
        _, _, H, W = batch.images.shape
        device = batch.images.device
        if len(batch.img_ids) == 0:
            # Collator dropped every image of this rank: reuse WildDet3D's empty-batch
            # path (all-parameter zero for DDP), with an empty tracker branch.
            empty = super().forward(batch, targets)
            if not self.training:
                return empty if self.eval_depth_modes is None else {m: empty._asdict() for m in self.eval_depth_modes}
            zero = empty.pred_logits.sum() * 0
            return UnifiedOut(det=empty, tracker=dict(task='video_3d', clips=[], zero_anchor=zero),
                              tracker_batch=dict(task='video_3d', clips=[]))
        if self.depth_backend == 'lingbot':
            return self._forward_lingbot(batch)
        images = self._convert_imagenet_to_sam3_norm(batch.images)
        features = self.vision.encode(images)
        backbone_out = dict(features.detector, img_batch_all_stages=batch.images)
        backbone_out.update(self.sam3.backbone.forward_text(batch.unique_texts, device=device))
        find_target = self._build_find_target(batch) if self.training else None
        sam3_out = self.sam3.forward_grounding(
            backbone_out=backbone_out, find_input=self._build_find_stage(batch, device),
            find_target=find_target, geometric_prompt=self._build_geometric_prompt(batch, device))

        if not self.training:
            outputs = {}
            for mode in self.eval_depth_modes or (None,):
                depth, K_rays = self._depth_and_rays(batch, B, device, eval_mode=mode)
                encoding = self.lift.encode(features.trunk, depth, K_rays, (H, W))
                reg, conf = self._detector_3d(encoding, batch.img_ids, sam3_out['queries'],
                                              sam3_out['pred_boxes_xyxy'], (H, W))
                outputs[mode] = self._forward_test(
                    pred_logits=sam3_out['pred_logits'], pred_boxes_2d=sam3_out['pred_boxes_xyxy'],
                    pred_boxes_3d=reg, pred_conf_3d=conf, presence_logits=sam3_out.get('presence_logit_dec'),
                    batch=batch, geom_out=None)
            if self.eval_depth_modes is None:
                return outputs[None]
            return {mode: out._asdict() for mode, out in outputs.items()}
        depth, K_rays = self._depth_and_rays(batch, B, device)
        encoding = self.lift.encode(features.trunk, depth, K_rays, (H, W))
        reg, conf = self._detector_3d(encoding, batch.img_ids, sam3_out['queries'],
                                      sam3_out['pred_boxes_xyxy'], (H, W))
        reg_o2m = conf_o2m = None
        if sam3_out.get('queries_o2m') is not None:
            reg_o2m, conf_o2m = self._detector_3d(encoding, batch.img_ids, sam3_out['queries_o2m'],
                                                  sam3_out['pred_boxes_xyxy_o2m'], (H, W))
        aux = []
        for a in sam3_out.get('aux_outputs', []) or []:
            item = dict(pred_logits=a['pred_logits'], pred_boxes_2d=a['pred_boxes_xyxy'])   # 2D-only deep supervision
            if 'presence_logit_dec' in a:
                item['presence_logits'] = a['presence_logit_dec']
            aux.append(item)
        det = WildDet3DOut(
            pred_logits=sam3_out['pred_logits'], pred_boxes_2d=sam3_out['pred_boxes_xyxy'], pred_boxes_3d=reg,
            aux_outputs=aux or None, geom_losses=None, presence_logits=sam3_out.get('presence_logit_dec'),
            queries=sam3_out['queries'], encoder_hidden_states=sam3_out.get('encoder_hidden_states'),
            indices=sam3_out.get('indices'), pred_boxes_2d_cxcywh=sam3_out['pred_boxes'],
            pred_logits_o2m=sam3_out.get('pred_logits_o2m'), pred_boxes_2d_o2m=sam3_out.get('pred_boxes_xyxy_o2m'),
            pred_boxes_2d_cxcywh_o2m=sam3_out.get('pred_boxes_o2m'), pred_boxes_3d_o2m=reg_o2m,
            pred_conf_3d=conf, pred_conf_3d_o2m=conf_o2m)
        tracker_out, tracker_batch = self._tracker_branch(batch, images, features, encoding)
        dense = None
        if encoding.log_depth is not None:
            dense = (encoding.log_depth, *self._depth_target)
        return UnifiedOut(det=det, tracker=tracker_out, tracker_batch=tracker_batch,
                          det_masks=sam3_out.get('pred_masks'), dense_depth=dense)

    # ------------------------------------------------------------------ depth_backend='lingbot'
    def _lingbot_depth(self, batch, eval_mode=None):
        """LingBot's depth input [B,1,H,W] metres (0 = none) or None: training applies WildDet3D's
        per-image policy to the GT depth; evaluation uses the mode's depth ('rgb': none)."""
        if self.training:
            return self.lift.apply_depth_policy(batch.depth_gt, self.generator)
        if eval_mode is None:
            return batch.depth_input
        return {'rgb': None, 'depth': batch.depth_gt}[eval_mode]

    def _encode_lingbot(self, batch, depth):
        _, _, H, W = batch.images.shape
        return self.lift.encode(batch.images, depth, batch.intrinsics.float(), (H, W), batch.padding,
                                depth_target=batch.depth_gt if self.training else None)

    def _ground_lingbot(self, batch, features, text_out, depth, encoding=None):
        """WildDet3D's image path on SAM3.1: LingBot -> early fusion into the detector FPN -> grounding
        -> 3D head branch 0 (o2o, and o2m when present). ``encoding``: LingBot's output when already run."""
        device = batch.images.device
        if encoding is None:
            encoding = self._encode_lingbot(batch, depth)
        _, _, H, W = batch.images.shape
        encoding = self.lift.readout_encode(encoding, features.trunk, batch.intrinsics.float(), (H, W))
        self.lift.attach_tracker_fusion(features, encoding)      # tracker_fusion: the tracker prompt frames too
        backbone_out = dict(features.detector, img_batch_all_stages=batch.images,
                            backbone_fpn=self.lift.fuse(features.detector['backbone_fpn'], encoding))
        backbone_out.update(text_out)
        find_target = self._build_find_target(batch) if self.training else None
        sam3_out = self.sam3.forward_grounding(
            backbone_out=backbone_out, find_input=self._build_find_stage(batch, device),
            find_target=find_target, geometric_prompt=self._build_geometric_prompt(batch, device))
        reg, conf = self._lingbot_3d(encoding, batch, sam3_out, '')
        return encoding, sam3_out, reg, conf

    def _lingbot_3d(self, encoding, batch, sam3_out, suffix):
        """Detector 3D readout of ``sam3_out['queries' + suffix]``: head branch 0 on the queries (readout
        'wilddet3d') or the Boxer lift per predicted 2D box (readout 'boxer', as the Boxer backend does)."""
        if getattr(self.lift, 'readout3d', None) is not None:
            return self._detector_3d(encoding, batch.img_ids, sam3_out['queries' + suffix],
                                     sam3_out['pred_boxes_xyxy' + suffix], tuple(batch.images.shape[-2:]),
                                     masks=sam3_out.get('pred_masks' + suffix))
        return self.lift.detect(encoding, batch.img_ids, sam3_out['queries' + suffix])

    def _forward_lingbot(self, batch):
        device = batch.images.device
        images = self._convert_imagenet_to_sam3_norm(batch.images)
        if self.training:
            # SAM3.1 ViT and LingBot are independent until the fusion: two CUDA streams (as WildDet3D)
            from .streams import run_concurrently
            depth = self._lingbot_depth(batch)
            features, encoding = run_concurrently(lambda: self.vision.encode(images),
                                                  lambda: self._encode_lingbot(batch, depth),
                                                  keep=lambda: self.lift._geom_losses)
        else:
            features = self.vision.encode(images)
        text_out = self.sam3.backbone.forward_text(batch.unique_texts, device=device)
        if not self.training:
            outputs = {}
            # Early fusion makes the 2D detections depend on the depth input: ground once per mode.
            for mode in self.eval_depth_modes or (None,):
                _, sam3_out, reg, conf = self._ground_lingbot(batch, features, text_out, self._lingbot_depth(batch, mode))
                outputs[mode] = self._forward_test(
                    pred_logits=sam3_out['pred_logits'], pred_boxes_2d=sam3_out['pred_boxes_xyxy'],
                    pred_boxes_3d=reg, pred_conf_3d=conf, presence_logits=sam3_out.get('presence_logit_dec'),
                    batch=batch, geom_out=None)
            if self.eval_depth_modes is None:
                return outputs[None]
            return {mode: out._asdict() for mode, out in outputs.items()}
        encoding, sam3_out, reg, conf = self._ground_lingbot(batch, features, text_out, depth, encoding)
        reg_o2m = conf_o2m = None
        if sam3_out.get('queries_o2m') is not None:
            reg_o2m, conf_o2m = self._lingbot_3d(encoding, batch, sam3_out, '_o2m')
        aux = []
        for a in sam3_out.get('aux_outputs', []) or []:
            item = dict(pred_logits=a['pred_logits'], pred_boxes_2d=a['pred_boxes_xyxy'])   # 2D-only, as WildDet3D
            if 'presence_logit_dec' in a:
                item['presence_logits'] = a['presence_logit_dec']
            aux.append(item)
        det = WildDet3DOut(
            pred_logits=sam3_out['pred_logits'], pred_boxes_2d=sam3_out['pred_boxes_xyxy'], pred_boxes_3d=reg,
            aux_outputs=aux or None, geom_losses=self.lift.pop_geom_losses(),   # lingbot_train: LingBot's losses
            presence_logits=sam3_out.get('presence_logit_dec'),
            queries=sam3_out['queries'], encoder_hidden_states=sam3_out.get('encoder_hidden_states'),
            indices=sam3_out.get('indices'), pred_boxes_2d_cxcywh=sam3_out['pred_boxes'],
            pred_logits_o2m=sam3_out.get('pred_logits_o2m'), pred_boxes_2d_o2m=sam3_out.get('pred_boxes_xyxy_o2m'),
            pred_boxes_2d_cxcywh_o2m=sam3_out.get('pred_boxes_o2m'), pred_boxes_3d_o2m=reg_o2m,
            pred_conf_3d=conf, pred_conf_3d_o2m=conf_o2m)
        tracker_out, tracker_batch = self._tracker_branch(batch, images, features, encoding)
        return UnifiedOut(det=det, tracker=tracker_out, tracker_batch=tracker_batch,
                          det_masks=sam3_out.get('pred_masks'), dense_depth=None)
