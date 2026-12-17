"""Causal native SAM3.1 mask memory plus existing WildDet stage-wise 3D heads."""
import os
from types import SimpleNamespace

import torch
from torch import nn

from .optional_depth_tracker import OptionalDepthBoxTracker
from .depth_memory import extend_memory_attention
from .native_depth import native_depth_tokens, fuse_native_features
from wilddet3d.depth.optional_depth import OptionalDepthFusion

# UNIFIED_MASK_LOSS_RECOMPUTE=1 (math-equivalent memory saving): the full-resolution multimask logits that only the
# native mask loss reads are dropped after each training step and recomputed from the kept low-res logits inside a
# per-frame checkpoint of the loss (wilddet3d/loss/native_mask_video_loss.py). Dropped only where they are exactly
# the bilinear upsampling of the low-res logits (mask-as-output frames store something else and keep theirs).
_MASK_LOSS_RECOMPUTE = os.environ.get('UNIFIED_MASK_LOSS_RECOMPUTE') == '1'


def upsample_multimasks(low, size):
    # autocast off: the stored tensor is fp32 and the equality check below decides whether the recompute matches it
    with torch.autocast(low.device.type, enabled=False):
        return torch.nn.functional.interpolate(low.float(), size=tuple(size), mode='bilinear', align_corners=False)


def _drop_recomputable_high_res(native):
    lows, highs = native.get('multistep_pred_multimasks'), native.get('multistep_pred_multimasks_high_res')
    if lows is None or highs is None or len(lows) != len(highs):
        return
    with torch.no_grad():
        ok = all(h.dtype == torch.float32 and torch.equal(upsample_multimasks(l, h.shape[-2:]), h)
                 for l, h in zip(lows, highs))
    _DROP_COUNTS[ok] += 1
    if _DROP_COUNTS[ok] in (1, 1000):
        print(f'[NativeMaskTracker] mask-loss recompute: high-res multimasks dropped {_DROP_COUNTS[True]}, '
              f'kept (not an exact upsampling) {_DROP_COUNTS[False]}', flush=True)
    if ok:
        native['multistep_high_res_size'] = tuple(highs[0].shape[-2:])
        del native['multistep_pred_multimasks_high_res']


_DROP_COUNTS = {True: 0, False: 0}


class NativeMask3DTracker(nn.Module):
    def __init__(self, tracker, *, coder_spec=None, auxiliary_outputs=False,
                 random_slots_training=False, ray_downsample=16, optional_depth=True,
                 batch_clip_backbone=False, boxer=None):
        super().__init__()
        # Opt-in: clip forward encodes all frames in one backbone call (frames are
        # independent; bit-identical on the real SAM3.1 tracker). Streaming stays per-frame.
        self.batch_clip_backbone = bool(batch_clip_backbone)
        if getattr(tracker, 'reference_policy', None) != 'previous_mask':
            raise ValueError('V2 requires the validated previous-mask reference checkpoint')
        self.tracker = tracker
        self.predict_3d = True
        self.auxiliary_outputs = bool(auxiliary_outputs)
        self.random_slots_training = bool(random_slots_training)
        self.num_decoder_layers = len(tracker.sam_mask_decoder.transformer.layers)
        if self.num_decoder_layers != len(tracker.interactive_sam_mask_decoder.transformer.layers):
            raise ValueError('interactive and propagation stage counts differ')
        self.ray_downsample = int(ray_downsample)
        if self.ray_downsample <= 0:
            raise ValueError('positive camera-ray downsample is required')
        self.detach_box_anchor = True
        self.native_frozen = True
        tracker.requires_grad_(False)
        self.bounded_history = True
        if getattr(tracker, 'use_memory_selection', False):
            raise ValueError('V2 compact history requires the validated fixed native memory-selection policy')
        self.depth_enabled = bool(optional_depth)
        self.depth_fusion = (OptionalDepthFusion(tracker.hidden_dim, with_rays=False, depth_dropout=0.)
                             if self.depth_enabled else None)
        if self.depth_enabled:
            extend_memory_attention(tracker.transformer.encoder)
            tracker._memory_depth_reader = native_depth_tokens
        from wilddet3d.head import Det3DHead, Det3DCoder
        self.box_coder = Det3DCoder(**({'canonical_rotation': True} | (coder_spec or {})))
        # Default matches native SAM3.1 tracker training: only the final decoder
        # output is supervised, so the 3D head has one branch. auxiliary_outputs=True
        # restores per-layer (deep) supervision as an explicit opt-in ablation.
        # Boxer lifting (boxer_lift.py): per-object query cross-attends to
        # [detached tracker feature | patch depth | rays]; rays live in its input,
        # so the head's own camera-prompt branch is disabled.
        if boxer is not None and self.auxiliary_outputs:
            raise ValueError('Boxer lifting supports the final-stage readout only')
        self.boxer = None
        if boxer is not None:
            from wilddet3d.head.boxer_lift import BoxerLift
            self.boxer = BoxerLift(tracker.hidden_dim, out_dim=tracker.hidden_dim, token_dim=tracker.hidden_dim,
                                   **dict(boxer))
        self.bbox3d_head = Det3DHead(embed_dims=tracker.hidden_dim,
            num_decoder_layer=self.num_decoder_layers if self.auxiliary_outputs else 1, as_two_stage=False,
            box_coder=self.box_coder, use_camera_prompt=self.boxer is None, use_depth_prompt=False)
        tracker.export_auxiliary_object_tokens = self.auxiliary_outputs
        # Clip-start rotation policy: outputs stay continuous, never re-folded per frame.
        self.canonical_decode = False
        self.train()

    def _lift_stages(self, stages, intrinsics, image_hw):
        if self.boxer is None:
            # Use precisely the same prediction/decoding function as the existing route.
            return OptionalDepthBoxTracker._lift_stages(self, stages, intrinsics, image_hw)
        head, stage = self.bbox3d_head, stages[-1]
        anchor = stage['boxes2d'].detach()
        scale = anchor.new_tensor([image_hw[1], image_hw[0], image_hw[1], image_hw[0]], dtype=torch.float32)
        boxes_px = anchor.float() * scale
        query = self.boxer(stage['lift_features'], stage['lift_depth'], intrinsics, boxes_px[None], tuple(image_hw),
                           stage['queries'][None] if self.boxer.query_mode == 'box_token' else None)[0]
        layer = head.num_pred_layer - 1
        reg, quality = head.reg_branches[layer](query), head.conf_branches[layer](query)
        with torch.autocast(anchor.device.type, enabled=False):
            decoded = self.box_coder.decode(boxes_px, reg.float(), intrinsics[0].float(),
                                            canonicalize=getattr(self, 'canonical_decode', None))
        stage.update(boxes3d=decoded, regression3d=reg, quality3d_logits=quality, quality3d=quality.sigmoid())

    def train(self, mode=True):
        super().train(mode)
        if self.native_frozen:
            self.tracker.eval()
        return self

    def new_state(self, num_objects, device, object_ids=None, *, num_frames):
        if num_objects < 1 or not isinstance(num_frames, int) or num_frames < 1:
            raise ValueError('positive object count and known clip/video length are required')
        ids = list(range(num_objects)) if object_ids is None else list(object_ids)
        if len(ids) != num_objects or len(set(ids)) != num_objects:
            raise ValueError('unique stable object identities are required')
        return SimpleNamespace(frame_idx=0, num_frames=num_frames, object_ids=ids,
            mux=self.tracker.multiplex_controller.get_state(num_objects, device=device,
                dtype=torch.float32, random=self.training and self.random_slots_training),
            outputs={'cond_frame_outputs': {}, 'non_cond_frame_outputs': {}})

    def encode_clip(self, images):
        """Backbone features for every frame of a clip in one call, split per frame.

        Returns [(image[1,3,H,W], features)] matching _prepare_backbone_features_per_frame:
        only frame 0 carries the interactive neck, as in the per-frame path.
        """
        from sam3.model.data_misc import NestedTensor
        out = self.tracker.forward_image(NestedTensor(images, None), need_interactive_out=True,
                                         need_propagation_out=True)
        batched = self.tracker._prepare_backbone_features(out)
        frames = []
        for t in range(len(images)):
            features = {}
            for neck, value in batched.items():
                if neck == 'interactive' and t > 0:
                    continue
                features[neck] = dict(
                    vision_feats=[x[:, t:t+1] for x in value['vision_feats']],
                    vision_pos_embeds=[x[:, t:t+1] for x in value['vision_pos_embeds']],
                    vision_masks=[None if m is None else m[t:t+1] for m in value['vision_masks']],
                    feat_sizes=value['feat_sizes'])
            frames.append((images[t:t+1], features))
        return frames

    def step(self, image, state, *, initial_boxes=None, intrinsics=None,
             camera_valid=None, depth_patch=None, depth_coverage=None, preprocessing=None,
             encoded=None, prompt_points=None, prompt_masks=None):
        """One causal step. The first frame takes `initial_boxes` (normalized xyxy; encoded as the
        native two-corner box prompt) or `prompt_points` (dict point_coords [O,P,2] input pixels,
        point_labels [O,P] with 1 positive / 0 negative). With point prompts the frame-0 2D box
        (3D anchor) is the tracker's own box prediction instead of the prompt box.
        `prompt_masks` [O,1,H,W] bool (input pixels) replaces the box prompt; `initial_boxes` then
        gives the masks' boxes, used only as the frame-0 3D anchor."""
        from sam3.model.data_misc import NestedTensor
        from training.model.box_tracking.aligned_modules import predict_reference_boxes
        first = state.frame_idx == 0
        if image.shape != (1, 3, self.tracker.image_size, self.tracker.image_size):
            raise ValueError('one checkpoint-sized RGB frame is required')
        if state.frame_idx >= state.num_frames:
            raise ValueError('stream exceeded its declared frame horizon')
        if first != (initial_boxes is not None or prompt_points is not None):
            raise ValueError('only the initial frame receives box prompts')
        if initial_boxes is not None and prompt_points is not None:
            raise ValueError('use either a box or a point prompt per call')
        if prompt_masks is not None and (initial_boxes is None or prompt_points is not None
                                         or prompt_masks.shape != (len(state.object_ids), 1, *image.shape[-2:])):
            raise ValueError('mask prompts need [O,1,H,W] masks plus their boxes as initial_boxes')
        if prompt_points is not None:
            coords, labels = prompt_points['point_coords'], prompt_points['point_labels']
            if (coords.ndim != 3 or coords.shape[0] != len(state.object_ids) or coords.shape[-1] != 2
                    or labels.shape != coords.shape[:2] or not torch.isfinite(coords).all()
                    or not ((labels == 0) | (labels == 1)).all() or not (labels == 1).any(-1).all()):
                raise ValueError('point prompts need [O,P,2] coordinates and 0/1 labels with a positive')
        if first and initial_boxes is not None and (initial_boxes.shape != (len(state.object_ids), 4)
                      or not torch.isfinite(initial_boxes).all()
                      or (initial_boxes < 0).any() or (initial_boxes > 1).any()
                      or (initial_boxes[:, 2:] <= initial_boxes[:, :2]).any()):
            raise ValueError('initial boxes must be positive normalized xyxy')
        if (depth_patch is None) != (depth_coverage is None):
            raise ValueError('depth and coverage must be provided together')
        if (not self.depth_enabled and self.boxer is None and depth_patch is not None
                and ((depth_patch != -1).any() or (depth_coverage != 0).any())):
            raise ValueError('nonmissing depth requires the optional-depth adapter')
        do_3d = bool(intrinsics is not None) if camera_valid is None else bool(camera_valid)
        if do_3d:
            from wilddet3d.data.sav_patch_video import validate_intrinsics
            if intrinsics is None or intrinsics.shape != (1, 3, 3):
                raise ValueError('one valid camera is required for 3D decoding')
            validate_intrinsics(intrinsics.detach().float().cpu().numpy())
        points = None
        if prompt_masks is not None:
            points = None
        elif prompt_points is not None:
            points = dict(point_coords=prompt_points['point_coords'].float(),
                          point_labels=prompt_points['point_labels'].long())
        elif first:
            points = dict(point_coords=initial_boxes.reshape(-1, 2, 2)*self.tracker.image_size,
                point_labels=torch.tensor([2, 3], device=image.device).expand(len(initial_boxes), -1))
        # The native routine encodes masks and pointers before the box/3D readouts.
        with torch.set_grad_enabled(torch.is_grad_enabled() and (not self.native_frozen or self.depth_enabled)):
            if encoded is not None:
                current_image, features = encoded
            else:
                current_image, features = self.tracker._prepare_backbone_features_per_frame(
                    NestedTensor(image, None), torch.zeros(1, dtype=torch.long, device=image.device),
                    need_interactive_out=first, need_propagation_out=True)
            lift_features = None
            if self.boxer is not None:
                propagation = features['sam2_backbone_out']
                h, w = propagation['feat_sizes'][-1]
                lift_features = propagation['vision_feats'][-1].permute(1, 2, 0).reshape(1, -1, h, w)
                lift_depth = (depth_patch if depth_patch is not None
                              else lift_features.new_full((1, 1, h, w), -1., dtype=torch.float32))
            if self.depth_enabled:
                features, depth_patch, depth_coverage = fuse_native_features(features, self.depth_fusion,
                    image_hw=image.shape[-2:], depth_patch=depth_patch,
                    depth_coverage=depth_coverage, preprocessing=preprocessing)
            native = self.tracker.track_step(frame_idx=state.frame_idx, is_init_cond_frame=first,
                backbone_features_interactive=features.get('interactive'),
                backbone_features_propagation=features['sam2_backbone_out'], image=current_image,
                point_inputs=points, mask_inputs=prompt_masks, gt_masks=None,
                frames_to_add_correction_pt=[], output_dict=state.outputs,
                num_frames=state.num_frames, multiplex_state=state.mux)
            if _MASK_LOSS_RECOMPUTE and torch.is_grad_enabled():
                _drop_recomputable_high_res(native)
            if self.depth_enabled:
                # Keep one shared observation per frame; fuser never rewrites it.
                native['depth_patch'] = depth_patch.detach().clone()
            stages = []
            if self.auxiliary_outputs:
                auxiliary = native.get('aux_object_outputs', [])
                if len(auxiliary) != self.num_decoder_layers-1:
                    raise ValueError('native auxiliary object-token export is incomplete')
                for stage in auxiliary:
                    boxes = predict_reference_boxes(self.tracker.box_head, self.tracker.box_norm,
                        stage['sam_output_token'], native['box_reference'])
                    if self.tracker.clip_boxes:
                        boxes = boxes.clamp(0., 1.)
                    stages.append(dict(queries=stage['sam_output_token'], boxes=boxes,
                        boxes2d=initial_boxes if initial_boxes is not None else boxes,
                        object_score_logits=stage['object_score_logits'],
                        is_initial=first, head_executed=do_3d))
        result = dict(boxes=native['pred_boxes'],
            boxes2d=initial_boxes if initial_boxes is not None else native['pred_boxes'],
            queries=native['sam_output_token'], object_score_logits=native['object_score_logits'],
            mask_logits=native['pred_masks_high_res'], memory=native.get('maskmem_features'),
            obj_ptr=native['obj_ptr'], native_output=native,
            is_initial=first, head_executed=do_3d)
        if self.depth_enabled:
            result.update(depth_patch=depth_patch, depth_coverage=depth_coverage)
        if self.boxer is not None:
            result.update(lift_features=lift_features, lift_depth=lift_depth)
        stages.append(result)
        if do_3d:
            self._lift_stages(stages, intrinsics, image.shape[-2:])
        if self.auxiliary_outputs:
            result['aux_outputs'] = stages[:-1]
        state.outputs['cond_frame_outputs' if first else 'non_cond_frame_outputs'][state.frame_idx] = native
        if self.bounded_history:
            # Native fixed selection only reads the initial conditioning record,
            # recent spatial slots and recent pointers. Keep a conservative
            # horizon that covers both, without changing the native selector.
            stride = 1 if self.tracker.training else self.tracker.memory_temporal_stride_for_eval
            keep = max(self.tracker.max_obj_ptrs_in_encoder, self.tracker.num_maskmem*stride)
            cutoff = state.frame_idx-keep+1
            old = [f for f in state.outputs['non_cond_frame_outputs'] if f < cutoff]
            for frame in old:
                del state.outputs['non_cond_frame_outputs'][frame]
        state.frame_idx += 1
        return result

    @torch.no_grad()
    def track_step(self, image, state, **kwargs):
        if self.training:
            raise ValueError('call eval() before streaming inference')
        return self.step(image, state, **kwargs)

    def forward(self, images, initial_boxes, *, object_ids=None, intrinsics=None,
                camera_valid=None, depth_patches=None, depth_coverage=None, preprocessing=None):
        if images.ndim != 4 or not len(images):
            raise ValueError('a nonempty [T,3,H,W] clip is required')
        for name, value in [('intrinsics', intrinsics), ('camera_valid', camera_valid),
                            ('depth_patches', depth_patches), ('depth_coverage', depth_coverage)]:
            if value is not None and len(value) != len(images):
                raise ValueError(f'{name} must have one entry per frame')
        state = self.new_state(len(initial_boxes), images.device, object_ids, num_frames=len(images))
        encoded = None
        if self.batch_clip_backbone:
            with torch.set_grad_enabled(torch.is_grad_enabled() and (not self.native_frozen or self.depth_enabled)):
                encoded = self.encode_clip(images)
        outputs = []
        for t in range(len(images)):
            def item(value):
                return None if value is None else value[t:t+1]
            outputs.append(self.step(images[t:t+1], state,
                initial_boxes=initial_boxes if t == 0 else None,
                intrinsics=item(intrinsics), camera_valid=None if camera_valid is None else camera_valid[t],
                depth_patch=item(depth_patches), depth_coverage=item(depth_coverage),
                preprocessing=preprocessing, encoded=None if encoded is None else encoded[t]))
        return outputs
