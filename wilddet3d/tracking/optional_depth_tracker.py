"""Causal RGB + explicit shared patch-depth tracking; no learned depth backbone.

Every frame retains an immutable FP32 patch-depth channel alongside SAM's
existing learned memory. All object groups read that channel in every memory
attention layer. Predicted 3D boxes are NOT written into the depth map.
"""
from __future__ import annotations

import torch
from torch import nn

from wilddet3d.depth.optional_depth import OptionalDepthFusion, patch_rays
from .depth_memory import extend_memory_attention, depth_state_view, commit_depth_state, detach_state


class OptionalDepthBoxTracker(nn.Module):
    """Takes ownership of a loaded RGB box student; inherit weights BEFORE wrapping.

    One state per video, one current frame per step. Optional 3D lifting reuses
    WildDet's regression branches and camera-coordinate box coder. New weights
    require post-training; loading a 2D student does not yield trained 3D boxes.
    """
    def __init__(self, tracker, *, depth_dropout=0.5, predict_3d=True,
                 temporal_pe_mode='streaming_fixed_horizon', detach_box_anchor=False,
                 coder_spec=None, random_slots_training=False, auxiliary_outputs=True, ray_downsample=16):
        super().__init__()
        if temporal_pe_mode not in ('legacy_clip', 'streaming_fixed_horizon'):
            raise ValueError('unsupported pointer temporal PE mode')
        self.tracker = tracker
        self.predict_3d = predict_3d
        self.temporal_pe_mode = temporal_pe_mode
        self.detach_box_anchor = bool(detach_box_anchor)
        self.auxiliary_outputs = bool(auxiliary_outputs)
        self.ray_downsample = int(ray_downsample)
        if self.ray_downsample < 1:
            raise ValueError('ray_downsample must be positive')
        self.num_decoder_layers = len(tracker.decoder.transformer.layers)
        self.random_slots_training = bool(random_slots_training)
        self.depth_fusion = OptionalDepthFusion(tracker.hidden_dim, with_rays=False,
                                               depth_dropout=depth_dropout)
        extend_memory_attention(tracker.memory_attention)
        if predict_3d:
            from wilddet3d.head import Det3DHead, Det3DCoder
            dim = tracker.hidden_dim
            self.box_coder = Det3DCoder(**(coder_spec or {}))
            # Same head implementation as image, independent parameters at every stage.
            self.bbox3d_head = Det3DHead(
                embed_dims=dim, num_decoder_layer=self.num_decoder_layers, as_two_stage=False,
                box_coder=self.box_coder, use_camera_prompt=True, use_depth_prompt=False)
        # Match the loaded student's mode without unfreezing/reinitializing it.
        self.train(tracker.training)

    def new_state(self, num_objects, device, object_ids=None, **kwargs):
        return self.tracker.new_state(num_objects, device, object_ids, **kwargs)

    @staticmethod
    def detach_state(state):
        return detach_state(state)

    def step_features(self, image, pos, state, *, image_hw, intrinsics=None,
                      depth=None, depth_valid=None, padding=None, initial_boxes=None,
                      memory_boxes=None, memory_presence=None, depth_patch=None,
                      depth_coverage=None, preprocessing=None, camera_valid=None):
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("one stream/frame per state; image must be [1,C,H,W]")
        if pos.shape != image.shape:
            raise ValueError("image and positional feature grids must match")
        if state.entries and state.entries[-1]['image'].shape != image.shape:
            raise ValueError("feature grid changed; reset state for a new resolution")
        # Validate all geometry before the state is advanced.
        do_3d = self.predict_3d and (intrinsics is not None if camera_valid is None else bool(camera_valid))
        if do_3d:
            patch_rays(intrinsics, image, image_hw)
            k = intrinsics.float()
            if (not torch.allclose(k[:, 2], k.new_tensor([0., 0., 1.]).expand(len(k), 3), atol=1e-6, rtol=0)
                    or not torch.allclose(k[:, (0, 1), (1, 0)], torch.zeros_like(k[:, (0, 1), (1, 0)]), atol=1e-6, rtol=0)):
                raise ValueError('3D head requires zero-skew pinhole intrinsics')
        depth_patch, coverage = self.depth_fusion.prepare(
            image, depth, depth_valid, image_hw=image_hw, padding=padding,
            depth_patch=depth_patch, coverage=depth_coverage, preprocessing=preprocessing)
        fused = self.depth_fusion.fuse_patch(image, depth_patch, image_hw=image_hw)
        temporary = depth_state_view(state, self.tracker.hidden_dim)
        out = self.tracker.step_features(fused, pos, temporary, initial_boxes=initial_boxes,
                                        memory_boxes=memory_boxes, memory_presence=memory_presence,
                                        return_intermediate=self.training and self.auxiliary_outputs)
        boxes2d = initial_boxes if out['is_initial'] else out['boxes']
        result = dict(**out, boxes2d=boxes2d, depth_patch=depth_patch,
                      depth_coverage=coverage, head_executed=do_3d)
        auxiliary = out.get('aux_outputs', [])
        stages = [dict(stage, boxes2d=initial_boxes if out['is_initial'] else stage['boxes'],
                       head_executed=do_3d, is_initial=out['is_initial']) for stage in auxiliary]
        stages.append(result)
        if do_3d:
            self._lift_stages(stages, intrinsics, image_hw)
        if auxiliary:
            result['aux_outputs'] = stages[:-1]
        # Only after a successful frame, commit the bounded bank selected by SAM.
        commit_depth_state(state, temporary, depth_patch)
        return result

    def _lift_stages(self, stages, intrinsics, image_hw):
        from wilddet3d.head.stages import predict_box3d_stages
        head = self.bbox3d_head
        # One object is one prompt group. No extra attention across tracked objects.
        queries = [stage['queries'].unsqueeze(1) for stage in stages]
        # Final-only readout uses the head's last branch (one branch when deep supervision is off).
        layer_ids = list(range(head.num_pred_layer)) if len(stages) > 1 else [head.num_pred_layer-1]
        rays = head.get_camera_embeddings(intrinsics.float(), image_hw, self.ray_downsample)
        rays = rays.expand(queries[0].shape[0], -1, -1)
        predictions = predict_box3d_stages(head, queries, rays, layer_ids=layer_ids)
        for stage, prediction in zip(stages, predictions):
            reg, quality = prediction['regression3d'][:, 0], prediction['quality3d_logits'][:, 0]
            anchor = stage['boxes2d'].detach() if self.detach_box_anchor else stage['boxes2d']
            with torch.autocast(anchor.device.type, enabled=False):
                boxes_px = anchor.float() * anchor.new_tensor(
                    [image_hw[1], image_hw[0], image_hw[1], image_hw[0]], dtype=torch.float32)
                decoded = self.box_coder.decode(boxes_px, reg.float(), intrinsics[0].float(),
                                                canonicalize=getattr(self, 'canonical_decode', None))
            stage.update(boxes3d=decoded, regression3d=reg, quality3d_logits=quality,
                         quality3d=quality.sigmoid())

    def step(self, image, state, *, intrinsics=None, depth=None, depth_valid=None,
             padding=None, initial_boxes=None, memory_boxes=None, memory_presence=None,
             depth_patch=None, depth_coverage=None, preprocessing=None, camera_valid=None):
        """RGB uses the existing SAM student's normalization; only current frame."""
        if image.ndim != 4 or image.shape[:2] != (1, 3):
            raise ValueError("step consumes exactly one RGB frame [1,3,H,W]")
        if image.shape[-2:] != (self.tracker.image_size, self.tracker.image_size):
            raise ValueError("RGB resolution must match the restored SAM checkpoint")
        features, pos = self.tracker.encode_images(image)
        return self.step_features(features, pos, state, intrinsics=intrinsics,
                                  image_hw=image.shape[-2:], depth=depth, depth_valid=depth_valid,
                                  padding=padding, initial_boxes=initial_boxes,
                                  memory_boxes=memory_boxes, memory_presence=memory_presence,
                                  depth_patch=depth_patch, depth_coverage=depth_coverage,
                                  preprocessing=preprocessing, camera_valid=camera_valid)

    @torch.no_grad()
    def track_step(self, *args, **kwargs):
        """Bounded-memory inference; call eval() first."""
        if self.training:
            raise ValueError("call eval() before track_step")
        return self.step(*args, **kwargs)

    def forward(self, images, initial_boxes, *, depths=None, depth_valid=None,
                intrinsics=None, object_ids=None, depth_patches=None, depth_coverage=None,
                camera_valid=None, preprocessing=None):
        """Differentiable causal clip interface; depths/valid are lists or [T,...].

        A fresh state is created per clip. The data caller can represent an
        entire missing video or a contiguous gap with None entries. Depth GT
        is never used implicitly. Use detach_state for explicit truncated BPTT.
        """
        if images.ndim != 4 or len(images) == 0:
            raise ValueError("images must be a nonempty [T,3,H,W] clip")
        for name, value in (("depths", depths), ("depth_valid", depth_valid), ("intrinsics", intrinsics),
                            ('depth_patches', depth_patches), ('depth_coverage', depth_coverage),
                            ('camera_valid', camera_valid)):
            if value is not None and len(value) != len(images):
                raise ValueError(f"{name} must contain one entry per frame")
        num_frames = len(images) if self.temporal_pe_mode == 'legacy_clip' else None
        state = self.new_state(len(initial_boxes), images.device, object_ids, num_frames=num_frames,
                               random_slots=self.training and self.random_slots_training)
        outputs = []
        for t in range(len(images)):
            def item(value):
                if value is None or value[t] is None:
                    return None
                x = value[t]
                return x.unsqueeze(0)
            outputs.append(self.step(images[t:t+1], state, intrinsics=item(intrinsics),
                                     depth=item(depths), depth_valid=item(depth_valid),
                                     depth_patch=item(depth_patches), depth_coverage=item(depth_coverage),
                                     preprocessing=preprocessing if depth_patches is not None else None,
                                     camera_valid=None if camera_valid is None else camera_valid[t],
                                     initial_boxes=initial_boxes if t == 0 else None))
        return outputs
