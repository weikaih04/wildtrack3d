"""The V2 native-mask tracker with its 3D readout routed through the shared UnifiedLift3D."""
from __future__ import annotations

import os
import warnings

import torch

from wilddet3d.tracking.native_mask_tracker import NativeMask3DTracker


def _point_prompt_tracker_class():
    """V2 tracker that also accepts first-frame point prompts.

    V2's 2D box readout predicts boxes relative to a reference box: the prompt box on
    frame 0, then the box of the previous predicted mask. For a point prompt there is
    no prompt box, so frame 0 uses the box of its own predicted mask (the same
    previous-mask rule V2 uses for every later frame; full image if the mask is empty).
    Box prompts take V2's unchanged path.
    """
    from sam3.model.box_ops import box_xyxy_to_cxcywh
    from training.model.mask_memory_v2 import V2HeadMaskMemoryTrain
    from training.model.sam3_multiplex_train import SAM3MultiplexTrain
    from training.model.box_tracking.geometry import masks_to_boxes

    class PointPromptV2Tracker(V2HeadMaskMemoryTrain):
        def _use_mask_as_output(self, *args, **kwargs):
            # Native mask-as-output returns the projected object pointer as `sam_output_token`.
            # The 3D lift reads the SAM decoder token on every other prompt kind, so keep the
            # decoder token of the internal mask-prompted decoder call instead.
            captured = []
            original = self._forward_sam_heads

            def capture(*a, **k):
                out = original(*a, **k)
                captured.append(out)
                return out
            self._forward_sam_heads = capture
            try:
                out = super()._use_mask_as_output(*args, **kwargs)
            finally:
                del self._forward_sam_heads
            if len(captured) != 1 or 'sam_output_token' not in captured[0]:
                raise RuntimeError('mask prompt did not run the SAM decoder once')
            out['sam_output_token'] = captured[0]['sam_output_token']
            return out

        def track_step(self, **kwargs):
            masks = kwargs.get('mask_inputs')
            if kwargs['frame_idx'] == 0 and masks is not None:
                if kwargs.get('point_inputs') is not None:
                    raise ValueError('use either a mask or a point/box prompt per call')
                out = SAM3MultiplexTrain.track_step(self, **kwargs)
                with torch.no_grad():
                    boxes, valid = masks_to_boxes(masks[:, 0] > 0)
                if not bool(valid.all()):
                    raise ValueError('mask prompts must be non-empty')
                return self.attach_reference_boxes(out, box_xyxy_to_cxcywh(boxes.float()).detach(), initial=True)
            points = kwargs.get('point_inputs')
            corner = points is not None and points['point_labels'].shape[1:] == (2,) and torch.equal(
                points['point_labels'], points['point_labels'].new_tensor([2, 3]).expand_as(points['point_labels']))
            if kwargs['frame_idx'] != 0 or points is None or corner:
                return super().track_step(**kwargs)
            if kwargs.get('mask_inputs') is not None or (points['point_labels'] > 1).any():
                raise ValueError('point prompts use labels 0/1 only and no mask input')
            out = SAM3MultiplexTrain.track_step(self, **kwargs)
            with torch.no_grad():
                boxes, valid = masks_to_boxes(out['pred_masks_high_res'][:, 0] > 0)
                boxes = torch.where(valid[:, None], boxes.float(), boxes.new_tensor([0., 0., 1., 1.]))
            return self.attach_reference_boxes(out, box_xyxy_to_cxcywh(boxes).detach(), initial=True)

    return V2HeadMaskMemoryTrain, PointPromptV2Tracker



MEM3D_REF_FPS = 2.0     # frame rate whose step count the 3D memory's time encoding was trained on


def memory_time(state):
    """Time of the current step for the 3D memory's gap encoding.

    Default (UNIFIED_MEM3D_TIME=steps): the step index, so a gap counts frames whatever their rate.
    UNIFIED_MEM3D_TIME=seconds: the frame's timestamp x MEM3D_REF_FPS, i.e. the step count of a 2 fps stream: at 2 fps
    the encoding is unchanged, at other rates a gap keeps its real duration. Falls back to the step index when the
    stream gives no timestamp."""
    if os.environ.get('UNIFIED_MEM3D_TIME', 'steps') == 'seconds' and getattr(state, 'time_s', None) is not None:
        return float(state.time_s) * MEM3D_REF_FPS
    return state.frame_idx

class UnifiedTrackerBranch(NativeMask3DTracker):
    """NativeMask3DTracker whose final-stage 3D readout is the shared lift (source='tracker').

    Before each step the caller sets `lift_context = (encoding, image_index)`: the
    shared Boxer encoding [B,N,768] of the batch and the index of this frame's image.
    The 3D head reads and decodes from the predicted mask's box (`_anchor_boxes`). The native 2D
    box head (`tracker.box_head`) is deprecated: nothing downstream needs it, and
    `freeze_box_head()` stops its training (its weights stay loadable for old checkpoints).
    """

    def __init__(self, tracker, lift, *, coder_spec=None, **kwargs):
        base, point_class = _point_prompt_tracker_class()
        if type(tracker) is base:
            tracker.__class__ = point_class        # adds behaviour only; same parameters and buffers
        super().__init__(tracker, coder_spec=coder_spec, optional_depth=False, boxer=None, **kwargs)
        if self.auxiliary_outputs:
            raise ValueError('the shared lift reads the final tracker stage only')
        # The lift (and its 3D head) is owned by the unified model; keep plain references here so
        # every parameter is registered exactly once.
        del self._modules['bbox3d_head']
        object.__setattr__(self, 'lift', lift)
        object.__setattr__(self, 'bbox3d_head', lift.head)
        self.box_coder = lift.box_coder
        self.lift_context = None
        self._mem_state = self._mem_gt = None

    def step(self, image, state, *, memory_gt=None, **kwargs):
        """Native step; with the lift's 3D memory (lift.mem3d) the stream ``state`` also carries the
        per-object 3D memory (``state.mem3d``). ``memory_gt`` = (boxes3d [O,10], valid [O]) of this
        frame for memory teacher forcing (training only). With the v4 3D context (``ctx3d`` of the Boxer readout)
        the state also carries ``state.ctx3d`` and ``memory_gt`` feeds its training prior."""
        ctx = self._ctx3d()
        track3d = getattr(self.lift, 'track3d', None)
        if track3d is not None and 'pe' in track3d.modes:
            kwargs = self._with_point_encoding(track3d, image, kwargs)
        if self.lift.mem3d is None and ctx is None and track3d is None:
            return super().step(image, state, **kwargs)
        if self.lift.mem3d is not None and getattr(state, 'mem3d', None) is None:
            state.mem3d = self.lift.mem3d.new_state()
        if ctx is not None and getattr(state, 'ctx3d', None) is None:
            state.ctx3d = ctx.new_state()
        self._mem_state, self._mem_gt = state, memory_gt
        try:
            return super().step(image, state, **kwargs)
        finally:
            self._mem_state = self._mem_gt = None

    def _with_point_encoding(self, track3d, image, kwargs):
        """v5 'pe': the frame's tracker necks (``encoded``) + the patch 3D-point encoding from the LingBot depth of
        this frame (lift_context) and its camera. Frames without encoded features, a camera or depth are unchanged."""
        encoded, K = kwargs.get('encoded'), kwargs.get('intrinsics')
        if encoded is None or K is None or self.lift_context is None:
            return kwargs
        encoding, index = self.lift_context
        depth_map = getattr(encoding, 'depth_map', None)
        if depth_map is None:
            return kwargs
        current, features = encoded
        features = track3d.add_point_encoding(features, depth_map[int(index)].detach(), K[0].detach(),
                                              tuple(image.shape[-2:]))
        return dict(kwargs, encoded=(current, features))

    def _ctx3d(self):
        """The v4 3D context module (Boxer readout or Boxer lift), or None."""
        owner = getattr(self.lift, 'readout3d', None) or self.lift
        return getattr(owner, 'ctx3d', None)

    def freeze_box_head(self):
        """Deprecated 2D box head: keep its parameters (checkpoint compatibility), stop training them."""
        for name in ('box_head', 'box_norm'):
            module = getattr(self.tracker, name, None)
            if module is not None:
                module.requires_grad_(False)

    def _anchor_boxes(self, stage):
        """Normalized xyxy box the 3D head reads and decodes from.

        The prompt box on a box-prompted first frame; otherwise the box of this frame's predicted
        mask. An empty mask falls back to the previous mask's box (the native box reference).
        `anchor_source='head'` (env UNIFIED_3D_ANCHOR=head) restores the deprecated 2D-box-head
        anchor: the head boxes are markedly worse than the mask boxes indoors (ADT/CA-1M
        median IoU with GT 0.16/0.27 vs 0.53/0.56) and the 3D boxes inherited their errors.
        """
        source = getattr(self, 'anchor_source', None) or os.environ.get('UNIFIED_3D_ANCHOR', 'mask')
        if source not in ('mask', 'head'):
            raise ValueError(f'unknown 3D anchor source {source!r}')
        head = stage['boxes2d'].detach()
        prompt_box = stage['is_initial'] and stage['boxes2d'] is not stage['boxes']
        if source == 'head' or prompt_box:
            if source == 'head':
                warnings.warn('the 2D-box-head 3D anchor is deprecated; use the mask anchor',
                              DeprecationWarning, stacklevel=3)
            return head
        from sam3.model.box_ops import box_cxcywh_to_xyxy
        from training.model.box_tracking.geometry import masks_to_boxes
        boxes, valid = masks_to_boxes(stage['mask_logits'][:, 0].detach() > 0)
        reference = stage['native_output'].get('box_reference')
        fallback = box_cxcywh_to_xyxy(reference.detach()).clamp(0, 1) if reference is not None else head
        return torch.where(valid[:, None], boxes.to(head.dtype), fallback.to(head.dtype))

    def _lift_stages(self, stages, intrinsics, image_hw):
        if self.lift_context is None:
            raise RuntimeError('set lift_context=(encoding, image_index) before stepping')
        encoding, image_index = self.lift_context
        stage = stages[-1]
        anchor = self._anchor_boxes(stage)
        stage['anchor2d'] = anchor
        scale = anchor.new_tensor([image_hw[1], image_hw[0], image_hw[1], image_hw[0]], dtype=torch.float32)
        boxes_px = anchor.float() * scale
        index = torch.full((len(boxes_px),), int(image_index), dtype=torch.long, device=boxes_px.device)
        memory, state = self.lift.mem3d, self._mem_state
        # mask_anchor (LingbotLift): depth anchor from the full-resolution depth inside the predicted mask
        wants = getattr(self.lift, 'wants_masks', None)
        extra = dict(masks=stage['mask_logits'][:, 0]) if wants is not None and wants('tracker') else {}
        ctx, step = self._ctx3d(), None
        if ctx is not None and state is not None:
            from .context3d import Context3DStep
            step = Context3DStep(state.ctx3d, state.frame_idx)
            extra['context'] = step
        if memory is None or state is None:
            reg, quality = self.lift.lift(encoding, index, boxes_px, stage['queries'], tuple(image_hw), 'tracker',
                                          **extra)
        else:
            t, mem = memory_time(state), state.mem3d
            read = (lambda q: memory.read(q, mem, t, anchor)) if memory.has_memory(mem) else None
            if not self.training and os.environ.get('UNIFIED_MEM3D_EVAL_OFF') == '1':
                read = None   # inference-only ablation: the 3D memory is written but not read
            reg, quality, h = self.lift.lift(encoding, index, boxes_px, stage['queries'], tuple(image_hw), 'tracker',
                                             memory=read, return_features=True, **extra)
        with torch.autocast(anchor.device.type, enabled=False):
            decoded = self.box_coder.decode(boxes_px, reg.float(), intrinsics[0].float(),
                                            canonicalize=getattr(self, 'canonical_decode', None))
        stage.update(boxes3d=decoded, regression3d=reg, quality3d_logits=quality, quality3d=quality.sigmoid())
        track3d = getattr(self.lift, 'track3d', None)
        if track3d is not None and 'ptr' in track3d.modes and state is not None:
            # v5 'ptr': the object's 3D box on its object pointer before the step's record is stored, so the later
            # frames' memory attention read it (the record is stored by the caller after this readout)
            native = stage['native_output']
            presence = stage['object_score_logits'].detach().reshape(len(anchor), -1)[:, 0].float().sigmoid()
            delta = track3d.pointer_residual(decoded.detach(), quality.detach().float().sigmoid()[:, 0], presence)
            ptr = native['obj_ptr']
            native['obj_ptr'] = ptr + state.mux.mux(delta.to(state.mux.mux_matrix.dtype)).to(ptr.dtype)
            stage['obj_ptr'] = native['obj_ptr']
        if step is not None:
            # v4: store this frame's rotation / size (and point tokens) for the later frames of the stream; a stream
            # that ends here (e.g. single-frame pose samples) is not written
            frames = getattr(state, 'num_frames', None)
            if frames is None or state.frame_idx + 1 < frames:
                with torch.autocast(anchor.device.type, enabled=False):
                    raw = self.box_coder.decode(boxes_px, reg.float(), intrinsics[0].float(), canonicalize=False)
                ctx.write(state.ctx3d, state.frame_idx, boxes=raw, quality=quality.detach().sigmoid()[:, 0],
                          present=stage['object_score_logits'].detach().reshape(len(anchor), -1)[:, 0] > 0,
                          step=step, gt=self._mem_gt)
        if memory is not None and state is not None:
            stage['features3d'] = h   # per-object 3D readout feature (external pose heads read it)
        if memory is not None and state is not None:
            # LingBot + Boxer readout: the memory reads / writes the Boxer encoding (its tokens and patch depth)
            source = encoding.readout if getattr(encoding, 'readout', None) is not None else encoding
            tokens = source.tokens if hasattr(source, 'tokens') else source
            depth = getattr(source, 'depth', None)
            fH = fW = int(round(tokens.shape[1] ** 0.5))
            depth = (depth[image_index, 0] if depth is not None
                     else tokens.new_full((fH, fW), -1., dtype=torch.float32))
            memory.write(mem, t, h=h, boxes=decoded, anchors=anchor, quality=quality.detach().sigmoid()[:, 0],
                         present=stage['object_score_logits'].detach().reshape(len(anchor), -1)[:, 0] > 0,
                         tokens=tokens[image_index], depth=depth, mask_logits=stage['mask_logits'],
                         K=intrinsics[0], patch=float(image_hw[0]) / depth.shape[-2], gt=self._mem_gt,
                         geo=None if step is None else step.geo)
