"""WildTrack3D unified model, Stage 2: the tracker's temporal memory on video (frozen ViT), mixed with
the S1 image task (detector + tracker prompt frame) in whole-batch steps.

`UnifiedStream` is the one per-frame tracking path, used both by training (`UnifiedS2Router`, every
frame of a clip with gradients) and by the WT3D benchmark runner (`track_step`, inference): for each
frame the shared ViT runs once (last ``backbone_train_blocks`` blocks trained, 4 as in S1; user
2026-10-11), the shared Boxer lift encodes
[trunk | patch depth | rays] with that frame's depth and camera, and the tracker advances one step
with its 3D readout through the lift (`UnifiedTrackerBranch`, source='tracker').

`UnifiedS2Router` is the Vis4D model boundary for `MixedTaskLoader` batches (one task per global
step on every rank): 'image_detection' runs the unchanged S1 forward (`UnifiedS1.forward`),
'video_3d' streams each clip and returns per-frame tracker outputs for `NativeMaskVideoLoss`.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import os

import torch
from torch import nn

from .model import S1_FROZEN_TRACKER_MODULES


def _depth_for_lift(depth, coverage):
    """Patch depth [T,1,72,72] metres with -1 wherever there is no observation."""
    depth = depth.float()
    valid = torch.isfinite(depth) & (depth > 0)
    if coverage is not None:
        valid &= coverage.float() > 0
    return torch.where(valid, depth, torch.full_like(depth, -1.))


def _snapshot(value, depth=0):
    """Copy of a stream state's containers (namespaces, dicts, lists, plain state objects); tensors and modules
    are shared. A checkpointed step runs on a copy, so its recomputation in the backward pass starts from the
    state as it was before the step, not from the state the later frames left behind."""
    if depth > 6 or isinstance(value, (torch.Tensor, nn.Module, str, bytes, int, float, bool, type(None))):
        return value
    if isinstance(value, dict):
        return type(value)((k, _snapshot(v, depth + 1)) for k, v in value.items())
    if isinstance(value, list):
        return [_snapshot(v, depth + 1) for v in value]
    if isinstance(value, tuple):
        return tuple(_snapshot(v, depth + 1) for v in value)
    if hasattr(value, '__dict__') and not callable(value):
        out = copy.copy(value)
        out.__dict__.update({k: _snapshot(v, depth + 1) for k, v in vars(value).items()})
        return out
    return value


def step_checkpointing():
    """UNIFIED_STEP_CKPT=1: per-frame activation checkpointing of the clip loop (training only). Each frame keeps
    only its inputs and outputs; its activations are recomputed in the backward pass, so the activation memory of
    the tracker no longer grows with the clip length. Same gradients, about one extra forward per frame."""
    return os.environ.get('UNIFIED_STEP_CKPT', '0') == '1'


def _encode_kwargs():
    # only passed when on, so the default call is unchanged
    return {'lazy_necks': True} if lazy_necks() else {}


def lazy_necks():
    """UNIFIED_LAZY_NECKS=1 (memory only): a clip's tracker necks are computed per frame from the kept
    ViT trunk when the frame is tracked (``SharedFeatures.tracker_features``), so with UNIFIED_STEP_CKPT they are
    recomputed in the frame's backward instead of all frames' neck outputs being held for the whole clip."""
    return os.environ.get('UNIFIED_LAZY_NECKS', '0') == '1'


class UnifiedStream:
    """Streaming facade over a UnifiedS1 model with the NativeMask3DTracker step signature."""

    def __init__(self, model):
        self.model = model

    @property
    def training(self):
        return self.model.training

    def eval(self):
        self.model.eval()
        return self

    def new_state(self, num_objects, device, object_ids=None, *, num_frames):
        return self.model.track.new_state(num_objects, device, object_ids, num_frames=num_frames)

    def encode(self, images, depth, coverage, intrinsics, preprocessing=None, depth_full=None, depth_target=True,
               depth_required=False):
        """All frames of a clip at once: (SharedFeatures, LiftEncoding | DepthEncoding). images [T,3,H,W]
        SAM norm; depth / coverage [T,1,72,72] patch means; preprocessing: the clip's centre-pad spec;
        depth_full [T,1,H,W] metres (0 = none) in the same geometry (lingbot: preferred over the 72x72
        cells; frames without a stored map have no depth input)."""
        model = self.model
        if getattr(model.lift, 'kind', 'boxer') == 'lingbot':
            from .lingbot_lift import depth_from_patches, sam_to_imagenet
            hw = tuple(images.shape[-2:])
            padding = (preprocessing or {}).get('padding') if isinstance(preprocessing, dict) else None
            if depth_full is not None:
                full = depth_full.float()
            else:
                full = None if depth is None else depth_from_patches(depth, coverage, hw, padding)
            # lingbot_train: LingBot's own losses on the stored full-resolution maps only (never on the
            # 72x72 cell means)
            # (and only for clips whose depth may supervise it: depth_target False = pseudo depth, e.g. SA-V)
            target = depth_full.float() if model.training and depth_full is not None and depth_target else None
            if full is not None and model.training:
                # WildDet3D's depth policy, drawn once per clip (consistent over its frames)
                full = model.lift.apply_depth_policy(full, model.generator, shared=True, padding=padding,
                                                     no_mono=depth_required)
            from .streams import run_concurrently
            # SAM3.1 ViT and LingBot on two CUDA streams (independent until the 3D readout)
            features, encoding = run_concurrently(
                lambda: model.vision.encode(images, detector=False, **_encode_kwargs()),
                lambda: model.lift.encode(sam_to_imagenet(images), full, intrinsics.float(), hw, padding,
                                          depth_target=target,
                                          train_frames=int(os.environ.get('UNIFIED_LINGBOT_TRAIN_FRAMES', 2))),
                keep=lambda: model.lift._geom_losses)
            if getattr(model.lift, 'readout3d', None) is not None:     # readout 'boxer': SAM3.1 trunk + LingBot depth
                encoding = model.lift.readout_encode(encoding, features.trunk, intrinsics.float(), hw)
            if getattr(model.lift, 'tracker_fusion', None) is not None:   # LingBot latents into the tracker necks
                model.lift.attach_tracker_fusion(features, encoding)
            return features, encoding
        features = model.vision.encode(images, detector=False, **_encode_kwargs())
        if depth is None:
            depth = images.new_full((len(images), 1, 72, 72), -1., dtype=torch.float32)
        else:
            depth = _depth_for_lift(depth, coverage)
        encoding = model.lift.encode(features.trunk, depth, intrinsics.float(), tuple(images.shape[-2:]))
        return features, encoding

    def step(self, image, state, *, initial_boxes=None, intrinsics=None, camera_valid=None, depth_patch=None,
             depth_coverage=None, preprocessing=None, encoded=None, prompt_points=None, prompt_masks=None,
             frame_index=0, memory_gt=None, time_s=None):
        """One causal step. ``encoded`` = (SharedFeatures, LiftEncoding) of a clip and ``frame_index`` the
        frame inside it; without it the frame is encoded here (streaming inference). ``time_s``: the frame's
        timestamp in seconds (used by the 3D memory with UNIFIED_MEM3D_TIME=seconds)."""
        if time_s is not None:
            state.time_s = float(time_s)
        if encoded is not None and self.model.training and torch.is_grad_enabled() and step_checkpointing():
            return self._checkpointed_step(image, state, initial_boxes=initial_boxes, intrinsics=intrinsics,
                                           camera_valid=camera_valid, depth_patch=depth_patch,
                                           depth_coverage=depth_coverage, preprocessing=preprocessing,
                                           encoded=encoded, prompt_points=prompt_points, prompt_masks=prompt_masks,
                                           frame_index=frame_index, memory_gt=memory_gt)
        return self._step(image, state, initial_boxes=initial_boxes, intrinsics=intrinsics,
                          camera_valid=camera_valid, depth_patch=depth_patch, depth_coverage=depth_coverage,
                          preprocessing=preprocessing, encoded=encoded, prompt_points=prompt_points,
                          prompt_masks=prompt_masks, frame_index=frame_index, memory_gt=memory_gt)

    def _checkpointed_step(self, image, state, **kwargs):
        from torch.utils.checkpoint import checkpoint
        before, after = _snapshot(state), {'first': True}

        def run(image):
            local = _snapshot(before)         # the recomputation starts again from the state before the step
            out = self._step(image, local, **kwargs)
            if after.pop('first', False):     # the first (forward) run's state is the one the stream continues with
                after['state'] = local
            return out

        out = checkpoint(run, image, use_reentrant=False, preserve_rng_state=True)
        state.__dict__.clear()
        state.__dict__.update(vars(after['state']))
        # Break the cycle graph -> checkpoint frame -> run closure -> after -> state tensors -> graph: otherwise a
        # clip's whole graph (ViT / LingBot activations kept for the backward) stays alive after its backward until
        # Python's cyclic gc happens to run (measured on a 16-frame clip: 9 GiB of stale ViT block inputs).
        # The recomputation only uses `before`, never `after`.
        after.clear()
        return out

    def _step(self, image, state, *, initial_boxes=None, intrinsics=None, camera_valid=None, depth_patch=None,
              depth_coverage=None, preprocessing=None, encoded=None, prompt_points=None, prompt_masks=None,
              frame_index=0, memory_gt=None):
        if encoded is None:
            K = intrinsics if intrinsics is not None else image.new_tensor(
                [[[1., 0, image.shape[-1]/2], [0, 1., image.shape[-2]/2], [0, 0, 1]]])
            encoded, frame_index = self.encode(image, depth_patch, depth_coverage, K, preprocessing), 0
        features, encoding = encoded
        track = self.model.track
        track.lift_context = (encoding, frame_index)
        extra = {} if memory_gt is None else dict(memory_gt=memory_gt)
        try:
            return track.step(image, state, **extra, initial_boxes=initial_boxes, intrinsics=intrinsics,
                              camera_valid=camera_valid, preprocessing=preprocessing, prompt_points=prompt_points,
                              prompt_masks=prompt_masks,
                              encoded=(image, features.tracker_features(frame_index)))
        finally:
            track.lift_context = None

    @torch.no_grad()
    def track_step(self, image, state, **kwargs):
        if self.model.training:
            raise ValueError('call eval() before streaming inference')
        kwargs.pop('encoded', None)       # runner backbone sharing does not apply: one encode per frame
        return self.step(image, state, **kwargs)

    def clip(self, clip):
        """Training/eval forward of one clip dict (WT3D V2 sample inputs) -> list of per-frame outputs."""
        images = clip['images']
        T = len(images)
        K = clip['intrinsics'].float()
        encoded = self.encode(images, clip.get('depth_patches'), clip.get('depth_coverage'), K, clip.get('preprocessing'),
                              clip.get('depth_full'), clip.get('depth_target', True),
                              clip.get('depth_required', False))
        state = self.new_state(len(clip['initial_boxes']), images.device, clip.get('object_ids'), num_frames=T)
        camera_valid = clip.get('camera_valid')
        gt = clip.get('memory_targets')      # GT 3D boxes for 3D-memory teacher forcing (training)
        outputs = []
        for t in range(T):
            outputs.append(self.step(images[t:t+1], state, initial_boxes=clip['initial_boxes'] if t == 0 else None,
                                     intrinsics=K[t:t+1],
                                     camera_valid=None if camera_valid is None else camera_valid[t],
                                     preprocessing=clip.get('preprocessing'), encoded=encoded, frame_index=t,
                                     memory_gt=None if gt is None else (gt['boxes3d_cam'][t], gt['valid'][t]),
                                     time_s=None if clip.get('timestamps_s') is None else float(clip['timestamps_s'][t])))
        return outputs


class UnifiedS2Router(nn.Module):
    """Vis4D model boundary of S2: whole-batch image or video tasks on one UnifiedS1 model."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.stream = UnifiedStream(model)

    def forward(self, task, inputs=None, image_inputs=None):
        if task == 'image_detection':
            if image_inputs is None:
                raise ValueError('image task requires connected image inputs')
            return {'task': task, 'image_output': self.model(**image_inputs)}
        if task != 'video_3d' or not inputs:
            raise ValueError('expected a nonempty video_3d task batch')
        clips = [self.stream.clip(clip) for clip in inputs]
        result = {'task': task, 'clips': clips}
        geom = self.model.lift.pop_geom_losses() if hasattr(self.model.lift, 'pop_geom_losses') else None
        if geom is not None:
            result['geom_losses'] = geom          # lingbot_train: LingBot's losses of this batch's clips
        if self.training:
            # Backward edge on every rank even when no frame has a camera (no 3D readout).
            lift = self.model.lift
            result['zero_anchor'] = (lift.zero_anchor() if hasattr(lift, 'zero_anchor')
                                     else lift.boxer.input2emb.weight.reshape(-1)[0] * 0)
        return result


def configure_s2_trainable(model, backbone_train_blocks=4):
    """S2 policy on a UnifiedS1 model: S1's (last ``backbone_train_blocks`` ViT blocks, detector, necks,
    tracker heads, lift; text encoder frozen) plus the S1-frozen temporal tracker modules."""
    model.configure_trainable(backbone_train_blocks)
    tracker = model.track.tracker
    for name in S1_FROZEN_TRACKER_MODULES:
        module = getattr(tracker, name, None)
        if isinstance(module, (nn.Module, nn.Parameter)):
            module.requires_grad_(True)
    tracker.backbone.vision_backbone.propagation_convs.requires_grad_(True)
    if hasattr(tracker, 'decoder') and hasattr(tracker.decoder, 'quality_head'):
        tracker.decoder.quality_head.requires_grad_(False)   # pretrained mask-quality selector (as V2)
    return model


def build_unified_s2(*, backbone_train_blocks=4, lift_trunk_grad=True, train_box_head=False, **kwargs):
    """UnifiedS1 (``build_unified_s1`` arguments, e.g. init_checkpoint) wrapped for S2.
    ``lift_trunk_grad``: the lift's image features keep their graph, so the 3D losses also reach the
    trained ViT blocks through the patch tokens (WildDet3D-like; S1 detached them as Boxer does).
    ``train_box_head`` (deprecated): train the tracker's 2D box head. The 3D head is anchored on the
    predicted mask's box, so by default the head is frozen (kept only for checkpoint compatibility)."""
    from .build import build_unified_s1
    model = build_unified_s1(backbone_train_blocks=backbone_train_blocks, **kwargs)
    if getattr(model.lift, 'kind', 'boxer') == 'boxer':
        model.lift.boxer.trunk_grad = bool(lift_trunk_grad)
    elif getattr(model.lift, 'readout3d', None) is not None:
        model.lift.readout3d.boxer.trunk_grad = bool(lift_trunk_grad)
    configure_s2_trainable(model, backbone_train_blocks)
    if not train_box_head:
        model.track.freeze_box_head()
    return UnifiedS2Router(model)


def partition_groups(groups, num_frames, stride, parts):
    """Prompt rows of ``groups`` ({prompt row: (columns, prompts)}) split into ``parts`` lists of similar
    tracking work (rows tracked x (1 + objects)), largest group first onto the lightest part. Deterministic,
    so every rank derives the same split; a part can be empty when there are fewer groups than parts."""
    cost = {p: len(range(p, num_frames, stride)) * (1 + len(c)) for p, (c, _) in groups.items()}
    load, out = [0] * parts, [[] for _ in range(parts)]
    for p in sorted(cost, key=lambda p: (-cost[p], p)):
        k = min(range(parts), key=lambda k: (load[k], k))
        load[k] += cost[p]
        out[k].append(p)
    return [sorted(o) for o in out]


def _unified_runner_class():
    from wilddet3d.eval.track3d.runners import WildTrack3DRunner, runnable_groups
    from wilddet3d.eval.track3d.predictions import empty

    class UnifiedRunner(WildTrack3DRunner):
        """``predict(shared_backbone=True)``: every stored frame is encoded once (ViT + lift with that
        frame's depth) and handed to all prompt groups that score it; the per-group tracker states are
        the same as in the per-group path (SharedVision computes the interactive and propagation necks
        on every frame either way)."""

        def _predict_shared(self, video, *, root=None, frame_stride=1, chunk=64, part=None):
            """part=(k, n): only the k-th of n ``partition_groups`` parts (the other columns stay empty;
            ``pred.meta['part_columns']`` lists the columns this part predicted, see ``merge_parts``)."""
            torch_ = self.torch
            a = video.arrays
            stride = max(1, int(frame_stride))
            group_part = part          # ``part`` is reused below for the frame chunk
            pred = empty(video.video_id, a['frame_index'], video.track_ids, with_bbox2d=True)
            autocast = dict(device_type='cuda', dtype=self.dtype,
                            enabled=self.dtype != torch_.float32 and str(self.device).startswith('cuda'))
            groups = {}
            runnable, skipped = runnable_groups(video)
            if group_part is not None:
                keep = partition_groups(runnable, video.num_frames, stride, group_part[1])[group_part[0]]
                runnable = {p: runnable[p] for p in keep}
            for prompt_row, (columns, prompts) in runnable.items():
                rows = list(range(prompt_row, video.num_frames, stride))
                groups[prompt_row] = dict(columns=columns, rows=set(rows), num_frames=len(rows), state=None,
                                          prompts=prompts, ids=[video.track_ids[c] for c in columns])
            all_rows = sorted(set().union(*(g['rows'] for g in groups.values()))) if groups else []
            stream = self.tracker
            for start in range(0, len(all_rows), chunk):
                part = all_rows[start:start + chunk]
                images, intrinsics, camera_valid, depth, coverage, spec = self._inputs(video, part, root)
                depth_full = getattr(self, 'depth_full', None) if self.use_depth else None   # set by _inputs
                with torch_.inference_mode(), torch_.autocast(**autocast):
                    for k, row in enumerate(part):
                        image = images[k:k+1].to(self.device)
                        K = intrinsics[k:k+1].to(self.device)
                        encoded = stream.encode(image, depth[k:k+1].to(self.device),
                                                coverage[k:k+1].to(self.device), K, spec,
                                                None if depth_full is None else depth_full[k:k+1].to(self.device))
                        for p in [p for p, g in groups.items() if row in g['rows']]:
                            g, first = groups[p], p == row
                            if g['state'] is None:
                                g['state'] = stream.new_state(len(g['columns']), self.device, g['ids'],
                                                              num_frames=g['num_frames'])
                            initial = torch_.from_numpy(g['prompts']).to(self.device) if first else None
                            out = stream.step(image, g['state'], initial_boxes=initial, intrinsics=K,
                                              camera_valid=camera_valid[k], preprocessing=spec,
                                              encoded=encoded, frame_index=0,
                                              time_s=float(video.arrays['timestamp_s'][row]))
                            self._write_step(pred, out, row, g['columns'], first, spec)
            pred.meta = dict(method='wildtrack3d_unified', frame_stride=stride, shared_backbone=True,
                             skipped_tracks=skipped, **self.provenance)
            if group_part is not None:
                pred.meta.update(part=list(group_part),
                                 part_columns=sorted(int(c) for g in groups.values() for c in g['columns']))
            return pred.check()

        def predict_part(self, video, part, *, root=None, frame_stride=1, chunk=64):
            return self._predict_shared(video, root=root, frame_stride=frame_stride, chunk=chunk, part=part)

    return UnifiedRunner


def merge_parts(parts):
    """One prediction from the ``predict_part`` predictions of all n parts of a video: each part's columns
    (``meta['part_columns']``) are copied over the empty prediction; the other fields come from part 0."""
    import copy
    parts = sorted(parts, key=lambda p: p.meta['part'][0])
    n = parts[0].meta['part'][1]
    if [p.meta['part'] for p in parts] != [[k, n] for k in range(n)]:
        raise ValueError(f'incomplete parts {[p.meta["part"] for p in parts]} of {parts[0].video_id}')
    merged = copy.deepcopy(parts[0])
    fields = ('presence_score', 'has_box3d', 'center_cam', 'dimensions', 'R_cam', 'bbox2D')
    for p in parts[1:]:
        cols = p.meta['part_columns']
        for f in fields:
            if getattr(p, f) is not None:
                getattr(merged, f)[:, cols] = getattr(p, f)[:, cols]
    merged.meta = {k: v for k, v in parts[0].meta.items() if k not in ('part', 'part_columns')}
    merged.meta['parts'] = n
    return merged.check()


def unified_runner(model, provenance=None, *, use_depth=True, device='cuda', precision='bf16', full_depth_root=None):
    """WT3D benchmark runner (WildTrack3DRunner interface) over an in-memory UnifiedS1 model.
    full_depth_root (default: env UNIFIED_FULL_DEPTH_ROOT): full-resolution benchmark depth for LingBot."""
    cls = _unified_runner_class()
    runner = cls.__new__(cls)
    runner.torch, runner.device, runner.use_depth = torch, device, bool(use_depth)
    runner.dtype = torch.bfloat16 if precision == 'bf16' else torch.float32
    runner.tracker = UnifiedStream(model).eval()
    runner._verified = set()
    import os
    runner.full_depth_root = full_depth_root or os.environ.get('UNIFIED_FULL_DEPTH_ROOT') or None
    runner.depth_full = None
    runner.provenance = dict(method_model='wildtrack3d_unified', use_depth=bool(use_depth), **(provenance or {}))
    return runner
