"""Strict native-mask initialization and opt-in Vis4D Phase A/B model factory."""
import re
from pathlib import Path

import torch
from torch import nn

from wilddet3d.tracking.native_mask_tracker import NativeMask3DTracker
from wilddet3d.tracking.depth_memory import DepthLinear
from .build import coder_spec, load_image_initialization
from .task_router import WildTrackTaskRouter


class NativeMaskTaskRouter(WildTrackTaskRouter):
    def __init__(self, video_model, image_model=None):
        super().__init__(video_model, image_model)
        # Empty-camera ranks still have a backward edge, without zero gradients
        # on otherwise unused head weights that would enable AdamW decay.
        self.task_anchor = nn.Parameter(torch.zeros(()))

    def _zero_anchor(self):
        return self.task_anchor*0


def configure_native_mask_phase(router, phase='head', backbone_train_blocks=0):
    if phase not in ('head', 'temporal'):
        raise ValueError('native-mask V2 phase must be head or temporal')
    video = router.video_model
    video.tracker.requires_grad_(False)
    video.bbox3d_head.requires_grad_(True)
    video.native_frozen = phase == 'head'
    if phase == 'temporal':
        video.tracker.requires_grad_(True)
        video.tracker.backbone.requires_grad_(False)
        if backbone_train_blocks:
            # Like WildDet3D (backbone_freeze_blocks=28 of 32): train the last N ViT
            # blocks; patch embedding, ln_pre and earlier blocks stay frozen.
            blocks = video.tracker.backbone.vision_backbone.trunk.blocks
            if not 0 < backbone_train_blocks <= len(blocks):
                raise ValueError('backbone_train_blocks out of range')
            for block in blocks[-backbone_train_blocks:]:
                block.requires_grad_(True)
    elif backbone_train_blocks:
        raise ValueError('backbone_train_blocks applies to the temporal phase only')
    if getattr(video, 'boxer', None) is not None:
        video.boxer.requires_grad_(True)
    if video.depth_fusion is not None:
        video.depth_fusion.requires_grad_(True)
        for module in video.tracker.transformer.encoder.modules():
            if isinstance(module, DepthLinear):
                module.depth_proj.requires_grad_(True)
    router.phase = phase
    return router.train()


HEAD_BRANCHES = ('reg_branches', 'conf_branches', 'project_rays', 'prompt_camera')


def copy_wilddet3d_head(video_head, checkpoint):
    """Copy (never tie) the LAST WildDet3D 3D-head branches into the video head.

    WildDet3D has one branch per detector decoder stage; the video head has one per
    supervised tracker stage (1 when only the final output is supervised). The last
    ``n`` source branches initialize the ``n`` video branches. Every video-head
    parameter must be covered with an identical shape.
    """
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    for key in ('state_dict', 'model'):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    prefix = next((p for p in ('bbox3d_head.', 'model.bbox3d_head.', 'module.bbox3d_head.')
                   if any(k.startswith(p) for k in state)), None)
    if prefix is None:
        raise ValueError('checkpoint has no bbox3d_head weights')
    source = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    count = len(video_head.reg_branches)
    total = 1 + max(int(k.split('.')[1]) for k in source if k.startswith('reg_branches.'))
    if total < count:
        raise ValueError('source head has fewer stages than the video head')
    target = video_head.state_dict()
    loaded = {}
    for name in target:
        branch, index, rest = name.split('.', 2)
        if branch not in HEAD_BRANCHES:
            raise ValueError(f'unexpected video-head parameter {name}')
        src = f'{branch}.{total - count + int(index)}.{rest}'
        if src not in source or source[src].shape != target[name].shape:
            raise ValueError(f'WildDet3D head mismatch for {name} <- {src}')
        loaded[name] = source[src].detach().clone().to(target[name].dtype)
    video_head.load_state_dict(loaded, strict=True)
    return dict(checkpoint=str(Path(checkpoint).resolve()), source_stages=total,
                copied_stages=list(range(total - count, total)), tensors=len(loaded))


# Warm start into the Boxer-lift architecture from a checkpoint trained with the
# memory depth residual and the camera-prompt head. Every difference must be one of
# these explicit cases; anything else stays a strict-load error.
BOXER_DROPPED = ('.depth_proj.', 'video_model.depth_fusion.', 'video_model.bbox3d_head.project_rays.',
                 'video_model.bbox3d_head.prompt_camera.')
BOXER_NEW = ('video_model.boxer.',)


def adapt_state_for_model(state, model_keys):
    """Return (state, report): DepthLinear '.base.' renamed, dropped/new keys listed."""
    model_keys = set(model_keys)
    adapted, renamed, dropped = {}, [], []
    for key, value in state.items():
        if key in model_keys:
            adapted[key] = value
            continue
        # Depth-memory wrappers: DepthLinear keeps the projection under '.base.',
        # CheckpointableLayer keeps each encoder layer under '.core.'.
        plain = re.sub(r'(\.encoder\.layers\.\d+)\.core\.', r'\1.', key.replace('_proj.base.', '_proj.'))
        if plain != key and plain in model_keys:
            adapted[plain] = value; renamed.append(key)
        elif any(tag in key for tag in BOXER_DROPPED):
            dropped.append(key)
        else:
            raise ValueError(f'unexpected checkpoint key for this architecture: {key}')
    new = sorted(model_keys - set(adapted))
    unexplained = [k for k in new if not k.startswith(BOXER_NEW)]
    if unexplained:
        raise ValueError(f'model keys missing from checkpoint: {unexplained[:5]}')
    return adapted, dict(renamed=len(renamed), dropped=len(dropped), new=len(new))


def build_native_mask_router(student_checkpoint, *, phase='head', image_model=None,
                             image_init_checkpoint=None, canonical_rotation=True,
                             random_slots_training=False, image_auxiliary_3d=False,
                             optional_depth=True, auxiliary_outputs=False,
                             video_head_init_checkpoint=None, compile_backbone=False,
                             batch_clip_backbone=False, init_weights=None, backbone_train_blocks=0,
                             boxer=None):
    from training.model.mask_memory_v2 import V2HeadMaskMemoryTrain, _student_state, reference_policy_from_state
    path = Path(student_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    state = _student_state(str(path))
    if reference_policy_from_state(state) != 'previous_mask':
        raise ValueError('expected the trained native-mask previous-reference checkpoint')
    tracker = V2HeadMaskMemoryTrain(image_size=1008, multiplex_count=16, num_maskmem=7,
        checkpoint_path=None, freeze_image_encoder=True, reference_policy='previous_mask', clip_boxes=True,
        prob_to_use_pt_input_for_train=1., prob_to_use_box_input_for_train=1.,
        prob_to_use_pt_input_for_eval=1., prob_to_use_box_input_for_eval=1.,
        num_frames_to_correct_for_train=1, num_frames_to_correct_for_eval=1,
        rand_init_cond_frames_for_train=False, rand_init_cond_frames_for_eval=False)
    tracker.load_state_dict(state, strict=True)
    del state
    if image_init_checkpoint is not None:
        if image_model is None:
            raise ValueError('image checkpoint requires the image model')
        load_image_initialization(image_model, image_init_checkpoint)
    if image_auxiliary_3d:
        if image_model is None:
            raise ValueError('image auxiliary supervision requires an image model')
        image_model.decoder_auxiliary_3d = True
        image_model.sam3.export_auxiliary_queries = True
    spec = dict(canonical_rotation=canonical_rotation) if image_model is None else coder_spec(image_model.bbox3d_head.box_coder)
    if spec['canonical_rotation'] != canonical_rotation:
        raise ValueError('image/video coder canonicalization differs')
    video = NativeMask3DTracker(tracker, coder_spec=spec, random_slots_training=random_slots_training,
                               optional_depth=optional_depth, auxiliary_outputs=auxiliary_outputs,
                               batch_clip_backbone=batch_clip_backbone, boxer=boxer)
    if compile_backbone:
        # Frozen image encoder only; per-frame tracker recurrence stays eager.
        tracker.backbone.forward_image = torch.compile(tracker.backbone.forward_image, dynamic=False)
    head_init = (copy_wilddet3d_head(video.bbox3d_head, video_head_init_checkpoint)
                 if video_head_init_checkpoint is not None else None)
    router = configure_native_mask_phase(NativeMaskTaskRouter(video, image_model), phase,
                                         backbone_train_blocks=backbone_train_blocks)
    weights_init = None
    if init_weights is not None:
        # Warm start (e.g. temporal phase from a head-phase run): model weights only,
        # strict; optimizer/sampler state and phase come from the new run.
        checkpoint = torch.load(init_weights, map_location='cpu', weights_only=False)
        state = {k[6:]: v for k, v in checkpoint['state_dict'].items() if k.startswith('model.')}
        report = None
        if set(state) != set(router.state_dict()):
            state, report = adapt_state_for_model(state, router.state_dict().keys())
            missing, unexpected = router.load_state_dict(state, strict=False)
            if unexpected or any(not k.startswith(BOXER_NEW) for k in missing):
                raise ValueError('adapted warm start is not exact')
        else:
            router.load_state_dict(state, strict=True)
        weights_init = dict(checkpoint=str(Path(init_weights).resolve()), global_step=checkpoint.get('global_step'),
                            **({'adapted': report} if report else {}))
        del checkpoint, state
    router.initialization = dict(student_checkpoint=str(path.resolve()),
        architecture='wildtrack3d_native_mask_v2', memory_source='native_predicted_mask', memory_channels=256,
        reference_policy='previous_mask', image_size=1008, multiplex_count=16, num_maskmem=7,
        clip_boxes=True, coder=coder_spec(video.box_coder), decoder_layers=video.num_decoder_layers,
        auxiliary_outputs=bool(auxiliary_outputs), head_branches=video.bbox3d_head.num_pred_layer,
        optional_depth=bool(optional_depth),
        depth_policy='optional_original_frame_centerpad_patch_depth',
        memory_depth_channels=1 if optional_depth else 0,
        depth_encoding='log1p_camera_z_over_1m_missing_zero',
        depth_fusion='reused_fixed_identity_zero_init_residual',
        head_owner='independent_video_head',
        head_path='boxer_lift_detached_features_patch_depth_rays' if boxer else 'native_selected_mask_token',
        random_slots_training=bool(random_slots_training), image_auxiliary_3d=bool(image_auxiliary_3d),
        image_init_checkpoint=image_init_checkpoint, pointer_horizon='native_declared_clip_length',
        video_head_init=head_init or 'random', compile_backbone=bool(compile_backbone),
        **({'boxer': dict(boxer)} if boxer else {}),
        **({'backbone_train_blocks': int(backbone_train_blocks)} if backbone_train_blocks else {}),
        **({'init_weights': weights_init} if weights_init else {}))
    return router
