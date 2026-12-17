"""Build the SAM3.1 detector + tracker pair that shares one vision backbone."""
from __future__ import annotations

import os
from pathlib import Path

from ..paths import ws

import torch
from torch import nn

# Parameters of the unified-head switches (UnifiedLift3D): absent from checkpoints trained without them.
HEAD_NEW = ('depth_residual.', 'pool2emb.', 'box_bias_scale', 'mask_bias_scale', 'mask2emb.', 'ctx3d.')
# Optional Boxer-readout modules a checkpoint may hold while the model being built leaves them out
OPTIONAL_READOUT = ('depth2emb.', 'boxdepth2emb.', 'dense_depth_head.', 'scale_mlp.') + HEAD_NEW


def adapt_readout_state(state, own, prefix=''):
    """A checkpoint's Boxer readout tensors for a model built with fewer of them: drops optional modules the model
    does not have and, for token_depth=False, Boxer's patch-depth column of input2emb (column feat_dim)."""
    out = {}
    for k, v in state.items():
        sub = k[len(prefix):] if k.startswith(prefix) else None
        if sub is not None and sub.startswith(OPTIONAL_READOUT) and k not in own:
            continue
        if sub == 'boxer.input2emb.weight' and k in own and v.shape[1] == own[k].shape[1] + 1:
            feat = v.shape[1] - 1 - 6          # [feat | depth | 6 rays]
            v = torch.cat([v[:, :feat], v[:, feat + 1:]], 1)
        out[k] = v
    return out
# SAM 3.1 release checkpoint and the mask-memory tracker checkpoint (the 2D tracker both stages start from)
SAM31 = os.environ.get('WT3D_SAM31_CKPT') or ws('sam3.1-training/checkpoints/sam3.1_multiplex.pt')
STUDENT = os.environ.get('WT3D_TRACKER_CKPT') or ws('sam3.1-training/outputs/native_mask_v2_aligned/'
                                                    'self_teacher_full_3epochs/checkpoints/checkpoint_30.pt')


class _NoVision(nn.Module):
    """Placeholder for the detector's own (deleted) vision neck; features come from SharedVision."""

    def forward(self, *args, **kwargs):
        raise RuntimeError('the detector vision backbone is shared; call SharedVision.encode')


def model_only():
    """WT3D_MODEL_ONLY=1: build the architecture only and read no pretrained file (SAM 3.1, tracker, image-stage
    and readout checkpoints); every weight then comes from the trained checkpoint loaded afterwards. Used for
    inference and evaluation of a trained model (wilddet3d.tracker.WildTrack3D.from_checkpoint, eval_s2_ckpt.py).
    LingBot-Depth is still built from its public Hugging Face release (its architecture comes with the weights)."""
    return os.environ.get('WT3D_MODEL_ONLY') == '1'


def build_tracker(student_checkpoint=STUDENT):
    """The V2 native-mask tracker (SAM3.1 multiplex + 2D box head), strict load."""
    from training.model.mask_memory_v2 import V2HeadMaskMemoryTrain, _student_state, reference_policy_from_state
    # WT3D_TRACKER_CKPT=none: build the same tracker without its initial weights. Only valid when a unified init_checkpoint replaces them (checked in
    # build_unified_s1); never for building a model from SAM 3.1 alone.
    state = None
    if str(student_checkpoint) != 'none':
        state = _student_state(str(Path(student_checkpoint)))
        if reference_policy_from_state(state) != 'previous_mask':
            raise ValueError('expected the native-mask previous-reference student checkpoint')
    tracker = V2HeadMaskMemoryTrain(image_size=1008, multiplex_count=16, num_maskmem=7,
        checkpoint_path=None, freeze_image_encoder=True, reference_policy='previous_mask', clip_boxes=True,
        prob_to_use_pt_input_for_train=1., prob_to_use_box_input_for_train=1.,
        prob_to_use_pt_input_for_eval=1., prob_to_use_box_input_for_eval=1.,
        num_frames_to_correct_for_train=1, num_frames_to_correct_for_eval=1,
        rand_init_cond_frames_for_train=False, rand_init_cond_frames_for_eval=False)
    if state is not None:
        tracker.load_state_dict(state, strict=True)
    return tracker


def detector_state(checkpoint=SAM31):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=True)
    ckpt = ckpt.get('model', ckpt)
    return {k[len('detector.'):]: v for k, v in ckpt.items() if k.startswith('detector.')}


def build_detector(checkpoint=SAM31, *, enable_segmentation=True, keep_vision=False):
    """SAM3.1 detector heads (text encoder, geometry encoder, encoder/decoder, scoring, seg head).

    Loads every `detector.*` tensor strictly except the vision neck, whose trunk and
    detector convs are owned by the tracker's tri-neck (bitwise the same SAM3.1
    tensors). With keep_vision=True the stand-alone dual neck is kept (reference only).
    """
    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(checkpoint_path=None, load_from_HF=False, device='cpu', eval_mode=False,
                                   enable_segmentation=enable_segmentation, enable_inst_interactivity=False)
    if checkpoint is None:      # model_only(): the weights come from a trained checkpoint
        if not keep_vision:
            model.backbone.vision_backbone = _NoVision()
            model.backbone.scalp = 0
        return model
    state = detector_state(checkpoint)
    vision = 'backbone.vision_backbone.'
    own = model.state_dict()
    load = {k: v for k, v in state.items() if k in own}
    skipped = sorted(k for k in state if k not in own)
    allowed_skip = (vision + 'interactive_convs.', vision + 'propagation_convs.') + (
        () if enable_segmentation else ('segmentation_head.',))
    if any(not k.startswith(allowed_skip) for k in skipped):
        bad = [k for k in skipped if not k.startswith(allowed_skip)]
        raise ValueError(f'unexpected SAM3.1 detector tensors: {bad[:5]}')
    missing = sorted(k for k in own if k not in load)
    # The dual neck has a 4th (0.5x) level that SAM3.1 lacks; it is scalped (unused).
    allowed = [k for k in missing if k.startswith(vision + 'convs.3.')]
    other = [k for k in missing if k not in allowed and not (not enable_segmentation and 'segmentation_head' in k)]
    if other:
        raise ValueError(f'SAM3.1 checkpoint misses detector tensors: {other[:5]}')
    model.load_state_dict(load, strict=False)
    if not keep_vision:
        model.backbone.vision_backbone = _NoVision()
        model.backbone.scalp = 0
    return model


def build_unified_s1(*, sam31_checkpoint=SAM31, student_checkpoint=STUDENT, backbone_train_blocks=4,
                     seed=0, roi2det3d=None, eval_3d_conf_weight=0.5, use_presence_score=True,
                     enable_segmentation=True, focal_jitter=0.0, eval_depth_modes=None,
                     depth_policy=(0.7, 0.2), depth_tokens=False, depth_query=False, dense_depth=False, init_checkpoint=None,
                     memory3d='off', scale_head=False, depth_backend='boxer', memory_position='after',
                     fusion_init='zero', wilddet3d_checkpoint=None, lingbot_fp32=True, lingbot_train=False,
                     lingbot_box_query=False, lingbot_readout='wilddet3d', readout_init=None,
                     readout_latents=False, depth_anchor=False, source_pool=False, source_drop=0.0,
                     box_attn_bias=False, box_attn_bias_init=1.0, tracker_fusion=False, mask_anchor='off',
                     latent_align=False, detector_fusion=True, token_depth=True, mask_cond='off',
                     geo_points='off', rot_prior='off', geo_memory=False, rot_prior_noise=(0.5, 10.0, 0.1),
                     tracker3d='off'):
    """Unified S1 model from SAM3.1 (ViT, necks, detector) + the native-mask student (tracker).

    init_checkpoint: a unified S1 Lightning checkpoint whose model weights initialise this model (no
    optimizer / schedule state). Only the optional lift depth pathways / dense depth head / 3D memory
    may be missing from it. memory3d: 'off' | 'summary' | 'points' | 'scene' (wilddet3d/unified/memory3d.py).
    scale_head: relative 3D head + one metric log scale per image (UnifiedLift3D, MoGe-2 style).
    depth_backend: 'boxer' (UnifiedLift3D: Boxer lift + 72x72 patch depth) | 'lingbot' (LingbotLift:
    WildDet3D's LingBot-Depth + early fusion into the detector FPN + Det3DHead branch 0; frozen LingBot,
    head and LingBot from ``wilddet3d_checkpoint`` unless ``init_checkpoint`` is already a lingbot
    model; the fusion layer zero-initialised or WildDet3D's (``fusion_init``); 3D memory read at
    ``memory_position`` 'after' the depth prompt or 'before' the camera prompt).
    depth_anchor / source_pool / source_drop / box_attn_bias(_init): the unified-head switches of the Boxer
    lift (UnifiedLift3D; with depth_backend=lingbot only for lingbot_readout=boxer). All off by default.
    tracker_fusion (depth_backend=lingbot): LingBot latents also into the tracker necks (zero-init fusion).
    mask_anchor 'off' | 'tracker' | 'all' (lingbot + boxer readout + depth_anchor): the depth anchor from LingBot's
    full-resolution depth inside the predicted mask (tracker objects / also detector queries).
    latent_align (lingbot): LingBot latents of centre-padded images resampled to their own pixels (WildDet3D's repad
    pastes the content token grid without resampling: up to ~300 px off on 16:9 frames).
    detector_fusion (lingbot): LingBot latents into the detector FPN (WildDet3D's early fusion); False keeps SAM3.1
    purely 2D. token_depth (boxer readout): Boxer's raw patch-depth column in the readout's input tokens.
    mask_cond 'off' | 'bias' | 'emb' | 'both' (boxer readout): the object's predicted 2D mask as a condition of
    the 3D readout (cross-attention bias / shape embedding of the query; UnifiedLift3D).
    geo_points 'off' | 'pointnet2', rot_prior 'off' | 'residual', geo_memory, rot_prior_noise (P(GT prior), sigma
    degrees, P(flip)): the v4 3D context of tracked objects (wilddet3d/unified/context3d.py; Boxer readout / lift).
    tracker3d 'off' | 'pe' | 'ptr' | 'pe,ptr' (lingbot): 3D into the tracker's own memory (wilddet3d/unified/tracker3d.py).
    """
    head_opts = dict(depth_anchor=bool(depth_anchor), source_pool=bool(source_pool), source_drop=float(source_drop),
                     box_attn_bias=bool(box_attn_bias), box_attn_bias_init=float(box_attn_bias_init),
                     mask_cond=str(mask_cond), geo_points=str(geo_points), rot_prior=str(rot_prior),
                     geo_memory=bool(geo_memory), rot_prior_noise=tuple(float(x) for x in rot_prior_noise))
    if not detector_fusion and depth_backend != 'lingbot':
        raise ValueError('detector_fusion=False needs depth_backend=lingbot')
    if latent_align and depth_backend != 'lingbot':
        raise ValueError('latent_align needs depth_backend=lingbot')
    if mask_anchor != 'off' and depth_backend != 'lingbot':
        raise ValueError('mask_anchor needs depth_backend=lingbot (the full-resolution LingBot depth)')
    if tracker3d != 'off' and depth_backend != 'lingbot':
        raise ValueError('tracker3d needs depth_backend=lingbot (the full-resolution LingBot depth)')
    if tracker_fusion and depth_backend != 'lingbot':
        raise ValueError('tracker_fusion needs depth_backend=lingbot (the LingBot latents)')
    head_on = (head_opts['depth_anchor'] or head_opts['source_pool'] or head_opts['source_drop'] > 0
               or head_opts['box_attn_bias'] or head_opts['mask_cond'] != 'off' or head_opts['geo_points'] != 'off'
               or head_opts['rot_prior'] != 'off' or head_opts['geo_memory'])
    if head_opts['mask_cond'] != 'off' and depth_backend != 'lingbot':
        raise ValueError('mask_cond is wired for depth_backend=lingbot with the Boxer readout')
    from .model import UnifiedS1
    from .lift3d import UnifiedLift3D
    only = model_only()
    if not only and str(student_checkpoint) == 'none' and not init_checkpoint:
        raise ValueError('WT3D_TRACKER_CKPT=none needs a unified init_checkpoint (UNIFIED_INIT) holding the tracker')
    tracker = build_tracker('none' if only else student_checkpoint)
    detector = build_detector(None if only else sam31_checkpoint, enable_segmentation=enable_segmentation)
    # The seg head's activation checkpointing costs 3% step time and no measurable memory here.
    detector.use_act_checkpoint_seg_head = False
    if depth_backend == 'lingbot':
        if dense_depth or scale_head or ((depth_tokens or depth_query) and lingbot_readout != 'boxer'):
            raise ValueError('the Boxer depth pathways / dense depth / scale head do not exist with depth_backend=lingbot'
                             ' (depth_tokens / depth_query: only with lingbot_readout=boxer)')
        if head_on and lingbot_readout != 'boxer':
            raise ValueError('the unified-head switches exist only for the Boxer readout (lingbot_readout=boxer)')
        from .lingbot_lift import LingbotLift
        lift = LingbotLift(head_opts=head_opts, memory3d=memory3d, memory_position=memory_position, depth_policy=depth_policy,
                           lingbot_fp32=lingbot_fp32, lingbot_train=lingbot_train, box_query=lingbot_box_query,
                           readout=lingbot_readout, readout_depth_tokens=depth_tokens, readout_depth_query=depth_query,
                           readout_latents=readout_latents, tracker_fusion=tracker_fusion, mask_anchor=mask_anchor,
                           latent_align=latent_align, detector_fusion=detector_fusion,
                           readout_token_depth=token_depth, tracker3d=tracker3d)
    elif depth_backend == 'boxer':
        lift = UnifiedLift3D(depth_tokens=depth_tokens, depth_query=depth_query, dense_depth=dense_depth,
                             memory3d=memory3d, scale_head=scale_head, **head_opts)
    else:
        raise ValueError(f'unknown depth_backend {depth_backend!r}')
    model = UnifiedS1(detector, tracker, lift=lift, backbone_train_blocks=backbone_train_blocks, seed=seed,
                     roi2det3d=roi2det3d, eval_3d_conf_weight=eval_3d_conf_weight,
                     use_presence_score=use_presence_score, focal_jitter=(float(focal_jitter), 0.15),
                     eval_depth_modes=eval_depth_modes, depth_policy=tuple(float(p) for p in depth_policy))
    if only:
        return model
    lingbot_init = False
    if init_checkpoint:
        lingbot_init = load_unified_weights(model, init_checkpoint)
    if depth_backend == 'lingbot' and not lingbot_init:
        from .lingbot_lift import load_wilddet3d_depth, WILDDET3D_CKPT
        load_wilddet3d_depth(lift, wilddet3d_checkpoint or WILDDET3D_CKPT, fusion_init=fusion_init)
    if getattr(lift, 'readout3d', None) is not None:
        if readout_init:
            load_readout_weights(lift, readout_init)
        elif not getattr(lift, '_readout_loaded', False):
            raise ValueError('lingbot_readout=boxer needs readout_init (a Boxer-backend checkpoint) unless '
                             'init_checkpoint already holds the Boxer readout')
    return model


def load_readout_weights(lift, path):
    """readout 'boxer': the Boxer lift (``lift.*`` of a depth_backend=boxer unified S1 / S2 checkpoint) into
    ``lift.readout3d``. Only the optional depth pathways may be missing from it."""
    state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    state = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
    if state and all(k.startswith('model.') for k in state):
        state = {k[len('model.'):]: v for k, v in state.items()}
    if any(k.startswith('lift.backend.') for k in state):
        raise ValueError(f'{path} is a depth_backend=lingbot checkpoint, not a Boxer lift')
    sub = {k[len('lift.'):]: v for k, v in state.items() if k.startswith('lift.') and not k.startswith('lift.mem3d.')}
    sub = adapt_readout_state(sub, lift.readout3d.state_dict())
    missing, unexpected = lift.readout3d.load_state_dict(sub, strict=False)
    bad = [k for k in missing if not k.startswith(('depth2emb.', 'boxdepth2emb.') + HEAD_NEW)]
    if bad or unexpected:
        raise ValueError(f'{path}: readout missing {bad[:5]} ({len(bad)}), unexpected {unexpected[:5]} ({len(unexpected)})')
    print(f'[UnifiedS1] Boxer readout from {path}: {len(sub)} tensors, new {missing}', flush=True)


def load_unified_weights(model, path):
    """Model weights of a unified S1 / S2 Lightning checkpoint. Returns True when the checkpoint already
    holds a LingbotLift (lift.backend.*); a Boxer checkpoint loaded into a lingbot model contributes
    everything except its lift (the SAM3.1 ViT, necks, detector, seg head and tracker)."""
    state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
    state = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
    if state and all(k.startswith('model.') for k in state):    # S2 checkpoint: UnifiedS2Router(model)
        state = {k[len('model.'):]: v for k, v in state.items()}
    lingbot_model = getattr(model.lift, 'kind', 'boxer') == 'lingbot'
    lingbot_state = any(k.startswith('lift.backend.') for k in state)
    if lingbot_state and not lingbot_model:
        raise ValueError(f'{path} is a depth_backend=lingbot checkpoint; build the model with depth_backend=lingbot')
    if lingbot_model and not lingbot_state:
        dropped = [k for k in state if k.startswith('lift.')]
        state = {k: v for k, v in state.items() if not k.startswith('lift.')}
        print(f'[UnifiedS1] {path}: dropped {len(dropped)} Boxer lift tensors (depth_backend=lingbot)', flush=True)
    # The latent placement flag describes the run being built (latent_align), not the initialisation.
    state.pop('lift.latent_align_flag', None)
    own = model.state_dict()
    if lingbot_model and lingbot_state:
        state = adapt_readout_state(state, own, 'lift.readout3d.')
        if getattr(model.lift, 'fusion', None) is None:      # detector_fusion=False: drop the checkpoint's fusion
            state = {k: v for k, v in state.items() if not k.startswith('lift.fusion.')}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if getattr(model.lift, 'mem3d', None) is None:      # e.g. a v3 checkpoint (points memory) into a v4 model
        dropped = [k for k in unexpected if k.startswith('lift.mem3d.')]
        if dropped:
            print(f'[UnifiedS1] {path}: unused 3D memory tensors (UNIFIED_MEM3D=off): {len(dropped)}', flush=True)
        unexpected = [k for k in unexpected if not k.startswith('lift.mem3d.')]
    if getattr(model.lift, 'readout3d', None) is not None:
        object.__setattr__(model.lift, '_readout_loaded', any(k.startswith('lift.readout3d.') for k in state))
    if lingbot_model and not lingbot_state:
        new = ('lift.',)
    elif lingbot_model:
        new = ('lift.mem3d.', 'lift.box2emb.', 'lift.readout3d.', 'lift.latent2emb.',   # readout3d covers HEAD_NEW
               'lift.tracker_fusion.', 'lift.track3d.', 'lift.latent_align_flag')
        if getattr(model.lift, 'readout3d', None) is not None:
            # a LingBot-readout checkpoint into the Boxer readout: its head branch 0 / tracker projection go unused
            unused = [k for k in unexpected if k.startswith(('lift.head.', 'lift.token2emb.'))]
            if unused:
                print(f'[UnifiedS1] {path}: unused LingBot-readout head tensors: {len(unused)} {sorted({k.split(".")[1] for k in unused})}', flush=True)
            unexpected = [k for k in unexpected if not k.startswith(('lift.head.', 'lift.token2emb.'))]
    else:
        new = ('lift.depth2emb.', 'lift.boxdepth2emb.', 'lift.dense_depth_head.', 'lift.mem3d.', 'lift.scale_mlp.') + tuple(
            'lift.' + k for k in HEAD_NEW)
    bad = [k for k in missing if not k.startswith(new)]
    if bad or unexpected:
        raise ValueError(f'{path}: missing {bad[:5]} ({len(bad)}), unexpected {unexpected[:5]} ({len(unexpected)})')
    print(f'[UnifiedS1] initialised from {path}; new tensors: {len(missing)}', flush=True)
    if missing:     # the names, so an eval report can show nothing outside the lift was left uninitialised
        print(f'[UnifiedS1] new tensor prefixes: {sorted({".".join(k.split(".")[:2]) for k in missing})}', flush=True)
    return lingbot_state
