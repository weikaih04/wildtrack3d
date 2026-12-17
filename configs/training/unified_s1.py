"""WildTrack3D unified S1: image pre-training of SAM3.1 detector + tracker prompt frame + shared 3D lift.

Design: docs/WILDTRACK3D_UNIFIED_S1.md. Data = WildDet3D stage-2 mixture with stage-3
prompt modes; WildDet3D transforms without random scale (flip only); Waymo camera-Z
depth (WildDet3D issue #24); nuScenes-mini benchmark images removed.

Run from a directory whose `data/` is WildDet3D's data layout (data/wilddet3d_full).
Env: UNIFIED_EPOCHS (12), UNIFIED_SAMPLES_PER_GPU (4), UNIFIED_WORKERS (4), UNIFIED_LR (1e-4),
UNIFIED_BACKBONE_TRAIN_BLOCKS (4), UNIFIED_TRACKER_WEIGHT (1.0), UNIFIED_MINI (0: full data),
UNIFIED_ACCUMULATE (1), UNIFIED_GLOBAL_BATCH (0 | N: images per optimizer step; sets samples/GPU), UNIFIED_DATA (mix | omni3d: Omni3D only, like WildDet3D stage 1),
UNIFIED_TRACKER (1 | 0: no tracker prompt-frame objects, detector + 3D lift only),
UNIFIED_DEPTH_POLICY (0.5,0.1: P(no depth), P(masked depth); the rest gets full depth),
UNIFIED_DEPTH_TOKENS / UNIFIED_DEPTH_QUERY (0 | 1: optional lift depth pathways),
UNIFIED_DENSE_DEPTH (0 | 1: dense per-patch log-depth head on the lift encoding) and
UNIFIED_DENSE_DEPTH_WEIGHT (1.0: its L1 log-depth loss weight), UNIFIED_CONSTANT_LR (0 | 1: no LR step decay),
UNIFIED_EVAL_DEPTH_MODES (rgb,depth; also depth_dc: missing patches filled by LingBot-Depth completion),
UNIFIED_INIT (unified S1 checkpoint: model weights only), UNIFIED_DEPTH_LR_MULT (1.0: LR multiplier
of the depth pathways), UNIFIED_DEPTH_LOSS_WEIGHT (1.0: log-depth L1 weight of the detector and tracker
3D losses), UNIFIED_LIFT_LR_MULT (1.0: LR multiplier of the 3D lift), UNIFIED_HEADS_LR_MULT (0 = off | m: detector + tracker heads at m x, ViT/necks 0.1x), UNIFIED_WARMUP (1 | 0: no LR warmup), UNIFIED_WARMUP_STEPS (1000 optimizer steps), UNIFIED_EPOCH_STEPS (0 | N: an epoch is N
steps, e.g. a short fine-tune that still ends with the Omni3D evaluation),
UNIFIED_DEPTH_BACKEND (boxer | lingbot: WildDet3D's depth conditioning, wilddet3d/unified/lingbot_lift.py;
default depth policy then 0.7,0.2), UNIFIED_MEM3D_POSITION (after | before: lingbot 3D-memory read position),
UNIFIED_FUSION_INIT (zero | wilddet3d: lingbot early-fusion init), UNIFIED_LINGBOT_FP32 (1 | 0: LingBot in fp32),
UNIFIED_LINGBOT_TRAIN (0 | 1: train LingBot's last 3 blocks + decoder with its own losses, as WildDet3D).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import types


def _vis4d_zoo_without_registry():
    """vis4d.zoo/__init__ imports every model zoo entry, incl. bdd100k (not installed).
    WildDet3D's config helpers only need vis4d.zoo.base; register the package path
    without running its __init__."""
    if 'vis4d.zoo' not in sys.modules:
        import vis4d
        package = types.ModuleType('vis4d.zoo')
        package.__path__ = [os.path.join(os.path.dirname(vis4d.__file__), 'zoo')]
        sys.modules['vis4d.zoo'] = package


_vis4d_zoo_without_registry()

from vis4d.config import class_config
from vis4d.config.typing import DataConfig, ExperimentConfig
from vis4d.data.data_pipe import DataPipe
from vis4d.data.io import FileBackend
from vis4d.data.io.hdf5 import HDF5Backend
from vis4d.data.transforms.base import compose
from vis4d.data.transforms.to_tensor import ToTensor
from vis4d.zoo.base import get_default_cfg, get_inference_dataloaders_cfg

from lightning.pytorch.callbacks import ModelCheckpoint
from vis4d.engine.callbacks import LoggingCallback
from configs.base.connector import get_wilddet3d_data_connector_cfg
from configs.base.data import wilddet3d_test_collate_fn
from configs.training.video_3d import wt3d_data
from configs.base.dataset.cubifyanything import get_ca1m_train_cfg
from configs.base.dataset.foundationpose import get_foundationpose_train_cfg
from configs.base.dataset.in_the_wild import get_in_the_wild_train_cfg
from configs.base.dataset.omni3d import get_omni3d_test_cfg, get_omni3d_train_cfg
from configs.base.dataset.threeeed import get_threeeed_train_cfg
from configs.base.dataset.waymo import get_waymo_train_cfg
from configs.base.loss import get_wilddet3d_loss_cfg
from configs.base.model import get_wilddet3d_hyperparams_cfg
from configs.base.optim import get_wilddet3d_optim_cfg
from configs.base.pl import get_pl_cfg
from wilddet3d.data.samplers import build_train_dataloader_with_ratios
from wilddet3d.head import Det3DCoder, RoI2Det3D
from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
from wilddet3d.unified.build import build_unified_s1
from wilddet3d.unified.collate import unified_train_collate_fn
from wilddet3d.unified.loss import UnifiedS1Loss
from wilddet3d.unified.sav_frames import SavFramesAsImages
from wilddet3d.unified.wt3d_frames import WT3DFramesAsImages
from wilddet3d.unified.pose_train import PoseFramesAsImages, build_unified_pose
from wilddet3d.paths import ws

EXPERIMENT_NAME = 'wildtrack3d_unified_s1'
EVAL_MODES = tuple(os.environ.get('UNIFIED_EVAL_DEPTH_MODES', 'rgb,depth').split(','))
DEPTH_BACKEND = os.environ.get('UNIFIED_DEPTH_BACKEND', 'boxer')
SHAPE = (1008, 1008)
from wilddet3d.paths import WORKSPACE   # $WT3D_WORKSPACE, default the repository root
MASK_ROOT = 'data/masks'
MASK_FILES_COCO_OBJ365 = {
    'coco/train': [f'{MASK_ROOT}/lvis/lvis_v1_train.json', f'{MASK_ROOT}/coco/annotations/instances_train2017.json'],
    'coco/val': [f'{MASK_ROOT}/lvis/lvis_v1_val.json', f'{MASK_ROOT}/coco/annotations/instances_val2017.json'],
    'obj365/train': f'{MASK_ROOT}/obj365/obj365_train_with_masks.json',
    'obj365/val': f'{MASK_ROOT}/obj365/obj365_val_with_masks.json',
}
# WildDet3D stage-2 mixture scaled to 1 - SAV_FRACTION, plus video frames as images from the
# WT3D-Video splits WILDTRACK_WT3D_SPLITS (default sav/train; UNIFIED_SAV_FRACTION, default 0.10);
# one epoch = one pass over Omni3D. UNIFIED_SAV_LEGACY=1 reads SA-V with the pre-WT3D manifest
# reader instead (SAV below), as s1_v2 was trained.
WILDDET3D_PROPORTIONS = [0.80, 0.03, 0.02, 0.01, 0.01, 0.06, 0.05, 0.02]
SAV_LEGACY = dict(manifest=ws('outputs/full47k_20261006/train_valid.jsonl'),
           rgb_root=ws('data/sa-v'),
           cache_root=ws('data/sav_3d_tracking_patch72_fp32_v1'),
           native_depth_root=ws('data/sav_native_depth_centerpad_v2_6fps/native_depth'))


def _env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def _walk(node):
    """Yield every ConfigDict / dict inside a config tree."""
    if isinstance(node, dict) or hasattr(node, 'items'):
        yield node
        for value in list(node.values()):
            yield from _walk(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk(value)


def _no_random_scale(cfg):
    n = 0
    for node in _walk(cfg):
        if str(node.get('class_path', '')).endswith('GenResizeParameters'):
            node['init_args']['scales'] = [1.0, 1.0]
            n += 1
    if not n:
        raise ValueError('no GenResizeParameters found to fix')
    return cfg


def _dataset_init_args(cfg, class_suffix):
    found = [node['init_args'] for node in _walk(cfg)
             if str(node.get('class_path', '')).endswith(class_suffix) and 'init_args' in node]
    if not found:
        raise ValueError(f'no dataset {class_suffix} in config')
    return found


def image_samples_per_gpu():
    """UNIFIED_GLOBAL_BATCH (images per optimizer step, e.g. 128 as WildDet3D stages 2/3) fixes the global batch:
    samples/GPU = global / (UNIFIED_GPUS x UNIFIED_ACCUMULATE). Unset: UNIFIED_SAMPLES_PER_GPU (4)."""
    total = _env('UNIFIED_GLOBAL_BATCH', 0, int)
    if not total:
        return _env('UNIFIED_SAMPLES_PER_GPU', 4, int)
    split = _env('UNIFIED_GPUS', 8, int) * _env('UNIFIED_ACCUMULATE', 1, int)
    if total % split:
        raise ValueError(f'UNIFIED_GLOBAL_BATCH={total} is not divisible by GPUs x accumulation = {split}')
    return total // split


def get_config() -> ExperimentConfig:
    config = get_default_cfg(exp_name=os.environ.get('UNIFIED_RUN', EXPERIMENT_NAME),
                             work_dir=os.environ.get('UNIFIED_WORK_DIR') or ws('outputs/unified_s1/runs'))
    config.use_checkpoint = True
    epochs = _env('UNIFIED_EPOCHS', 12, int)
    params = get_wilddet3d_hyperparams_cfg(
        num_epochs=epochs, samples_per_gpu=image_samples_per_gpu(),
        workers_per_gpu=_env('UNIFIED_WORKERS', 4, int), base_lr=_env('UNIFIED_LR', 1e-4, float),
        # max(1, ...): a 1-epoch run must not decay the LR at step 0.
        # UNIFIED_CONSTANT_LR=1: no step decay (milestones after the last epoch).
        step_1=epochs + 1 if _env('UNIFIED_CONSTANT_LR', 0, int) else max(1, epochs // 2),
        step_2=epochs + 2 if _env('UNIFIED_CONSTANT_LR', 0, int) else max(1, (3 * epochs) // 4),
        nms=True, nms_iou_threshold=0.6, score_threshold=0.05)
    params.accumulate_grad_batches = _env('UNIFIED_ACCUMULATE', 1, int)

    box_coder = class_config(Det3DCoder, canonical_rotation=True)
    # UNIFIED_POSE_SPLITS (comma list of WT3D split dirs, e.g. Omni6DPose sope_train): category-level 9D pose
    # fine-tuning (wilddet3d/unified/pose_train.py) - only these frames, always mask-prompted, full-rotation targets
    # with a symmetry-aware rotation loss in the tracker branch, the 3D losses reaching the trained ViT blocks (S2),
    # UNIFIED_MEM3D for loading 3D-memory checkpoints, detector 3D loss scaled by UNIFIED_DET_3D_SCALE (default 0:
    # its targets are W<=L / yaw folded).
    pose_splits = [x for x in os.environ.get('UNIFIED_POSE_SPLITS', '').split(',') if x]
    config.model = class_config(
        build_unified_pose if pose_splits else build_unified_s1,
        **(dict(memory3d=_env('UNIFIED_MEM3D', 'off')) if pose_splits else {}),
        backbone_train_blocks=_env('UNIFIED_BACKBONE_TRAIN_BLOCKS', 4, int),
        roi2det3d=class_config(RoI2Det3D, box_coder=box_coder, nms=True, class_agnostic_nms=False,
                               iou_threshold=0.6, score_threshold=_env('UNIFIED_EVAL_SCORE_THR', 0.0, float)),
        # Inference-time ranking (no effect on training), as the released WildDet3D: score threshold 0.0, presence
        # score not multiplied in, 3D-conf weight 0.5 (override WILDDET3D_CONF_WEIGHT, wilddet3d/model.py).
        # Omni3D text AP, RGB: 30.0 with the old 0.05 / presence-on ranking -> 32.7 (docs/INFERENCE.md).
        # Old ranking: UNIFIED_EVAL_SCORE_THR=0.05 UNIFIED_EVAL_PRESENCE=1.
        eval_3d_conf_weight=0.5, use_presence_score=bool(_env('UNIFIED_EVAL_PRESENCE', 0, int)),
        focal_jitter=_env('UNIFIED_FOCAL_JITTER', 0.0, float),   # ray-input focal ±15%; off by default
        eval_depth_modes=EVAL_MODES,
        # Training depth input per image: P(none), P(60-90% patches masked); the rest is full depth.
        # 0.5 / 0.1 gives depth more often than WildDet3D's 0.7 / 0.2;
        # s1_v2 was trained with UNIFIED_DEPTH_POLICY=0.7,0.2.
        depth_policy=tuple(float(p) for p in _env('UNIFIED_DEPTH_POLICY', '0.7,0.2' if DEPTH_BACKEND == 'lingbot'
                                                  else '0.5,0.1').split(',')),
        # 'boxer' (Boxer lift + 72x72 patch depth) | 'lingbot' (WildDet3D: frozen LingBot-Depth + early fusion
        # into the detector FPN + Det3DHead branch 0; wilddet3d/unified/lingbot_lift.py; WildDet3D policy 0.7/0.2)
        depth_backend=DEPTH_BACKEND,
        memory_position=_env('UNIFIED_MEM3D_POSITION', 'after'),       # lingbot: memory read after the depth prompt
        fusion_init=_env('UNIFIED_FUSION_INIT', 'zero'),               # lingbot: zero | wilddet3d
        lingbot_fp32=_env('UNIFIED_LINGBOT_FP32', 1, int) == 1,
        # UNIFIED_LINGBOT_TRAIN=1: train LingBot as WildDet3D does (blocks 21-23 + decoder/heads, own losses)
        lingbot_train=_env('UNIFIED_LINGBOT_TRAIN', 0, int) == 1,
        # UNIFIED_LINGBOT_BOX_QUERY=1: per-object 2D box + box depth statistics into head branch 0 (zero-init MLP)
        lingbot_box_query=_env('UNIFIED_LINGBOT_BOX_QUERY', 0, int) == 1,
        # UNIFIED_LINGBOT_READOUT=boxer: LingBot unchanged, per-object 3D readout = the Boxer lift (s2_v1's head;
        # its depth input is LingBot's depth map; UNIFIED_DEPTH_TOKENS / _QUERY as for the Boxer backend),
        # initialised from UNIFIED_READOUT_INIT (a Boxer-backend checkpoint's lift)
        lingbot_readout=_env('UNIFIED_LINGBOT_READOUT', 'wilddet3d'),
        readout_init=_env('UNIFIED_READOUT_INIT', '') or None,
        # UNIFIED_READOUT_LATENTS=1: LingBot's latents also into the Boxer readout's input tokens (zero-init)
        readout_latents=_env('UNIFIED_READOUT_LATENTS', 0, int) == 1,
        # UNIFIED_TRACKER_FUSION=1 (lingbot): LingBot's latents also into the tracker's interactive / propagation
        # necks (own zero-init EarlyDepthFusionLingbot, lift.tracker_fusion), not only the detector FPN
        tracker_fusion=_env('UNIFIED_TRACKER_FUSION', 0, int) == 1,
        # UNIFIED_MASK_ANCHOR=tracker|all (lingbot, boxer readout, UNIFIED_DEPTH_ANCHOR=1): depth anchor = median of
        # LingBot's full-resolution depth inside the predicted mask (tracker objects / also detector queries)
        mask_anchor=_env('UNIFIED_MASK_ANCHOR', 'off'),
        # UNIFIED_LATENT_ALIGN=1 (lingbot): LingBot latents of centre-padded (non-square) images resampled to their own
        # pixels; WildDet3D's repad pastes the content token grid unscaled (misplaced by up to ~300 px on 16:9)
        # (default on since 2026-10-22; checkpoints trained before have the old placement: evaluate them with
        # scripts/unified/eval_s2_ckpt.py, which reads the placement from the checkpoint)
        latent_align=_env('UNIFIED_LATENT_ALIGN', 1 if DEPTH_BACKEND == 'lingbot' else 0, int) == 1,
        # UNIFIED_DETECTOR_FUSION=0 (lingbot): no LingBot latents in the detector FPN (SAM3.1 purely 2D);
        # UNIFIED_TOKEN_DEPTH=0 (boxer readout): no raw patch-depth column in the readout's input tokens.
        # The minimal depth conditioning = DETECTOR_FUSION=0 TOKEN_DEPTH=0 DEPTH_TOKENS=0
        # DEPTH_QUERY=0 + READOUT_LATENTS=1 + DEPTH_ANCHOR=1 (MASK_ANCHOR=all): latents into the readout tokens and
        # the explicit depth as the anchor the head predicts a delta from.
        detector_fusion=_env('UNIFIED_DETECTOR_FUSION', 1, int) == 1,
        token_depth=_env('UNIFIED_TOKEN_DEPTH', 1, int) == 1,
        # UNIFIED_MASK_COND=off|bias|emb|both (lingbot, boxer readout): the object's predicted 2D mask as a condition
        # of the 3D readout - cross-attention bias towards the mask cells / mask shape in the box added to the query
        mask_cond=_env('UNIFIED_MASK_COND', 'off'),
        # v4 3D context of tracked objects (wilddet3d/unified/context3d.py), all off by default:
        # UNIFIED_GEO_POINTS=pointnet2 PointNet++ point tokens from the full-resolution depth inside the mask;
        # UNIFIED_ROT_PRIOR=residual rotation / size as a residual of the object's previous prediction (=refine: of the
        # frame's own absolute prediction, with the previous one as input), trained with
        # UNIFIED_ROT_PRIOR_NOISE 'P(GT prior),sigma deg,P(flip)'; UNIFIED_GEO_MEMORY=1 past frames' point tokens
        geo_points=_env('UNIFIED_GEO_POINTS', 'off'),
        rot_prior=_env('UNIFIED_ROT_PRIOR', 'off'),
        geo_memory=_env('UNIFIED_GEO_MEMORY', 0, int) == 1,
        rot_prior_noise=tuple(float(x) for x in _env('UNIFIED_ROT_PRIOR_NOISE', '0.5,10,0.1').split(',')),
        # v5: UNIFIED_TRACKER3D=pe,ptr puts 3D into the tracker's own memory - patch 3D-point encodings
        # on the tracker necks ('pe') and the predicted 3D box on the stored object pointer ('ptr'); zero-init
        tracker3d=_env('UNIFIED_TRACKER3D', 'off'),
        # Unified-head switches of the Boxer lift / readout (wilddet3d/unified/lift3d.py), all off by default:
        # UNIFIED_DEPTH_ANCHOR=1 object depth = box median depth x exp(zero-init residual);
        # UNIFIED_SOURCE_POOL=1 box-pooled encoder tokens into the query; UNIFIED_SOURCE_DROP=p drops the
        # detector / tracker token term per object in training; UNIFIED_BOX_ATTN_BIAS=1 learnable box-indicator
        # bias in the cross-attention (init UNIFIED_BOX_ATTN_BIAS_INIT).
        depth_anchor=_env('UNIFIED_DEPTH_ANCHOR', 0, int) == 1,
        source_pool=_env('UNIFIED_SOURCE_POOL', 0, int) == 1,
        source_drop=_env('UNIFIED_SOURCE_DROP', 0.0, float),
        box_attn_bias=_env('UNIFIED_BOX_ATTN_BIAS', 0, int) == 1,
        box_attn_bias_init=_env('UNIFIED_BOX_ATTN_BIAS_INIT', 1.0, float),
        # Optional depth pathways of the 3D lift (wilddet3d/unified/lift3d.py); s1_v2 has none.
        depth_tokens=_env('UNIFIED_DEPTH_TOKENS', 0, int) == 1,
        depth_query=_env('UNIFIED_DEPTH_QUERY', 0, int) == 1,
        # Dense depth head on the lift encoding (per-patch log depth, GT depth supervision).
        dense_depth=_env('UNIFIED_DENSE_DEPTH', 0, int) == 1,
        # Model weights only (fresh optimizer / LR schedule), e.g. to fine-tune s1_v2 with depth pathways.
        init_checkpoint=_env('UNIFIED_INIT', '') or None)

    from wilddet3d.unified.build import model_only
    if model_only():            # inference / evaluation of a trained checkpoint: the model alone, no data
        return config.value_mode()

    # ------------------------------------------------------------------ data
    mini = _env('UNIFIED_MINI', 0, int)
    hdf5, files = class_config(HDF5Backend), class_config(FileBackend)
    common = dict(shape=SHAPE, use_mini_dataset=bool(mini), mini_dataset_size=max(mini, 1))
    omni3d_train = get_omni3d_train_cfg(data_root='data/omni3d', data_backend=hdf5, **common)
    _, _, registry, _ = wt3d_data(WORKSPACE)
    for args in _dataset_init_args(omni3d_train, 'nuScenes'):
        # nuScenes-mini benchmark scenes: the registry's exclude_image_names.
        args['exclude_image_basenames'] = registry
    ca1m = get_ca1m_train_cfg(data_root='data/cubifyanything', data_backend=hdf5, cache_as_binary=True, **common)
    waymo = get_waymo_train_cfg(data_root='data/waymo', train_datasets=('Waymo_train',), data_backend=hdf5,
                                cache_as_binary=True, **common)
    for args in _dataset_init_args(waymo, 'WaymoDataset'):
        args['depth_path_replace'] = ('/depth/', '/depth_camz/')   # camera Z, not LiDAR range
    eed_det = get_threeeed_train_cfg(data_root='data/3eed', train_datasets=('3EED_det_train',), data_backend=hdf5,
                                     cache_as_binary=True, **common)
    eed_ref = get_threeeed_train_cfg(data_root='data/3eed', train_datasets=('3EED_ref_train',), data_backend=hdf5,
                                     cache_as_binary=True, **common)
    fp = get_foundationpose_train_cfg(data_root='data/foundationpose', train_datasets=('FoundationPose_train',),
                                      data_backend=hdf5, cache_as_binary=True, **common)
    itw = get_in_the_wild_train_cfg(data_root='data/in_the_wild', train_dataset='InTheWild_v3_train_human',
                                    data_backend=files, cache_as_binary=True, depth_confidence_threshold=128,
                                    mask_annotation_files=MASK_FILES_COCO_OBJ365, **common)
    v3det = get_in_the_wild_train_cfg(data_root='data/in_the_wild', train_dataset='InTheWild_v3_v3det_human',
                                      data_backend=files, cache_as_binary=True, depth_confidence_threshold=128,
                                      **common)
    datasets = [_no_random_scale(d) for d in (omni3d_train, ca1m, waymo, eed_det, eed_ref, fp, itw, v3det)]
    sav_fraction = _env('UNIFIED_SAV_FRACTION', 0.10, float)
    proportions = [p * (1 - sav_fraction) for p in WILDDET3D_PROPORTIONS]
    if pose_splits:
        datasets, proportions, sav_fraction = [class_config(
            PoseFramesAsImages, splits=pose_splits, root=str(Path(pose_splits[0]).parents[2]),   # <root>/wt3d_v1/<dataset>/<split>
            max_objects=16, full_depth_root=os.environ.get('UNIFIED_FULL_DEPTH_ROOT') or None,
            sampling_fps=_env('UNIFIED_FRAMES_FPS', 6, float), any_steps=_env('UNIFIED_POSE_ANY_STEPS', 360, int))], [1.0], 0.0
    elif _env('UNIFIED_DATA', 'mix') == 'omni3d':   # Omni3D only, like WildDet3D stage 1
        datasets, proportions, sav_fraction = datasets[:1], [1.0], 0.0
    elif _env('UNIFIED_DATA', 'mix') != 'mix':
        raise ValueError('UNIFIED_DATA must be mix or omni3d')
    if sav_fraction > 0:
        if _env('UNIFIED_SAV_LEGACY', 0, int):
            # Held-out SA-V benchmark videos are already excluded from this manifest.
            frames = class_config(SavFramesAsImages, **SAV_LEGACY, hflip_probability=0.5, max_objects=16)
        else:     # the registry check runs at construction: any held-out video is an error
            splits, root, registry, _ = wt3d_data(WORKSPACE)
            # UNIFIED_FULL_DEPTH_ROOT: the frame's full-resolution depth map instead of the 72x72 cells.
            # Training splits store full depth on the 2 fps grid only, so the frame grid defaults to 2 fps then
            # (UNIFIED_FRAMES_FPS; 6 fps frames off that grid would read as no depth).
            full_root = os.environ.get('UNIFIED_FULL_DEPTH_ROOT') or None
            frames = class_config(WT3DFramesAsImages, splits=splits, root=root, registry=registry,
                                  hflip_probability=0.5, max_objects=16, full_depth_root=full_root,
                                  sampling_fps=_env('UNIFIED_FRAMES_FPS', 2 if full_root else 6, float))
        datasets.append(frames)
        proportions.append(sav_fraction)
    data = DataConfig()
    data.train_dataloader = class_config(
        build_train_dataloader_with_ratios, dataset=class_config(DataPipe, datasets=datasets),
        target_proportions=proportions, epoch_dataset_idx=0,
        balance_ranks=bool(_env('UNIFIED_BALANCE_RANKS', 1, int)),   # equalize prompts per rank
        samples_per_gpu=params.samples_per_gpu, workers_per_gpu=params.workers_per_gpu,
        batchprocess_fn=class_config(compose, transforms=[class_config(ToTensor)]),
        collate_fn=unified_train_collate_fn)
    omni3d_test_sets = ['KITTI_test', 'nuScenes_test', 'SUNRGBD_test', 'Hypersim_test', 'ARKitScenes_test',
                        'Objectron_test']
    if os.environ.get('UNIFIED_TEST_SETS'):     # e.g. KITTI_test,nuScenes_test for a quick check
        omni3d_test_sets = os.environ['UNIFIED_TEST_SETS'].split(',')
    omni3d_test = get_omni3d_test_cfg(data_root='data/omni3d', test_datasets=omni3d_test_sets, data_backend=hdf5,
                                      shape=SHAPE, with_depth=True)
    data.test_dataloader = get_inference_dataloaders_cfg(
        datasets_cfg=class_config(DataPipe, datasets=[omni3d_test]),
        batchprocess_cfg=class_config(compose, transforms=[class_config(ToTensor)]),
        samples_per_gpu=1, workers_per_gpu=params.workers_per_gpu, collate_fn=wilddet3d_test_collate_fn)
    config.data = data

    # ------------------------------------------------------------------ loss
    # WildDet3D stage-2/3 loss; UNIFIED_DEPTH_LOSS_WEIGHT scales the log-depth term in both branches.
    depth_loss_weight = _env('UNIFIED_DEPTH_LOSS_WEIGHT', 1.0, float)
    loss_module = get_wilddet3d_loss_cfg(params, box_coder=box_coder, use_3d_conf=True, use_ignore_suppress=True,
                                         presence_loss_weight=5.0, loss_depth_weight=depth_loss_weight,
                                         loss_3d_scale=_env('UNIFIED_DET_3D_SCALE', 0.0 if pose_splits else 1.0, float))
    detector_loss = loss_module['init_args']['losses'][0]['loss']
    tracker_loss = class_config(
        NativeMaskVideoLoss, mask_weight=1.0, rotation_policy='clip_start', measured_only=True,
        anchor_gt_probability=0.5, auxiliary_layers=0, fail_on_empty=False,
        bbox_weight=5.0, giou_weight=2.0, presence_weight=1.0, delta_2d_weight=1.0, depth_weight=depth_loss_weight,
        dim_weight=1.0, rot_weight=1.0, quality_weight=20.0, quality_alpha=0.25, quality_min_target=0.01,
        quality_pos_weight=5.0, quality_gamma=2.0, quality_depth_weight=0.7, quality_iou_weight=0.3)
    loss_module['init_args']['losses'][0]['loss'] = class_config(
        UnifiedS1Loss, detector_loss=detector_loss, tracker_loss=tracker_loss,
        tracker_weight=_env('UNIFIED_TRACKER_WEIGHT', 1.0, float),
        dense_depth_weight=_env('UNIFIED_DENSE_DEPTH_WEIGHT', 1.0, float))
    loss_module['init_args']['exclude_attributes'] = [
        'UnifiedS1Loss.metric_ce_f1', 'UnifiedS1Loss.metric_presence_acc', 'UnifiedS1Loss.metric_fusion_delta'] + [
        f'UnifiedS1Loss.metric_trk_{n}' for n in ('loss_delta_2d', 'loss_depth', 'loss_dim', 'loss_rot')]
    config.loss = loss_module

    # ------------------------------------------------------------------ optim
    # ViT (last N blocks) and all necks: 0.1x like WildDet3D's backbone; tracker heads
    # 0.1x like V2; detector heads, lift: 1x. The text encoder is frozen (requires_grad).
    # One group: vis4d matches custom_keys by substring, so 'track.tracker.' covers the ViT/necks
    # ('track.tracker.backbone.*') and every tracker head; everything else 1x.
    groups = [{'custom_keys': ['track.tracker.'], 'lr_mult': 0.1}]
    heads_lr_mult = _env('UNIFIED_HEADS_LR_MULT', 0.0, float)
    if heads_lr_mult > 0:
        # Pretrained SAM3.1 heads aligned: detector ('sam3.') and tracker heads at
        # heads_lr_mult; ViT + necks ('track.tracker.backbone.') stay at 0.1x; lift 1x. First match wins.
        groups = [{'custom_keys': ['track.tracker.backbone.'], 'lr_mult': 0.1},
                  {'custom_keys': ['track.tracker.', 'sam3.'], 'lr_mult': heads_lr_mult}]
    if _env('UNIFIED_LINGBOT_TRAIN', 0, int):   # WildDet3D: depth encoder 0.1x, LingBot neck / heads 1x
        # UNIFIED_LINGBOT_LR_MULT m scales both (S2 at base LR 3e-4: m=1/3 gives WildDet3D's absolute 1e-4)
        m = _env('UNIFIED_LINGBOT_LR_MULT', 1.0, float)
        groups[:0] = [{'custom_keys': ['lift.backend.encoder.'], 'lr_mult': 0.1 * m}]
        if m != 1.0:
            groups.insert(1, {'custom_keys': ['lift.backend.'], 'lr_mult': m})
    depth_lr_mult = _env('UNIFIED_DEPTH_LR_MULT', 1.0, float)
    if depth_lr_mult != 1.0:   # new lift depth MLPs (lift.depth2emb, lift.boxdepth2emb) when fine-tuning at low LR
        groups.append({'custom_keys': ['depth2emb', 'dense_depth_head'], 'lr_mult': depth_lr_mult})
    latent_lr_mult = _env('UNIFIED_LATENT_LR_MULT', 1.0, float)
    if latent_lr_mult != 1.0:  # new LingBot-latent projection of the Boxer readout (lift.latent2emb) at a low-LR fine-tune
        groups.append({'custom_keys': ['lift.latent2emb.'], 'lr_mult': latent_lr_mult})
    mem3d_lr_mult = _env('UNIFIED_MEM3D_LR_MULT', 1.0, float)
    if mem3d_lr_mult != 1.0:   # new 3D memory (lift.mem3d, S2) trained from scratch next to a low-LR fine-tune
        groups.append({'custom_keys': ['lift.mem3d.'], 'lr_mult': mem3d_lr_mult})
    ctx3d_lr_mult = _env('UNIFIED_CTX3D_LR_MULT', 1.0, float)
    if ctx3d_lr_mult != 1.0:   # new v4 3D context (ctx3d: point encoder, prior, memory) next to a low-LR fine-tune
        groups.append({'custom_keys': ['ctx3d.'], 'lr_mult': ctx3d_lr_mult})
    scale_lr_mult = _env('UNIFIED_SCALE_LR_MULT', 1.0, float)
    if scale_lr_mult != 1.0:   # new scale head (lift.scale_mlp) trained from scratch next to a low-LR fine-tune
        groups.append({'custom_keys': ['lift.scale_mlp.'], 'lr_mult': scale_lr_mult})
    lift_lr_mult = _env('UNIFIED_LIFT_LR_MULT', 1.0, float)
    if lift_lr_mult != 1.0:    # the rest of the 3D lift (first matching group wins: depth MLPs keep theirs)
        groups.append({'custom_keys': ['lift.'], 'lr_mult': lift_lr_mult})
    config.optimizers = get_wilddet3d_optim_cfg(params, param_groups=groups,
                                                warmup=bool(_env('UNIFIED_WARMUP', 1, int)),
                                                warmup_steps=_env('UNIFIED_WARMUP_STEPS', 1000, int))
    # Omni3D test (WildDet3D's official 3D AP; needs the vis4d_cuda_ops 3D-IoU extension built
    # into .vis4d-cuda-ops) every UNIFIED_EVAL_EVERY_EPOCHS epochs, once per depth-input mode:
    # 'rgb' (no depth input) and 'depth' (the test set's depth maps as input, like WildDet3D's
    # "w/ depth" rows). Metrics are logged as rgb/3D/... and depth/3D/...; the per-dataset
    # evaluations of both modes run in parallel on the ranks (Omni3DDepthModesCallback).
    from configs.base.callback import get_omni3d_evaluator_cfg, CONN_OMNI3D_DET3D_EVAL
    from wilddet3d.unified.eval_callback import Omni3DDepthModesCallback
    eval_every = _env('UNIFIED_EVAL_EVERY_EPOCHS', 2, int)
    callbacks = [
        class_config(LoggingCallback, refresh_rate=_env('UNIFIED_LOG_EVERY', 20, int)),
        class_config(Omni3DDepthModesCallback, key_mapping=CONN_OMNI3D_DET3D_EVAL, metric='3D',
                     evaluators={mode: get_omni3d_evaluator_cfg(data_root='data/omni3d', omni3d50=True,
                                                                test_datasets=omni3d_test_sets)
                                 for mode in EVAL_MODES},
                     output_dir=config.output_dir, save_prefix='detection')]
    if eval_every > 0:   # one kept checkpoint per evaluated epoch (see the rolling checkpoint below)
        callbacks.append(class_config(
            ModelCheckpoint, dirpath=config.output_dir + '/checkpoints/milestones', filename='{epoch}-{step}',
            every_n_epochs=eval_every, save_on_train_epoch_end=True, save_top_k=-1, save_last=False))
    config.callbacks = callbacks
    config.train_data_connector, config.test_data_connector = get_wilddet3d_data_connector_cfg()
    trainer = get_pl_cfg(config, params)
    trainer.check_val_every_n_epoch = eval_every if eval_every > 0 else epochs + 1
    trainer.val_check_interval = 1.0
    trainer.limit_val_batches = 1.0 if eval_every > 0 else 0
    trainer.num_sanity_val_steps = 0
    trainer.precision = os.environ.get('UNIFIED_PRECISION', 'bf16-mixed')
    trainer.max_steps = _env('UNIFIED_MAX_STEPS', -1, int)
    if _env('UNIFIED_EPOCH_STEPS', 0, int) > 0:
        trainer.limit_train_batches = _env('UNIFIED_EPOCH_STEPS', 0, int)
    trainer.enable_progress_bar = False
    config.log_every_n_steps = _env('UNIFIED_LOG_EVERY', 20, int)
    trainer.log_every_n_steps = _env('UNIFIED_LOG_EVERY', 20, int)
    trainer.use_distributed_sampler = False         # the ratio sampler splits indices across ranks
    trainer.default_root_dir = config.output_dir
    # Checkpoints (5 GB each): a rolling resume point every UNIFIED_CKPT_STEPS steps keeping the
    # latest UNIFIED_CKPT_KEEP (2), plus one kept checkpoint per Omni3D evaluation epoch
    # (checkpoints/milestones). Keeping every step checkpoint would grow to ~220 GB per run.
    trainer.checkpoint_callback = class_config(
        ModelCheckpoint, dirpath=config.output_dir + '/checkpoints',
        every_n_train_steps=_env('UNIFIED_CKPT_STEPS', 2000, int), every_n_epochs=0,
        save_on_train_epoch_end=False, save_last='link',
        save_top_k=_env('UNIFIED_CKPT_KEEP', 2, int), monitor='step', mode='max')
    config.pl_trainer = trainer
    return config.value_mode()
