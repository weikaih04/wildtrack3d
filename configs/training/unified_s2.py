"""WildTrack3D unified model, Stage 2: video tracking (temporal memory) + 15% S1 image steps.

Starts from a unified S1 checkpoint (UNIFIED_INIT, weights only). Each global step is one task on every
rank (``MixedTaskLoader``, SAM 2 style: SA-1B ~15% of its full-training mixture, a full batch from one
source per iteration):
  video_3d        8-frame WT3D-Video clips of every training split (``WT3DClipDataset``), tracker
                  streamed frame by frame through the shared ViT + Boxer lift (``unified.s2``);
                  NativeMaskVideoLoss: 2D box, presence, 3D, quality and the mask loss on frames with masks.
  image_detection the unchanged S1 batch (detector text/box/point prompts + tracker prompt frame) and loss.
Trainable: S1's policy (last UNIFIED_BACKBONE_TRAIN_BLOCKS=4 ViT blocks, necks / tracker 0.1x, detector,
lift) plus the tracker's temporal modules frozen in S1. Every UNIFIED_VIDEO_EVAL_EPOCHS (1) epochs the
quick WT3D benchmark subset is evaluated in the loop (``UnifiedVideoEvalCallback``).

Environment (besides the UNIFIED_* image switches of configs/training/unified_s1.py, read for the image task):
  UNIFIED_INIT                 unified S1 checkpoint (required)
  UNIFIED_S2_SPLITS            comma list of WT3D training splits (default: all seven)
  UNIFIED_S2_IMAGE_FRACTION    share of image steps (0.15)
  UNIFIED_S2_VIDEO_GLOBAL_BATCH / UNIFIED_GLOBAL_BATCH  clips / images per optimizer step (256 / 256)
  UNIFIED_ACCUMULATE           micro-batches per optimizer step (1); per GPU = global / (GPUs x accumulate)
  UNIFIED_S2_VIDEO_STEPS       video optimizer steps per epoch (default: the epoch's clips / video global batch)
  UNIFIED_S2_DATASET_WEIGHTS   per-dataset epoch shares 'sav=0.55,ca1m=0.1,...' (unset: one clip per video)
  UNIFIED_S2_EPOCH_BASE / _EPOCH_CLIPS  epoch = this dataset seen once (e.g. sav) / this many clips
  UNIFIED_S2_BALANCED_RANKS    1 (default): clips of similar work in each micro-batch across ranks (0 = plain split)
  UNIFIED_S2_DEPTH_REQUIRED    datasets whose clips never get the monocular depth input, e.g. kubric_movi (random object scale)
  UNIFIED_S2_FRAMES / _FPS     clip length (8) / sampling fps (2)
  UNIFIED_S2_TEMPORAL          temporal augmentation of the clips (off; wilddet3d/data/wt3d_clip.py::parse_temporal)
  UNIFIED_STEP_CKPT            1 = per-frame activation checkpointing of the tracker steps (same gradients; for
                               clips longer than 8 frames: 16 frames fit an H200 with it, wilddet3d/unified/s2.py)
  UNIFIED_VIDEO_EVAL_EPOCHS    in-loop video evaluation period in epochs (1; 0 = off)
  UNIFIED_TRAIN_BOX_HEAD       1 = also train the deprecated 2D box head (default 0: frozen, no 2D box loss)
  UNIFIED_REL_MOTION_WEIGHT    relative-motion loss weight (0 = off); UNIFIED_REL_MOTION_STRIDES frame gaps (1,2,4)
  UNIFIED_LIFT_TRUNK_GRAD      1 (default): lift patch tokens keep the ViT graph (3D losses reach the ViT)
  UNIFIED_GEO_POINTS / _ROT_PRIOR / _ROT_PRIOR_NOISE / _GEO_MEMORY   v4 3D context (configs/training/unified_s1.py)
  UNIFIED_MEM3D                3D memory of the tracker's 3D readout: off (default) | summary | points | scene | geo
                               (geo = summary + the v4 geometry branch's PointNet++ tokens; needs UNIFIED_GEO_POINTS)
                               (wilddet3d/unified/memory3d.py); UNIFIED_MEM3D_LR_MULT its LR multiplier;
                               UNIFIED_MEM3D_TEACHER 'start,fraction' (0.5,0.3): P(stored box = GT) decays
                               linearly from start to 0 over that fraction of the optimizer steps
  UNIFIED_SCALE_HEAD           1 = relative 3D head + one metric log scale per image (lift.scale_mlp, MoGe-2
                               style; input depth enters divided by its median); UNIFIED_SCALE_LR_MULT its LR
  UNIFIED_FULL_DEPTH_ROOT      full-resolution depth store (wt3d_full_depth_logu16_v1): clips also carry
                               inputs['depth_full'] [T,1,1008,1008] metres (unset: 72x72 depth only)
"""
import os
from pathlib import Path

from vis4d.config.typing import DataConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from vis4d.config import class_config

from configs.training import unified_s1
from configs.training.video_3d import wt3d_data
from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
from wilddet3d.training.callbacks import TrainingStateCallback
from wilddet3d.training.connectors import TaskDataConnector
from wilddet3d.training.data import build_task_loaders
from wilddet3d.training.task_loss import TaskLossAdapter
from wilddet3d.unified.s2 import build_unified_s2
from wilddet3d.unified.video_eval_callback import UnifiedVideoEvalCallback

# Training splits: the original 7 + nuScenes (official train minus the mini benchmark scenes) +
# the hand-object / robot sets. Zero-shot datasets (DexYCB, HO3D, YCB-V, HO-Cap, Wild6D, ROPE) are never listed;
# the registry refuses them (splits.json role 'zeroshot'). Kubric-5D (self-rendered, real object sizes) added
# 2026-10-27; its test scenes (0-399, held-out assets) are a benchmark.
ALL_SPLITS = ('sav/train,ca1m/train,waymo/train,hoi4d/train,adt/train,embodiedscan/train,sailvos3d/train,'
              'nuscenes/train,form_hoi/train,oakink2/train,taco/train,droid/train,kubric5d/train')
# In-loop benchmark = the fast suite of benchmark v2 (wilddet3d/wt3d/suites.py): every benchmark split, slow ones
# capped to evenly spaced videos. Model selection only; paper numbers come from the full suite.
from wilddet3d.wt3d.suites import splits as _suite_splits  # noqa: E402
QUICK_EVAL = _suite_splits('fast')


def _env(name, default, cast=str):
    return cast(os.environ.get(name, default))


def get_config():
    if not os.environ.get('UNIFIED_INIT') and os.environ.get('WT3D_MODEL_ONLY') != '1':
        raise ValueError('S2 starts from a unified S1 checkpoint: set UNIFIED_INIT')
    os.environ.setdefault('UNIFIED_RUN', 'wildtrack3d_unified_s2')
    os.environ.setdefault('UNIFIED_EVAL_EVERY_EPOCHS', '0')        # no Omni3D image eval loop in S2
    os.environ['WILDTRACK_WT3D_SPLITS'] = os.environ.get('UNIFIED_S2_SPLITS', ALL_SPLITS)
    # Global batches (256 as SAM 2): images and clips per optimizer step, reached with
    # UNIFIED_ACCUMULATE micro-batches of one task (per GPU: global / (GPUs x accumulate)).
    os.environ.setdefault('UNIFIED_GLOBAL_BATCH', '256')
    cfg = unified_s1.get_config()                                   # image task: data, connector, loss, optim
    seed = _env('UNIFIED_SEED', 20261011, int)
    cfg.seed = seed                       # DataModule passes trainer seed to the loader builder
    world = _env('UNIFIED_GPUS', 8, int)
    frames, fps = _env('UNIFIED_S2_FRAMES', 8, int), _env('UNIFIED_S2_FPS', 2, float)

    # ------------------------------------------------------------------ model
    model_args = dict(cfg.model['init_args'])
    model_args.pop('eval_depth_modes', None)
    model_args['backbone_train_blocks'] = _env('UNIFIED_BACKBONE_TRAIN_BLOCKS', 4, int)
    # 3D losses also reach the trained ViT blocks through the lift's patch tokens
    model_args['lift_trunk_grad'] = _env('UNIFIED_LIFT_TRUNK_GRAD', 1, int) == 1
    lingbot = model_args.get('depth_backend') == 'lingbot'
    # The tracker's 2D box head is deprecated (2026-10-13): the 3D head is anchored on the predicted
    # mask's box. UNIFIED_TRAIN_BOX_HEAD=1 restores its training and its 2D box loss.
    train_box_head = _env('UNIFIED_TRAIN_BOX_HEAD', 0, int) == 1
    model_args['train_box_head'] = train_box_head
    memory3d = _env('UNIFIED_MEM3D', 'off')
    if memory3d == 'geo' and _env('UNIFIED_GEO_POINTS', 'off') == 'off':
        raise ValueError('UNIFIED_MEM3D=geo stores the v4 geometry branch tokens: set UNIFIED_GEO_POINTS=pointnet2')
    model_args['memory3d'] = memory3d
    model_args['scale_head'] = _env('UNIFIED_SCALE_HEAD', 0, int) == 1
    cfg.model = class_config(build_unified_s2, **model_args)
    from wilddet3d.unified.build import model_only
    if model_only():            # inference / evaluation of a trained checkpoint: the model alone, no data
        return cfg
    from wilddet3d.paths import WORKSPACE as workspace   # $WT3D_WORKSPACE, default the repository root
    splits, root, registry, index_sha256 = wt3d_data(workspace)

    # ------------------------------------------------------------------ data (one task per global step)
    import json
    names = [json.loads(line)['dataset'] if 'dataset' in json.loads(line) else Path(s).parent.name
             for s in splits for line in open(Path(s) / 'index.jsonl') if line.strip()]
    # Per-dataset shares of every epoch: UNIFIED_S2_DATASET_WEIGHTS='sav=0.55,ca1m=0.10,...' (unset = natural,
    # one clip per video); epoch = UNIFIED_S2_EPOCH_BASE seen once (e.g. sav) or UNIFIED_S2_EPOCH_CLIPS clips.
    weights = {k: float(v) for k, v in (kv.split('=') for kv in os.environ.get('UNIFIED_S2_DATASET_WEIGHTS', '').split(',') if kv)}
    epoch_clips = _env('UNIFIED_S2_EPOCH_CLIPS', 0, int) or None
    epoch_base = os.environ.get('UNIFIED_S2_EPOCH_BASE') or None
    if weights:
        from wilddet3d.training.weighted_sampler import epoch_size
        epoch_clips = epoch_clips or (epoch_size(names, weights, epoch_base) if epoch_base else len(names))
    n_clips = epoch_clips or len(names)
    accumulate = _env('UNIFIED_ACCUMULATE', 1, int)
    video_global = _env('UNIFIED_S2_VIDEO_GLOBAL_BATCH', 256, int)
    if video_global % (world * accumulate):
        raise ValueError(f'UNIFIED_S2_VIDEO_GLOBAL_BATCH={video_global} is not divisible by GPUs x accumulate')
    clips_per_gpu = video_global // (world * accumulate)
    # budgets count micro-batches: optimizer steps x accumulate
    video_steps = _env('UNIFIED_S2_VIDEO_STEPS', max(1, n_clips // video_global), int)
    video_batches = video_steps * accumulate
    fraction = _env('UNIFIED_S2_IMAGE_FRACTION', 0.15, float)
    image_batches = max(1, round(video_steps * fraction / (1 - fraction))) * accumulate if fraction > 0 else 0
    image_loader = cfg.data.train_dataloader
    data = DataConfig()
    data.train_dataloader = class_config(
        build_task_loaders, manifest=None, rgb_root=None, cache_root=None,
        wt3d_splits=splits, wt3d_root=root, wt3d_registry=registry,
        full_depth_root=os.environ.get('UNIFIED_FULL_DEPTH_ROOT') or None,
        clip_length=frames, sampling_fps=fps, batch_size=clips_per_gpu, max_objects=16,
        num_workers=_env('UNIFIED_S2_WORKERS', 6, int), seed=seed, expected_seed=seed,
        # lingbot: the model draws WildDet3D's depth policy once per clip; the loader keeps every observation
        random_start=True, depth_dropout=not lingbot, photometric=True, native_mask_v2=True,
        rotation_policy='clip_start', skip_invalid=True, hflip_probability=0.5, require_3d=False,
        video_batches=video_batches, dataset_weights=weights or None, epoch_samples=epoch_clips if weights else None,
        balanced_ranks=_env('UNIFIED_S2_BALANCED_RANKS', 1, int) == 1,
        image_loader=image_loader if image_batches else None, image_batches=image_batches,
        accumulate=accumulate, occlusion=os.environ.get('UNIFIED_S2_OCCLUDE') or None,
        temporal=os.environ.get('UNIFIED_S2_TEMPORAL') or None)
    data.test_dataloader = []
    cfg.data = data
    image_connector = cfg.train_data_connector
    # lingbot_train: LingBot's own depth losses only on clips with measured / rendered depth (gt_quality in
    # UNIFIED_LINGBOT_TARGET_QUALITY; default human,synthetic: not SA-V's VGGT pseudo depth); 'all' = every clip
    quality = os.environ.get('UNIFIED_LINGBOT_TARGET_QUALITY', 'human,synthetic')
    depth_target_quality = (None if not _env('UNIFIED_LINGBOT_TRAIN', 0, int) or quality == 'all'
                            else tuple(q for q in quality.split(',') if q))
    cfg.train_data_connector = class_config(TaskDataConnector, image_connector=image_connector,
                                            # GT boxes for the 3D memory's teacher forcing / the v4 training prior
                                            memory_targets=memory3d != 'off' or _env('UNIFIED_ROT_PRIOR', 'off') != 'off',
                                            depth_target_quality=depth_target_quality,
                                            depth_target_exclude=tuple(
                                                d for d in os.environ.get('UNIFIED_LINGBOT_TARGET_EXCLUDE', '').split(',') if d),
                                            depth_required=tuple(
                                                d for d in os.environ.get('UNIFIED_S2_DEPTH_REQUIRED', '').split(',') if d))
    cfg.test_data_connector = cfg.train_data_connector

    # ------------------------------------------------------------------ loss
    depth_weight = _env('UNIFIED_DEPTH_LOSS_WEIGHT', 1.0, float)
    video_loss = class_config(
        NativeMaskVideoLoss, mask_weight=1.0, rotation_policy='clip_start', measured_only=True,
        anchor_gt_probability=0.5, auxiliary_layers=0, fail_on_empty=False,
        bbox_weight=5.0 if train_box_head else 0.0, giou_weight=2.0 if train_box_head else 0.0,
        presence_weight=1.0, delta_2d_weight=1.0, depth_weight=depth_weight,
        dim_weight=1.0, rot_weight=1.0, quality_weight=20.0, quality_alpha=0.25, quality_min_target=0.01,
        quality_pos_weight=5.0, quality_gamma=2.0, quality_depth_weight=0.7, quality_iou_weight=0.3,
        # relative motion (frame-pair change of center / log depth / rotation vs GT change), 0 = off
        rel_motion_weight=_env('UNIFIED_REL_MOTION_WEIGHT', 0.0, float),
        rel_motion_strides=tuple(int(k) for k in os.environ.get('UNIFIED_REL_MOTION_STRIDES', '1,2,4').split(',')))
    cfg.loss = class_config(TaskLossAdapter, video_loss=video_loss, image_loss=cfg.loss)

    # ------------------------------------------------------------------ callbacks
    eval_every = _env('UNIFIED_VIDEO_EVAL_EPOCHS', 1, int)
    metadata = dict(schema='wildtrack3d_unified_s2', version=1, seed=seed, init=os.environ['UNIFIED_INIT'],
                    wt3d_splits=splits, wt3d_index_sha256=index_sha256, image_fraction=fraction,
                    video_steps=video_steps, image_batches=image_batches, video_global_batch=video_global, accumulate=accumulate,
                    image_global_batch=_env('UNIFIED_GLOBAL_BATCH', 0, int), frames=frames, fps=fps,
                    dataset_weights=weights or 'natural', epoch_clips=n_clips, memory3d=memory3d)
    callbacks = [c for c in cfg.callbacks if 'Omni3DDepthModesCallback' not in str(c.get('class_path', ''))]
    callbacks.insert(0, class_config(TrainingStateCallback, metadata=metadata))
    if memory3d != 'off':
        from wilddet3d.unified.memory3d import teacher_schedule_callback
        start, fraction = (float(x) for x in _env('UNIFIED_MEM3D_TEACHER', '0.5,0.3').split(','))
        callbacks.append(class_config(teacher_schedule_callback, start=start, fraction=fraction))
    cap = _env('UNIFIED_VIDEO_EVAL_MAX', 0, int)        # smoke tests: at most this many videos per split
    quick = [(split, min(n or cap, cap) if cap else n) for split, n in QUICK_EVAL]
    # one kept checkpoint per epoch (the rolling step checkpoints of the S1 trainer stay)
    callbacks.append(class_config(ModelCheckpoint, dirpath=cfg.output_dir + '/checkpoints/epochs',
                                  filename='{epoch}-{step}', every_n_epochs=1, save_on_train_epoch_end=True,
                                  save_top_k=-1, save_last=False))
    if eval_every > 0:
        callbacks.append(class_config(UnifiedVideoEvalCallback, root=root, splits=quick,
                                      every_epochs=eval_every, output_dir=cfg.output_dir))
    cfg.callbacks = callbacks
    trainer = cfg.pl_trainer
    trainer.limit_val_batches = 0
    trainer.check_val_every_n_epoch = 10 ** 6
    trainer.limit_train_batches = None
    trainer.use_distributed_sampler = False
    trainer.accumulate_grad_batches = accumulate         # = MixedTaskLoader accumulate (one task per step)
    return cfg
