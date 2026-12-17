"""WildTrack3D video training (native mask-memory V2) with the standard Vis4D optimizer/epoch setup.

Required: WILDTRACK_STUDENT (trained native-mask checkpoint_30.pt). Parameters use environment
variables so the same config works through the standard Vis4D CLI (tools/train_video.py).

Training data (docs/WT3D_DATA.md §5): WT3D-Video v1 splits read by ``WT3DClipDataset``.
  WILDTRACK_WT3D_SPLITS   comma list of split dirs, absolute or relative to <WT3D root>/wt3d_v1
                          (default ``sav/train``; e.g. ``sav/train,ca1m/train,waymo/train``).
  WILDTRACK_WT3D_ROOT     WT3D root (default $WT3D_ROOT, else <workspace>/data/wt3d).
  WILDTRACK_WT3D_REGISTRY held-out registry; construction fails on any held-out video
                          (default <WT3D root>/heldout_registry.json).
Legacy: WILDTRACK_MANIFEST selects the pre-WT3D SA-V manifest reader (``NativeMaskVideoDataset``,
with WILDTRACK_NATIVE_DEPTH_ROOT / WILDTRACK_RGB_ROOT / WILDTRACK_CACHE_ROOT) to resume or
reproduce runs started before the WT3D format; it cannot be combined with WILDTRACK_WT3D_SPLITS.
For a fixed-clip diagnostic set WILDTRACK_OVERFIT=1 (no stochastic sampling/depth dropout).
"""
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from lightning.pytorch.callbacks import ModelCheckpoint
from ml_collections import ConfigDict
from torch.optim import AdamW
from vis4d.config import class_config, copy_and_resolve_references
from vis4d.config.typing import ExperimentConfig, OptimizerConfig
from vis4d.engine.callbacks import LoggingCallback

from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
from wilddet3d.tracking.fusion_callback import DepthFusionMonitorCallback
from wilddet3d.training.callbacks import TrainingStateCallback
from wilddet3d.training.configuration import plain_config
from wilddet3d.training.connectors import TaskDataConnector
from wilddet3d.training.data import build_task_loaders
from wilddet3d.training.diagnostics import VideoDiagnosticsCallback
from wilddet3d.training.native_mask_build import build_native_mask_router
from wilddet3d.training.task_loss import TaskLossAdapter

DEFAULT_WT3D_SPLITS = 'sav/train'


def source_digest():
    """Small code-only fingerprint, including locally modified SAM source."""
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for relative in ('wilddet3d', 'configs', 'third_party/sam3/training', 'third_party/sam3/sam3'):
        for path in sorted((root/relative).rglob('*.py')):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def wt3d_data(workspace):
    """(split dirs, WT3D root, registry, sha256 of the split indexes) from the WILDTRACK_WT3D_* variables."""
    root = Path(os.environ.get('WILDTRACK_WT3D_ROOT') or os.environ.get('WT3D_ROOT') or workspace/'data/wt3d').resolve()
    names = [p for p in os.environ.get('WILDTRACK_WT3D_SPLITS', DEFAULT_WT3D_SPLITS).split(',') if p]
    splits = [Path(p) if Path(p).is_absolute() else root/'wt3d_v1'/p for p in names]
    missing = [str(s) for s in splits if not (s/'index.jsonl').is_file()]
    if not splits or missing:
        raise FileNotFoundError(f'WT3D training splits need an index.jsonl: {missing or names}')
    registry = Path(os.environ.get('WILDTRACK_WT3D_REGISTRY', root/'heldout_registry.json')).resolve()
    if not registry.is_file():
        raise FileNotFoundError(f'held-out registry missing: {registry}')
    digest = hashlib.sha256()
    for split in splits:
        digest.update((split/'index.jsonl').read_bytes())
    return [str(s) for s in splits], str(root), str(registry), digest.hexdigest()


def get_config():
    from wilddet3d.paths import WORKSPACE as workspace   # $WT3D_WORKSPACE, default the repository root
    if not os.environ.get('WILDTRACK_STUDENT'):
        raise ValueError('V2 requires WILDTRACK_STUDENT=trained native-mask checkpoint_30.pt')
    student = Path(os.environ['WILDTRACK_STUDENT']).resolve()
    if not student.is_file():
        raise FileNotFoundError(f'WILDTRACK_STUDENT does not exist: {student}')
    legacy_manifest = os.environ.get('WILDTRACK_MANIFEST')
    if legacy_manifest and os.environ.get('WILDTRACK_WT3D_SPLITS'):
        raise ValueError('set either WILDTRACK_WT3D_SPLITS (WT3D) or WILDTRACK_MANIFEST (legacy SA-V), not both')
    overfit = os.environ.get('WILDTRACK_OVERFIT', '0') == '1'
    phase = os.environ.get('WILDTRACK_PHASE', 'head')
    seed = int(os.environ.get('WILDTRACK_SEED', '20260915'))
    clip_length = int(os.environ.get('WILDTRACK_FRAMES', '8'))
    sampling_fps = float(os.environ.get('WILDTRACK_FPS', '2'))
    batch_size = int(os.environ.get('WILDTRACK_BATCH_SIZE', '1'))
    max_objects = int(os.environ.get('WILDTRACK_MAX_OBJECTS', '16'))
    num_workers = int(os.environ.get('WILDTRACK_WORKERS', '4'))
    learning_rate = float(os.environ.get('WILDTRACK_LR', '0.0001'))
    if phase not in ('head', 'temporal'):
        raise ValueError('V2 phase must be head or temporal')
    if seed < 0:
        raise ValueError('WILDTRACK_SEED must be nonnegative')
    if min(clip_length, batch_size, max_objects) < 1 or num_workers < 0:
        raise ValueError('frame/batch/object limits must be positive and workers nonnegative')
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('WILDTRACK_LR must be finite and positive')
    if not math.isfinite(sampling_fps) or sampling_fps <= 0:
        raise ValueError('WILDTRACK_FPS must be finite and positive')
    # Build the normal Vis4D config types without importing its entire model
    # zoo (which requires unrelated BDD100K/SHIFT evaluation packages).
    cfg = ExperimentConfig()
    cfg.value_mode()
    cfg.work_dir = str(Path(__file__).resolve().parents[2]/'outputs')
    cfg.experiment_name = 'wildtrack_native_mask_v2'
    cfg.timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')
    cfg.version = os.environ.get('WILDTRACK_RUN', cfg.timestamp)
    cfg.output_dir = cfg.work_dir+'/'+cfg.experiment_name+'/'+cfg.version
    cfg.use_tf32 = False
    cfg.tf32_matmul_precision = 'highest'
    cfg.benchmark = False
    cfg.compute_flops = False
    cfg.check_unused_parameters = False
    cfg.seed = seed
    # Logging/diagnostic callbacks run every log step; overfit defaults to every step.
    cfg.log_every_n_steps = int(os.environ.get('WILDTRACK_LOG_EVERY', 1 if overfit else 20))
    cfg.model = class_config(build_native_mask_router,
        student_checkpoint=str(student), phase=phase,
        canonical_rotation=True, random_slots_training=not overfit,
        video_head_init_checkpoint=os.environ.get('WILDTRACK_VIDEO_HEAD_INIT') or None,
        compile_backbone=os.environ.get('WILDTRACK_COMPILE_BACKBONE', '0') == '1',
        batch_clip_backbone=os.environ.get('WILDTRACK_BATCH_BACKBONE', '0') == '1',
        init_weights=os.environ.get('WILDTRACK_INIT_WEIGHTS') or None,
        backbone_train_blocks=int(os.environ.get('WILDTRACK_BACKBONE_TRAIN_BLOCKS', '0')),
        optional_depth=os.environ.get('WILDTRACK_OPTIONAL_DEPTH', '1') == '1',
        # WILDTRACK_BOXER=box|box_token: Boxer lifting before the 3D head (tracker stays RGB-only
        # when WILDTRACK_OPTIONAL_DEPTH=0).
        boxer=(dict(query_mode=os.environ['WILDTRACK_BOXER']) if os.environ.get('WILDTRACK_BOXER') else None))
    cfg.train_data_connector = class_config(TaskDataConnector)
    cfg.test_data_connector = class_config(TaskDataConnector)

    # One switch for loader and loss: 'clip_start' (default) or legacy 'per_frame' (ablation).
    rotation_policy = os.environ.get('WILDTRACK_ROTATION_POLICY', 'clip_start')
    data = dict(clip_length=clip_length, batch_size=batch_size, sampling_fps=sampling_fps,
                max_objects=max_objects, num_workers=num_workers,
                random_start=not overfit, depth_dropout=not overfit, photometric=not overfit,
                seed=seed, expected_seed=seed, native_mask_v2=True, rotation_policy=rotation_policy,
                skip_invalid=os.environ.get('WILDTRACK_SKIP_INVALID', '0') == '1',
                balanced_ranks=os.environ.get('WILDTRACK_BALANCED_RANKS', '0') == '1',
                hflip_probability=float(os.environ.get('WILDTRACK_HFLIP', '0')),
                require_3d=os.environ.get('WILDTRACK_REQUIRE_3D', '0') == '1')
    if legacy_manifest:
        manifest = Path(legacy_manifest).resolve()
        if not manifest.is_file():
            raise FileNotFoundError(f'WILDTRACK_MANIFEST does not exist: {manifest}')
        native_depth_root = os.environ.get('WILDTRACK_NATIVE_DEPTH_ROOT')
        data.update(manifest=str(manifest),
                    rgb_root=os.environ.get('WILDTRACK_RGB_ROOT', str(workspace/'data/sa-v')),
                    cache_root=os.environ.get('WILDTRACK_CACHE_ROOT', str(workspace/'data/sav_3d_tracking_patch72_fp32_v1')),
                    native_depth_root=native_depth_root,
                    cache_samples=os.environ.get('WILDTRACK_CACHE_SAMPLES', '0') == '1',
                    seek_decode=os.environ.get('WILDTRACK_SEEK_DECODE', '0') == '1')
        source = dict(data_source='sav_manifest', manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
        uses_depth = bool(native_depth_root)
    else:
        splits, root, registry, index_sha256 = wt3d_data(workspace)
        data.update(manifest=None, rgb_root=None, cache_root=None,
                    wt3d_splits=splits, wt3d_root=root, wt3d_registry=registry)
        source = dict(data_source='wt3d_v1', wt3d_splits=splits, wt3d_index_sha256=index_sha256)
        uses_depth = True       # WT3D videos carry their depth cache; the loader drops it where absent
    cfg.data = ConfigDict()
    cfg.data.train_dataloader = class_config(build_task_loaders, **data)
    cfg.data.test_dataloader = []

    # Upstream depth adapters can affect masks even with native weights frozen.
    mask_weight = 1. if phase == 'temporal' or uses_depth else 0.
    cfg.loss = class_config(TaskLossAdapter, video_loss=class_config(
        NativeMaskVideoLoss, measured_only=True, anchor_gt_probability=0.5,
        # Align with native SAM3.1 tracker training: supervise the final decoder output only.
        auxiliary_layers=0, auxiliary_weight=1.0,
        bbox_weight=5.0, giou_weight=2.0, presence_weight=1.0,
        delta_2d_weight=1.0, depth_weight=1.0, dim_weight=1.0, rot_weight=1.0,
        quality_weight=20.0, quality_alpha=0.25, quality_min_target=0.01,
        quality_pos_weight=5.0, quality_gamma=2.0,
        quality_depth_weight=0.7, quality_iou_weight=0.3,
        mask_weight=mask_weight, rotation_policy=rotation_policy))
    # New zero-init depth columns are intentionally slower and never decayed.
    cfg.optimizers = [OptimizerConfig(dict(
        optimizer=class_config(AdamW, lr=learning_rate, weight_decay=.01),
        lr_schedulers=[], param_groups=[
            {'custom_keys': ['depth_proj'], 'lr_mult': .1, 'decay_mult': 0.},
            {'custom_keys': ['video_model.tracker.'], 'lr_mult': .1},
        ]))]
    metadata = dict(schema='wildtrack_native_mask_v2', version=2, source_sha256=source_digest(),
                    student=str(student), student_size=student.stat().st_size,
                    student_mtime_ns=student.stat().st_mtime_ns,
                    phase=phase, seed=seed, clip_length=clip_length, batch_size=batch_size,
                    sampling_fps=sampling_fps, overfit=overfit,
                    coder='camera_wlh_wxyz_canonical_rotation_6d',
                    preprocessing='original_frame_wilddet_centerpad_1008', memory_source='native_mask',
                    temporal_pe_mode='native_declared_clip_length',
                    depth_input_policy='optional_original_frame_centerpad_patch_depth',
                    mask_weight=mask_weight, decoder_supervision='final_layer_only',
                    rotation_policy=rotation_policy, **source,
                    model_config_json=json.dumps(plain_config(cfg.model), sort_keys=True),
                    loss_config_json=json.dumps(plain_config(cfg.loss), sort_keys=True),
                    optimizer_config_json=json.dumps(plain_config(cfg.optimizers), sort_keys=True),
                    data_config_json=json.dumps(plain_config(cfg.data), sort_keys=True))
    cfg.callbacks = [class_config(TrainingStateCallback, metadata=metadata),
                     class_config(LoggingCallback, refresh_rate=cfg.log_every_n_steps),
                     class_config(VideoDiagnosticsCallback, every=cfg.log_every_n_steps),
                     class_config(DepthFusionMonitorCallback, every=cfg.log_every_n_steps)]
    trainer = ConfigDict(dict(work_dir=cfg.work_dir, exp_name=cfg.experiment_name,
                               version=cfg.version, seed=seed, accelerator='gpu', devices=1,
                               enable_progress_bar=False, log_every_n_steps=cfg.log_every_n_steps,
                               benchmark=False, epoch_based=True, save_top_k=1))
    trainer.max_epochs = int(os.environ.get('WILDTRACK_EPOCHS', '10'))
    trainer.max_steps = int(os.environ.get('WILDTRACK_MAX_STEPS', '-1'))
    trainer.precision = 'bf16-mixed'
    trainer.accumulate_grad_batches = 1
    trainer.gradient_clip_val = .1
    trainer.find_unused_parameters = True
    trainer.limit_val_batches = 0
    trainer.num_sanity_val_steps = 0
    trainer.checkpoint_period = int(os.environ.get('WILDTRACK_CHECKPOINT_EPOCHS', '1'))
    checkpoint_steps = int(os.environ.get('WILDTRACK_CHECKPOINT_STEPS', '0'))
    if checkpoint_steps < 0:
        raise ValueError('WILDTRACK_CHECKPOINT_STEPS must be nonnegative')
    if checkpoint_steps:
        # Lightning's default epoch callback writes last.ckpt EVERY epoch,
        # even if every_n_epochs is larger. Short overfit epochs need an
        # explicit step callback to avoid saving the frozen backbone each time.
        trainer.checkpoint_callback = class_config(
            ModelCheckpoint, dirpath=cfg.output_dir+'/checkpoints',
            every_n_train_steps=checkpoint_steps, every_n_epochs=0,
            save_on_train_epoch_end=False, save_last='link',
            # WILDTRACK_KEEP_ALL_CKPTS=1 keeps every step checkpoint (best is chosen by eval later).
            save_top_k=-1 if os.environ.get('WILDTRACK_KEEP_ALL_CKPTS', '0') == '1' else 1)
    trainer.use_distributed_sampler = False
    trainer.default_root_dir = cfg.output_dir
    cfg.pl_trainer = trainer
    return copy_and_resolve_references(cfg)
