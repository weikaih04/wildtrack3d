"""Rank-sharded task loaders built by the existing Vis4D DataModule."""
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from wilddet3d.data.legacy.sav_video import SavVideoDataset
from wilddet3d.data.video_collate import video_collate
from .mixed_loader import MixedTaskLoader


def build_task_loaders(manifest, rgb_root, cache_root, *, clip_length=8,
                       max_objects=16, batch_size=1, num_workers=4, seed=20260915,
                       random_start=True, depth_dropout=True, video_batches=None,
                       image_loader=None, image_batches=0, drop_last=True, photometric=True,
                       expected_seed=None, sampling_fps=None, native_mask_v2=False,
                       native_depth_root=None, rotation_policy='clip_start', cache_samples=False,
                       skip_invalid=False, seek_decode=False, balanced_ranks=False,
                       hflip_probability=0.0, require_3d=False, wt3d_splits=None, wt3d_root=None,
                       wt3d_registry=None, full_depth_root=None, dataset_weights=None, epoch_samples=None, epoch_base=None,
                       accumulate=1, occlusion=None, temporal=None):
    """``wt3d_splits`` (list of WT3D-Video split directories under ``wt3d_root``) switches the video
    loader to ``WT3DClipDataset`` (any dataset converted to WT3D-Video v1, docs/WT3D_DATA.md) with the
    same V2 sample contract; ``manifest``/``rgb_root``/``cache_root`` are then unused.
    ``wt3d_registry``: held-out registry; construction fails if a training video is held out.
    ``full_depth_root``: WT3D clips also carry ``inputs['depth_full']`` (``WT3DClipDataset``).
    ``dataset_weights`` ({dataset: weight}, WT3D only): fixed per-dataset shares of every epoch
    (``WeightedDatasetSampler``), with ``epoch_samples`` clips per epoch or, with ``epoch_base``, as many
    as make that dataset seen once.
    """
    if seed is None or seed < 0:
        raise ValueError('video training requires an explicit nonnegative seed')
    if expected_seed is not None and seed != expected_seed:
        raise ValueError('trainer.seed differs from the configured dataset/metadata seed')
    dataset_class, collate = SavVideoDataset, video_collate
    if wt3d_splits:
        if not native_mask_v2:
            raise ValueError('WT3D splits use the V2 native-mask sample contract (native_mask_v2=True)')
        if cache_samples or native_depth_root is not None:
            raise ValueError('WT3D splits carry their own depth and do not cache samples')
    if full_depth_root is not None and not wt3d_splits:
        raise ValueError('full_depth_root needs WT3D splits')
    if native_mask_v2:
        from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset
        from wilddet3d.data.clip_contract import native_mask_collate
        dataset_class, collate = NativeMaskVideoDataset, native_mask_collate
    elif native_depth_root is not None:
        raise ValueError('native depth caches require the V2 data interface')
    extra = ({'native_depth_root': native_depth_root, 'rotation_policy': rotation_policy,
              'cache_samples': cache_samples, 'skip_invalid': skip_invalid,
              'hflip_probability': hflip_probability, 'require_3d': require_3d} if native_mask_v2 else {})
    if seek_decode:
        # Keyframe seek with exactness fallback; pixel/PTS-identical to the sequential reference.
        from wilddet3d.data.clip_ops import decode_video_frames_seek
        extra['decoder'] = decode_video_frames_seek
    if wt3d_splits:
        from wilddet3d.data.wt3d_clip import WT3DClipDataset
        dataset = WT3DClipDataset(list(wt3d_splits), wt3d_root, clip_length=clip_length, max_objects=max_objects,
                                  seed=seed, random_start=random_start, depth_dropout=depth_dropout,
                                  photometric=photometric, sampling_fps=sampling_fps, require_3d=require_3d,
                                  rotation_policy=rotation_policy, hflip_probability=hflip_probability,
                                  skip_invalid=skip_invalid, registry=wt3d_registry,
                                  full_depth_root=full_depth_root, occlusion=occlusion, temporal=temporal)
    else:
        dataset = dataset_class(manifest, rgb_root, cache_root, clip_length=clip_length,
                                max_objects=max_objects, seed=seed,
                                random_start=random_start, depth_dropout=depth_dropout,
                                photometric=photometric, sampling_fps=sampling_fps, **extra)
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if dataset_weights:
        from .weighted_sampler import WeightedDatasetSampler, epoch_size
        if not wt3d_splits:
            raise ValueError('dataset_weights need WT3D splits (per-record dataset names)')
        names = [r['dataset'] for r in dataset.records]
        if epoch_samples is None:
            epoch_samples = epoch_size(names, dict(dataset_weights), epoch_base) if epoch_base else len(names)
        # rank-balanced micro-batches (similar work on every rank; balanced_ranks=False keeps the plain split)
        costs = None
        if balanced_ranks:
            from .balanced_sampler import clip_cost
            costs = [clip_cost(r, clip_length, max_objects) for r in dataset.records]
        sampler = WeightedDatasetSampler(names, dict(dataset_weights), epoch_samples, world, rank, seed=seed,
                                         costs=costs, batch_size=batch_size)
    elif balanced_ranks:
        # Similar per-rank work in every global step (DDP waits for the slowest rank).
        from .balanced_sampler import BalancedDistributedSampler, manifest_cost
        if not (random_start and drop_last):
            raise ValueError('balanced_ranks is a shuffled training sampler')
        sampler = BalancedDistributedSampler([manifest_cost(r, max_objects) for r in dataset.records],
                                             world, rank, seed=seed)
    else:
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank,
                                     shuffle=random_start, seed=seed, drop_last=drop_last)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                        num_workers=num_workers, collate_fn=collate,
                        pin_memory=True, persistent_workers=num_workers > 0,
                        drop_last=drop_last)
    loaders = {'video_3d': loader}
    budgets = {'video_3d': len(loader) if video_batches is None else video_batches}
    if image_loader is not None:
        if image_batches < 1:
            raise ValueError('co-training requires a positive image batch budget')
        loaders['image_detection'] = image_loader
        budgets['image_detection'] = image_batches
    elif image_batches:
        raise ValueError('image budget requires an image loader')
    return MixedTaskLoader(loaders, budgets, seed=seed, manifest_hash=dataset.manifest_sha256, rank=rank,
                           world_size=world, accumulate=accumulate)
