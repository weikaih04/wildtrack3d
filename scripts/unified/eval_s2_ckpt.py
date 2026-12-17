"""Offline WT3D video evaluation of a unified S2 checkpoint, same path and scoring as the in-loop
UnifiedVideoEvalCallback (per-video predictions are kept, so an interrupted run resumes).

    torchrun --nproc_per_node 8 scripts/unified/eval_s2_ckpt.py CKPT OUT_DIR --suite full   (or --splits sailvos3d/heldout,adt/heldout)

Model architecture comes from the configs.training.unified_s2 env (UNIFIED_INIT, UNIFIED_DEPTH_* ... as for
training); the checkpoint's weights then replace the initialisation. --splits takes split[:max_videos] items.
CKPT = sam31: no unified checkpoint at all (native SAM3.1 detector + the native-mask student tracker, random 3D
lift) -- a 2D tracking baseline; only its 2D / presence metrics are meaningful.
CKPT = init: the UNIFIED_INIT weights only (e.g. an S1 checkpoint before any video training).
"""
from __future__ import annotations

import argparse
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ckpt')
    parser.add_argument('out', type=Path)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--suite', choices=('fast', 'full'),
                       help='benchmark v2 suite (wilddet3d/wt3d/suites.py, docs/WT3D_BENCHMARK.md)')
    which.add_argument('--splits', help='comma list of split[:max_videos], relative to <root>/wt3d_v1')
    parser.add_argument('--root', default=os.environ.get('WT3D_ROOT') or os.path.join(os.environ.get('WT3D_WORKSPACE') or str(Path(__file__).resolve().parents[2]), 'data/wt3d'))
    parser.add_argument('--no-depth', action='store_true')
    parser.add_argument('--fps', type=float, help='frame rate of the evaluated grid (default: the benchmark rule, ~2 FPS); '
                        'each video uses the largest stored-frame stride whose rate is >= this, so a split stored below it '
                        'is evaluated at its stored rate')
    parser.add_argument('--box2d', choices=('mask', 'head'), default='mask',
                        help="predicted 2D box: the tight box of the predicted mask, or the deprecated 2D box head")
    args = parser.parse_args()
    if 'LOCAL_RANK' in os.environ:
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        # Only barriers / object gathers between ranks: gloo, whose waits at the end-of-prediction barrier (ranks
        # done early wait for the slowest long video) are not killed by the NCCL watchdog.
        dist.init_process_group('gloo', timeout=timedelta(hours=6))
    from vis4d.config import copy_and_resolve_references, instantiate_classes
    from configs.training.unified_s2 import get_config
    from wilddet3d.unified.video_eval_callback import UnifiedVideoEvalCallback
    native, init_only = args.ckpt == 'sam31', args.ckpt == 'init'
    if native:
        os.environ.setdefault('UNIFIED_INIT', 'none')     # required by the config; not loaded below
    state = {} if native or init_only else torch.load(args.ckpt, map_location='cpu', weights_only=False)
    weights = {k[len('model.'):]: v for k, v in state['state_dict'].items() if k.startswith('model.')} if state else {}
    if any(k.startswith('lift.backend.') for k in weights):
        # LingBot latent placement as trained (no flag: before 2026-10-22 = WildDet3D's paste, UNIFIED_LATENT_ALIGN=0)
        flag = int(weights.setdefault('lift.latent_align_flag', torch.tensor(0)))
        if os.environ.get('UNIFIED_LATENT_ALIGN', str(flag)) != str(flag):
            print(f'[eval] UNIFIED_LATENT_ALIGN={os.environ["UNIFIED_LATENT_ALIGN"]} overridden by the checkpoint ({flag})')
        os.environ['UNIFIED_LATENT_ALIGN'] = str(flag)
        print(f'[eval] LingBot latent placement: {"aligned" if flag else "WildDet3D paste"} (from the checkpoint)', flush=True)
    if weights:
        os.environ['WT3D_MODEL_ONLY'] = '1'     # architecture only: every weight comes from the checkpoint
    cfg = copy_and_resolve_references(get_config())
    if native:
        cfg.model.init_args.init_checkpoint = None
    model = instantiate_classes(cfg.model)
    if weights:
        model.load_state_dict(weights, strict=True)
    model = model.cuda().eval()
    if args.suite:
        from wilddet3d.wt3d.suites import splits as suite_splits
        splits = suite_splits(args.suite)
    else:
        splits = []
        for item in args.splits.split(','):
            name, _, limit = item.partition(':')
            splits.append((name, int(limit) if limit else None))
    if not args.no_depth:
        # The model's depth input is the full-resolution store; a split without it is evaluated from RGB alone.
        full = os.environ.get('UNIFIED_FULL_DEPTH_ROOT')
        missing = [name for name, _ in splits if not (full and os.path.isdir(os.path.join(full, name)))]
        if missing:
            print(f'[eval] WARNING: no full-resolution depth under UNIFIED_FULL_DEPTH_ROOT={full!r} for '
                  f'{", ".join(missing)}: these splits are evaluated WITHOUT depth (docs/EVALUATION.md)', flush=True)
    callback = UnifiedVideoEvalCallback(root=args.root, splits=splits, output_dir=str(args.out),
                                        use_depth=not args.no_depth, box2d_source=args.box2d,
                                        target_fps=args.fps)
    trainer = SimpleNamespace(global_step=int(state.get('global_step', 0)), loggers=[], default_root_dir=str(args.out))
    callback.run(trainer, SimpleNamespace(model=model), int(state.get('epoch', 0)) + 1)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
