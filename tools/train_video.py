"""Thin launch entrypoint using the existing Vis4D module, trainer and data module.

Avoids Vis4D's global model-zoo registry import; there is no custom train loop.
Run from repo root with its SAM dependency on PYTHONPATH.
"""
import argparse
import importlib
import logging
from pathlib import Path
import yaml

from lightning.pytorch.loggers import CSVLogger
from vis4d.common.logging import setup_logger
from vis4d.common.util import set_tf32
from vis4d.config import instantiate_classes, copy_and_resolve_references
from vis4d.engine.callbacks import LRSchedulerCallback
from vis4d.engine.data_module import DataModule
from vis4d.engine.trainer import PLTrainer
from vis4d.engine.training_module import TrainingModule
from wilddet3d.training.configuration import plain_config


def _named_callables(value):
    """Config archive only: functions passed directly (e.g. WildDet3D collate_fn) as dotted names."""
    if isinstance(value, dict):
        return {k: _named_callables(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_named_callables(v) for v in value]
    if callable(value) and hasattr(value, '__qualname__'):
        return f'{value.__module__}.{value.__qualname__}'
    return value


def main(default_config='configs.training.video_3d'):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=default_config)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--nodes', type=int, default=1,
                        help='Nodes (one launch per node: MASTER_ADDR/MASTER_PORT/NODE_RANK set, SLURM_JOB_NAME=bash)')
    parser.add_argument('--resume', help='Complete Lightning checkpoint, including optimizer and sampler state')
    parser.add_argument('--validate', action='store_true', help='Only run the validation loop (model weights from the config)')
    args = parser.parse_args()
    if args.gpus < 0:
        parser.error('--gpus must be nonnegative')
    import os
    if args.nodes > 1:
        # Lightning (LightningEnvironment) exports WORLD_SIZE/LOCAL_RANK/NODE_RANK but not RANK; vis4d's get_rank()
        # (samplers, broadcast, rank_zero_only, all_gather_object_cpu) then falls back to the LOCAL rank, which is
        # wrong on every node > 0. Spawned ranks re-run this with their LOCAL_RANK.
        os.environ['RANK'] = str(int(os.environ['NODE_RANK']) * args.gpus + int(os.environ.get('LOCAL_RANK', 0)))
    if args.resume and os.path.isfile(args.resume):
        # Exact mid-epoch resume for samplers that support it (wilddet3d.data.samplers). A missing
        # checkpoint is left to Lightning, which fails on it in fit().
        from wilddet3d.data.samplers import RESUME_ENV, resume_position_from_checkpoint
        os.environ[RESUME_ENV] = '%d:%d' % resume_position_from_checkpoint(args.resume)
    config_module = importlib.import_module(args.config)
    pin = os.environ.get('WILDTRACK_RUN_TIMESTAMP')
    if pin:
        # One output directory for every process: Lightning's spawned ranks (and other nodes) re-import the
        # config later and would otherwise get their own vis4d timestamp (YYYY-MM-DD_HH-MM-SS).
        import sys
        runtime = sys.modules['vis4d.zoo.base.runtime']     # imported by the config (vis4d.zoo itself is not importable here)
        from datetime import datetime
        fixed = datetime.strptime(pin, '%Y-%m-%d_%H-%M-%S')
        runtime.datetime = type('PinnedDatetime', (datetime,), {'now': classmethod(lambda cls, tz=None: fixed)})
    cfg = copy_and_resolve_references(config_module.get_config())
    root = Path(cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root/f'config_{cfg.timestamp}.yaml').write_text(yaml.safe_dump(_named_callables(plain_config(cfg)), sort_keys=True))
    for name in ('vis4d', 'lightning.pytorch'):
        setup_logger(logging.getLogger(name), str(root/'train.log'))
    set_tf32(cfg.use_tf32, cfg.tf32_matmul_precision)
    trainer_args = instantiate_classes(cfg.pl_trainer).to_dict()
    trainer_args.update(accelerator='gpu' if args.gpus else 'cpu', devices=max(1, args.gpus), num_nodes=args.nodes)
    if trainer_args.get('strategy') == 'ddp_find_unused_parameters_true':
        # Rank 0 alone scores the in-loop video evaluation while the others wait in a barrier: the default
        # 30 min collective timeout is too short for it.
        from datetime import timedelta
        from lightning.pytorch.strategies import DDPStrategy
        minutes = int(os.environ.get('WILDTRACK_DDP_TIMEOUT_MIN', 180))
        trainer_args['strategy'] = DDPStrategy(find_unused_parameters=True, timeout=timedelta(minutes=minutes))
    callbacks = [instantiate_classes(cb) for cb in cfg.callbacks] + [LRSchedulerCallback()]
    trainer = PLTrainer(callbacks=callbacks,
                        logger=CSVLogger(cfg.work_dir, name=cfg.experiment_name, version=cfg.version),
                        **trainer_args)
    module = TrainingModule(cfg.model, cfg.optimizers, instantiate_classes(cfg.loss),
                            instantiate_classes(cfg.train_data_connector),
                            instantiate_classes(cfg.test_data_connector), seed=cfg.seed)
    print(f'WildTrack output: {root}', flush=True)
    if args.validate:
        trainer.validate(module, datamodule=DataModule(cfg.data))
        return
    trainer.fit(module, datamodule=DataModule(cfg.data), ckpt_path=args.resume)


if __name__ == '__main__':
    main()
