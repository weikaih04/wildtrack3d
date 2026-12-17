"""In-loop Omni3D evaluation of the unified model in several depth-input modes.

With `eval_depth_modes`, UnifiedS1 returns {mode: Det3DOut fields} in evaluation ('rgb': no
depth input, 'depth': the test set's depth maps as input). This callback keeps one unchanged
Omni3DEvaluator per mode (same evaluator config as WildDet3D's), feeds each its mode's
predictions through the usual connector keys (prefixed `<mode>.`), and logs `<mode>/<metric>`.

Only the scheduling differs from vis4d's EvaluatorCallback: the per-dataset evaluations
(`Omni3DEvaluator.evaluate_dataset`, independent of each other) of all modes are spread over
the ranks instead of running one after another on rank 0, and rank 0 combines them with
`Omni3DEvaluator.aggregate`, exactly as `Omni3DEvaluator.evaluate` does.
"""
from __future__ import annotations

import itertools
import os

import torch.distributed as dist
from vis4d.common.distributed import all_gather_object_cpu, broadcast, get_rank, get_world_size, synchronize
from vis4d.common.logging import rank_zero_info
from vis4d.engine.callbacks.base import Callback
from vis4d.engine.connectors import CallbackConnector

# Relative evaluation cost (minutes on one core, Omni3D test, epoch-2 model) for scheduling.
DATASET_COST = dict(Hypersim_test=11.5, nuScenes_test=3.9, SUNRGBD_test=2.7, KITTI_test=2.3,
                    ARKitScenes_test=1.9, Objectron_test=1.4)


def mode_key_mapping(key_mapping, mode):
    """Prefix the prediction keys of a CallbackConnector mapping with `<mode>.`."""
    out = {}
    for name, source in key_mapping.items():
        source = dict(source)
        if source['source'] == 'prediction':
            source['key'] = f"{mode}.{source['key']}"
        out[name] = source
    return out


def schedule(tasks, world_size):
    """Longest-first assignment of (mode, dataset) tasks to ranks -> {task: rank}."""
    load, owner = [0.0] * world_size, {}
    for task in sorted(tasks, key=lambda t: (-DATASET_COST.get(t[1], 5.0), t)):
        rank = min(range(world_size), key=lambda r: (load[r], r))
        owner[task] = rank
        load[rank] += DATASET_COST.get(task[1], 5.0)
    return owner


class Omni3DDepthModesCallback(Callback):
    def __init__(self, *args, evaluators, key_mapping, metric='3D', output_dir=None,
                 save_prefix='detection', **kwargs):
        """evaluators: {mode: Omni3DEvaluator}, one instance per mode."""
        super().__init__(*args, **kwargs)
        self.evaluators = dict(evaluators)
        self.modes = tuple(self.evaluators)
        if len({id(e) for e in self.evaluators.values()}) != len(self.modes):
            raise ValueError('each mode needs its own evaluator instance')
        self.connectors = {m: CallbackConnector(key_mapping=mode_key_mapping(key_mapping, m)) for m in self.modes}
        self.metric = metric
        self.output_dir = None if output_dir is None else os.path.join(output_dir, 'eval')
        self.save_prefix = save_prefix

    def setup(self, trainer, pl_module, stage):
        if self.output_dir is not None:
            self.output_dir = broadcast(self.output_dir)
        for evaluator in self.evaluators.values():
            evaluator.reset()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        for mode, evaluator in self.evaluators.items():
            evaluator.process_batch(**self.connectors[mode](outputs, batch))

    def on_validation_epoch_end(self, trainer, pl_module):
        for k, v in self.run_eval().items():
            pl_module.log(f'val/{k}', v, sync_dist=True, rank_zero_only=True)

    def _gather_predictions(self):
        """Every rank gets every prediction (vis4d's gather keeps them on rank 0 only)."""
        if not (dist.is_available() and dist.is_initialized()) or get_world_size() == 1:
            return
        for evaluator in self.evaluators.values():
            for sub in evaluator.evaluators.values():
                parts = [None] * get_world_size()
                dist.all_gather_object(parts, sub._predictions)
                sub._predictions = list(itertools.chain(*parts))

    def run_eval(self):
        self._gather_predictions()
        rank, world = get_rank(), get_world_size()
        tasks = [(m, d) for m in self.modes for d in self.evaluators[m].dataset_names]
        owner = schedule(tasks, world)
        mine = {}
        for mode, name in tasks:
            if owner[(mode, name)] == rank:
                print(f'[Omni3D eval] {mode}: {name} on rank {rank}', flush=True)
                mine[(mode, name)] = self.evaluators[mode].evaluate_dataset(name, self.metric)
        gathered = all_gather_object_cpu(mine)
        log_dict = {}
        if rank == 0:
            results = {k: v for part in gathered for k, v in part.items()}
            for mode in self.modes:
                evaluator = self.evaluators[mode]
                if self.output_dir is not None:
                    evaluator.save(self.metric, os.path.join(self.output_dir, f'{self.save_prefix}_{mode}',
                                                             self.metric))
                rank_zero_info(f'Omni3D evaluation, depth input mode: {mode}')
                logs, text = evaluator.aggregate(
                    self.metric, {name: results[(mode, name)] for name in evaluator.dataset_names})
                rank_zero_info(text)
                for k, v in logs.items():
                    rank_zero_info(f'{mode}/{self.metric}/{k}: {v:.4f}')
                    log_dict[f'{mode}/{self.metric}/{k}'] = v
        log_dict = broadcast(log_dict)
        for evaluator in self.evaluators.values():
            evaluator.reset()
        synchronize()
        return log_dict
