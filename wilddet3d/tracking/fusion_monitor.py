"""Sample actual depth contributions, not a fictitious scalar fusion gate.

Statistics are rank-0 local activation samples. DDP-synchronized parameter
gradients are read only immediately before optimizer.step, after AMP unscaling.
No model tensors/graphs are retained and no distributed collectives are added.
"""
import json
from pathlib import Path

import torch

from wilddet3d.depth.optional_depth import OptionalDepthFusion
from .depth_memory import DepthLinear


class FusionMonitor:
    def __init__(self, model, every=100, log_path=None, logger=None):
        if every < 1:
            raise ValueError('monitor interval must be positive')
        self.every, self.step = every, 0
        self.log_path = Path(log_path) if log_path else None
        self.logger = logger  # callable(metrics, step), e.g. existing logger adapter
        self.active = False
        self.stats = {}
        self.last_metrics = {}
        self.branches = {}
        self.handles = []
        for name, module in model.named_modules():
            if isinstance(module, (OptionalDepthFusion, DepthLinear)):
                if getattr(module, '_fusion_observer', None) is not None:
                    raise ValueError('fusion monitor already attached')
                label = name or 'current'
                self.branches[label] = module
                module._fusion_observer = lambda base, delta, encoded, key=label: self.record(key, base, delta, encoded)
        self.handles.append(model.register_forward_pre_hook(self._begin))
        self.handles.append(model.register_forward_hook(self._end, always_call=True))

    @staticmethod
    def is_rank_zero():
        return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0

    def _begin(self, model, args):
        self.active = model.training and self.is_rank_zero() and self.step % self.every == 0

    def _end(self, model, args, output):
        # Disable before backward so activation-checkpoint recomputation cannot
        # double-count the sampled forward. Accumulation microbatches share stats.
        self.active = False

    @torch.no_grad()
    def record(self, key, base, delta, encoded):
        if not self.active:
            return
        base, delta, encoded = base.detach().float(), delta.detach().float(), encoded.detach().float()
        values = torch.stack((delta.square().sum(), base.square().sum(),
                              delta.new_tensor(delta.numel()), (encoded > 0).sum(),
                              delta.new_tensor(encoded.numel())))
        self.stats[key] = self.stats.get(key, 0) + values

    @torch.no_grad()
    def collect(self):
        """Call after AMP unscale, before step/zero_grad. Clears sampled stats."""
        metrics = {}
        if self.is_rank_zero() and self.step % self.every == 0:
            for key, module in self.branches.items():
                prefix = f'fusion/{key}'
                weight = module.depth_proj.weight.detach().float()
                metrics[prefix+'/weight_rms'] = weight.square().mean().sqrt().item()
                grad = module.depth_proj.weight.grad
                metrics[prefix+'/grad_present'] = float(grad is not None)
                if grad is not None:
                    metrics[prefix+'/grad_rms'] = grad.detach().float().square().mean().sqrt().item()
                metrics[prefix+'/sampled'] = float(key in self.stats)
                if key in self.stats:
                    ds, bs, count, valid, total = self.stats[key]
                    drms, brms = (ds/count).sqrt(), (bs/count).sqrt()
                    metrics[prefix+'/depth_rms'] = drms.item()
                    metrics[prefix+'/base_rms'] = brms.item()
                    metrics[prefix+'/depth_to_base_rms'] = (drms/brms.clamp_min(1e-8)).item()
                    # Historical denominator includes pointer slots (zero depth).
                    metrics[prefix+'/nonzero_depth_input_fraction'] = (valid/total).item()
        self.stats.clear()
        self.last_metrics = metrics
        return metrics

    def emit(self, metrics):
        if not metrics:
            return
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open('a') as stream:
                stream.write(json.dumps(dict(step=self.step, scope='rank0_local_activations', metrics=metrics))+'\n')
        if self.logger:
            self.logger(metrics, self.step)

    def bind_optimizer(self, optimizer):
        """Works with GradScaler: its unscale happens before optimizer hooks.

        Skipped AMP updates do not advance the counter. Store this small counter
        in optimizer.state_dict so logging cadence continues on training resume.
        """
        def before(opt, args, kwargs):
            self.step = int(opt.param_groups[0].get('fusion_monitor_step', 0))
            self.emit(self.collect())
        def after(opt, args, kwargs):
            self.step += 1
            opt.param_groups[0]['fusion_monitor_step'] = self.step
        def loaded(opt):
            self.step = int(opt.param_groups[0].get('fusion_monitor_step', 0))
            self.stats.clear()
        self.handles.extend((optimizer.register_step_pre_hook(before),
                             optimizer.register_step_post_hook(after),
                             optimizer.register_load_state_dict_post_hook(loaded)))
        loaded(optimizer)
        return self

    def close(self):
        for handle in self.handles:
            handle.remove()
        for module in self.branches.values():
            module._fusion_observer = None
        self.stats.clear()
        self.active = False
