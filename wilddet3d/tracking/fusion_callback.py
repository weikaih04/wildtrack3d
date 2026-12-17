"""Fusion telemetry integrated into the existing Vis4D/Lightning logger."""
from pathlib import Path

from vis4d.engine.callbacks import Callback

from .fusion_monitor import FusionMonitor


class DepthFusionMonitorCallback(Callback):
    def __init__(self, every=100):
        super().__init__()
        self.every = every
        self.monitor = None

    def on_train_start(self, trainer, pl_module):
        self.monitor = FusionMonitor(pl_module.model, every=self.every,
                                     log_path=Path(getattr(trainer, 'output_dir', trainer.default_root_dir))/'depth_fusion.jsonl')

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.monitor.step = trainer.global_step

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        # Lightning invokes this after unscale, including gradient accumulation.
        metrics = self.monitor.collect()
        self.monitor.emit(metrics)
        if metrics:
            pl_module.log_dict(metrics, on_step=True, on_epoch=False,
                               rank_zero_only=True, sync_dist=False)

    def teardown(self, trainer, pl_module, stage):
        if self.monitor:
            self.monitor.close()
            self.monitor = None
