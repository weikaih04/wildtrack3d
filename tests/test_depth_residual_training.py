"""Learned missing-depth behavior, optimizer isolation and real fusion telemetry."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from configs.optional_depth_video import build_optimizer
from test_optional_depth_pipeline import model_and_inputs
from wilddet3d.depth.optional_depth import OptionalDepthFusion, encode_patch_depth
from wilddet3d.tracking.depth_memory import DepthLinear
from wilddet3d.tracking.fusion_monitor import FusionMonitor


def test_depth_encoding_fixed_across_frames_and_finite_extremes():
    d = torch.tensor([-1., 0., float('nan'), float('inf'), .1, 1., 100., 1e30])
    encoded = encode_patch_depth(d)
    assert (encoded[:4] == 0).all() and torch.isfinite(encoded).all()
    torch.testing.assert_close(encoded[4:], torch.log1p(d[4:]))
    assert encode_patch_depth(torch.tensor([3., 3000.]))[0] == encode_patch_depth(torch.tensor([3., .01]))[0]


def test_frozen_projection_preserves_identity_and_gradient_flags():
    base = torch.nn.Linear(8, 8).requires_grad_(False)
    layer = DepthLinear.from_linear(base)
    assert layer.base is base and not layer.base.weight.requires_grad
    assert layer.depth_proj.weight.requires_grad
    # Match SAM's sequence-first -> batch-first activation layout.
    x = torch.randn(3, 2, 8).transpose(0, 1)
    with torch.no_grad():
        layer.depth_proj.weight.normal_()
    torch.testing.assert_close(layer(torch.cat((x, torch.zeros(2, 3, 1)), -1)), base(x), atol=0, rtol=0)
    layer(torch.cat((x, torch.ones(2, 3, 1)), -1)).square().mean().backward()
    assert base.weight.grad is None and layer.depth_proj.weight.grad.abs().sum() > 0


def test_depth_only_optimizer_learns_both_paths_and_keeps_rgb_unchanged(tmp_path):
    model, images, boxes, depths = model_and_inputs()
    model.train()
    original = {k: v.clone() for k, v in model.tracker.state_dict().items() if '.depth_proj.' not in k}
    optimizer = build_optimizer(model, monitor_every=1, monitor_path=tmp_path/'fusion.jsonl')
    for _ in range(2):
        out = model(images[:2], boxes, depths=depths[:2])[-1]
        (out['boxes'].square().mean()+out['object_score_logits'].square().mean()).backward()
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
    for key, value in original.items():
        torch.testing.assert_close(model.tracker.state_dict()[key], value, rtol=0, atol=0)
    assert model.depth_fusion.depth_proj.weight.abs().sum() > 0
    for layer in model.tracker.memory_attention.layers:
        for proj in (layer.cross_attn_k_proj, layer.cross_attn_v_proj):
            assert proj.depth_proj.weight.abs().sum() > 0
    records = [json.loads(line) for line in (tmp_path/'fusion.jsonl').read_text().splitlines()]
    assert [row['step'] for row in records] == [0, 1]
    first, second = [row['metrics'] for row in records]
    assert first['fusion/depth_fusion/depth_rms'] == 0
    assert second['fusion/depth_fusion/depth_rms'] > 0
    assert second['fusion/tracker.memory_attention.layers.0.core.cross_attn_v_proj/depth_rms'] > 0
    # Both branches have learned, but an entirely missing stream still follows
    # the frozen RGB baseline, including after real AdamW updates.
    baseline, _, _, _ = model_and_inputs()
    baseline.eval(); model.eval()
    with torch.no_grad():
        actual, expected = model(images, boxes), baseline(images, boxes)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a['boxes'], b['boxes'], rtol=0, atol=0)
    optimizer.fusion_monitor.close()


def test_monitor_has_no_output_or_gradient_side_effects_and_no_graph_retention():
    torch.manual_seed(41)
    a = OptionalDepthFusion(4, depth_dropout=0).train()
    with torch.no_grad():
        a.depth_proj.weight.normal_()
    b = deepcopy(a)
    monitor = FusionMonitor(a, every=2)
    f = torch.randn(1, 4, 2, 2)
    d = torch.full((1, 1, 4, 4), 3.)
    y = a([f], d, image_hw=(4, 4))[0]
    z = b([f], d, image_hw=(4, 4))[0]
    torch.testing.assert_close(y, z, rtol=0, atol=0)
    assert not monitor.active
    assert all(not value.requires_grad and value.grad_fn is None for value in monitor.stats.values())
    y.square().sum().backward(); z.square().sum().backward()
    torch.testing.assert_close(a.depth_proj.weight.grad, b.depth_proj.weight.grad, rtol=0, atol=0)
    metrics = monitor.collect()
    expected_delta = y-f
    assert metrics['fusion/current/depth_rms'] == pytest.approx(expected_delta.square().mean().sqrt().item())
    assert metrics['fusion/current/nonzero_depth_input_fraction'] == 1
    assert monitor.stats == {}
    monitor.step = 1
    a([f], d, image_hw=(4, 4))
    assert monitor.collect() == {}
    monitor.step = 2
    a([f], None, image_hw=(4, 4))
    assert monitor.collect()['fusion/current/depth_rms'] == 0
    monitor.close()


def test_monitor_resume_interval_and_non_rank_zero(tmp_path, monkeypatch):
    model, images, boxes, depths = model_and_inputs()
    optimizer = build_optimizer(model, monitor_every=2, monitor_path=tmp_path/'fusion.jsonl')
    optimizer.param_groups[0]['fusion_monitor_step'] = 17
    state = optimizer.state_dict()
    optimizer.load_state_dict(state)
    assert optimizer.fusion_monitor.step == 17
    monkeypatch.setattr(FusionMonitor, 'is_rank_zero', staticmethod(lambda: False))
    optimizer.fusion_monitor.step = 18
    model(images[:2], boxes, depths=depths[:2])
    assert optimizer.fusion_monitor.stats == {} and optimizer.fusion_monitor.collect() == {}
    assert not (tmp_path/'fusion.jsonl').exists()
    optimizer.fusion_monitor.close()


def test_lightning_callback_logs_existing_framework_metrics(tmp_path):
    from wilddet3d.tracking.fusion_callback import DepthFusionMonitorCallback
    model, images, boxes, depths = model_and_inputs()
    logged = {}
    module = SimpleNamespace(model=model, log_dict=lambda metrics, **kw: logged.update(metrics))
    trainer = SimpleNamespace(global_step=0, default_root_dir=tmp_path)
    callback = DepthFusionMonitorCallback(every=100)
    callback.on_train_start(trainer, module)
    callback.on_train_batch_start(trainer, module, None, 0)
    out = model(images[:2], boxes, depths=depths[:2])[-1]
    out['object_score_logits'].square().mean().backward()
    callback.on_before_optimizer_step(trainer, module, None)
    assert logged['fusion/depth_fusion/grad_rms'] > 0
    assert (tmp_path/'depth_fusion.jsonl').exists()
    callback.teardown(trainer, module, 'fit')


def test_monitor_checkpoint_recompute_is_not_double_counted():
    model, images, boxes, depths = model_and_inputs()
    model.tracker.memory_attention.use_act_checkpoint = True
    monitor = FusionMonitor(model)
    out = model(images[:2], boxes, depths=depths[:2])[-1]
    counts = {name: value.clone() for name, value in monitor.stats.items()}
    out['object_score_logits'].square().mean().backward()
    for key, value in counts.items():
        torch.testing.assert_close(monitor.stats[key], value, rtol=0, atol=0)
    monitor.close()


def test_monitor_reads_unscaled_gradients_and_accumulates_microbatches():
    module = OptionalDepthFusion(4, depth_dropout=0).train()
    optimizer = torch.optim.SGD(module.parameters(), lr=.01)
    monitor = FusionMonitor(module, every=1).bind_optimizer(optimizer)
    scaler = torch.amp.GradScaler('cpu', init_scale=128.)
    for depth in (2., 7.):
        f = torch.ones(1, 4, 2, 2)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            loss = module([f], torch.full((1, 1, 4, 4), depth), image_hw=(4, 4))[0].square().mean()
        scaler.scale(loss).backward()
    assert monitor.stats['current'][2] == 32  # both microbatches, not only last
    expected = module.depth_proj.weight.grad.float().square().mean().sqrt()/scaler.get_scale()
    scaler.step(optimizer); scaler.update()
    assert monitor.last_metrics['fusion/current/grad_rms'] == pytest.approx(expected.item())
    assert monitor.step == 1
    monitor.close()


def test_real_lightning_loop_emits_monitor_and_updates_depth(tmp_path):
    import lightning.pytorch as pl
    from wilddet3d.tracking.fusion_callback import DepthFusionMonitorCallback
    from torch.utils.data import DataLoader, TensorDataset

    class TrainingModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.model = OptionalDepthFusion(4, depth_dropout=0)
        def training_step(self, batch, batch_idx):
            f, d = batch
            return self.model([f], d, image_hw=(4, 4))[0].square().mean()
        def configure_optimizers(self):
            return torch.optim.SGD(self.model.parameters(), lr=.01)

    module = TrainingModule()
    callback = DepthFusionMonitorCallback(every=1)
    trainer = pl.Trainer(accelerator='cpu', devices=1, max_steps=2, logger=False,
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, default_root_dir=tmp_path,
                         callbacks=[callback])
    loader = DataLoader(TensorDataset(torch.ones(2, 4, 2, 2), torch.ones(2, 1, 4, 4)*3), batch_size=1)
    trainer.fit(module, train_dataloaders=loader)
    rows = [json.loads(line) for line in (tmp_path/'depth_fusion.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [0, 1]
    assert rows[1]['metrics']['fusion/current/depth_rms'] > 0
    assert 'fusion/current/grad_rms' in trainer.callback_metrics
