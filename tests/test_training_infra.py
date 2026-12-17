"""Task boundaries, optimization totals and actual Lightning loader resume."""
from copy import deepcopy
from types import SimpleNamespace
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from wilddet3d.training.connectors import TaskDataConnector
from wilddet3d.training.mixed_loader import MixedTaskLoader
from wilddet3d.training.task_loss import TaskLossAdapter, assert_unique_optimizer_parameters
from wilddet3d.training.callbacks import TrainingStateCallback, capture_rng_state, restore_rng_state


class RandomDataset(Dataset):
    def __init__(self, count=12):
        self.count = count
        self.reads = []

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        self.reads.append(index)
        return torch.tensor([index, random.random(), np.random.random(), torch.rand(()).item()])


def random_collate(samples):
    return torch.stack(samples) + torch.tensor([0., random.random(), np.random.random(), torch.rand(()).item()])


class TinyImageTask(nn.Module):
    """Importable config target used to exercise Vis4D's real object builder."""
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 1)

    def forward(self, task, image_inputs):
        return {"task": task, "image_output": self.head(image_inputs["samples"][:, 1:2])}


class TinyLegacyImageLoss(nn.Module):
    def forward(self, output, batch):
        total = (output - batch[:, 2:3]).square().mean()
        return total, {"loss": total.detach().item()}


def tiny_image_connector(batch):
    return {"samples": batch}


def make_loader(workers=0, seed=7, count=12):
    return MixedTaskLoader({"image_detection": DataLoader(RandomDataset(count), batch_size=2,
                           shuffle=True, num_workers=workers, persistent_workers=workers > 0,
                           collate_fn=random_collate)}, {"image_detection": count//2}, seed=seed,
                           manifest_hash="fixture_v1")


def consume(loader):
    values = []
    for batch in loader:
        values.append(batch["image_batch"].clone())
        loader.acknowledge(batch["_schedule"])
    return values


def test_connector_never_forwards_targets_or_future_labels():
    inputs = {"images": torch.zeros(2, 3, 4, 4), "initial_boxes": torch.ones(1, 4)}
    batch = {"task": "video_3d", "clips": [{"inputs": inputs, "targets": {"future": object()}}]}
    out = TaskDataConnector()(batch)
    assert out == {"task": "video_3d", "inputs": [inputs]}
    image = object()
    connector = TaskDataConnector(image_connector=lambda value: {"legacy_batch": value})
    assert connector({"task": "image_detection", "image_batch": image})["image_inputs"]["legacy_batch"] is image
    legacy_video = object()
    assert connector({"task": "video_box_parity", "parity_input": legacy_video})["parity_input"] is legacy_video


def test_task_loss_does_not_double_count_sam_parts_and_registers_state():
    class Criterion(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.tensor(2.))
        def forward(self, output, batch):
            x = output["x"]
            return {"core_loss": self.weight*x, "part_a": x, "part_b": x}
    loss = TaskLossAdapter(box_parity_loss=Criterion())
    x = torch.tensor(3., requires_grad=True)
    total, metrics = loss({"task": "video_box_parity", "x": x}, {"task": "video_box_parity"})
    total.backward()
    assert total.item() == 6. and x.grad.item() == 2.
    assert metrics["video_box_parity/part_a"] == 3.
    assert "box_parity_loss.weight" in dict(loss.named_buffers())


def test_image_loss_is_delegated_without_weight_or_structure_changes():
    old_output, old_batch = object(), object()
    total = torch.tensor(3., requires_grad=True)
    metrics = {"old/metric": 17.}
    def legacy(output, batch):
        assert output is old_output and batch is old_batch
        return total, metrics
    adapter = TaskLossAdapter(image_loss=legacy)
    got, logs = adapter({"task": "image_detection", "image_output": old_output},
                        {"task": "image_detection", "image_batch": old_batch})
    assert got is total and logs is metrics


def test_optimizer_parameter_alias_is_rejected():
    p = nn.Parameter(torch.ones(1))
    fake = SimpleNamespace(param_groups=[{"params": [p]}, {"params": [p]}])
    with pytest.raises(ValueError, match="more than once"):
        assert_unique_optimizer_parameters(fake)


def test_task_budget_schedule_is_same_on_ranks_and_differs_next_epoch():
    tasks = {"image_detection": [torch.tensor(i) for i in range(7)],
             "video_3d": [{"task": "video_3d", "clips": []} for _ in range(5)]}
    a = MixedTaskLoader(tasks, {"image_detection": 7, "video_3d": 5}, rank=0, world_size=2)
    b = MixedTaskLoader(tasks, {"image_detection": 7, "video_3d": 5}, rank=1, world_size=2)
    assert a._schedule == b._schedule
    original = list(a._schedule)
    for batch in a:
        a.acknowledge(batch["_schedule"])
    a.set_epoch(1)
    assert a._schedule != original
    assert a._schedule.count("video_3d") == 5
    with pytest.raises(ValueError, match="exceeds"):
        MixedTaskLoader(tasks, {"image_detection": 8, "video_3d": 5})


def test_occurrence_aware_dataset_receives_epoch_and_duplicate_occurrences():
    class OccurrenceDataset(Dataset):
        accepts_occurrence_index = True
        def __len__(self):
            return 1
        def __getitem__(self, request):
            return torch.tensor(request)
    dl = DataLoader(OccurrenceDataset(), batch_size=1, sampler=[0, 0])
    loader = MixedTaskLoader({"image_detection": dl}, {"image_detection": 2})
    got = torch.cat(consume(loader))
    torch.testing.assert_close(got, torch.tensor([[0, 0, 0], [0, 0, 1]]))
    loader.set_epoch(3)
    # Same outer iterator is valid after Lightning changes its sampler's epoch.
    batch = next(loader)
    torch.testing.assert_close(batch["image_batch"], torch.tensor([[0, 3, 0]]))


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_uses_consumed_cursor_and_reproduces_worker_and_collator_rng(workers):
    baseline = consume(make_loader(workers))
    first = make_loader(workers)
    iterator = iter(first)
    for _ in range(2):
        batch = next(iterator)
        first.acknowledge(batch["_schedule"])
    prefetched = next(iterator)  # yielded/prefetched, but not trained or acknowledged
    saved = deepcopy(first.state_dict())
    assert saved["consumed"] == 2
    resumed = make_loader(workers)
    resumed.load_state_dict(saved)
    actual = consume(resumed)
    for got, expected in zip(actual, baseline[2:]):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[0], prefetched["image_batch"], rtol=0, atol=0)
    if workers == 0:
        # Four remaining batches only: old indices were replayed, old data wasn't.
        assert len(resumed.loaders["image_detection"].dataset.dataset.reads) == 8


def test_manifest_world_and_duplicate_ack_are_checked():
    loader = make_loader()
    batch = next(iter(loader))
    loader.acknowledge(batch["_schedule"])
    with pytest.raises(ValueError, match="acknowledgement"):
        loader.acknowledge(batch["_schedule"])
    for key, value in [("manifest_hash", "changed"), ("world_size", 17)]:
        state = deepcopy(loader.state_dict()); state[key] = value
        with pytest.raises(ValueError, match=key):
            make_loader().load_state_dict(state)


def test_distributed_plain_loader_requires_real_rank_sharding():
    data = RandomDataset()
    with pytest.raises(ValueError, match="sharded"):
        MixedTaskLoader({"image_detection": DataLoader(data, batch_size=2)},
                        {"image_detection": 2}, rank=0, world_size=2)
    loaders = []
    for rank in range(2):
        dl = DataLoader(data, batch_size=2, sampler=DistributedSampler(data, num_replicas=2, rank=rank))
        loaders.append(MixedTaskLoader({"image_detection": dl}, {"image_detection": 3}, rank=rank, world_size=2))
    ids = [set(torch.cat(consume(loader))[:, 0].tolist()) for loader in loaders]
    assert not ids[0] & ids[1]


def test_callback_rng_roundtrip_and_loader_aligned_accumulation():
    callback = TrainingStateCallback(metadata={"manifest": "x"})
    trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=1, global_rank=0)
    checkpoint = {}
    callback.on_save_checkpoint(trainer, None, checkpoint)
    expected = (random.random(), np.random.random(), torch.rand(3))
    callback.on_load_checkpoint(trainer, None, checkpoint)
    random.random(); np.random.random(); torch.rand(21)
    callback.on_train_batch_start(trainer, None, None, 0)
    actual = (random.random(), np.random.random(), torch.rand(3))
    assert actual[:2] == expected[:2]
    torch.testing.assert_close(actual[2], expected[2], rtol=0, atol=0)
    # accumulation must be the MixedTaskLoader's (one task per optimizer step) ...
    trainer.accumulate_grad_batches = 2
    with pytest.raises(ValueError, match="accumulate"):
        TrainingStateCallback._check_accumulation(trainer, SimpleNamespace(accumulate=1))
    TrainingStateCallback._check_accumulation(trainer, SimpleNamespace(accumulate=2))
    # ... and checkpoints only fall on complete accumulation windows
    from wilddet3d.training.mixed_loader import MixedTaskLoader
    loader = MixedTaskLoader({'video_3d': [{'task': 'video_3d'}] * 4}, {'video_3d': 4}, rank=0, world_size=1,
                             accumulate=2)
    trainer.train_dataloader, loader.consumed = loader, 1
    with pytest.raises(ValueError, match="accumulation window"):
        callback.on_save_checkpoint(trainer, None, {})
    loader.consumed = 2
    callback.on_save_checkpoint(trainer, None, {})


def test_callback_checks_full_coder_and_resume_behavior_and_scheduler_cursor():
    from vis4d.engine.callbacks import LRSchedulerCallback
    criterion = SimpleNamespace(export_coder_spec=lambda: {"depth_scale": 2., "canonical_rotation": True})
    video = SimpleNamespace(predict_3d=True, box_coder=SimpleNamespace(depth_scale=2., canonical_rotation=True))
    model = SimpleNamespace(initialization={"checkpoint": "fixture"}, phase="head", video_model=video)
    module = SimpleNamespace(model=model, loss_module=SimpleNamespace(video_loss=criterion))
    scheduler_callback = LRSchedulerCallback()
    step_checkpoint = SimpleNamespace(_last_global_step_saved=0)
    trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=1, global_rank=0,
                              global_step=13, callbacks=[scheduler_callback, step_checkpoint], optimizers=[])
    callback = TrainingStateCallback()
    callback.on_train_start(trainer, module)
    assert scheduler_callback.last_step == 13
    assert step_checkpoint._last_global_step_saved == 13   # no re-save mid-accumulation right after resume
    checkpoint = {}
    callback.on_save_checkpoint(trainer, module, checkpoint)
    model.phase = "temporal"
    with pytest.raises(ValueError, match="Runtime"):
        callback.on_load_checkpoint(trainer, module, checkpoint)
    video.box_coder.canonical_rotation = False
    with pytest.raises(ValueError, match="coder"):
        callback.on_train_start(trainer, module)


def test_callback_rejects_legacy_or_missing_mixed_resume_state():
    callback = TrainingStateCallback()
    trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=1, global_rank=0,
                              global_step=0, callbacks=[], optimizers=[])
    checkpoint = {}
    callback.on_save_checkpoint(trainer, None, checkpoint)
    legacy = deepcopy(checkpoint)
    legacy[callback.CHECKPOINT_KEY]["version"] = 1
    with pytest.raises(ValueError, match="complete WildTrack"):
        callback.on_load_checkpoint(trainer, None, legacy)
    callback.on_load_checkpoint(trainer, None, checkpoint)
    trainer.train_dataloader = make_loader()
    with pytest.raises(ValueError, match="committed loader state"):
        callback.on_train_start(trainer, None)


def test_fusion_monitor_is_accepted_by_real_vis4d_cli_callback_contract():
    from vis4d.engine.callbacks import Callback
    from wilddet3d.tracking.fusion_callback import DepthFusionMonitorCallback
    assert isinstance(DepthFusionMonitorCallback(), Callback)


def test_real_vis4d_training_module_datamodule_and_trainer(tmp_path):
    from ml_collections import ConfigDict
    from lightning.pytorch.loggers import CSVLogger
    from vis4d.config import class_config
    from vis4d.engine.training_module import TrainingModule
    from vis4d.engine.data_module import DataModule
    from vis4d.engine.trainer import PLTrainer
    from vis4d.engine.callbacks import LRSchedulerCallback
    from wilddet3d.tracking.fusion_callback import DepthFusionMonitorCallback

    module = TrainingModule(
        model_cfg=class_config(TinyImageTask),
        optimizers_cfg=[ConfigDict({"optimizer": class_config(torch.optim.AdamW, lr=.01),
                                    "param_groups": None, "lr_schedulers": None})],
        loss_module=TaskLossAdapter(image_loss=TinyLegacyImageLoss()),
        train_data_connector=TaskDataConnector(image_connector=tiny_image_connector),
        test_data_connector=None, seed=19,
    )
    datamodule = DataModule(ConfigDict({"train_dataloader": class_config(make_loader, workers=0),
                                       "test_dataloader": []}))
    trainer = PLTrainer(work_dir=str(tmp_path), exp_name="vis4d-smoke", version="fixture",
                        accelerator="cpu", devices=1, max_steps=2, num_sanity_val_steps=0,
                        limit_val_batches=0, enable_progress_bar=False, enable_model_summary=False,
                        use_distributed_sampler=False, logger=CSVLogger(tmp_path, name="logs"),
                        callbacks=[TrainingStateCallback(metadata={"fixture": 1}),
                                   DepthFusionMonitorCallback(every=1), LRSchedulerCallback()])
    trainer.fit(module, datamodule=datamodule)
    assert trainer.global_step == 2
    assert trainer.train_dataloader.consumed == 2
    assert module.model.head.weight.grad is not None


def test_actual_vis4d_step_checkpoint_resume_after_second_epoch(tmp_path):
    """Real Vis4D optimizer setup creates its loader before loop restoration."""
    from ml_collections import ConfigDict
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from vis4d.config import class_config
    from vis4d.engine.training_module import TrainingModule
    from vis4d.engine.data_module import DataModule
    from vis4d.engine.trainer import PLTrainer
    from vis4d.engine.callbacks import LRSchedulerCallback

    class RecordingModule(TrainingModule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen, self.seen_lrs = [], []
        def training_step(self, batch, batch_idx):
            self.seen.append(batch["image_batch"].clone())
            self.seen_lrs.append(self.optimizers().param_groups[0]["lr"])
            return super().training_step(batch, batch_idx)

    def run(name, max_steps, checkpoint=None):
        module = RecordingModule(
            model_cfg=class_config(TinyImageTask),
            optimizers_cfg=[ConfigDict({
                "optimizer": class_config(torch.optim.AdamW, lr=.01), "param_groups": None,
                "lr_schedulers": [ConfigDict({
                    "scheduler": class_config(torch.optim.lr_scheduler.StepLR, step_size=2, gamma=.5),
                    "begin": 0, "end": -1, "epoch_based": False,
                    "convert_epochs_to_steps": False, "convert_attributes": None,
                })],
            })],
            loss_module=TaskLossAdapter(image_loss=TinyLegacyImageLoss()),
            train_data_connector=TaskDataConnector(image_connector=tiny_image_connector),
            test_data_connector=None, seed=19,
        )
        datamodule = DataModule(ConfigDict({
            "train_dataloader": class_config(make_loader, workers=2, count=4), "test_dataloader": [],
        }))
        checkpointer = ModelCheckpoint(dirpath=tmp_path/name/"checkpoints", every_n_train_steps=4,
            every_n_epochs=0, save_on_train_epoch_end=False, save_last="link", save_top_k=1)
        trainer = PLTrainer(work_dir=str(tmp_path), exp_name=name, version="fixture", seed=19,
            accelerator="cpu", devices=1, max_steps=max_steps, num_sanity_val_steps=0,
            limit_val_batches=0, enable_progress_bar=False, enable_model_summary=False,
            use_distributed_sampler=False, logger=CSVLogger(tmp_path, name=name),
            checkpoint_callback=checkpointer,
            callbacks=[TrainingStateCallback(metadata={"fixture": "actual_vis4d"}), LRSchedulerCallback()])
        trainer.fit(module, datamodule=datamodule, ckpt_path=checkpoint)
        return module, trainer

    baseline, baseline_trainer = run("baseline", 6)
    _, partial_trainer = run("partial", 4)
    checkpoint = partial_trainer.checkpoint_callback.last_model_path
    state = torch.load(checkpoint, weights_only=False)
    assert state[TrainingStateCallback.CHECKPOINT_KEY]["mixed_loader"]["epoch"] == 1
    assert state[TrainingStateCallback.CHECKPOINT_KEY]["mixed_loader"]["consumed"] == 2
    resumed, resumed_trainer = run("resumed", 6, checkpoint)
    assert len(resumed.seen) == 2 and resumed_trainer.global_step == 6
    for actual, expected in zip(resumed.seen, baseline.seen[4:]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert resumed.seen_lrs == baseline.seen_lrs[4:]
    for name, value in resumed.model.state_dict().items():
        torch.testing.assert_close(value, baseline.model.state_dict()[name], rtol=0, atol=0)
    actual, expected = (trainer.optimizers[0].state_dict() for trainer in (resumed_trainer, baseline_trainer))
    assert actual["param_groups"] == expected["param_groups"]
    for parameter, terms in actual["state"].items():
        for name, value in terms.items():
            torch.testing.assert_close(value, expected["state"][parameter][name], rtol=0, atol=0)


@pytest.mark.parametrize("break_step,early_setup,count", [
    pytest.param(2, False, 12, id="lightning_mid_epoch"),
    pytest.param(6, False, 12, id="lightning_epoch_end"),
    pytest.param(3, True, 4, id="vis4d_mid_second_epoch"),
    pytest.param(4, True, 4, id="vis4d_second_epoch_end"),
])
def test_actual_lightning_consumed_loader_checkpoint_and_next_update(tmp_path, break_step, early_setup, count):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from ml_collections import ConfigDict
    from vis4d.config import class_config
    from vis4d.engine.callbacks import LRSchedulerCallback
    from vis4d.engine.optim.scheduler import LRSchedulerWrapper

    class Model(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(.3))
            self.seen = []
            self.seen_lrs = []
        def training_step(self, batch, batch_idx):
            x = batch["image_batch"]
            self.seen.append(x.clone())
            self.seen_lrs.append(self.optimizers().param_groups[0]["lr"])
            # Model RNG is separate from occurrence-seeded dataset/collator RNG.
            return (self.weight*x[:, 1] + torch.rand_like(x[:, 1]) - x[:, 2]).square().mean()
        def configure_optimizers(self):
            if early_setup:
                # Vis4D does this to obtain steps_per_epoch before Lightning
                # restores loop/combined-loader state from the checkpoint.
                self.trainer.fit_loop.setup_data()
            optimizer = torch.optim.AdamW(self.parameters(), lr=.01)
            scheduler = LRSchedulerWrapper([ConfigDict({
                "scheduler": class_config(torch.optim.lr_scheduler.StepLR, step_size=2, gamma=.5),
                "begin": 0, "end": -1, "epoch_based": False,
                "convert_epochs_to_steps": False, "convert_attributes": None,
            })], optimizer, steps_per_epoch=count//2)
            return [optimizer], [scheduler]
        def lr_scheduler_step(self, scheduler, metric):
            scheduler.step(self.current_epoch)

    class Data(pl.LightningDataModule):
        def train_dataloader(self):
            return make_loader(workers=2, count=count)

    def run(max_steps, ckpt=None, save=False):
        pl.seed_everything(19, workers=True)
        model = Model()
        callbacks = [TrainingStateCallback(metadata={"manifest": "fixture_v1"}), LRSchedulerCallback()]
        if save:
            callbacks.append(ModelCheckpoint(dirpath=tmp_path, every_n_train_steps=break_step,
                every_n_epochs=0, save_on_train_epoch_end=False, save_last="link", save_top_k=1))
        trainer = pl.Trainer(accelerator="cpu", devices=1, max_steps=max_steps,
                             logger=False, enable_progress_bar=False, enable_model_summary=False,
                             enable_checkpointing=save, callbacks=callbacks, use_distributed_sampler=False)
        trainer.fit(model, datamodule=Data(), ckpt_path=ckpt)
        return model, trainer
    uninterrupted, uninterrupted_trainer = run(break_step + 2)
    _, partial_trainer = run(break_step, save=True)
    resumed, resumed_trainer = run(break_step + 2, ckpt=partial_trainer.checkpoint_callback.last_model_path)
    assert len(resumed.seen) == 2 and resumed_trainer.global_step == break_step + 2
    for got, expected in zip(resumed.seen, uninterrupted.seen[break_step:]):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert resumed.seen_lrs == uninterrupted.seen_lrs[break_step:]
    torch.testing.assert_close(resumed.weight, uninterrupted.weight, rtol=0, atol=0)
    saved_optim = resumed_trainer.optimizers[0].state_dict()
    expected_optim = uninterrupted_trainer.optimizers[0].state_dict()
    assert saved_optim["param_groups"] == expected_optim["param_groups"]
    for key, value in saved_optim["state"][0].items():
        torch.testing.assert_close(value, expected_optim["state"][0][key], rtol=0, atol=0)


def _gloo_resume_worker(rank, init_path, result_path):
    import torch.distributed as dist
    from datetime import timedelta
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        def make_shard():
            dataset = RandomDataset(24)
            sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=13)
            source = DataLoader(dataset, batch_size=2, sampler=sampler, collate_fn=random_collate)
            return MixedTaskLoader({"image_detection": source}, {"image_detection": 6},
                                    seed=7, manifest_hash="rank_fixture")
        baseline = consume(make_shard())
        partial = make_shard()
        iterator = iter(partial)
        for _ in range(2):
            batch = next(iterator)
            partial.acknowledge(batch["_schedule"])
        next(iterator)  # Unconsumed outer prefetch must not reach the checkpoint.
        shared_state = [partial.state_dict() if rank == 0 else None]
        dist.broadcast_object_list(shared_state, src=0)
        resumed = make_shard()
        resumed.load_state_dict(shared_state[0])
        for got, expected in zip(consume(resumed), baseline[2:]):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

        random.seed(100 + rank); np.random.seed(100 + rank); torch.manual_seed(100 + rank)
        trainer = SimpleNamespace(accumulate_grad_batches=1, world_size=2, global_rank=rank,
                                  train_dataloader=partial, optimizers=[], callbacks=[], global_step=2)
        callback = TrainingStateCallback(metadata={"fixture": "two_rank"})
        checkpoint = {}
        callback.on_save_checkpoint(trainer, None, checkpoint)
        expected_rng = (random.random(), np.random.random(), torch.rand(3))
        assert checkpoint[callback.CHECKPOINT_KEY]["world_size"] == 2
        assert not torch.equal(checkpoint[callback.CHECKPOINT_KEY]["rng_by_rank"][0]["torch"],
                               checkpoint[callback.CHECKPOINT_KEY]["rng_by_rank"][1]["torch"])
        # Real rank-zero checkpoint payload is restored on each rank.
        shared_checkpoint = [checkpoint if rank == 0 else None]
        dist.broadcast_object_list(shared_checkpoint, src=0)
        callback.on_load_checkpoint(trainer, None, shared_checkpoint[0])
        trainer.train_dataloader = make_shard()
        callback.on_train_start(trainer, None)
        for got, expected in zip(consume(trainer.train_dataloader), baseline[2:]):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        random.random(); np.random.random(); torch.rand(19)
        callback.on_train_batch_start(trainer, None, None, 0)
        actual_rng = (random.random(), np.random.random(), torch.rand(3))
        assert expected_rng[:2] == actual_rng[:2]
        torch.testing.assert_close(expected_rng[2], actual_rng[2], rtol=0, atol=0)
        ids = torch.cat(baseline)[:, 0].to(torch.int64)
        torch.save({"ids": ids, "rng": actual_rng[2]}, f"{result_path}.{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_real_two_rank_checkpoint_rng_and_sharded_resume(tmp_path):
    """Collectives and rank-zero payload replay, separate from full model DDP."""
    import torch.multiprocessing as mp
    mp.spawn(_gloo_resume_worker, args=(str(tmp_path / "gloo_init"), str(tmp_path / "result")),
             nprocs=2, join=True)
    results = [torch.load(tmp_path / f"result.{rank}.pt", weights_only=True) for rank in range(2)]
    assert not set(results[0]["ids"].tolist()) & set(results[1]["ids"].tolist())
    assert not torch.equal(results[0]["rng"], results[1]["rng"])
