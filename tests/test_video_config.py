"""Exercise Vis4D config instantiation and the real launcher without large weights."""
from __future__ import annotations

import builtins
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from ml_collections import ConfigDict, FieldReference
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import yaml

from vis4d.config import class_config, copy_and_resolve_references, instantiate_classes
from vis4d.config.typing import ExperimentConfig, DataConfig
from wilddet3d.training.configuration import plain_config


class ToyImage(nn.Module):
    def __init__(self, width=2):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))


class ToyImageCriterion(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = parts


class ToyImageConnector:
    def __call__(self, batch):
        return {"legacy": batch}


def make_image_loader(batch_size, seed):
    return DataLoader(TensorDataset(torch.arange(12)), batch_size=batch_size,
                      generator=torch.Generator().manual_seed(seed))


class StubVideoDataset(Dataset):
    """Constructor-only substitute for WT3DClipDataset / NativeMaskVideoDataset; decoding has its own tests."""
    accepts_occurrence_index = True
    def __init__(self, source, root, *args, clip_length, max_objects,
                 seed, random_start, depth_dropout, photometric, sampling_fps=None, **kwargs):
        self.source, self.kwargs = source, kwargs
        self.seed = seed
        self.clip_length = clip_length
        self.options = (random_start, depth_dropout, photometric)
        self.manifest_sha256 = hashlib.sha256(json.dumps(source, default=str).encode()).hexdigest()
    def __len__(self):
        return 12
    def __getitem__(self, item):
        raise AssertionError("Config tests must not decode source videos")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    # Isolate tests from a live launcher's environment.
    for name in list(__import__('os').environ):
        if name.startswith("WILDTRACK_"):
            monkeypatch.delenv(name)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"video_id":"fixture","rgb":"v.mp4","manual":"v.json","container":"v.h5"}\n')
    wt3d = tmp_path / "wt3d"
    (wt3d / "wt3d_v1/sav/train").mkdir(parents=True)
    (wt3d / "wt3d_v1/sav/train/index.jsonl").write_text('{"video_id":"sav_fixture"}\n')
    (wt3d / "heldout_registry.json").write_text('{"datasets": {}, "aliases": {}}')
    student = tmp_path / "student.pt"
    student.write_bytes(b"must-not-load-real-weights")
    image = tmp_path / "image.pt"
    image.write_bytes(b"must-not-load-image-weights")
    for name, value in {"WILDTRACK_WT3D_ROOT": str(wt3d), "WILDTRACK_STUDENT": str(student),
                        "WILDTRACK_SEED": "37", "WILDTRACK_WORKERS": "0"}.items():
        monkeypatch.setenv(name, value)
    config = importlib.import_module("configs.training.video_3d")
    monkeypatch.setattr(config, "source_digest", lambda: "fixture-source-digest")
    # Both readers are imported inside build_task_loaders; substitute them at their modules.
    monkeypatch.setattr("wilddet3d.data.wt3d_clip.WT3DClipDataset", StubVideoDataset)
    monkeypatch.setattr("wilddet3d.data.legacy.native_mask_sav.NativeMaskVideoDataset", StubVideoDataset)
    return SimpleNamespace(manifest=manifest, student=student, image=image, config=config, wt3d=wt3d)


def test_step_checkpoint_skips_tiny_epoch_saves(inputs, monkeypatch):
    monkeypatch.setenv('WILDTRACK_CHECKPOINT_STEPS', '64')
    cfg = inputs.config.get_config()
    callback = instantiate_classes(cfg.pl_trainer.checkpoint_callback)
    assert callback._every_n_train_steps == 64
    assert callback._every_n_epochs == 0
    assert callback._save_on_train_epoch_end is False
    assert callback.save_last == 'link'
    monkeypatch.setenv('WILDTRACK_CHECKPOINT_STEPS', '-1')
    with pytest.raises(ValueError, match='nonnegative'):
        inputs.config.get_config()


@pytest.fixture
def image_config(inputs, monkeypatch):
    original = ExperimentConfig()
    original.image_batch_size = 3
    original.model = class_config(ToyImage, width=2)
    original.data = DataConfig({
        "train_dataloader": class_config(make_image_loader, batch_size=original.image_batch_size, seed=991),
        "test_dataloader": [],
    })
    original.train_data_connector = class_config(ToyImageConnector)
    # ConfigDict inside list is the exact shape that shallow to_dict misses.
    original.loss = class_config(ToyImageCriterion, parts=[ConfigDict({"scale": 2.})])
    module = ModuleType("wildtrack_fixture_image_config")
    module.get_config = lambda: original
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("WILDTRACK_IMAGE_CONFIG", module.__name__)
    monkeypatch.setenv("WILDTRACK_IMAGE_CHECKPOINT", str(inputs.image))
    monkeypatch.setenv("WILDTRACK_IMAGE_BATCHES", "2")
    monkeypatch.setenv("WILDTRACK_VIDEO_BATCHES", "3")
    return original


def test_video_config_never_imports_global_vis4d_zoo(inputs, monkeypatch):
    original = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        if name == "vis4d.zoo" or name.startswith("vis4d.zoo."):
            raise AssertionError("new video config must not import Vis4D's global zoo")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    config = importlib.reload(inputs.config)
    monkeypatch.setattr(config, "source_digest", lambda: "fixture-source-digest")
    cfg = config.get_config()
    assert cfg.seed == cfg.pl_trainer.seed == cfg.data.train_dataloader.init_args.seed == 37
    assert cfg.data.train_dataloader.init_args.expected_seed == 37
    assert cfg.pl_trainer.use_distributed_sampler is False
    assert cfg.pl_trainer.accumulate_grad_batches == 1
    assert cfg.data.test_dataloader == []
    assert cfg.model.class_path.endswith("build_native_mask_router")


def test_callback_metadata_is_json_data_not_recursive_model_instantiation(inputs, monkeypatch):
    cfg = inputs.config.get_config()
    def forbidden_build(*args, **kwargs):
        raise AssertionError("callback metadata attempted to build the full model")
    monkeypatch.setattr("wilddet3d.training.native_mask_build.build_native_mask_router", forbidden_build)
    from vis4d.engine.callbacks import Callback
    callbacks = [instantiate_classes(c) for c in cfg.callbacks]
    assert all(isinstance(c, Callback) for c in callbacks)
    metadata = callbacks[0].metadata
    index = inputs.wt3d / "wt3d_v1/sav/train/index.jsonl"
    assert metadata["data_source"] == "wt3d_v1"
    assert metadata["wt3d_index_sha256"] == hashlib.sha256(index.read_bytes()).hexdigest()
    assert json.loads(metadata["model_config_json"])["class_path"].endswith("build_native_mask_router")
    assert json.loads(metadata["data_config_json"])["train_dataloader"]["init_args"]["seed"] == 37
    loss = instantiate_classes(cfg.loss)
    assert loss.video_loss.export_coder_spec()["canonical_rotation"] is True


@pytest.mark.parametrize("name,value,match", [
    ("WILDTRACK_PHASE", "typo", "phase"),
    ("WILDTRACK_SEED", "-1", "SEED"),
    ("WILDTRACK_FRAMES", "0", "limits"),
    ("WILDTRACK_BATCH_SIZE", "0", "limits"),
    ("WILDTRACK_MAX_OBJECTS", "0", "limits"),
    ("WILDTRACK_WORKERS", "-1", "limits"),
    ("WILDTRACK_LR", "nan", "LR"),
    ("WILDTRACK_FPS", "0", "FPS"),
    ("WILDTRACK_FPS", "nan", "FPS"),
])
def test_invalid_environment_fails_before_loading_model(inputs, monkeypatch, name, value, match):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        inputs.config.get_config()


def test_overfit_turns_off_all_dataset_randomness_and_slot_permutation(inputs, monkeypatch):
    monkeypatch.setenv("WILDTRACK_OVERFIT", "1")
    cfg = inputs.config.get_config()
    args = cfg.data.train_dataloader.init_args
    assert (args.random_start, args.depth_dropout, args.photometric) == (False, False, False)
    assert cfg.model.init_args.random_slots_training is False
    assert cfg.log_every_n_steps == 1


def test_sampling_fps_default_override_and_checkpoint_metadata(inputs, monkeypatch):
    for rate in (2, 6):
        if rate == 6:
            monkeypatch.setenv('WILDTRACK_FPS', '6')
        cfg = inputs.config.get_config()
        assert cfg.data.train_dataloader.init_args.sampling_fps == rate
        metadata = instantiate_classes(cfg.callbacks[0]).metadata
        assert metadata['sampling_fps'] == rate
        assert json.loads(metadata['data_config_json'])['train_dataloader']['init_args']['sampling_fps'] == rate


def test_explicit_step_checkpoint_does_not_save_every_short_epoch(inputs, monkeypatch):
    from lightning.pytorch.callbacks import ModelCheckpoint
    monkeypatch.setenv("WILDTRACK_CHECKPOINT_STEPS", "64")
    cfg = inputs.config.get_config()
    callback = instantiate_classes(cfg.pl_trainer.checkpoint_callback)
    assert isinstance(callback, ModelCheckpoint)
    assert callback._every_n_train_steps == 64
    assert callback._every_n_epochs == 0
    assert callback._save_on_train_epoch_end is False
    assert callback.save_last == "link" and callback.save_top_k == 1
    monkeypatch.setenv("WILDTRACK_CHECKPOINT_STEPS", "-1")
    with pytest.raises(ValueError, match="CHECKPOINT_STEPS"):
        inputs.config.get_config()


def test_reference_mode_image_config_and_nested_losses_compose_without_mutation(inputs, image_config, monkeypatch):
    assert isinstance(image_config.model, FieldReference)
    mixed = importlib.import_module("configs.training.image_video_3d")
    cfg = mixed.get_config()
    assert isinstance(image_config.model, FieldReference)  # composition did not change source mode
    assert cfg.model.init_args.image_model.class_path.endswith("ToyImage")
    assert cfg.model.init_args.image_init_checkpoint == str(inputs.image.resolve())
    assert cfg.data.train_dataloader.init_args.image_loader.init_args.batch_size == 3
    loss = instantiate_classes(cfg.loss)
    assert isinstance(loss.image_loss, ToyImageCriterion)
    assert loss.image_loss.parts[0]["scale"] == 2.
    connector = instantiate_classes(cfg.train_data_connector)
    old_batch = object()
    assert connector({"task": "image_detection", "image_batch": old_batch})["image_inputs"]["legacy"] is old_batch
    metadata = instantiate_classes(cfg.callbacks[0]).metadata
    plain_loss = json.loads(metadata["loss_config_json"])
    assert plain_loss["init_args"]["image_loss"]["init_args"]["parts"] == [{"scale": 2.}]
    plain = plain_config(cfg)
    assert yaml.safe_load(yaml.safe_dump(plain))["callbacks"][0]["init_args"]["metadata"] == metadata
    loader = instantiate_classes(cfg.data.train_dataloader, seed=37)
    assert loader.batch_budgets == {"image_detection": 2, "video_3d": 3}
    assert loader.loaders["image_detection"].batch_sampler.base.batch_size == 3
    assert loader.loaders["video_3d"].batch_sampler.base.batch_size == 1


@pytest.mark.parametrize("name,value,match", [
    ("WILDTRACK_PHASE", "adapter", "head or temporal"),
    ("WILDTRACK_IMAGE_BATCHES", "0", "positive"),
    ("WILDTRACK_VIDEO_BATCHES", "0", "positive"),
    ("WILDTRACK_IMAGE_CHECKPOINT", "/does/not/exist.pt", "strict image checkpoint"),
])
def test_mixed_rejects_inactive_image_phase_or_invalid_inputs(inputs, image_config, monkeypatch, name, value, match):
    monkeypatch.setenv(name, value)
    mixed = importlib.import_module("configs.training.image_video_3d")
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        mixed.get_config()


def test_real_datamodule_seed_override_cannot_silently_change_dataset_metadata(inputs, monkeypatch):
    from vis4d.engine.data_module import DataModule
    cfg = inputs.config.get_config()
    module = DataModule(copy_and_resolve_references(cfg.data))
    module.trainer = SimpleNamespace(seed=37)
    loader = module.train_dataloader()
    assert loader.seed == 37
    assert loader.loaders["video_3d"].dataset.dataset.seed == 37
    module.trainer.seed = 38
    with pytest.raises(ValueError, match="trainer.seed differs"):
        module.train_dataloader()


def test_real_main_writes_plain_yaml_and_builds_modules_with_one_seed(inputs, monkeypatch, tmp_path):
    from tools import train_video
    from wilddet3d.training.callbacks import TrainingStateCallback
    cfg = inputs.config.get_config()
    cfg.work_dir = str(tmp_path / "outputs")
    cfg.output_dir = str(Path(cfg.work_dir) / cfg.experiment_name / cfg.version)
    cfg.pl_trainer.work_dir = cfg.work_dir
    cfg.pl_trainer.default_root_dir = cfg.output_dir
    config_module = ModuleType("wildtrack_fixture_launcher_config")
    config_module.get_config = lambda: cfg
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)
    calls = {}
    def tiny_model_builder(**kwargs):
        calls["model"] = kwargs
        return ToyImage()
    monkeypatch.setattr("wilddet3d.training.native_mask_build.build_native_mask_router", tiny_model_builder)
    class TinyTrainer:
        def __init__(self, **kwargs):
            calls["trainer"] = kwargs
            self.seed = kwargs["seed"]
        def fit(self, module, datamodule, ckpt_path):
            module.trainer = self
            module.setup("fit")  # Real Vis4D object builder, with tiny model substituted.
            datamodule.trainer = self
            loader = datamodule.train_dataloader()
            calls["fit"] = (module, loader, ckpt_path)
    monkeypatch.setattr(train_video, "PLTrainer", TinyTrainer)
    monkeypatch.setattr(train_video, "setup_logger", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_video, "set_tf32", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["train_video", "--config", config_module.__name__,
                                     "--gpus", "0", "--resume", "full-training.ckpt"])
    train_video.main()
    module, loader, checkpoint = calls["fit"]
    assert checkpoint == "full-training.ckpt"
    assert module.seed == loader.seed == calls["trainer"]["seed"] == 37
    assert calls["trainer"]["accelerator"] == "cpu" and calls["trainer"]["devices"] == 1
    assert len([c for c in calls["trainer"]["callbacks"] if isinstance(c, TrainingStateCallback)]) == 1
    assert calls["model"]["student_checkpoint"] == str(inputs.student.resolve())
    paths = list(Path(cfg.output_dir).glob("config_*.yaml"))
    assert len(paths) == 1
    saved = yaml.safe_load(paths[0].read_text())
    assert saved["callbacks"][0]["init_args"]["metadata"]["seed"] == 37
    assert saved["model"]["class_path"].endswith("build_native_mask_router")


def test_default_data_is_wt3d_sav_train_with_registry(inputs):
    args = inputs.config.get_config().data.train_dataloader.init_args
    assert list(args.wt3d_splits) == [str(inputs.wt3d / "wt3d_v1/sav/train")]
    assert args.wt3d_root == str(inputs.wt3d)
    assert args.wt3d_registry == str(inputs.wt3d / "heldout_registry.json")
    assert args.manifest is None and args.native_mask_v2 is True
    loader = instantiate_classes(inputs.config.get_config().data.train_dataloader)
    dataset = loader.loaders["video_3d"].dataset.dataset
    assert isinstance(dataset, StubVideoDataset) and dataset.kwargs["registry"] == args.wt3d_registry


def test_wt3d_split_list_resolution_and_errors(inputs, monkeypatch):
    other = inputs.wt3d / "wt3d_v1/ca1m/train"
    other.mkdir(parents=True)
    (other / "index.jsonl").write_text('{}\n')
    monkeypatch.setenv("WILDTRACK_WT3D_SPLITS", f"sav/train,{other}")
    args = inputs.config.get_config().data.train_dataloader.init_args
    assert list(args.wt3d_splits) == [str(inputs.wt3d / "wt3d_v1/sav/train"), str(other)]
    monkeypatch.setenv("WILDTRACK_WT3D_SPLITS", "waymo/train")
    with pytest.raises(FileNotFoundError, match="index.jsonl"):
        inputs.config.get_config()
    monkeypatch.setenv("WILDTRACK_WT3D_SPLITS", "sav/train")
    monkeypatch.setenv("WILDTRACK_WT3D_REGISTRY", str(inputs.wt3d / "missing.json"))
    with pytest.raises(FileNotFoundError, match="registry"):
        inputs.config.get_config()
    monkeypatch.delenv("WILDTRACK_WT3D_REGISTRY")
    monkeypatch.setenv("WILDTRACK_MANIFEST", str(inputs.manifest))
    with pytest.raises(ValueError, match="not both"):
        inputs.config.get_config()


def test_legacy_manifest_selects_native_mask_reader(inputs, monkeypatch):
    monkeypatch.setenv("WILDTRACK_MANIFEST", str(inputs.manifest))
    monkeypatch.setenv("WILDTRACK_NATIVE_DEPTH_ROOT", "/depth")
    cfg = inputs.config.get_config()
    args = cfg.data.train_dataloader.init_args
    assert args.manifest == str(inputs.manifest.resolve()) and "wt3d_splits" not in args
    assert args.native_depth_root == "/depth"
    metadata = instantiate_classes(cfg.callbacks[0]).metadata
    assert metadata["data_source"] == "sav_manifest"
    assert metadata["manifest_sha256"] == hashlib.sha256(inputs.manifest.read_bytes()).hexdigest()
    dataset = instantiate_classes(cfg.data.train_dataloader).loaders["video_3d"].dataset.dataset
    assert dataset.source == str(inputs.manifest.resolve()) and dataset.kwargs["native_depth_root"] == "/depth"
