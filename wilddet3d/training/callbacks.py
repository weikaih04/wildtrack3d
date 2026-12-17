"""Training progress and per-rank RNG state for the new mixed-task configs."""
from __future__ import annotations

import random
from copy import deepcopy
import numpy as np
import torch
from vis4d.engine.callbacks import Callback
from vis4d.engine.callbacks.scheduler import LRSchedulerCallback

from .mixed_loader import MixedTaskLoader
from .task_loss import assert_unique_optimizer_parameters


def capture_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": ({"device": torch.cuda.current_device(), "state": torch.cuda.get_rng_state()}
                     if torch.cuda.is_initialized() else None)}


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if state["cuda"]["device"] != torch.cuda.current_device():
            raise ValueError("Exact resume requires the same rank-to-CUDA-device mapping")
        torch.cuda.set_rng_state(state["cuda"]["state"].cpu())


def _runtime_metadata(pl_module):
    """Capture non-tensor behavior that a state_dict alone cannot restore."""
    model = getattr(pl_module, "model", None)
    result = {name: deepcopy(getattr(model, name))
              for name in ("initialization", "phase") if hasattr(model, name)}
    criterion = getattr(getattr(pl_module, "loss_module", None), "video_loss", None)
    if criterion is not None and hasattr(criterion, 'export_loss_spec'):
        result['video_loss'] = criterion.export_loss_spec()
    video = getattr(model, "video_model", None)
    if video is not None and hasattr(video, 'num_decoder_layers') and hasattr(criterion, 'auxiliary_layers'):
        expected_aux = video.num_decoder_layers - 1 if video.auxiliary_outputs else 0
        if criterion.auxiliary_layers != expected_aux:
            raise ValueError('Video decoder and loss auxiliary stage counts differ')
        result['video_decoder'] = dict(layers=video.num_decoder_layers, auxiliary_layers=expected_aux,
                                       ray_downsample=video.ray_downsample)
    image = getattr(model, 'image_model', None)
    if image is not None and hasattr(image, 'decoder_auxiliary_3d'):
        if image.decoder_auxiliary_3d != getattr(image.sam3, 'export_auxiliary_queries', False):
            raise ValueError('Image wrapper and SAM auxiliary-query settings differ')
        result['image_auxiliary_3d'] = image.decoder_auxiliary_3d
    if criterion is not None and hasattr(criterion, "export_coder_spec"):
        spec = criterion.export_coder_spec()
        result["loss_coder"] = spec
        if video is not None and getattr(video, "predict_3d", False):
            model_spec = {name: getattr(video.box_coder, name) for name in spec}
            if model_spec != spec:
                raise ValueError("Video model and loss 3D box coder behavior differs")
            result["model_coder"] = model_spec
    return result


def allowed_metadata_changes():
    """Opt-in resume across deliberate changes, e.g.
    WILDTRACK_RESUME_ALLOW_CHANGES=source_sha256,hflip_probability. Entries name a
    top-level metadata field or the last key of a leaf inside a *_json field."""
    import os
    return {x.strip() for x in os.environ.get("WILDTRACK_RESUME_ALLOW_CHANGES", "").split(",") if x.strip()}


def _leaves(value, prefix=()):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, prefix + (str(key),))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, prefix + (str(index),))
    else:
        yield prefix, value


def metadata_changes(saved, current, allowed):
    """Differences between saved and current metadata that are not explicitly allowed."""
    import json
    unexpected = []
    for field in sorted(set(saved) | set(current)):
        a, b = saved.get(field), current.get(field)
        if a == b or field in allowed:
            continue
        if field.endswith("_json") and isinstance(a, str) and isinstance(b, str):
            la, lb = dict(_leaves(json.loads(a))), dict(_leaves(json.loads(b)))
            bad = [".".join(k) for k in sorted(set(la) | set(lb)) if la.get(k, object()) != lb.get(k, object())
                   and not (k and k[-1] in allowed)]
            unexpected += [f"{field}:{k}" for k in bad]
        else:
            unexpected.append(field)
    return unexpected


class TrainingStateCallback(Callback):
    """v1 supports exact replay only with unchanged topology. Gradient accumulation must be the mixed
    loader's own (one task per optimizer step) and checkpoints fall on complete accumulation windows.

    Explicitly restore the mixed loader after optimizer setup: Vis4D initializes
    its loader before Lightning restores loop state, bypassing Lightning's usual
    stateful-loader restore point. RNG is restored immediately before the next
    forward so setup and worker startup cannot consume the saved model stream.
    """
    CHECKPOINT_KEY = "wildtrack_training"
    CHECKPOINT_VERSION = 2

    def __init__(self, metadata=None):
        super().__init__()
        self.metadata = dict(metadata or {})
        self._pending_rng = None
        self._pending_loader = None

    @staticmethod
    def _check_accumulation(trainer, loader):
        if trainer.accumulate_grad_batches != getattr(loader, "accumulate", 1):
            raise ValueError("accumulate_grad_batches must equal the MixedTaskLoader accumulation "
                             "(one task per optimizer step)")

    def on_train_start(self, trainer, pl_module):
        _runtime_metadata(pl_module)
        loader = getattr(trainer, "train_dataloader", None)
        if self._pending_rng is not None and isinstance(loader, MixedTaskLoader) and self._pending_loader is None:
            raise ValueError("Mixed training resume requires the committed loader state")
        if self._pending_loader is not None:
            if not isinstance(loader, MixedTaskLoader):
                raise ValueError("Saved mixed loader state requires a MixedTaskLoader")
            # No batch has trained yet. Replace setup-time worker prefetch with
            # the exact committed cursor; the outer iterator remains this loader.
            loader.load_state_dict(self._pending_loader, approximate=getattr(self, "_approximate", False))
            self._pending_loader = None
        if isinstance(loader, MixedTaskLoader) or trainer.accumulate_grad_batches != 1:
            if not isinstance(loader, MixedTaskLoader):
                raise ValueError("Gradient accumulation requires a MixedTaskLoader")
            self._check_accumulation(trainer, loader)
        for optimizer in trainer.optimizers:
            assert_unique_optimizer_parameters(optimizer)
        for callback in trainer.callbacks:
            if isinstance(callback, LRSchedulerCallback):
                callback.last_step = trainer.global_step
            # Lightning does not restore ModelCheckpoint's last saved step: after a resume at a step
            # multiple of every_n_train_steps it would save again on the first (mid-accumulation) batch.
            if hasattr(callback, "_last_global_step_saved"):
                callback._last_global_step_saved = max(callback._last_global_step_saved, trainer.global_step)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self._pending_rng is not None:
            restore_rng_state(self._pending_rng)
            self._pending_rng = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loader = trainer.train_dataloader
        if isinstance(loader, MixedTaskLoader):
            loader.acknowledge(batch["_schedule"])

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        loader = getattr(trainer, "train_dataloader", None)
        accumulate = trainer.accumulate_grad_batches
        if accumulate != 1 and (not isinstance(loader, MixedTaskLoader) or loader.consumed % accumulate):
            raise ValueError("Cannot checkpoint an unfinished accumulation window")
        local = capture_rng_state()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            states = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(states, local)
        else:
            states = [local]
        loader = getattr(trainer, "train_dataloader", None)
        checkpoint[self.CHECKPOINT_KEY] = {"version": self.CHECKPOINT_VERSION, "metadata": self.metadata,
                                           "runtime": _runtime_metadata(pl_module),
                                           "mixed_loader": loader.state_dict() if isinstance(loader, MixedTaskLoader) else None,
                                           "world_size": len(states), "rng_by_rank": states}

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        saved = checkpoint.get(self.CHECKPOINT_KEY)
        if saved is None or saved.get("version") != self.CHECKPOINT_VERSION:
            raise ValueError("Resume requires a complete WildTrack training checkpoint")
        import os
        self._approximate = os.environ.get("WILDTRACK_APPROX_RESUME") == "1"
        if self._approximate:
            self._load_approximate(trainer, checkpoint, saved)
            return
        if saved["metadata"] != self.metadata:
            unexpected = metadata_changes(saved["metadata"], self.metadata, allowed_metadata_changes())
            if unexpected:
                raise ValueError("Training metadata differs from checkpoint (manifest/config/source): "
                                 + ", ".join(unexpected[:8]))
            print(f"[resume] accepted metadata changes: {sorted(allowed_metadata_changes())}", flush=True)
        if saved.get("runtime") != _runtime_metadata(pl_module):
            raise ValueError("Runtime model initialization/phase/coder differs from checkpoint")
        if saved["world_size"] != trainer.world_size:
            raise ValueError("Exact RNG resume requires unchanged world size")
        self._pending_loader = deepcopy(saved["mixed_loader"])
        self._pending_rng = saved["rng_by_rank"][trainer.global_rank]

    # Metadata fields that follow from the GPU count / accumulation only (global batch unchanged).
    APPROX_TOPOLOGY_FIELDS = ("accumulate", "image_batches", "video_steps")

    def _load_approximate(self, trainer, checkpoint, saved):
        """WILDTRACK_APPROX_RESUME=1: resume on another world size /
        accumulation with the same global batch. Kept exactly: model weights, optimizer, LR scheduler, global step,
        epoch (Lightning restores them as usual). Changed: the position inside the current epoch is carried over as
        the same number of completed optimizer steps, counted in this run's micro-batches (Lightning batch progress and
        the mixed loader cursor); the data order after it is not the one the old topology would have produced, and the
        per-rank RNG streams start fresh. Everything else must match as for an exact resume."""
        old_acc, new_acc = int(saved["metadata"].get("accumulate", 1)), int(self.metadata.get("accumulate", 1))
        allowed = set(self.APPROX_TOPOLOGY_FIELDS) | allowed_metadata_changes()
        unexpected = metadata_changes(saved["metadata"], self.metadata, allowed)
        if unexpected:
            raise ValueError("Approximate resume: training metadata differs beyond the topology fields: "
                             + ", ".join(unexpected[:8]))
        if saved.get("runtime") != _runtime_metadata(trainer.lightning_module):
            raise ValueError("Runtime model initialization/phase/coder differs from checkpoint")
        loader = deepcopy(saved["mixed_loader"])
        if loader is None or loader["consumed"] % old_acc:
            raise ValueError("Approximate resume needs a mixed-loader checkpoint on a complete accumulation window")
        steps = loader["consumed"] // old_acc
        loader["consumed"] = steps * new_acc
        # Lightning restores loop progress from this same dict after the callbacks (restore_callbacks ->
        # restore_training_state): rescale the micro-batch counters so accumulation windows stay aligned.
        progress = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]
        for part in ("total", "current"):
            for key, value in progress[part].items():
                if value % old_acc not in (0, old_acc - 1):
                    raise ValueError(f"Approximate resume: unexpected batch progress {progress}")
                progress[part][key] = (value + 1) // old_acc * new_acc - (1 if value % old_acc else 0)
        self._pending_loader = loader
        self._pending_rng = None
        print(f"[resume] APPROXIMATE: world size {saved['world_size']} -> {trainer.world_size}, accumulate "
              f"{old_acc} -> {new_acc}; epoch {loader['epoch']}, {steps} optimizer steps done in it -> mixed loader "
              f"cursor {loader['consumed']} micro-batches; weights/optimizer/scheduler/global step exact, RNG fresh",
              flush=True)
