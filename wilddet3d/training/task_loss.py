"""One optimization total per task, with an independent metrics dictionary."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


class TaskLossAdapter(nn.Module):
    def __init__(self, video_loss=None, image_loss=None, box_parity_loss=None, geom_loss_scale=5.0):
        super().__init__()
        # Video outputs may carry 'geom_losses' (the depth backend's own losses, e.g. a trained LingBot):
        # added as WildDet3D's image loss adds them, x loss_geom_scale (5.0 in its configs).
        self.geom_loss_scale = float(geom_loss_scale)
        self.video_loss = video_loss
        self.image_loss = image_loss
        self.box_parity_loss = box_parity_loss

    def forward(self, output: Mapping, batch: Mapping):
        task = batch["task"]
        if output["task"] != task:
            raise ValueError("Model output and batch tasks differ")
        if task == "image_detection":
            if self.image_loss is None:
                raise ValueError("image_detection requires the legacy image loss")
            total, metrics = self.image_loss(output["image_output"], batch["image_batch"])
        elif task == "video_3d":
            if self.video_loss is None:
                raise ValueError("video_3d requires a video criterion")
            total, metrics = self.video_loss(output, batch)
            for key, value in (output.get("geom_losses") or {}).items():
                term = self.geom_loss_scale * value
                total = total + term
                metrics = dict(metrics, **{f"video_3d/loss_geom_{key}": term.detach().float().item()})
            if output.get("geom_losses") and "loss" in metrics:
                metrics["loss"] = total.detach().float().item()
        elif task == "video_box_parity":
            if self.box_parity_loss is None and 'parity_losses' not in output:
                raise ValueError('legacy parity_output requires an explicit box_parity_loss adapter')
            losses = (self.box_parity_loss(output, batch) if self.box_parity_loss is not None
                      else output["parity_losses"])
            total = losses["core_loss"]
            metrics = {f"video_box_parity/{key}": value.detach().float().item()
                       for key, value in losses.items()}
            metrics["loss"] = total.detach().float().item()
        else:
            raise ValueError(f"Unsupported task: {task}")
        if not isinstance(total, torch.Tensor) or total.numel() != 1:
            raise ValueError("Criterion must return exactly one scalar optimization tensor")
        if not torch.isfinite(total.detach()).all():
            raise FloatingPointError(f"Nonfinite {task} loss")
        return total, metrics


def assert_unique_optimizer_parameters(optimizer) -> None:
    """Vis4D's recursive param-group builder does not deduplicate aliases."""
    owners = {}
    for group_index, group in enumerate(optimizer.param_groups):
        for parameter in group["params"]:
            previous = owners.get(id(parameter))
            if previous is not None:
                raise ValueError(f"Parameter appears more than once in optimizer groups: "
                                 f"{previous} and {group_index}")
            owners[id(parameter)] = group_index
