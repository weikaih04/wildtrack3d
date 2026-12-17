"""Task envelopes keep future labels outside the model's input arguments."""
from __future__ import annotations

from collections.abc import Callable, Mapping


class TaskDataConnector:
    def __init__(self, image_connector: Callable | None = None, memory_targets: bool = False,
                 depth_target_quality: tuple | None = None, depth_target_exclude: tuple = (),
                 depth_required: tuple = ()):
        self.image_connector = image_connector
        # unified S2 3D memory teacher forcing: hand each clip's GT 3D boxes to the model inputs
        self.memory_targets = bool(memory_targets)
        # lingbot_train: clips whose meta gt_quality is listed get inputs['depth_target']=True (their stored
        # depth supervises LingBot's own losses); others False (e.g. SA-V's VGGT pseudo depth). None: no flag.
        self.depth_target_quality = None if depth_target_quality is None else tuple(depth_target_quality)
        # ... and never for clips of these datasets (meta 'dataset', e.g. outdoor waymo / sailvos3d)
        self.depth_target_exclude = tuple(depth_target_exclude)
        # clips of these datasets (meta 'dataset') get inputs['depth_required']=True: never the monocular depth
        # input (e.g. Kubric, whose objects are randomly rescaled: only the depth tells their size)
        self.depth_required = tuple(depth_required)

    def __call__(self, batch: Mapping) -> dict:
        task = batch["task"]
        if task == "image_detection":
            if self.image_connector is None:
                raise ValueError("image_detection requires the existing image connector")
            return {"task": task, "image_inputs": self.image_connector(batch["image_batch"])}
        if task == "video_box_parity":
            # Migration-only route: use the original SAM batch/teacher contract,
            # not the new video3d schema with changed supervision semantics.
            return {"task": task, "parity_input": batch["parity_input"]}
        if task != "video_3d":
            raise ValueError(f"Unsupported task: {task}")
        clips = batch["clips"]
        if not clips:
            raise ValueError("A video batch must contain at least one clip")
        inputs = [_with_memory_targets(clip) if self.memory_targets else clip["inputs"] for clip in clips]
        if self.depth_target_quality is not None:
            inputs = [{**x, "depth_target": (clip.get("meta") or {}).get("gt_quality") in self.depth_target_quality
                       and (clip.get("meta") or {}).get("dataset") not in self.depth_target_exclude}
                      for x, clip in zip(inputs, clips)]
        if self.depth_required:
            inputs = [{**x, "depth_required": (clip.get("meta") or {}).get("dataset") in self.depth_required}
                      for x, clip in zip(inputs, clips)]
        return {"task": task, "inputs": inputs}


def _with_memory_targets(clip):
    """Clip inputs + memory_targets = GT boxes3d_cam [T,N,10] and valid [T,N] (all 3D components and
    the rotation measured); clips without 3D targets get none."""
    targets = clip.get("targets") or {}
    if "boxes3d_cam" not in targets or "valid3d_components" not in targets:
        return clip["inputs"]
    valid = targets["valid3d_components"].bool().all(-1)
    if "rotation_valid" in targets:
        valid = valid & targets["rotation_valid"].bool()
    return {**clip["inputs"], "memory_targets": {"boxes3d_cam": targets["boxes3d_cam"], "valid": valid}}
