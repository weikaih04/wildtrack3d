"""Vis4D model boundary: task batches, independent video state and independent image/video heads."""
from __future__ import annotations

import torch
from torch import nn

from wilddet3d.tracking.depth_memory import DepthLinear


class WildTrackTaskRouter(nn.Module):
    def __init__(self, video_model, image_model=None, box_parity_model=None):
        super().__init__()
        self.image_model = image_model
        self.video_model = video_model
        self.box_parity_model = box_parity_model
        if image_model is not None and video_model.predict_3d:
            if {id(p) for p in image_model.parameters()} & {id(p) for p in video_model.bbox3d_head.parameters()}:
                raise ValueError('Image/video 3D heads must have independent parameters')
        self.phase = None

    @property
    def video_head(self):
        return self.video_model.bbox3d_head if self.video_model.predict_3d else None

    def _zero_anchor(self):
        # Include this edge in the forward result so DDP can discover it even
        # on a rank with no executable 3D frame. Do not attach all parameters.
        # Use the common feature path. A synthetic zero edge to the 3D head
        # would give an otherwise unused 3D-only branch zero gradients and
        # allow AdamW momentum/decay to update it on a purely 2D batch.
        for module in (self.video_model.depth_fusion.depth_proj,):
            if module is not None:
                for parameter in module.parameters():
                    if parameter.requires_grad:
                        return parameter.reshape(-1)[0] * 0
        raise RuntimeError('video task has no trainable parameter for backward')

    def forward(self, task, inputs=None, image_inputs=None, parity_input=None):
        if task == 'image_detection':
            if self.image_model is None or image_inputs is None:
                raise ValueError('image task requires image_model and connected inputs')
            return {'task': task, 'image_output': self.image_model(**image_inputs)}
        if task == 'video_box_parity':
            if self.box_parity_model is None:
                raise ValueError('legacy parity requires the original distillation model')
            return {'task': task, 'parity_output': self.box_parity_model(parity_input)}
        if task != 'video_3d' or not inputs:
            raise ValueError('expected a nonempty video_3d task batch')
        clips = []
        for clip in inputs:
            # Never pass a label container, a future prompt, or a dataset key
            # to the model. Each call constructs an independent stream state.
            clips.append(self.video_model(
                clip['images'], clip['initial_boxes'], object_ids=clip.get('object_ids'),
                depth_patches=clip.get('depth_patches'), depth_coverage=clip.get('depth_coverage'),
                intrinsics=clip.get('intrinsics'), camera_valid=clip.get('camera_valid'),
                preprocessing=clip.get('preprocessing'),
            ))
        result = {'task': task, 'clips': clips}
        # Inference works when the entire model is frozen.
        if self.training:
            result['zero_anchor'] = self._zero_anchor()
        return result


def configure_training_phase(model, phase='head'):
    """Explicit stage policy; frozen modules still differentiate their inputs."""
    if phase not in ('adapter', 'head', 'temporal'):
        raise ValueError('phase must be adapter, head or temporal')
    image_policy = [(p, p.requires_grad) for p in model.image_model.parameters()] if model.image_model is not None else []
    model.requires_grad_(False)
    video = model.video_model
    video.depth_fusion.requires_grad_(True)
    for module in video.tracker.memory_attention.modules():
        if isinstance(module, DepthLinear):
            module.depth_proj.requires_grad_(True)
    # An image task keeps its own training policy and cannot update the video head.
    if model.image_model is not None:
        for parameter, trainable in image_policy:
            parameter.requires_grad_(trainable)
    if video.predict_3d:
        video.bbox3d_head.conf_branches.requires_grad_(True)
        if phase in ('head', 'temporal'):
            video.bbox3d_head.requires_grad_(True)
    if phase == 'temporal':
        # Match the original box-student trainable set, including top-level
        # temporal/absence embeddings, while preserving the frozen backbone.
        video.tracker.requires_grad_(True)
        # Preserve the pretrained frozen mask-quality selector.
        for name, parameter in video.tracker.named_parameters():
            if name.startswith(('backbone.', 'decoder.quality_head.')):
                parameter.requires_grad_(False)
    model.phase = phase
    return model


def trainable_parameter_names(model):
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]
