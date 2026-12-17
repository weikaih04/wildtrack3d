"""Versioned depth-tracker archives; never silently load RGB/LingBot checkpoints."""
from pathlib import Path

import torch

FORMAT = 'wildtrack3d_native_query_depth_v4'


def architecture(model):
    from training.model.box_tracking.checkpoint import student_architecture
    from wilddet3d.training.build import tracker_behavior, coder_spec
    return dict(student=student_architecture(model.tracker),
                behavior=tracker_behavior(model.tracker),
                temporal_pe_mode=model.temporal_pe_mode,
                random_slots_training=model.random_slots_training,
                detach_box_anchor=model.detach_box_anchor,
                coder=coder_spec(model.box_coder) if model.predict_3d else None,
                head_path="native_decoder_stages_v4", decoder_layers=model.num_decoder_layers,
                auxiliary_outputs=model.auxiliary_outputs, ray_downsample=model.ray_downsample,
                predict_3d=model.predict_3d, depth_dropout=model.depth_fusion.depth_dropout,
                depth_units='camera_z_meters', missing_depth=-1,
                storage_dtype='float32', memory_depth_channels=1,
                depth_encoding='log1p_camera_z_over_1m_missing_zero',
                fusion='fixed_identity_bias_free_depth_residual',
                memory_projection='independent_pretrained_and_depth',
                depth_in_memory_key=True, depth_in_memory_value=True)


def export_model(model, path, *, trained=False):
    """Weights only; optimizer/step belong to the training runner's checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(format=FORMAT, trained=bool(trained), architecture=architecture(model),
                    model={k: v.detach().cpu() for k, v in model.state_dict().items()}), path)


def restore_model(model, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError('expected native-query v4 checkpoint; older heads require their original code')
    if checkpoint['architecture'] != architecture(model):
        raise ValueError('depth tracker architecture mismatch')
    model.load_state_dict(checkpoint['model'], strict=True)
    return checkpoint.get('trained', False)


def load_model(path, device='cpu'):
    from training.model.sam3_multiplex_train import SAM3MultiplexTrain
    from training.model.box_tracking.tracker import MultiplexBoxTracker
    from .optional_depth_tracker import OptionalDepthBoxTracker
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != FORMAT:
        raise ValueError('expected native-query v4 checkpoint')
    config = checkpoint['architecture']
    if 'behavior' not in config:
        raise ValueError('legacy archive lacks tracker behavior; migrate with its original code version')
    student_args = dict(config['student'])
    variant = student_args.pop('box_variant', 'legacy_v2')
    clip_boxes = student_args.pop('clip_boxes', False)
    template = SAM3MultiplexTrain(**student_args, freeze_image_encoder=True)
    import inspect
    if clip_boxes and 'clip_boxes' not in inspect.signature(MultiplexBoxTracker).parameters:
        raise ValueError('this SAM revision cannot restore clip_boxes=True; use the source revision recorded at training')
    extra = {'clip_boxes': True} if clip_boxes else {}
    student = MultiplexBoxTracker(template, share_backbone=True, box_variant=variant, **extra)
    del template
    model = OptionalDepthBoxTracker(student, depth_dropout=config['depth_dropout'],
                                    predict_3d=config['predict_3d'],
                                    temporal_pe_mode=config['temporal_pe_mode'],
                                    detach_box_anchor=config['detach_box_anchor'],
                                    coder_spec=config['coder'],
                                    random_slots_training=config['random_slots_training'],
                                    auxiliary_outputs=config['auxiliary_outputs'], ray_downsample=config['ray_downsample'])
    if architecture(model) != config:
        raise ValueError('unsupported depth tracker architecture')
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()
