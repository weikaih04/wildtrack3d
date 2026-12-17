"""Strict initialization for new task configurations; legacy configs are untouched."""
from __future__ import annotations

from pathlib import Path
import hashlib
import inspect
import torch

from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker
from .task_router import WildTrackTaskRouter, configure_training_phase


def coder_spec(coder):
    return {name: getattr(coder, name) for name in (
        'center_scale', 'depth_scale', 'dim_scale', 'orientation',
        'canonical_rotation', 'ambiguous_rotation')}


def tracker_behavior(tracker):
    return dict(image_size=tracker.image_size, multiplex_count=tracker.multiplex_count,
                num_maskmem=tracker.num_maskmem, max_obj_ptrs=tracker.max_obj_ptrs,
                box_variant=tracker.box_variant,
                hold_reference_on_absence=bool(getattr(tracker, 'hold_reference_on_absence', False)),
                clip_boxes=bool(getattr(tracker, 'clip_boxes', False)),
                hypothesis_mode=getattr(tracker.decoder, 'hypothesis_mode', 'quality'))


def load_image_initialization(image_model, checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = state.get('state_dict', state.get('model', state))
    converted = {}
    for name, value in state.items():
        for prefix in ('module.', 'model.'):
            if name.startswith(prefix):
                name = name[len(prefix):]
        converted[name] = value
    image_model.load_state_dict(converted, strict=True)


def build_task_router(student_checkpoint, *, image_model=None, image_init_checkpoint=None,
                      phase='head', temporal_pe_mode='streaming_fixed_horizon',
                      expected_tracker_behavior=None, canonical_rotation=True,
                      random_slots_training=True, image_auxiliary_3d=False, expected_decoder_layers=2):
    from training.model.box_tracking.checkpoint import load_student
    if not Path(student_checkpoint).is_file():
        raise FileNotFoundError(f'RGB student checkpoint missing: {student_checkpoint}')
    tracker = load_student(student_checkpoint, device='cpu')
    behavior = tracker_behavior(tracker)
    if len(tracker.decoder.transformer.layers) != expected_decoder_layers:
        raise ValueError('tracker decoder layer count differs from configured auxiliary loss')
    if tracker.image_size != 1008:
        raise ValueError('production video cache requires a 1008 student checkpoint')
    if expected_tracker_behavior is not None:
        for key, value in expected_tracker_behavior.items():
            if behavior.get(key) != value:
                raise ValueError(f'RGB tracker behavior mismatch for {key}: {behavior.get(key)} != {value}')
    if image_init_checkpoint is not None:
        if image_model is None:
            raise ValueError('image initialization requires an image model')
        load_image_initialization(image_model, image_init_checkpoint)
    if image_auxiliary_3d:
        if image_model is None or not hasattr(image_model, 'decoder_auxiliary_3d'):
            raise ValueError('image auxiliary queries require the WildDet image wrapper')
        image_model.decoder_auxiliary_3d = True
        image_model.sam3.export_auxiliary_queries = True
    spec = dict(canonical_rotation=canonical_rotation)
    if image_model is not None:
        spec = coder_spec(image_model.bbox3d_head.box_coder)
        if spec['canonical_rotation'] != canonical_rotation:
            raise ValueError('image/video canonical_rotation settings must agree')
    video = OptionalDepthBoxTracker(
        tracker, depth_dropout=0, predict_3d=True, temporal_pe_mode=temporal_pe_mode,
        detach_box_anchor=True, coder_spec=spec,
        random_slots_training=random_slots_training,
    )
    router = configure_training_phase(WildTrackTaskRouter(video, image_model), phase)
    router.initialization = dict(student_checkpoint=str(Path(student_checkpoint).resolve()),
                                 image_init_checkpoint=image_init_checkpoint, image_auxiliary_3d=image_auxiliary_3d,
                                 tracker_behavior=behavior, coder=coder_spec(video.box_coder),
                                 temporal_pe_mode=temporal_pe_mode,
                                 random_slots_training=random_slots_training,
                                 video_anchor='detached_output_box', video_quality='wilddet_depth_iou',
                                 head_owner='independent_video_head', head_path='native_decoder_stages_v4',
                                 decoder_layers=video.num_decoder_layers, auxiliary_outputs=video.auxiliary_outputs)
    source = Path(inspect.getfile(type(tracker))).resolve()
    router.initialization['tracker_source'] = str(source)
    router.initialization['tracker_source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    # load_student returns eval(). A new child assigned during Lightning setup
    # does not automatically inherit its parent's train mode.
    return router.train()
