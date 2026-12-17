"""Real tracking/3D modules at a small grid; no synthetic loss substitute."""
from copy import deepcopy

import pytest
import torch
from torch import nn

from test_optional_depth_pipeline import model_and_inputs
from wilddet3d.data.patch_depth_cache import preprocessing_spec
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker
from wilddet3d.training.build import coder_spec, tracker_behavior
from wilddet3d.training.task_router import WildTrackTaskRouter, configure_training_phase


def clip(images, boxes):
    return dict(images=images, initial_boxes=boxes,
                depth_patches=torch.ones(len(images), 1, 4, 4)*4,
                depth_coverage=torch.ones(len(images), 1, 4, 4),
                preprocessing=preprocessing_spec((56, 56), image_size=56, grid=4),
                intrinsics=torch.tensor([[40., 0., 28.], [0., 40., 28.], [0., 0., 1.]]).repeat(len(images), 1, 1),
                camera_valid=torch.ones(len(images), dtype=torch.bool))


def test_cached_depth_matches_dense_and_rejects_changed_contract():
    model, images, boxes, _ = model_and_inputs(True)
    model.eval()
    inputs = clip(images, boxes)
    with torch.no_grad():
        a = model(**inputs)
        b = model(images, boxes, intrinsics=inputs['intrinsics'], depths=torch.ones(3, 1, 56, 56)*4)
    for x, y in zip(a, b):
        torch.testing.assert_close(x['boxes3d'], y['boxes3d'], rtol=0, atol=0)
    bad = deepcopy(inputs)
    bad['preprocessing']['padding'] = [1, 0, 0, 0]
    with pytest.raises(ValueError, match='preprocessing'):
        model(**bad)
    bad = deepcopy(inputs); bad['depth_patches'] = bad['depth_patches'].half()
    with pytest.raises(ValueError, match='FP32'):
        model(**bad)


def test_missing_camera_skips_only_3d_and_updates_state():
    model, images, boxes, _ = model_and_inputs(True)
    model.eval()
    inputs = clip(images, boxes)
    inputs['camera_valid'][1] = False
    inputs['intrinsics'][1] = torch.nan
    with torch.no_grad():
        outputs = model(**inputs)
    assert [o['head_executed'] for o in outputs] == [True, False, True]
    assert 'boxes3d' not in outputs[1]
    assert outputs[1]['memory'].shape == outputs[0]['memory'].shape
    assert torch.isfinite(outputs[2]['boxes3d']).all()


@pytest.mark.parametrize('row,col,value', [(0, 1, 1.), (2, 0, .01), (2, 2, 2.)])
def test_invalid_camera_fails_before_advancing_stream(row, col, value):
    model, _, boxes, _ = model_and_inputs(True)
    state = model.new_state(2, 'cpu')
    features = torch.randn(1, 256, 4, 4)
    k = clip(torch.zeros(1, 3, 56, 56), boxes[:2])['intrinsics']
    k[:, row, col] = value
    with pytest.raises(ValueError, match='zero-skew'):
        model.step_features(features, features, state, image_hw=(56, 56), intrinsics=k, initial_boxes=boxes[:2])
    assert state.frame_idx == 0 and not state.entries


def test_router_two_clips_match_independent_streams():
    model, images, boxes, _ = model_and_inputs(True)
    router = WildTrackTaskRouter(model).eval()
    first = clip(images, boxes[:2])
    second = clip(images.flip(0), boxes[:17])
    first['object_ids'] = [100, 300]
    second['object_ids'] = list(range(17))
    with torch.no_grad():
        batch = router('video_3d', inputs=[first, second])
        separate = [router('video_3d', inputs=[s])['clips'][0] for s in (first, second)]
    for xs, ys in zip(batch['clips'], separate):
        for x, y in zip(xs, ys):
            torch.testing.assert_close(x['boxes3d'], y['boxes3d'], rtol=0, atol=0)
    assert batch['clips'][0][-1]['boxes3d'].shape == (2, 10)
    assert batch['clips'][1][-1]['boxes3d'].shape == (17, 10)


class ImageOwner(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.bbox3d_head = head

    def forward(self, value):
        return value + 3


def shared_router():
    original, images, boxes, _ = model_and_inputs(True)
    owner = ImageOwner(original.bbox3d_head)
    # Obtain a fresh tracker; extending the same attention a second time is forbidden.
    fresh, _, _, _ = model_and_inputs(True)
    from test_box_aligned_v3 import make_aligned
    student, _ = make_aligned()
    student.backbone = fresh.tracker.backbone
    video = OptionalDepthBoxTracker(student, coder_spec=coder_spec(owner.bbox3d_head.box_coder),
                                   detach_box_anchor=True, depth_dropout=0)
    return WildTrackTaskRouter(video, owner), images, boxes


def test_independent_heads_and_image_forward_is_unchanged():
    router, images, boxes = shared_router()
    assert router.video_head is not router.image_model.bbox3d_head
    assert hasattr(router.video_model, 'bbox3d_head')
    names = [n for n, _ in router.named_parameters(remove_duplicate=False)]
    params = [p for _, p in router.named_parameters(remove_duplicate=False)]
    assert len(params) == len(set(map(id, params)))
    assert any(n.startswith('video_model.bbox3d_head') for n in names)
    value = torch.tensor(7.)
    assert router('image_detection', image_inputs={'value': value})['image_output'] == 10
    router.eval()
    with torch.no_grad():
        out = router('video_3d', inputs=[clip(images[:2], boxes[:2])])
    assert out['clips'][0][-1]['boxes3d'].shape == (2, 10)


@pytest.mark.parametrize('phase', ['adapter', 'head', 'temporal'])
def test_phase_policy_and_real_backward(phase):
    router, images, boxes = shared_router()
    configure_training_phase(router, phase).train()
    output = router('video_3d', inputs=[clip(images[:2], boxes[:2])])
    frame = output['clips'][0][-1]
    (frame['regression3d'].square().mean()+frame['quality3d_logits'].square().mean()+output['zero_anchor']).backward()
    assert not hasattr(router.video_model, "query2emb")
    assert router.video_model.depth_fusion.depth_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in router.video_model.tracker.backbone.parameters())
    assert all(p.grad is None for p in router.image_model.bbox3d_head.parameters())
    assert any(p.grad is not None for p in router.video_head.conf_branches.parameters())
    for p in router.video_head.reg_branches[-1].parameters():
        assert (p.grad is not None) == (phase != 'adapter')
    assert any(p.grad is not None for p in router.video_model.tracker.decoder.parameters()) == (phase == 'temporal')


def test_temporal_policy_is_explicit_and_recorded():
    model, images, boxes, _ = model_and_inputs(False)
    observed = []
    original = model.new_state
    def record(*args, **kwargs):
        observed.append(kwargs.get('num_frames'))
        return original(*args, **kwargs)
    model.new_state = record
    model.eval()
    with torch.no_grad():
        model(images, boxes)
        model.temporal_pe_mode = 'legacy_clip'
        model(images, boxes)
    assert observed == [None, 3]
    from wilddet3d.tracking.checkpoint import architecture
    assert architecture(model)['temporal_pe_mode'] == 'legacy_clip'
    assert architecture(model)['behavior'] == tracker_behavior(model.tracker)


def test_builder_enters_train_mode_without_unfreezing_backbone(tmp_path, monkeypatch):
    from test_box_aligned_v3 import make_aligned
    from wilddet3d.training.build import build_task_router
    import training.model.box_tracking.checkpoint as checkpoint
    student, _ = make_aligned()
    student.image_size = 1008
    student.eval()
    monkeypatch.setattr(checkpoint, 'load_student', lambda *args, **kwargs: student)
    path = tmp_path/'weights.pt'
    path.write_bytes(b'loader-is-injected')
    router = build_task_router(path)
    assert router.training and router.video_model.training
    assert router.video_model.tracker.memory_attention.training
    assert not router.video_model.tracker.backbone.training
    assert router.video_model.random_slots_training
    assert len(router.initialization['tracker_source_sha256']) == 64
