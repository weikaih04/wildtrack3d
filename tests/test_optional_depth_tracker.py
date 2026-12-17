"""Real SAM attention/decoder/rectangle encoder, plus the real WildDet 3D head."""
from copy import deepcopy

import pytest
import torch

from test_box_aligned_v3 import make_aligned
from test_box_tracking import make_student
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker
from wilddet3d.tracking.depth_memory import DepthLinear, depth_state_view


def inputs(n=17):
    f = torch.randn(3, 256, 4, 4)
    boxes = torch.tensor([[.2, .2, .6, .6]]).repeat(n, 1)
    k = torch.tensor([[[40., 0., 28.], [0., 40., 28.], [0., 0., 1.]]])
    return f, boxes, k


def run(model, f, state, boxes=None, depth=None, k=None):
    return model.step_features(f, f, state, image_hw=(56, 56), intrinsics=k,
                               initial_boxes=boxes, depth=depth)


@pytest.mark.parametrize('n', [1, 2, 16, 17, 33])
@pytest.mark.parametrize('variant', ['v2', 'v3'])
def test_original_tracker_parity_across_bucket_boundaries(n, variant):
    torch.manual_seed(9)
    student, _ = make_aligned() if variant == 'v3' else make_student()
    baseline = deepcopy(student).eval()
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=False).eval()
    f, boxes, _ = inputs(n)
    state = model.new_state(n, 'cpu', object_ids=list(range(100, 100+n)), random_slots=True)
    base_state = deepcopy(state)
    with torch.no_grad():
        for t in range(3):
            init = boxes if t == 0 else None
            out = run(model, f[t:t+1], state, init,
                      torch.full((1, 1, 56, 56), 7.) if t == 0 else None)
            base = baseline.step_features(f[t:t+1], f[t:t+1], base_state, initial_boxes=init)
            for key in ('boxes', 'object_score_logits', 'obj_ptr', 'memory'):
                torch.testing.assert_close(out[key], base[key], rtol=1e-5, atol=2e-6)
            entry = state.entries[-1]
            assert entry['memory'].shape == (state.mux.num_buckets, 256, 4, 4)
            assert entry['depth'].shape == (1, 1, 4, 4)
            assert entry['depth'].dtype == torch.float32
            assert (entry['depth'] == (7 if t == 0 else -1)).all()
    assert state.mux.num_buckets == (n+15)//16
    assert state.mux.object_ids == list(range(100, 100+n))


def test_past_depth_reaches_every_bucket_and_values_with_correct_time_order():
    torch.manual_seed(13)
    student, _ = make_aligned()
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=False).eval()
    f, boxes, _ = inputs(17)
    state = model.new_state(17, 'cpu')
    observed = []
    handle = model.tracker.memory_attention.register_forward_pre_hook(
        lambda module, args, kw: observed.append(kw['memory'].detach().clone()), with_kwargs=True)
    with torch.no_grad():
        for t, value in enumerate((3., 9., None)):
            d = None if value is None else torch.full((1, 1, 56, 56), value)
            run(model, f[t:t+1], state, boxes if t == 0 else None, d)
    handle.remove()
    memory = observed[-1]
    assert memory.shape == (32+32, 2, 257)  # 2*16 spatial, 2*16 pointers
    torch.testing.assert_close(memory[:16, :, -1], torch.full_like(memory[:16, :, -1], torch.log1p(torch.tensor(3.))))
    torch.testing.assert_close(memory[16:32, :, -1], torch.full_like(memory[16:32, :, -1], torch.log1p(torch.tensor(9.))))
    assert (memory[32:, :, -1] == 0).all()  # pointer tokens have no patch depth
    torch.testing.assert_close(memory[:, 0, -1], memory[:, 1, -1], rtol=0, atol=0)
    for layer in model.tracker.memory_attention.layers:
        assert isinstance(layer.cross_attn_k_proj, DepthLinear)
        assert isinstance(layer.cross_attn_v_proj, DepthLinear)
        assert layer.cross_attn_v_proj.in_features == 257
        assert layer.self_attn_q_proj.in_features == 256


def test_unmasked_background_depth_changes_future_predictions():
    torch.manual_seed(3)
    student, _ = make_aligned()
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=False).eval()
    # Keep input fusion neutral to isolate the new historical Value pathway.
    with torch.no_grad():
        for layer in model.tracker.memory_attention.layers:
            layer.cross_attn_v_proj.depth_proj.weight.normal_(std=.1)
    f, boxes, _ = inputs(17)
    s1 = model.new_state(17, 'cpu'); s2 = deepcopy(s1)
    d1 = torch.ones(1, 1, 56, 56)*5
    d2 = d1.clone(); d2[:, :, :14, :14] = 50  # outside all initial boxes
    with torch.no_grad():
        a = run(model, f[:1], s1, boxes, d1)
        b = run(model, f[:1], s2, boxes, d2)
        torch.testing.assert_close(a['boxes'], b['boxes'])
        assert s2.entries[0]['depth'][0, 0, 0, 0] == 50
        a2 = run(model, f[1:2], s1); b2 = run(model, f[1:2], s2)
    assert not torch.allclose(a2['obj_ptr'][0], b2['obj_ptr'][0])
    assert not torch.allclose(a2['obj_ptr'][1], b2['obj_ptr'][1])


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('amp', [False, True])
def test_temporal_backward_reaches_depth_columns_and_visual_memory(checkpointing, amp):
    torch.manual_seed(8)
    student, _ = make_aligned()
    model = OptionalDepthBoxTracker(student, depth_dropout=0, predict_3d=False).train()
    student.memory_attention.use_act_checkpoint = checkpointing
    f, boxes, _ = inputs(17)
    state = model.new_state(17, 'cpu', random_slots=True)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        a = run(model, f[:1], state, boxes, torch.ones(1, 1, 56, 56)*6)
        a['memory'].retain_grad()
        b = run(model, f[1:2], state)
        (b['boxes'].square().mean()+b['object_score_logits'].square().mean()).backward()
    assert a['memory'].grad is not None and a['memory'].grad.abs().sum() > 0
    for layer in student.memory_attention.layers:
        for proj in (layer.cross_attn_k_proj, layer.cross_attn_v_proj):
            assert torch.isfinite(proj.depth_proj.weight.grad).all()
            assert proj.depth_proj.weight.grad.abs().sum() > 0
    assert model.depth_fusion.depth_proj.weight.grad.abs().sum() > 0
    assert state.entries[0]['depth'].dtype == torch.float32


def test_cache_ownership_dropout_gaps_and_bounded_eviction():
    student, _ = make_aligned()
    model = OptionalDepthBoxTracker(student, depth_dropout=1, predict_3d=False).train()
    f, boxes, _ = inputs(2)
    state = model.new_state(2, 'cpu')
    depth = torch.ones(1, 1, 56, 56)*7
    first = run(model, f[:1], state, boxes, depth)
    assert (first['depth_patch'] == -1).all()
    assert (state.entries[0]['depth'] == -1).all()  # dropout cannot leak into the bank
    first['depth_patch'].fill_(123)
    depth.fill_(456)
    assert (state.entries[0]['depth'] == -1).all()
    model.detach_state(state)
    assert all(not v.requires_grad for e in state.entries for v in e.values() if isinstance(v, torch.Tensor))
    model.eval()
    with torch.no_grad():
        for t in range(1, 12):
            run(model, f[:1], state, depth=None if t > 5 else torch.ones_like(depth)*t)
    assert [e['frame_idx'] for e in state.entries] == [0, 9, 10, 11]
    assert all((e['depth'] == -1).all() for e in state.entries)
    assert len({e['depth'].data_ptr() for e in state.entries}) == len(state.entries)
    assert all(not e['depth'].requires_grad for e in state.entries)


def test_validation_is_transactional_and_foreign_state_is_rejected():
    student, _ = make_aligned()
    model = OptionalDepthBoxTracker(student, predict_3d=False).eval()
    f, boxes, _ = inputs(2)
    state = model.new_state(2, 'cpu')
    with pytest.raises(ValueError, match='align'):
        run(model, f[:1], state, boxes, torch.zeros(1, 1, 55, 56))
    assert state.frame_idx == 0 and state.entries == []
    with pytest.raises(ValueError, match='not allowed'):
        model.step_features(f[:1], f[:1], state, image_hw=(56, 56), initial_boxes=boxes, memory_boxes=boxes)
    assert state.frame_idx == 0
    with torch.no_grad():
        run(model, f[:1], state, boxes)
    with pytest.raises(ValueError, match='grid changed'):
        run(model, torch.zeros(1, 256, 5, 5), state)
    assert state.frame_idx == 1
    foreign = deepcopy(state)
    del foreign.entries[0]['depth']
    with pytest.raises(ValueError, match='missing explicit depth'):
        run(model, f[:1], foreign)
    with pytest.raises(ValueError, match='already'):
        OptionalDepthBoxTracker(student, predict_3d=False)


def test_real_wilddet_head_and_coder_backward():
    torch.manual_seed(5)
    student, _ = make_aligned()
    model = OptionalDepthBoxTracker(student, depth_dropout=0).train()
    f, boxes, k = inputs(17)
    state = model.new_state(17, 'cpu')
    with torch.autocast('cpu', dtype=torch.bfloat16):
        run(model, f[:1], state, boxes, torch.ones(1, 1, 56, 56)*4, k)
        result = run(model, f[1:2], state, k=k)
        loss = result['regression3d'].square().mean()+result['quality3d_logits'].square().mean()
    assert result['boxes3d'].shape == (17, 10)
    assert torch.isfinite(result['boxes3d']).all()
    expected = model.box_coder.decode(result['boxes2d'].float()*56, result['regression3d'].float(), k[0])
    torch.testing.assert_close(result['boxes3d'], expected)
    loss.backward()
    assert not hasattr(model, "patch_attention")
    assert not hasattr(model, "query2emb")
    for module in (model.tracker.decoder, model.bbox3d_head, model.depth_fusion):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0
