"""Boxer lifting: verbatim parity with the pinned Boxer checkout and V2 integration."""
from copy import deepcopy
import inspect
import os
import sys
from pathlib import Path

import pytest
import torch

from wilddet3d.head import boxer_lift
from wilddet3d.head.boxer_lift import BoxerLift, pinhole_plucker_encoding, boxer_query_tokens

BOXER = Path(os.environ.get('BOXER_REFERENCE_ROOT', str(Path(__file__).resolve().parents[2] / 'boxer')))


@pytest.fixture(scope='module')
def boxer():
    if not (BOXER / 'boxernet/boxernet.py').exists():
        pytest.skip('set BOXER_REFERENCE_ROOT to the official Boxer checkout for reference tests')
    sys.path.insert(0, str(BOXER))
    try:
        import boxernet.boxernet as reference
        from utils.tw.camera import CameraTW
        from utils.tw.pose import PoseTW
    finally:
        sys.path.remove(str(BOXER))
    return reference, CameraTW, PoseTW


@pytest.mark.parametrize('name', ['FeedForward', 'Attention', 'AttentionBlockV2', 'generate_patch_centers'])
def test_copied_source_is_verbatim(boxer, name):
    reference = boxer[0]
    assert inspect.getsource(getattr(boxer_lift, name)) == inspect.getsource(getattr(reference, name))


@pytest.mark.parametrize('depth,heads', [(2, 12), (6, 12), (1, 4)])
def test_attention_blocks_match_boxer_bitwise(boxer, depth, heads):
    reference = boxer[0]
    torch.manual_seed(0)
    dim = heads * 64
    ours, theirs = boxer_lift.AttentionBlockV2(dim, depth, heads), reference.AttentionBlockV2(dim, depth, heads)
    theirs.load_state_dict(ours.state_dict(), strict=True)
    x, y = torch.randn(2, 5, dim), torch.randn(2, 37, dim)
    assert torch.equal(ours(x), theirs(x))
    assert torch.equal(ours(x, y), theirs(x, y))


def pinhole(CameraTW, K, H, W):
    # Exactly how Boxer's CA-1M loader builds a pinhole camera (loaders/ca_loader.py).
    params = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=torch.float32)
    cam = CameraTW.from_surreal(width=W, height=H, type_str="pinhole", params=params)
    return type(cam)(cam._data[None])


def identity_pose(PoseTW):
    pose = PoseTW.from_Rt(torch.eye(3), torch.zeros(3))
    return type(pose)(pose._data[None])


@pytest.mark.parametrize('fH,fW,patch', [(4, 4, 14), (72, 72, 14), (6, 9, 16)])
def test_plucker_matches_boxer_pinhole_identity_frame(boxer, fH, fW, patch):
    reference, CameraTW, PoseTW = boxer
    K = torch.tensor([[48.3, 0., 30.1], [0., 51.7, 26.4], [0., 0., 1.]]) * (fW * patch / 56)
    K[2, 2] = 1.
    cam = pinhole(CameraTW, K, fH * patch, fW * patch)
    identity = identity_pose(PoseTW)
    theirs = reference.generate_plucker_encoding(1, fH, fW, patch, cam, identity)
    ours = pinhole_plucker_encoding(K[None], fH, fW, patch)
    torch.testing.assert_close(ours, theirs, atol=1e-6, rtol=0)
    assert torch.equal(ours[..., 3:], torch.zeros_like(ours[..., 3:]))
    assert torch.equal(ours.abs().sum(-1) == 0, theirs.abs().sum(-1) == 0)  # same zeroed (invalid) rays


def reference_net(reference, ours, monkeypatch, features, depth, rays):
    """BoxerNet with our modules, DINO/sdp/rays replaced by the identical tensors."""
    net = reference.BoxerNet.__new__(reference.BoxerNet)
    torch.nn.Module.__init__(net)
    net.in_depth, net.with_ray = ours.in_depth, ours.with_ray
    net.input2emb, net.query2emb, net.cross_attn = ours.input2emb, ours.query2emb, ours.cross_attn
    if ours.in_depth > 0:
        net.self_attn = ours.self_attn
    net.dino = type('Dino', (), {'patch_size': ours.patch_size})()
    net.head = lambda batch, output: (batch, output)
    monkeypatch.setattr(reference, 'batch_dino', lambda dino, img: features)
    monkeypatch.setattr(reference, 'sdp_to_patches', lambda *args: depth)
    monkeypatch.setattr(reference, 'generate_plucker_encoding', lambda *args: rays)
    return net


@pytest.mark.parametrize('in_depth,with_ray', [(2, True), (0, True), (2, False)])
def test_encode_and_query_match_boxernet(boxer, monkeypatch, in_depth, with_ray):
    reference, CameraTW, PoseTW = boxer
    torch.manual_seed(1)
    fH = fW = 4; patch = 14; H = W = fH * patch
    ours = BoxerLift(256, dim=128, in_depth=in_depth, cross_depth=2, with_ray=with_ray, patch_size=patch).eval()
    features = torch.randn(1, 256, fH, fW)
    depth = torch.rand(1, 1, fH, fW) * 5 + .3
    depth[0, 0, 1, 2] = -1.
    K = torch.tensor([[[48., 0., 28.], [0., 51., 28.], [0., 0., 1.]]])
    rays = pinhole_plucker_encoding(K, fH, fW, patch)
    net = reference_net(reference, ours, monkeypatch, features, depth, rays)
    identity = identity_pose(PoseTW)
    cam = pinhole(CameraTW, K[0], H, W)
    batch = dict(img0=torch.zeros(1, 3, H, W), cam0=cam, T_world_rig0=identity, T_world_voxel0=identity,
                 sdp_w_padded=torch.zeros(1, 1, 3))
    boxes = torch.tensor([[[5.5, 7., 30., 41.], [0., 0., 55., 55.], [12., 3., 20., 50.]]])  # xyxy px
    with torch.no_grad():
        out = net.encode(batch)
        torch.testing.assert_close(ours.encode(features, depth, K), out['input_enc'], atol=0, rtol=0)
        batch['bb2d'] = boxes[..., [0, 2, 1, 3]]  # Boxer (xmin, xmax, ymin, ymax)
        theirs = net.query(batch, out)['query']
        torch.testing.assert_close(ours.query(out['input_enc'], boxes, (H, W)), theirs, atol=0, rtol=0)


def test_query_normalisation_is_boxer():
    boxes = torch.tensor([[1., 2., 3., 4.]])
    assert torch.equal(boxer_query_tokens(boxes, (10, 20)), torch.tensor([[1.5/20, 3.5/20, 2.5/10, 4.5/10]]))


def test_missing_depth_and_token_mode_contract():
    lift = BoxerLift(8, dim=64, in_depth=1, cross_depth=1, query_mode='box_token', token_dim=8, out_dim=8)
    f, d, K = torch.randn(1, 8, 2, 2), torch.full((1, 1, 2, 2), -1.), torch.eye(3)[None]
    K[0, 0, 0] = K[0, 1, 1] = 20.
    with pytest.raises(ValueError, match='object tokens'):
        lift(f, d, K, torch.tensor([[[0., 0., 10., 10.]]]), (28, 28))
    assert lift(f, d, K, torch.tensor([[[0., 0., 10., 10.]]]), (28, 28), torch.randn(1, 1, 8)).shape == (1, 1, 8)
    with pytest.raises(ValueError, match='share the feature grid'):
        lift(f, d[..., :1], K, torch.tensor([[[0., 0., 10., 10.]]]), (28, 28), torch.randn(1, 1, 8))


# --- V2 integration ---------------------------------------------------------

from test_native_mask_v2_integration import native_model, model_inputs  # noqa: E402
from wilddet3d.tracking.native_mask_tracker import NativeMask3DTracker  # noqa: E402
from wilddet3d.training.native_mask_build import (NativeMaskTaskRouter, configure_native_mask_phase,  # noqa: E402
                                                  adapt_state_for_model)

SMALL = dict(dim=128, in_depth=2, cross_depth=2)


def depth_grid(value=None):
    d = torch.linspace(.5, 8., 16).reshape(1, 1, 4, 4) if value is None else torch.full((1, 1, 4, 4), value)
    return d, (d > 0).float()


def run(model, objects, depth=None, steps=3):
    images, boxes, k = model_inputs(objects)
    state = model.new_state(objects, 'cpu', num_frames=steps)
    out = []
    for t in range(steps):
        kwargs = {} if depth is None else dict(depth_patch=depth[0], depth_coverage=depth[1])
        out.append(model.step(images[t:t+1], state, initial_boxes=boxes if t == 0 else None,
                              intrinsics=k[t:t+1], **kwargs))
    return out


@pytest.mark.parametrize('objects', [1, 17])
@pytest.mark.parametrize('mode', ['box', 'box_token'])
def test_boxer_leaves_native_tracking_unchanged(monkeypatch, objects, mode):
    native = native_model(monkeypatch)
    plain = NativeMask3DTracker(deepcopy(native), optional_depth=False).eval()
    lifted = NativeMask3DTracker(deepcopy(native), optional_depth=False, boxer=dict(SMALL, query_mode=mode)).eval()
    assert lifted.bbox3d_head.prompt_camera is None and lifted.bbox3d_head.project_rays is None
    with torch.no_grad():
        a, b = run(plain, objects), run(lifted, objects, depth_grid())
    for x, y in zip(a, b):
        for key in ('boxes', 'mask_logits', 'memory', 'obj_ptr', 'queries', 'object_score_logits'):
            torch.testing.assert_close(x[key], y[key], atol=0, rtol=0)
        assert y['boxes3d'].shape == (objects, 10) and torch.isfinite(y['boxes3d']).all()


def test_depth_changes_3d_and_missing_depth_runs(monkeypatch):
    torch.manual_seed(3)
    lifted = NativeMask3DTracker(native_model(monkeypatch), optional_depth=False, boxer=dict(SMALL)).eval()
    with torch.no_grad():
        near, far = run(lifted, 2, depth_grid()), run(lifted, 2, depth_grid(9.))
        missing, absent = run(lifted, 2, depth_grid(-1.)), run(lifted, 2)
    assert not torch.allclose(near[1]['regression3d'], far[1]['regression3d'])
    for x, y in zip(missing, absent):  # explicit -1 grid == no depth argument
        torch.testing.assert_close(x['regression3d'], y['regression3d'], atol=0, rtol=0)
        assert torch.equal(x['mask_logits'], y['mask_logits'])


@pytest.mark.parametrize('mode,reaches_tracker', [('box', False), ('box_token', True)])
def test_3d_gradient_paths(monkeypatch, mode, reaches_tracker):
    torch.manual_seed(4)
    video = NativeMask3DTracker(native_model(monkeypatch), optional_depth=False, boxer=dict(SMALL, query_mode=mode))
    router = configure_native_mask_phase(NativeMaskTaskRouter(video, None), 'temporal')
    out = run(router.video_model, 2, depth_grid())
    sum(o['regression3d'].square().sum() for o in out[1:]).backward()
    grads = lambda module: [p.grad for p in module.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads(video.boxer) if g is not None)
    assert video.boxer.input2emb.weight.grad.abs().sum() > 0
    assert video.boxer.cross_attn.layers[0][0].to_q.weight.grad.abs().sum() > 0
    assert video.bbox3d_head.reg_branches[0][0].weight.grad.abs().sum() > 0
    tracker_grad = sum(float(g.abs().sum()) for g in grads(video.tracker) if g is not None)
    assert (tracker_grad > 0) == reaches_tracker


def test_head_phase_trains_boxer_only_with_head(monkeypatch):
    video = NativeMask3DTracker(native_model(monkeypatch), optional_depth=False, boxer=dict(SMALL))
    router = configure_native_mask_phase(NativeMaskTaskRouter(video, None), 'head')
    names = [n for n, p in router.named_parameters() if p.requires_grad]
    assert names and all(n == 'task_anchor' or n.startswith(('video_model.boxer.', 'video_model.bbox3d_head.')) for n in names)
    assert any(n.startswith('video_model.boxer.') for n in names)


def test_warm_start_adapter_is_explicit():
    model = ['video_model.tracker.transformer.encoder.layers.0.cross_attn_k_proj.weight',
             'video_model.bbox3d_head.reg_branches.0.0.weight', 'video_model.boxer.input2emb.weight']
    model.append('video_model.tracker.transformer.encoder.layers.0.self_attn_q_proj.weight')
    state = {'video_model.tracker.transformer.encoder.layers.0.core.cross_attn_k_proj.base.weight': torch.ones(1),
             'video_model.tracker.transformer.encoder.layers.0.core.self_attn_q_proj.weight': torch.ones(1),
             'video_model.tracker.transformer.encoder.layers.0.core.cross_attn_k_proj.depth_proj.weight': torch.ones(1),
             'video_model.depth_fusion.depth_proj.weight': torch.ones(1),
             'video_model.bbox3d_head.prompt_camera.0.norm1.weight': torch.ones(1),
             'video_model.bbox3d_head.reg_branches.0.0.weight': torch.full((1,), 2.)}
    adapted, report = adapt_state_for_model(state, model)
    assert report == dict(renamed=2, dropped=3, new=1)
    assert set(adapted) == set(model) - {'video_model.boxer.input2emb.weight'} and float(adapted[model[1]]) == 2.
    with pytest.raises(ValueError, match='unexpected checkpoint key'):
        adapt_state_for_model(dict(state, **{'video_model.tracker.other.weight': torch.ones(1)}), model)
    with pytest.raises(ValueError, match='missing from checkpoint'):
        adapt_state_for_model(state, model + ['video_model.tracker.extra.weight'])


def test_config_switches_select_boxer_rgb_tracker_and_checkpoint_retention(tmp_path, monkeypatch):
    import configs.training.video_3d as legacy
    from configs.training.video_3d import get_config
    for key in list(os.environ):
        if key.startswith('WILDTRACK_'):
            monkeypatch.delenv(key)
    monkeypatch.setattr(legacy, 'source_digest', lambda: 'test-source')
    manifest, checkpoint = tmp_path/'manifest.jsonl', tmp_path/'joint.pt'
    manifest.write_text('{}\n'); checkpoint.write_text('not-loaded-by-config')
    for key, value in dict(MANIFEST=str(manifest), STUDENT=str(checkpoint), CHECKPOINT_STEPS='10').items():
        monkeypatch.setenv('WILDTRACK_' + key, value)
    default = get_config()
    assert default.model.init_args.boxer is None and default.model.init_args.optional_depth
    assert default.pl_trainer.checkpoint_callback.init_args.save_top_k == 1
    monkeypatch.setenv('WILDTRACK_BOXER', 'box')
    monkeypatch.setenv('WILDTRACK_OPTIONAL_DEPTH', '0')
    monkeypatch.setenv('WILDTRACK_KEEP_ALL_CKPTS', '1')
    cfg = get_config()
    assert dict(cfg.model.init_args.boxer) == dict(query_mode='box')
    assert cfg.model.init_args.optional_depth is False
    assert cfg.pl_trainer.checkpoint_callback.init_args.save_top_k == -1
