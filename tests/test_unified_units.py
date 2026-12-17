"""Unified S1 building blocks on CPU (no checkpoints)."""
import math

import numpy as np
import pytest
import torch

from wilddet3d.unified.lift3d import UnifiedLift3D
from wilddet3d.unified.depth_input import pool_depth, depth_input_dropout, jitter_focal


def small_lift():
    torch.manual_seed(0)
    return UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2).eval()


def inputs(B=2, side=6):
    torch.manual_seed(1)
    trunk = torch.randn(B, 8, side, side)
    depth = torch.rand(B, 1, side, side) * 5 + 1
    depth[0, 0, :2] = -1
    K = torch.tensor([[50., 0, 40], [0, 50., 42], [0, 0, 1]]).expand(B, 3, 3).clone()
    return trunk, depth, K, (side * 14, side * 14)


@torch.no_grad()
def test_lift_batching_by_image_equals_one_query_at_a_time():
    lift = small_lift()
    trunk, depth, K, hw = inputs()
    enc = lift.encode(trunk, depth, K, hw)
    index = torch.tensor([1, 0, 1, 1, 0])
    boxes = torch.tensor([[1., 2, 30, 40], [5, 5, 60, 70], [0, 0, 84, 84], [10, 20, 11, 22], [40, 1, 41, 80]])
    tokens = torch.randn(5, 16)
    reg, q = lift.lift(enc, index, boxes, tokens, hw, 'detector')
    for i in range(5):
        r1, q1 = lift.lift(enc, index[i:i+1], boxes[i:i+1], tokens[i:i+1], hw, 'detector')
        assert torch.allclose(reg[i], r1[0], atol=1e-5) and torch.allclose(q[i], q1[0], atol=1e-5)
    assert reg.shape == (5, 12) and q.shape == (5, 1)


@torch.no_grad()
def test_sources_share_everything_but_token_projection():
    lift = small_lift()
    trunk, depth, K, hw = inputs()
    enc = lift.encode(trunk, depth, K, hw)
    args = (enc, torch.tensor([0]), torch.tensor([[1., 2, 30, 40]]), torch.zeros(1, 16), hw)
    lift.token2emb['tracker'].load_state_dict(lift.token2emb['detector'].state_dict())
    assert torch.equal(lift.lift(*args, 'detector')[0], lift.lift(*args, 'tracker')[0])
    with pytest.raises(ValueError):
        lift.lift(*args, 'other')
    names = {n.split('.')[0] for n, _ in lift.named_parameters()}
    assert names == {'boxer', 'token2emb', 'head'}


def test_depth_reaches_3d_and_gradients_skip_trunk():
    lift = small_lift().train()
    trunk, depth, K, hw = inputs()
    trunk.requires_grad_(True)
    enc = lift.encode(trunk, depth, K, hw)
    reg, _ = lift.lift(enc, torch.tensor([0, 1]), torch.tensor([[1., 2, 30, 40], [3, 3, 50, 50]]),
                       torch.randn(2, 16, requires_grad=True), hw, 'tracker')
    reg.sum().backward()
    assert trunk.grad is None                                 # Boxer reads detached image features
    assert lift.boxer.input2emb.weight.grad.abs().sum() > 0
    with torch.no_grad():
        enc2 = lift.encode(trunk, torch.full_like(depth, -1), K, hw)
        assert not torch.allclose(enc.tokens, enc2.tokens)



def test_box_depth_stats_match_brute_force():
    from wilddet3d.unified.lift3d import box_depth_stats
    torch.manual_seed(2)
    depth = torch.rand(2, 1, 6, 6) * 9 + 0.5
    depth[torch.rand_like(depth) < 0.4] = -1
    depth[1, 0, :, :3] = -1                                   # left half of image 1 has no depth
    hw = (84, 84)
    boxes = torch.tensor([[1., 2, 30, 40], [0, 0, 84, 84], [10, 20, 11, 22], [2, 2, 30, 80], [40, 1, 41, 80]])
    index = torch.tensor([0, 1, 0, 1, 1])
    got = box_depth_stats(depth, index, boxes, hw)

    def brute(d, b):
        x0, y0 = math.floor(float(b[0]) / 14), math.floor(float(b[1]) / 14)
        x1, y1 = max(math.ceil(float(b[2]) / 14), x0 + 1), max(math.ceil(float(b[3]) / 14), y0 + 1)
        patch = d[0, y0:y1, x0:x1]
        v = patch > 0
        mean = patch[v].log().mean() if v.any() else torch.tensor(0.)
        return [float(mean), float(v.any()), float(v.float().mean())]

    for q in range(len(boxes)):
        b = boxes[q]
        c, h = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) / 4
        want = brute(depth[index[q]], b) + brute(depth[index[q]], torch.cat([c - h, c + h]))
        assert torch.allclose(got[q], torch.tensor(want), atol=1e-5), (q, got[q], want)
    assert got[3, 1] == 0 and got[3, 0] == 0                  # box entirely in the no-depth half


@torch.no_grad()
def test_depth_pathways_start_as_the_plain_lift():
    trunk, depth, K, hw = inputs()
    index, boxes, tokens = torch.tensor([0, 1, 1]), torch.tensor([[1., 2, 30, 40], [0, 0, 84, 84], [5, 5, 9, 9]]), torch.randn(3, 16)
    plain = small_lift()
    torch.manual_seed(0)
    full = UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2,
                         depth_tokens=True, depth_query=True).eval()
    full.load_state_dict(plain.state_dict(), strict=False)
    a = plain.lift(plain.encode(trunk, depth, K, hw), index, boxes, tokens, hw, 'detector')
    b = full.lift(full.encode(trunk, depth, K, hw), index, boxes, tokens, hw, 'detector')
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1], b[1], atol=1e-6)


def test_depth_pathways_train_and_change_output_only_with_depth():
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2,
                         depth_tokens=True, depth_query=True).train()
    trunk, depth, K, hw = inputs()
    index, boxes, tokens = torch.tensor([0, 1]), torch.tensor([[1., 2, 30, 40], [3, 3, 50, 50]]), torch.randn(2, 16)
    reg, _ = lift.lift(lift.encode(trunk, depth, K, hw), index, boxes, tokens, hw, 'detector')
    reg[:, 2].sum().backward()
    for mlp in (lift.depth2emb, lift.boxdepth2emb):           # zero-init last layer still receives gradient
        assert mlp[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        for mlp in (lift.depth2emb, lift.boxdepth2emb):
            mlp[-1].weight.normal_(0, 0.1)
        none = torch.full_like(depth, -1)
        r_none = lift.lift(lift.encode(trunk, none, K, hw), index, boxes, tokens, hw, 'detector')[0]
        r_d1 = lift.lift(lift.encode(trunk, depth, K, hw), index, boxes, tokens, hw, 'detector')[0]
        r_d2 = lift.lift(lift.encode(trunk, depth * 2, K, hw), index, boxes, tokens, hw, 'detector')[0]
        assert not torch.allclose(r_d1, r_d2) and not torch.allclose(r_none, r_d1)
        with pytest.raises(ValueError):                       # depth_query needs the full encoding
            lift.lift(lift.encode(trunk, depth, K, hw).tokens, index, boxes, tokens, hw, 'detector')

def test_gpu_pooling_matches_video_cache_pooling():
    from wilddet3d.data.native_depth_cache import pool_original_depth
    from wilddet3d.data.native_preprocessing import centerpad_preprocessing, align_original_plane
    rng = np.random.default_rng(0)
    h, w = 375, 500
    depth = rng.uniform(0.5, 20, (h, w)).astype(np.float32)
    depth[rng.random((h, w)) < 0.3] = 0                       # sparse invalid pixels
    expected, coverage = pool_original_depth(depth, [h, w])
    spec = centerpad_preprocessing([h, w])
    full = align_original_plane(torch.from_numpy(depth)[None, None], spec)   # WildDet: nearest resize + pad 0
    got, got_cov = pool_depth(full)
    assert torch.allclose(got[0, 0], torch.from_numpy(expected), atol=1e-5)
    assert torch.allclose(got_cov[0, 0], torch.from_numpy(coverage), atol=1e-6)


def test_depth_dropout_modes_and_focal_jitter():
    g = torch.Generator().manual_seed(0)
    depth = torch.rand(400, 1, 72, 72) + 1
    coverage = torch.ones_like(depth)
    out, mode = depth_input_dropout(depth, coverage, g)
    frac = [(mode == m).float().mean().item() for m in range(3)]
    assert abs(frac[0] - .7) < .07 and abs(frac[1] - .2) < .06 and abs(frac[2] - .1) < .05
    assert (out[mode == 0] == -1).all() and torch.equal(out[mode == 2], depth[mode == 2])
    dropped = (out[mode == 1] == -1).float().mean().item()
    assert .55 < dropped < .95
    K = torch.tensor([[100., 0, 50], [0, 100., 60], [0, 0, 1]]).expand(1000, 3, 3)
    J = jitter_focal(K, g)
    changed = (J[:, 0, 0] != 100)
    assert abs(changed.float().mean().item() - .3) < .05
    assert torch.equal(J[:, 0, 0] / 100, J[:, 1, 1] / 100) and (J[:, :2, 2] == K[:, :2, 2]).all()
    assert ((J[:, 0, 0] >= 85 - 1e-4) & (J[:, 0, 0] <= 115 + 1e-4)).all()


def test_collator_tracker_objects():
    from wilddet3d.unified.collate import UnifiedCollator

    class Detector:
        filter_empty_boxes = True

        def __call__(self, batch):
            from types import SimpleNamespace
            return SimpleNamespace(images=torch.zeros(len([b for b in batch if len(b['boxes2d'])]), 3, 100, 120))

    H, W = 100, 120
    masks = np.zeros((3, H, W), np.uint8)
    masks[0, 10:30, 10:40] = 1
    masks[1, 50:90, 60:100] = 1
    masks[2, 0:5, 0:5] = 1
    good = dict(boxes2d=np.array([[10, 10, 40, 30], [60, 50, 100, 90], [0, 0, 5, 5]], np.float32),
                boxes3d=np.array([[0, 0, 5, 1, 1, 1, 1, 0, 0, 0], [0, 0, 7, 2, 1, 1, 1, 0, 0, 0],
                                  [0, 0, -1, 1, 1, 1, 1, 0, 0, 0]], np.float32), masks2d=masks)
    empty = dict(boxes2d=np.zeros((0, 4), np.float32), boxes3d=np.zeros((0, 10), np.float32))
    collate = UnifiedCollator(Detector(), p_points=1.0, seed=0)
    out = collate([good, empty])
    assert len(out.tracker_objects) == 1
    obj = out.tracker_objects[0]
    assert obj['boxes_norm'].shape == (2, 4)                   # behind-camera object dropped
    t = obj['targets']
    assert t['boxes3d_cam'].shape == (1, 2, 10) and t['masks'].shape == (1, 2, H, W) and t['mask_valid'].all()
    pts, lab = obj['prompt_points']['point_coords'], obj['prompt_points']['point_labels']
    assert (lab == 1).all()
    for j in range(2):
        x, y = pts[j, :, 0].long(), pts[j, :, 1].long()
        assert t['masks'][0, j, y, x].all()
    collate = UnifiedCollator(Detector(), p_points=0.0, seed=0)
    obj = collate([good])[0] if False else collate([good]).tracker_objects[0]
    assert obj['prompt_points'] is None and obj['prompt_boxes_norm'].shape == (2, 4)
    nomask = dict(good, masks2d=None)
    obj = UnifiedCollator(Detector(), p_points=1.0).__call__([nomask]).tracker_objects[0]
    assert obj['prompt_points'] is None and not obj['targets']['mask_valid'].any()


def test_collator_prompt_boxes_stay_in_image_at_the_border():
    """Noised boxes at the right/bottom edge (S1 crash 2026-10-17: x2 = W + 1 -> 'positive normalized xyxy')."""
    from types import SimpleNamespace
    from wilddet3d.unified.collate import UnifiedCollator

    class Detector:
        filter_empty_boxes = True

        def __call__(self, batch):
            return SimpleNamespace(images=torch.zeros(len(batch), 3, 100, 120))

    edge = dict(boxes2d=np.array([[110, 90, 120, 100], [117, 20, 120, 60], [0, 97, 50, 100]], np.float32),
                boxes3d=np.array([[0, 0, 5, 1, 1, 1, 1, 0, 0, 0]] * 3, np.float32))
    np.random.seed(0)
    collate = UnifiedCollator(Detector(), p_points=0.0, p_masks=0.0, box_noise_tiers=((1.0, 0.5),), seed=0)
    for _ in range(200):
        b = collate([edge]).tracker_objects[0]['prompt_boxes_norm']
        assert torch.isfinite(b).all() and (b >= 0).all() and (b <= 1).all()
        assert (b[:, 2:] > b[:, :2]).all()


def test_tracker_branch_box_and_point_prompts_with_v2_loss(monkeypatch):
    """Prompt frame through the native tracker + shared lift, supervised by the V2 loss (T=1)."""
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=256, dim=64, in_depth=1, cross_depth=1)
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift)
    branch.native_frozen = False
    branch.tracker.requires_grad_(True)
    branch.train()
    image = torch.linspace(-1, 1, 3*56*56).reshape(1, 3, 56, 56)
    K = torch.tensor([[[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]])
    trunk, depth = torch.randn(1, 8, 4, 4), torch.rand(1, 1, 4, 4) + 1
    encoding = lift.encode(trunk, depth, K, (56, 56))
    boxes = torch.tensor([[.1, .2, .55, .7], [.4, .3, .9, .8]])
    masks = torch.zeros(1, 2, 56, 56, dtype=torch.bool)
    masks[0, 0, 12:39, 6:31] = True
    masks[0, 1, 17:45, 23:50] = True
    targets = dict(boxes2d_xyxy_px=boxes[None] * 56, box2d_valid=torch.ones(1, 2, dtype=torch.bool),
                   visibility_known=torch.ones(1, 2, dtype=torch.bool), visible=torch.ones(1, 2, dtype=torch.bool),
                   boxes3d_cam=torch.tensor([[[0., 0, 4, 1, 1, 1, 1, 0, 0, 0], [1., .5, 6, 1, 2, 1, 1, 0, 0, 0]]]),
                   valid3d_components=torch.ones(1, 2, 4, dtype=torch.bool),
                   has_measurement=torch.ones(1, 2, dtype=torch.bool), rotation_valid=torch.ones(1, 2, dtype=torch.bool),
                   masks=masks, mask_valid=torch.ones(1, 2, dtype=torch.bool))
    loss_fn = NativeMaskVideoLoss(mask_weight=1., rotation_policy='clip_start', fail_on_empty=False)
    for prompt in ('box', 'points'):
        branch.zero_grad(set_to_none=True)
        lift.zero_grad(set_to_none=True)
        state = branch.new_state(2, 'cpu', num_frames=1)
        branch.lift_context = (lift.encode(trunk, depth, K, (56, 56)), 0)
        kwargs = dict(initial_boxes=boxes) if prompt == 'box' else dict(prompt_points=dict(
            point_coords=torch.tensor([[[20., 25.]], [[35., 30.]]]), point_labels=torch.ones(2, 1, dtype=torch.long)))
        frame = branch.step(image, state, intrinsics=K, **kwargs)
        assert frame['boxes3d'].shape == (2, 10) and frame['quality3d_logits'].shape == (2, 1)
        if prompt == 'points':
            assert torch.equal(frame['boxes2d'], frame['boxes'])      # 3D anchor = tracker's own box
        else:
            assert torch.equal(frame['boxes2d'], boxes)
        out = dict(task='video_3d', clips=[[frame]], zero_anchor=frame['regression3d'].sum() * 0)
        batch = dict(task='video_3d', clips=[dict(inputs=dict(images=image, initial_boxes=boxes,
                     camera_valid=torch.ones(1, dtype=torch.bool), intrinsics=K), targets=targets)])
        total, metrics = loss_fn(out, batch)
        assert torch.isfinite(total) and metrics['loss_depth'] > 0 and 'native_mask/core_loss' in metrics
        total.backward()
        assert lift.token2emb['tracker'].weight.grad.abs().sum() > 0
        assert lift.token2emb['detector'].weight.grad is None
        assert branch.tracker.interactive_sam_mask_decoder.output_upscaling[0].weight.grad.abs().sum() > 0
    empty_total, _ = loss_fn(dict(task='video_3d', clips=[], zero_anchor=encoding.tokens.sum() * 0),
                             dict(task='video_3d', clips=[]))
    assert empty_total.item() == 0


def test_detector_mask_targets_follow_sam3_target_order():
    from types import SimpleNamespace
    from wilddet3d.unified.collate import UnifiedCollator
    H = W = 64
    m = np.zeros((3, H, W), np.uint8)
    m[0, :10, :10] = 1
    m[1, 20:40, 20:40] = 1
    m[2, 50:, 50:] = 1
    kept = [dict(masks2d=m), dict(masks2d=None)]
    out = SimpleNamespace(gt_sources=[(0, [2, 0]), (1, [0]), (0, []), (0, [1])])
    masks, valid = UnifiedCollator.detector_masks(out, kept, (H, W), size=16)
    assert masks.shape == (4, 16, 16) and valid.tolist() == [True, True, False, True]
    assert masks[0, 15, 15] == 1 and masks[0, 0, 0] == 0     # first target = object 2
    assert masks[1, 0, 0] == 1 and masks[3, 7, 7] == 1 and masks[2].sum() == 0


def test_collator_mask_prompts_carry_mask_boxes_and_skip_mask_targets():
    from wilddet3d.unified.collate import UnifiedCollator

    class Detector:
        filter_empty_boxes = True

        def __call__(self, batch):
            from types import SimpleNamespace
            return SimpleNamespace(images=torch.zeros(len(batch), 3, 100, 120))
    H, W = 100, 120
    masks = np.zeros((2, H, W), np.uint8)
    masks[0, 10:30, 10:40] = 1
    masks[1, 50:90, 60:100] = 1
    sample = dict(boxes2d=np.array([[10, 10, 40, 30], [60, 50, 100, 90]], np.float32),
                  boxes3d=np.array([[0, 0, 5, 1, 1, 1, 1, 0, 0, 0], [0, 0, 7, 2, 1, 1, 1, 0, 0, 0]], np.float32),
                  masks2d=masks)
    obj = UnifiedCollator(Detector(), p_points=0.0, p_masks=1.0).__call__([sample]).tracker_objects[0]
    assert obj['prompt_masks'].shape == (2, 1, H, W) and obj['prompt_points'] is None
    assert torch.allclose(obj['mask_boxes_norm'] * torch.tensor([W, H, W, H]), torch.tensor([[10., 10, 40, 30],
                                                                                             [60, 50, 100, 90]]))
    assert not obj['targets']['mask_valid'].any()


def test_tracker_mask_prompt_uses_decoder_token_and_mask_box(monkeypatch):
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=256, dim=64, in_depth=1, cross_depth=1)
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift).eval()
    image = torch.linspace(-1, 1, 3*56*56).reshape(1, 3, 56, 56)
    K = torch.tensor([[[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]])
    masks = torch.zeros(2, 1, 56, 56, dtype=torch.bool)
    masks[0, 0, 12:39, 6:31] = True
    masks[1, 0, 17:45, 23:50] = True
    boxes = torch.tensor([[6., 12, 31, 39], [23., 17, 50, 45]]) / 56
    captured = []
    original = branch.tracker._forward_sam_heads

    def spy(*a, **k):
        out = original(*a, **k)
        captured.append(out)
        return out
    monkeypatch.setattr(branch.tracker, '_forward_sam_heads', spy, raising=False)
    with torch.no_grad():
        branch.lift_context = (lift.encode(torch.randn(1, 8, 4, 4), torch.rand(1, 1, 4, 4) + 1, K, (56, 56)), 0)
        frame = branch.step(image, branch.new_state(2, 'cpu', num_frames=1), initial_boxes=boxes,
                            prompt_masks=masks, intrinsics=K)
    native = frame['native_output']
    assert torch.equal(frame['queries'], captured[-1]['sam_output_token'])     # decoder token, not obj_ptr
    assert not torch.equal(frame['queries'], frame['obj_ptr'])
    assert torch.equal((frame['mask_logits'] > 0), masks)                      # mask-as-output
    expected = torch.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
                            boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], -1)
    assert torch.allclose(native['box_reference'], expected, atol=1e-6)
    assert frame['boxes3d'].shape == (2, 10)


def test_sav_frame_conversion_helpers():
    from wilddet3d.unified.sav_frames import sam_to_imagenet, expand_patch_depth
    mean = torch.tensor([.485, .456, .406])
    pad = (2 * mean - 1)[:, None, None].expand(3, 4, 4)
    assert np.abs(sam_to_imagenet(pad)).max() < 1e-6                           # padding -> ImageNet zero
    patch = np.full((72, 72), -1., np.float32)
    patch[3, 5] = 2.5
    full = expand_patch_depth(patch)
    assert full.shape == (1008, 1008) and full[42:56, 70:84].min() == 2.5 and full.sum() == 2.5 * 196
    pooled, _ = pool_depth(torch.from_numpy(full)[None, None])
    assert torch.allclose(pooled[0, 0], torch.from_numpy(patch), rtol=1e-5)


def test_final_sample_cache_roundtrip_and_key(tmp_path, monkeypatch):
    from vis4d.data.datasets.util import DatasetFromList
    from wilddet3d.data.datasets.coco3d import load_final_samples, final_cache_path, FINAL_SAMPLE_CACHE_ENV
    monkeypatch.setenv(FINAL_SAMPLE_CACHE_ENV, str(tmp_path / 'cache'))
    source = tmp_path / 'mapping.pkl'
    source.write_bytes(b'x')

    class Obj:
        def __init__(self, thr):
            self.dataset_name, self.truncation_thres, self.backend = 'toy', thr, object()
    samples = [dict(img=dict(file_path=f'a/{i}.jpg'), boxes2d=np.ones((i, 4))) for i in range(5)]
    calls = []

    def build():
        calls.append(1)
        return DatasetFromList(samples)
    first = load_final_samples(Obj(0.5), build, str(source))
    second = load_final_samples(Obj(0.5), build, str(source))
    assert len(calls) == 1 and len(second) == 5
    assert all(np.array_equal(second[i]['boxes2d'], samples[i]['boxes2d']) for i in range(5))
    assert isinstance(second._lst, np.memmap)
    assert final_cache_path(Obj(0.5), str(source)) != final_cache_path(Obj(0.4), str(source))
    source.write_bytes(b'changed source')
    assert final_cache_path(Obj(0.5), str(source)) != first and load_final_samples(Obj(0.5), build, str(source))
    assert len(calls) == 2
    monkeypatch.delenv(FINAL_SAMPLE_CACHE_ENV)
    assert final_cache_path(Obj(0.5), str(source)) is None


def test_s1_frozen_tracker_modules_get_no_gradient_for_any_prompt(monkeypatch):
    """Every module S1 freezes is unused by the prompt-frame loss for box, point and mask prompts."""
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    from wilddet3d.unified.model import S1_FROZEN_TRACKER_MODULES
    from wilddet3d.loss.native_mask_video_loss import NativeMaskVideoLoss
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=256, dim=64, in_depth=1, cross_depth=1)
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift)
    branch.native_frozen = False
    branch.tracker.requires_grad_(True)
    branch.train()
    image = torch.linspace(-1, 1, 3*56*56).reshape(1, 3, 56, 56)
    K = torch.tensor([[[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]])
    masks = torch.zeros(2, 1, 56, 56, dtype=torch.bool)
    masks[0, 0, 12:39, 6:31] = True
    masks[1, 0, 17:45, 23:50] = True
    boxes = torch.tensor([[6., 12, 31, 39], [23., 17, 50, 45]]) / 56
    targets = dict(boxes2d_xyxy_px=boxes[None] * 56, box2d_valid=torch.ones(1, 2, dtype=torch.bool),
                   visibility_known=torch.ones(1, 2, dtype=torch.bool), visible=torch.ones(1, 2, dtype=torch.bool),
                   boxes3d_cam=torch.tensor([[[0., 0, 4, 1, 1, 1, 1, 0, 0, 0], [1., .5, 6, 1, 2, 1, 1, 0, 0, 0]]]),
                   valid3d_components=torch.ones(1, 2, 4, dtype=torch.bool),
                   has_measurement=torch.ones(1, 2, dtype=torch.bool), rotation_valid=torch.ones(1, 2, dtype=torch.bool),
                   masks=masks[:, 0][None], mask_valid=torch.ones(1, 2, dtype=torch.bool))
    loss_fn = NativeMaskVideoLoss(mask_weight=1., rotation_policy='clip_start', fail_on_empty=False)
    prompts = dict(box=dict(initial_boxes=boxes),
                   points=dict(prompt_points=dict(point_coords=torch.tensor([[[20., 25.]], [[35., 30.]]]),
                                                  point_labels=torch.ones(2, 1, dtype=torch.long))),
                   mask=dict(initial_boxes=boxes, prompt_masks=masks))
    used = set()
    for kind, kwargs in prompts.items():
        branch.zero_grad(set_to_none=True)
        branch.lift_context = (lift.encode(torch.randn(1, 8, 4, 4), torch.rand(1, 1, 4, 4) + 1, K, (56, 56)), 0)
        frame = branch.step(image, branch.new_state(2, 'cpu', num_frames=1), intrinsics=K, **kwargs)
        out = dict(task='video_3d', clips=[[frame]], zero_anchor=frame['regression3d'].sum() * 0)
        batch = dict(task='video_3d', clips=[dict(inputs=dict(images=image, initial_boxes=boxes,
                     camera_valid=torch.ones(1, dtype=torch.bool), intrinsics=K), targets=targets)])
        loss_fn(out, batch)[0].backward()
        for name in S1_FROZEN_TRACKER_MODULES:
            module = getattr(branch.tracker, name)
            params = [module] if isinstance(module, torch.nn.Parameter) else list(module.parameters())
            if any(p.grad is not None and p.grad.abs().sum() > 0 for p in params):
                used.add((kind, name))
        if kind == 'mask':
            assert branch.tracker.interactive_mask_downsample.weight.grad.abs().sum() > 0
    assert not used, used


def test_init_checkpoint_allows_only_new_depth_pathways(tmp_path):
    from wilddet3d.unified.build import load_unified_weights
    old, new = nn_holder(small_lift()), nn_holder(UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1,
                                                                cross_depth=2, depth_query=True))
    path = tmp_path / 'old.ckpt'
    torch.save({'state_dict': {'model.' + k: v for k, v in old.state_dict().items()}}, path)
    load_unified_weights(new, path)
    assert torch.equal(new.lift.boxer.input2emb.weight, old.lift.boxer.input2emb.weight)
    other = nn_holder(small_lift())
    other.extra = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError):                           # anything else missing is an error
        load_unified_weights(other, path)


def nn_holder(lift):
    holder = torch.nn.Module()
    holder.lift = lift
    return holder


def test_dense_depth_head_layout_gradient_and_loss():
    from wilddet3d.unified.loss import UnifiedS1Loss
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2, dense_depth=True).train()
    trunk, depth, K, hw = inputs()
    enc = lift.encode(trunk, depth, K, hw)
    B, _, fH, fW = depth.shape
    assert enc.log_depth.shape == (B, 1, fH, fW)
    with torch.no_grad():                                     # patch (y, x) is token y * fW + x
        direct = lift.dense_depth_head(enc.tokens)[..., 0]
        assert torch.allclose(enc.log_depth[1, 0, 2, 3], direct[1, 2 * fW + 3])
    loss = UnifiedS1Loss(None, None, dense_depth_weight=2.0)
    coverage = torch.ones_like(depth)
    coverage[0, 0, :2] = 0                                    # missing input depth = no target either
    coverage[1, 0, 0, 0] = 0.3                                # below min coverage: ignored
    perfect = torch.where(depth > 0, depth.clamp_min(1e-3).log(), torch.zeros_like(depth))
    assert float(loss.dense_depth_loss((perfect, depth, coverage))) == pytest.approx(0, abs=1e-6)
    shifted = perfect + 0.5
    shifted[1, 0, 0, 0] += 100                                # ignored patch must not count
    assert float(loss.dense_depth_loss((shifted, depth, coverage))) == pytest.approx(2.0 * 0.5, rel=1e-5)
    value = loss.dense_depth_loss((enc.log_depth, depth, coverage))
    value.backward()
    assert lift.dense_depth_head[-1].weight.grad.abs().sum() > 0
    assert lift.boxer.input2emb.weight.grad[:, 8].abs().sum() > 0   # the depth input column learns from it
    empty = loss.dense_depth_loss((enc.log_depth.detach(), torch.full_like(depth, -1), torch.zeros_like(depth)))
    assert float(empty) == 0


def test_init_checkpoint_allows_new_dense_depth_head(tmp_path):
    from wilddet3d.unified.build import load_unified_weights
    old = nn_holder(small_lift())
    new = nn_holder(UnifiedLift3D(feat_dim=8, token_dim=16, dim=64, in_depth=1, cross_depth=2, dense_depth=True))
    path = tmp_path / 'old.ckpt'
    torch.save({'state_dict': {'model.' + k: v for k, v in old.state_dict().items()}}, path)
    load_unified_weights(new, path)


def test_task_loss_adds_video_geom_losses():
    """A trained LingBot's losses on video clips enter the total x geom_loss_scale (WildDet3D's 5.0)."""
    from wilddet3d.training.task_loss import TaskLossAdapter

    def video(output, batch):
        return torch.tensor(2.0), {'loss': 2.0}

    adapter = TaskLossAdapter(video_loss=video, geom_loss_scale=5.0)
    total, metrics = adapter({'task': 'video_3d'}, {'task': 'video_3d'})
    assert float(total) == 2.0
    geom = {'depth_l1': torch.tensor(0.1), 'camera_ray': torch.tensor(0.02)}
    total, metrics = adapter({'task': 'video_3d', 'geom_losses': geom}, {'task': 'video_3d'})
    assert abs(float(total) - 2.6) < 1e-6 and abs(metrics['loss'] - 2.6) < 1e-6
    assert abs(metrics['video_3d/loss_geom_depth_l1'] - 0.5) < 1e-6


def test_run_concurrently_matches_sequential(monkeypatch):
    from wilddet3d.unified import streams
    a, b = streams.run_concurrently(lambda: torch.ones(2) * 3, lambda: (torch.arange(3), {'x': torch.zeros(1)}))
    assert a.tolist() == [3., 3.] and b[0].tolist() == [0, 1, 2]
    if torch.cuda.is_available():
        x = torch.randn(64, 64, device='cuda', requires_grad=True)
        a, b = streams.run_concurrently(lambda: (x @ x).sum(), lambda: (x.relu() * 2).sum())
        (a + b).backward()
        ref = x.detach().clone().requires_grad_(True)
        ((ref @ ref).sum() + (ref.relu() * 2).sum()).backward()
        assert torch.allclose(x.grad, ref.grad, atol=1e-4)


def test_connector_flags_clips_whose_depth_may_supervise_lingbot():
    """lingbot_train: only clips with measured / rendered depth supervise LingBot (not SA-V pseudo depth)."""
    from wilddet3d.training.connectors import TaskDataConnector
    clips = [{'inputs': {'images': 1}, 'meta': {'gt_quality': q}} for q in ('pseudo', 'human', 'synthetic')]
    batch = {'task': 'video_3d', 'clips': clips}
    out = TaskDataConnector(depth_target_quality=('human', 'synthetic'))(batch)['inputs']
    assert [x['depth_target'] for x in out] == [False, True, True] and out[0]['images'] == 1
    assert 'depth_target' not in TaskDataConnector()(batch)['inputs'][0]


def test_connector_flags_clips_that_need_a_depth_input():
    """UNIFIED_S2_DEPTH_REQUIRED: clips of the listed datasets never get the monocular depth input."""
    from wilddet3d.training.connectors import TaskDataConnector
    clips = [{'inputs': {'images': 1}, 'meta': {'dataset': d}} for d in ('sav', 'kubric_movi')]
    batch = {'task': 'video_3d', 'clips': clips}
    out = TaskDataConnector(depth_required=('kubric_movi',))(batch)['inputs']
    assert [x['depth_required'] for x in out] == [False, True]
    assert 'depth_required' not in TaskDataConnector()(batch)['inputs'][0]


def test_depth_policy_without_mono_keeps_the_masked_share():
    from types import SimpleNamespace
    from wilddet3d.unified.lingbot_lift import LingbotLift
    ns = SimpleNamespace(depth_policy=(0.7, 0.2), mask_style='random', mask_ratio_range=(0.6, 0.9))
    lift = SimpleNamespace(apply_depth_policy=lambda *a, **k: LingbotLift.apply_depth_policy(ns, *a, **k))
    depth = torch.full((3, 1, 28, 28), 2.)
    g = torch.Generator().manual_seed(0)
    kinds = []
    for _ in range(400):
        out = lift.apply_depth_policy(depth, g, shared=True, no_mono=True)
        kinds.append('mono' if not out.any() else 'full' if (out > 0).all() else 'masked')
    assert 'mono' not in kinds
    assert abs(kinds.count('masked') / 400 - 0.2 / 0.3) < 0.08          # (0.7, 0.2) -> masked 2/3, as is 1/3


def test_s2_encode_drops_lingbot_target_for_unsupervised_clips(monkeypatch):
    """depth_target=False: LingBot still gets the depth input, but no GT for its own losses."""
    from types import SimpleNamespace
    from wilddet3d.unified import s2, lingbot_lift, streams
    seen = {}
    lift = SimpleNamespace(kind='lingbot', _geom_losses=[],
                           apply_depth_policy=lambda d, g, shared, padding=None, no_mono=False: d,
                           encode=lambda *a, depth_target=None, train_frames=None: seen.update(input=a[1], target=depth_target))
    model = SimpleNamespace(lift=lift, training=True, generator=None,
                            vision=SimpleNamespace(encode=lambda images, detector: 'features'))
    stream = s2.UnifiedStream(model)
    monkeypatch.setattr(lingbot_lift, 'sam_to_imagenet', lambda x: x)
    monkeypatch.setattr(streams, 'run_concurrently', lambda main, side, keep=(): (main(), side()))
    images, K = torch.zeros(2, 3, 8, 8), torch.eye(3).expand(2, 3, 3)
    full = torch.ones(2, 1, 8, 8)
    for flag, has_target in ((True, True), (False, False)):
        stream.encode(images, None, None, K, None, full, flag)
        assert seen['input'] is not None and (seen['target'] is not None) == has_target


def test_lingbot_backend_loss_weights_match_wilddet3d_training():
    """WildDet3D's training config (configs/base/model.py): affine / edge 1.0, not the backend's 10.0 defaults;
    'l1' keeps only LingBot's pretraining L1."""
    from wilddet3d.unified.lingbot_lift import lingbot_loss_weights
    assert lingbot_loss_weights() == dict(depth_loss_weight=1.0, silog_loss_weight=0.5, affine_global_weight=1.0,
                                          affine_local_weight=1.0, edge_loss_weight=1.0, mask_loss_weight=0.1,
                                          camera_loss_weight=1.0)
    l1 = lingbot_loss_weights('l1')
    assert l1.pop('depth_loss_weight') == 1.0 and set(l1.values()) == {0.0}


def test_connector_excludes_datasets_from_lingbot_depth_targets():
    from wilddet3d.training.connectors import TaskDataConnector
    c = TaskDataConnector(depth_target_quality=('human', 'synthetic'), depth_target_exclude=('waymo',))
    clips = [{'inputs': {}, 'meta': {'gt_quality': q, 'dataset': d}}
             for q, d in (('human', 'waymo'), ('human', 'ca1m'), ('pseudo', 'sav'))]
    assert [x['depth_target'] for x in c({'task': 'video_3d', 'clips': clips})['inputs']] == [False, True, False]


def test_sensor_keep_mask_masks_missing_depth_first_and_meets_ratio_inside_the_image():
    import torch
    from wilddet3d.unified.lingbot_lift import _sensor_keep_mask
    d = torch.ones(1, 140, 140)
    d[:, :, :28] = 0                       # left padding: 2 of 10 patch columns
    d[:, :14, 28:] = 0                     # a sensor hole: first patch row inside the image
    keep = _sensor_keep_mask(d, torch.Generator().manual_seed(0), 0.5, 14, padding=[28, 0, 0, 0])
    grid = keep[::14, ::14]
    inside = grid[:, 2:]
    assert (grid[0, 2:] == 0).all()                        # missing depth always masked
    assert int((inside == 0).sum()) == 40                  # 50% of the 80 image patches
    hole_free = torch.ones(1, 140, 140)
    k2 = _sensor_keep_mask(hole_free, torch.Generator().manual_seed(1), 0.75, 14)
    assert int((k2[::14, ::14] == 0).sum()) == 75
