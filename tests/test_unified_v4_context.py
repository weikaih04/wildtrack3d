"""v4 3D context of the Boxer readout (wilddet3d/unified/context3d.py): point clouds, PointNet++ tokens, the rotation /
size prior residual and the geometry memory, on CPU without checkpoints."""
import math

import pytest
import torch
from scipy.spatial.transform import Rotation

from wilddet3d.ops.rotation import matrix_to_rotation_6d, rotation_6d_to_matrix
from wilddet3d.unified.context3d import (Context3D, Context3DStep, PointNet2Tokens, normalise_points,
                                         sample_object_points)
from wilddet3d.unified.lift3d import LiftEncoding, UnifiedLift3D
from wilddet3d.unified.memory3d import quat_to_matrix

DIM, TOK, SIDE, PATCH = 64, 16, 6, 14
HW = (SIDE * PATCH, SIDE * PATCH)
K = torch.tensor([[50., 0, 40], [0, 50., 42], [0, 0, 1]])
FG, BG = 2.0, 5.0


def quat(R):
    q = Rotation.from_matrix(R).as_quat()            # xyzw
    return torch.tensor([q[3], q[0], q[1], q[2]], dtype=torch.float32)


def scene(side=HW[0], square=(20, 60)):
    """Full-resolution depth (object FG in front of BG) and the object's mask at ``side`` pixels."""
    depth = torch.full((1, 1, *HW), BG)
    a, b = square
    depth[:, :, a:b, a:b] = FG
    s = side / HW[0]
    mask = torch.full((1, side, side), -1.)
    mask[:, int(a * s):int(b * s), int(a * s):int(b * s)] = 1.
    return depth, mask


def lifts(**opts):
    """(plain lift, lift with the v4 context) sharing every plain weight."""
    torch.manual_seed(0)
    plain = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2).eval()
    torch.manual_seed(1)
    v4 = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, **opts).eval()
    missing, unexpected = v4.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith('ctx3d.') for k in missing)
    return plain, v4


def encoding(lift, depth=None):
    torch.manual_seed(3)
    trunk = torch.randn(1, 8, SIDE, SIDE)
    patch = torch.rand(1, 1, SIDE, SIDE) * 4 + 1
    enc = lift.encode(trunk, patch, K[None], HW)
    return enc._replace(depth_map=depth if depth is not None else scene()[0])


def call(lift, enc, step=None, masks=None, Q=1, source='tracker'):
    torch.manual_seed(4)
    boxes = torch.tensor([[20., 20., 60., 60.]] * Q)
    tokens = torch.randn(Q, TOK)
    return lift.lift(enc, torch.zeros(Q, dtype=torch.long), boxes, tokens, HW, source,
                     masks=masks if masks is not None else scene()[1].expand(Q, -1, -1), context=step)


# ---------------------------------------------------------------------------------------------- point clouds
@pytest.mark.parametrize('side', [HW[0], HW[0] // 4])
def test_points_lie_on_the_object_and_back_project_with_K(side):
    depth, mask = scene(side)
    xyz, uv, has = sample_object_points(depth, torch.tensor([0]), mask, K[None], HW, n_points=256)
    assert bool(has[0]) and xyz.shape == (1, 256, 3)
    assert float((xyz[0, :, 2] == FG).float().mean()) == 1.0          # eroded mask: no background depth
    u = xyz[0, :, 0] / xyz[0, :, 2] * K[0, 0] + K[0, 2]
    v = xyz[0, :, 1] / xyz[0, :, 2] * K[1, 1] + K[1, 2]
    torch.testing.assert_close(torch.stack([u, v], -1), uv[0], atol=1e-4, rtol=0)
    assert float(uv[0].min()) >= 20 - 1e-4 and float(uv[0].max()) <= 60 + 1e-4


def test_sampling_is_fixed_in_eval_random_in_training_and_skips_tiny_masks():
    depth, mask = scene()
    a = sample_object_points(depth, torch.tensor([0]), mask, K[None], HW, n_points=128)[0]
    b = sample_object_points(depth, torch.tensor([0]), mask, K[None], HW, n_points=128)[0]
    c = sample_object_points(depth, torch.tensor([0]), mask, K[None], HW, n_points=128, jitter=True)[0]
    assert torch.equal(a, b) and not torch.equal(a, c)
    tiny = torch.full_like(mask, -1.)
    tiny[:, 30:33, 30:33] = 1.                                      # 9 cells < 16
    xyz, _, has = sample_object_points(depth, torch.tensor([0]), tiny, K[None], HW)
    assert not bool(has[0]) and float(xyz.abs().sum()) == 0
    few = torch.full_like(mask, -1.)
    few[:, 30:36, 30:36] = 1.                                       # 36 cells: eroded 16 -> repeated to 64 points
    xyz, _, has = sample_object_points(depth, torch.tensor([0]), few, K[None], HW, n_points=64)
    assert bool(has[0]) and len(torch.unique(xyz[0], dim=0)) == 16


def test_missing_depth_is_never_sampled():
    depth, mask = scene()
    depth[:, :, 20:40, :] = 0                                       # top half of the object has no depth
    xyz, _, has = sample_object_points(depth, torch.tensor([0]), mask, K[None], HW, n_points=256, jitter=True)
    assert bool(has[0]) and float((xyz[0, :, 2] == FG).float().mean()) == 1.0


def test_normalisation_removes_translation_and_scale():
    torch.manual_seed(0)
    xyz = torch.randn(2, 100, 3)
    unit, centre, scale = normalise_points(xyz)
    unit2, centre2, scale2 = normalise_points(xyz * 3 + torch.tensor([1., -2., 5.]))
    torch.testing.assert_close(unit, unit2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(scale2, scale * 3)


def test_pointnet2_shapes_and_neighbourhoods():
    torch.manual_seed(0)
    enc = PointNet2Tokens(point_feat=8)
    xyz, feats = torch.randn(3, 1024, 3), torch.randn(3, 1024, 8)
    centres, f = enc(xyz, feats)
    assert centres.shape == (3, 128, 3) and f.shape == (3, 128, enc.out_dim) and enc.out_dim == 512
    torch.testing.assert_close(centres, xyz[:, :128])
    # a point outside every radius never changes another centre's feature, wherever it is
    far = xyz.clone()
    far[:, -1] = 100.
    _, f1 = enc(far, feats)
    far[:, -1] = torch.tensor([-50., 80., 300.])
    _, f2 = enc(far, feats)
    torch.testing.assert_close(f2, f1, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------------------------- geometry tokens
def test_off_builds_nothing_and_geometry_starts_as_the_plain_readout():
    assert UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2).ctx3d is None
    plain, v4 = lifts(geo_points='pointnet2')
    assert v4.wants_masks('tracker') and not v4.wants_masks('detector') and not plain.wants_masks('tracker')
    with torch.no_grad():
        ref = call(plain, encoding(plain), masks=None)
        step = Context3DStep(v4.ctx3d.new_state(), 0)
        got = call(v4, encoding(v4), step)
        det = call(v4, encoding(v4), source='detector')
    for a, b in zip(ref, got):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(det[0], call(plain, encoding(plain), source='detector')[0])
    assert step.geo['tokens'].shape == (1, 129, DIM) and bool(step.geo['has'][0])


def test_geometry_trains_and_changes_the_output_once_trained():
    _, v4 = lifts(geo_points='pointnet2')
    v4.train()
    reg, conf = call(v4, encoding(v4))
    (reg.sum() + conf.sum()).backward()
    ctx = v4.ctx3d
    assert ctx.read_out.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(ctx.read_out.weight, std=0.1)
    v4.zero_grad()
    reg, _ = call(v4, encoding(v4))
    reg.sum().backward()
    assert ctx.encoder.levels[0].branches[0][0].weight.grad.abs().sum() > 0
    assert ctx.feat_proj[1].weight.grad.abs().sum() > 0
    v4.eval()
    with torch.no_grad():
        near = call(v4, encoding(v4))[0]
        depth, _ = scene()
        depth[depth == FG] = 3.0                                   # same mask, the object further away
        far = call(v4, encoding(v4, depth))[0]
    assert not torch.allclose(near, far)


def test_an_object_without_points_reads_only_the_null_key():
    _, v4 = lifts(geo_points='pointnet2')
    torch.nn.init.normal_(v4.ctx3d.read_out.weight, std=0.1)
    tiny = torch.full((2, *HW), -1.)
    tiny[0, 20:60, 20:60] = 1.
    tiny[1, 30:32, 30:32] = 1.
    with torch.no_grad():
        both = call(v4, encoding(v4), masks=tiny, Q=2)[0]
        empty = call(v4, encoding(v4), masks=tiny[1:].expand(2, -1, -1), Q=2)[0]
    torch.testing.assert_close(both[1], empty[1])
    assert torch.isfinite(both).all()


# ---------------------------------------------------------------------------------------------- prior residual
def prior_state(ctx, R, dims, t=0, present=True, Q=1):
    state = ctx.new_state()
    state.add(dict(t=t, R=R.expand(Q, 3, 3).clone(), dims=dims.expand(Q, 3).clone(), quality=torch.full((Q,), .8),
                   present=torch.full((Q,), present)))
    return state


@pytest.mark.parametrize('angular', [False, True])
def test_prior_starts_as_the_prior_and_leaves_depth_and_centre(monkeypatch, angular):
    monkeypatch.setenv('UNIFIED_ANGULAR_DIMS', '1' if angular else '0')
    plain, v4 = lifts(rot_prior='residual')
    R = torch.tensor(Rotation.from_euler('xyz', [20, -35, 70], degrees=True).as_matrix(), dtype=torch.float32)
    dims = torch.tensor([0.4, 0.9, 1.3])
    state = prior_state(v4.ctx3d, R, dims)
    with torch.no_grad():
        ref = call(plain, encoding(plain))[0]
        none = call(v4, encoding(v4), Context3DStep(v4.ctx3d.new_state(), 1))[0]
        got = call(v4, encoding(v4), Context3DStep(state, 1))[0]
    torch.testing.assert_close(none, ref)                          # no prior: the absolute head
    torch.testing.assert_close(got[:, :3], ref[:, :3])
    torch.testing.assert_close(rotation_6d_to_matrix(got[:, 6:12])[0], R, atol=1e-5, rtol=0)
    decoded = v4.box_coder.decode(torch.tensor([[20., 20., 60., 60.]]), got, K, canonicalize=False)
    torch.testing.assert_close(decoded[0, 3:6], dims, atol=1e-4, rtol=1e-4)


def test_prior_is_only_used_within_max_frames_and_when_present():
    _, v4 = lifts(rot_prior='residual')
    ctx = v4.ctx3d
    R = torch.eye(3)
    assert ctx.prior(prior_state(ctx, R, torch.ones(3), t=0), 1, 1, 'cpu') is not None
    assert ctx.prior(prior_state(ctx, R, torch.ones(3), t=0), 9, 1, 'cpu') is None
    assert ctx.prior(prior_state(ctx, R, torch.ones(3), t=0, present=False), 1, 1, 'cpu') is None
    state = prior_state(ctx, R, torch.ones(3), t=0)
    R2 = torch.tensor(Rotation.from_euler('z', 40, degrees=True).as_matrix(), dtype=torch.float32)
    state.add(dict(t=2, R=R2[None], dims=torch.full((1, 3), 2.), quality=torch.ones(1), present=torch.tensor([True])))
    p = ctx.prior(state, 3, 1, 'cpu')
    torch.testing.assert_close(p['R'][0], R2) and float(p['gap'][0]) == 1.0


def test_residual_applies_the_predicted_rotation_on_the_left():
    _, v4 = lifts(rot_prior='residual')
    ctx = v4.ctx3d
    R_prev = torch.tensor(Rotation.from_euler('xyz', [10, 50, -20], degrees=True).as_matrix(), dtype=torch.float32)
    dR = torch.tensor(Rotation.from_euler('y', 15, degrees=True).as_matrix(), dtype=torch.float32)
    with torch.no_grad():
        ctx.drot[-1].bias.copy_(matrix_to_rotation_6d(dR) - ctx.identity6d)
        ctx.dsize[-1].bias.fill_(math.log(1.5))
    prior = dict(R=R_prev[None], dims=torch.ones(1, 3), gap=torch.ones(1), quality=torch.ones(1),
                 has=torch.tensor([True]))
    reg = torch.zeros(1, 12)
    reg[:, 6:12] = matrix_to_rotation_6d(torch.eye(3))[None]
    out = ctx.residual(reg, torch.zeros(1, TOK), prior, K[None], v4.box_coder)
    torch.testing.assert_close(rotation_6d_to_matrix(out[:, 6:12])[0], dR @ R_prev, atol=1e-5, rtol=0)
    torch.testing.assert_close(out[0, 3:6], torch.full((3,), math.log(1.5) * v4.box_coder.dim_scale))


def test_prior_trains_and_its_gradient_reaches_every_new_module():
    _, v4 = lifts(rot_prior='residual')
    v4.train()
    R = torch.tensor(Rotation.from_euler('xyz', [5, 60, 0], degrees=True).as_matrix(), dtype=torch.float32)
    reg, _ = call(v4, encoding(v4), Context3DStep(prior_state(v4.ctx3d, R, torch.tensor([.5, 1., 2.])), 1))
    (reg ** 2).sum().backward()                                    # centre / depth reach prior2emb at init
    ctx = v4.ctx3d
    for module in (ctx.drot[-1], ctx.dsize[-1], ctx.prior2emb[-1]):
        assert module.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('angular', [False, True])
def test_refine_starts_as_the_absolute_head(monkeypatch, angular):
    monkeypatch.setenv('UNIFIED_ANGULAR_DIMS', '1' if angular else '0')
    plain, v4 = lifts(rot_prior='refine')
    R = torch.tensor(Rotation.from_euler('xyz', [20, -35, 70], degrees=True).as_matrix(), dtype=torch.float32)
    state = prior_state(v4.ctx3d, R, torch.tensor([0.4, 0.9, 1.3]))
    with torch.no_grad():
        ref = call(plain, encoding(plain))[0]
        got = call(v4, encoding(v4), Context3DStep(state, 1))[0]
    torch.testing.assert_close(got[:, :6], ref[:, :6], atol=1e-5, rtol=1e-5)   # the prior changes nothing at init
    torch.testing.assert_close(rotation_6d_to_matrix(got[:, 6:12]), rotation_6d_to_matrix(ref[:, 6:12]),
                               atol=1e-5, rtol=0)                  # (the 6D comes back Gram-Schmidt normalised)


@pytest.mark.parametrize('angular', [False, True])
def test_refine_applies_the_correction_to_the_absolute_pose(monkeypatch, angular):
    monkeypatch.setenv('UNIFIED_ANGULAR_DIMS', '1' if angular else '0')
    _, v4 = lifts(rot_prior='refine')
    ctx = v4.ctx3d
    R_abs = torch.tensor(Rotation.from_euler('xyz', [10, 50, -20], degrees=True).as_matrix(), dtype=torch.float32)
    dR = torch.tensor(Rotation.from_euler('y', 15, degrees=True).as_matrix(), dtype=torch.float32)
    with torch.no_grad():
        ctx.drot[-1].bias.copy_(matrix_to_rotation_6d(dR) - ctx.identity6d)
        ctx.dsize[-1].bias.fill_(math.log(1.5))
    prior = dict(R=torch.eye(3)[None], dims=torch.ones(1, 3), gap=torch.ones(1), quality=torch.ones(1),
                 has=torch.tensor([True]))
    reg = torch.zeros(1, 12)
    reg[:, 2] = 1.0
    reg[:, 3:6] = torch.tensor([0.3, -0.2, 0.5])
    reg[:, 6:12] = matrix_to_rotation_6d(R_abs)[None]
    out = ctx.residual(reg, torch.zeros(1, TOK), prior, K[None], v4.box_coder)
    torch.testing.assert_close(rotation_6d_to_matrix(out[:, 6:12])[0], dR @ R_abs, atol=1e-5, rtol=0)
    torch.testing.assert_close(out[0, 3:6], reg[0, 3:6] + math.log(1.5) * v4.box_coder.dim_scale)
    torch.testing.assert_close(out[0, :3], reg[0, :3])
    none = dict(prior, has=torch.tensor([False]))
    torch.testing.assert_close(ctx.residual(reg, torch.zeros(1, TOK), none, K[None], v4.box_coder), reg)


def test_refine_sees_the_prior_and_its_gradient_reaches_every_new_module():
    _, v4 = lifts(rot_prior='refine')
    ctx = v4.ctx3d
    with torch.no_grad():                                          # make the input layers matter downstream
        ctx.drot[-1].weight.normal_(0, 0.1)
        ctx.dsize[-1].weight.normal_(0, 0.1)
    enc = encoding(v4)
    with torch.no_grad():
        a = call(v4, enc, Context3DStep(prior_state(ctx, torch.eye(3), torch.ones(3)), 1))[0]
        R2 = torch.tensor(Rotation.from_euler('z', 60, degrees=True).as_matrix(), dtype=torch.float32)
        b = call(v4, enc, Context3DStep(prior_state(ctx, R2, torch.full((3,), 2.)), 1))[0]
    assert not torch.allclose(a[:, 3:12], b[:, 3:12])                # a different prior moves the output
    _, v4 = lifts(rot_prior='refine')
    v4.train()
    R = torch.tensor(Rotation.from_euler('xyz', [5, 60, 0], degrees=True).as_matrix(), dtype=torch.float32)
    reg, _ = call(v4, encoding(v4), Context3DStep(prior_state(v4.ctx3d, R, torch.tensor([.5, 1., 2.])), 1))
    (reg ** 2).sum().backward()
    for module in (v4.ctx3d.drot[-1], v4.ctx3d.dsize[-1], v4.ctx3d.prior2emb[-1]):
        assert module.weight.grad.abs().sum() > 0


def test_eval_off_skips_prior_and_memory_only_in_eval(monkeypatch):
    monkeypatch.setenv('UNIFIED_CTX3D_EVAL_OFF', 'prior,memory')
    ctx = Context3D(dim=DIM, token_dim=TOK, geo='pointnet2', prior='refine', geo_memory=True).eval()
    state = prior_state(ctx, torch.eye(3), torch.ones(3), t=0)
    assert ctx.prior(state, 1, 1, 'cpu') is None and ctx.memory_keys(state, 1, 1) is None
    ctx.train()
    assert ctx.prior(state, 1, 1, 'cpu') is not None
    monkeypatch.setenv('UNIFIED_CTX3D_EVAL_OFF', 'prior')
    ctx = Context3D(dim=DIM, token_dim=TOK, prior='refine').eval()
    assert ctx.prior(state, 1, 1, 'cpu') is None
    monkeypatch.setenv('UNIFIED_CTX3D_EVAL_OFF', 'geo')      # a valid part since the v5 commit
    Context3D(dim=DIM, token_dim=TOK, prior='refine')
    monkeypatch.setenv('UNIFIED_CTX3D_EVAL_OFF', 'unknown')
    with pytest.raises(ValueError):
        Context3D(dim=DIM, token_dim=TOK, prior='refine')


def test_memory_without_prior_stores_the_prediction_in_training():
    ctx = Context3D(dim=DIM, token_dim=TOK, geo='pointnet2', geo_memory=True, prior_noise=(0.0, 0.0, 1.0)).train()
    state = ctx.new_state()
    box = torch.cat([torch.tensor([0., 0., 3.]), torch.tensor([0.5, 1.0, 2.0]), quat(torch.eye(3))])[None]
    ctx.write(state, 0, boxes=box, quality=torch.ones(1), present=torch.tensor([True]))
    torch.testing.assert_close(state.entries[-1]['R'][0], torch.eye(3))      # no flip without the prior


def test_training_prior_size_noise():
    gt = torch.cat([torch.tensor([0., 0., 3.]), torch.tensor([0.5, 1.0, 2.0]), quat(torch.eye(3))])[None]
    ctx = Context3D(dim=DIM, token_dim=TOK, prior='refine', prior_noise=(1.0, 0.0, 0.0)).train()
    assert ctx.prior_noise == (1.0, 0.0, 0.0, 0.0)                   # three values: no size noise (old runs)
    _, dims = ctx._training_prior(torch.eye(3)[None], torch.ones(1, 3), (gt, torch.tensor([True])))
    torch.testing.assert_close(dims[0], torch.tensor([0.5, 1.0, 2.0]))
    ctx = Context3D(dim=DIM, token_dim=TOK, prior='refine', prior_noise=(1.0, 0.0, 0.0, 0.2)).train()
    torch.manual_seed(0)
    logs = torch.stack([ctx._training_prior(torch.eye(3)[None], torch.ones(1, 3), (gt, torch.tensor([True])))[1][0]
                        for _ in range(400)]).log() - torch.tensor([0.5, 1.0, 2.0]).log()
    assert abs(float(logs.mean())) < 0.05 and 0.15 < float(logs.std()) < 0.25
    with pytest.raises(ValueError):
        Context3D(dim=DIM, token_dim=TOK, prior='refine', prior_noise=(1.0, 0.0, 0.0, -1.0))


def test_training_prior_uses_the_nearest_gt_representative_and_flips():
    ctx = Context3D(dim=DIM, token_dim=TOK, prior='residual', prior_noise=(1.0, 0.0, 0.0)).train()
    R_gt = torch.tensor(Rotation.from_euler('xyz', [0, 30, 0], degrees=True).as_matrix(), dtype=torch.float32)
    gt = torch.cat([torch.tensor([0., 0., 3.]), torch.tensor([0.5, 1.0, 2.0]), quat(R_gt)])[None]
    # the prediction is the 180-degree equivalent of the GT box: the GT prior follows that representative
    R_pred = R_gt @ torch.tensor(Rotation.from_euler('y', 180, degrees=True).as_matrix(), dtype=torch.float32)
    R, dims = ctx._training_prior(R_pred[None], torch.ones(1, 3), (gt, torch.tensor([True])))
    torch.testing.assert_close(R[0], R_pred, atol=1e-5, rtol=0)
    torch.testing.assert_close(dims[0], torch.tensor([0.5, 1.0, 2.0]))
    R, _ = ctx._training_prior(R_pred[None], torch.ones(1, 3), (gt, torch.tensor([False])))
    torch.testing.assert_close(R[0], R_pred)                      # no GT: the prediction
    ctx.prior_noise = (0.0, 0.0, 1.0)
    for _ in range(5):
        R, _ = ctx._training_prior(R_pred[None], torch.ones(1, 3), None)
        angle = math.degrees(Rotation.from_matrix((R_pred.T @ R[0]).double().numpy()).magnitude())
        assert min(abs(angle - a) for a in (90, 180)) < 1e-3
    ctx.prior_noise = (1.0, 10.0, 0.0)
    R, _ = ctx._training_prior(R_gt[None], torch.ones(1, 3), (gt, torch.tensor([True])))
    angle = math.degrees(Rotation.from_matrix((R_gt.T @ R[0]).double().numpy()).magnitude())
    assert 0 < angle < 60


# ---------------------------------------------------------------------------------------------- geometry memory
def test_geometry_memory_write_read_and_zero_init():
    plain, v4 = lifts(geo_points='pointnet2', rot_prior='residual', geo_memory=True)
    ctx = v4.ctx3d
    state = ctx.new_state()
    R = torch.tensor(Rotation.from_euler('xyz', [0, 25, 0], degrees=True).as_matrix(), dtype=torch.float32)
    box = torch.cat([torch.tensor([0., 0., FG]), torch.tensor([.8, .8, .8]), quat(R)])[None]
    with torch.no_grad():
        step = Context3DStep(state, 0)
        call(v4, encoding(v4), step)
        ctx.write(state, 0, boxes=box, quality=torch.ones(1), present=torch.tensor([True]), step=step)
    e = state.entries[0]
    assert e['geo_feats'].shape == (1, 32, 512) and e['geo_box'].shape == (1, 32, 3)
    assert float(e['geo_box'].abs().max()) <= 2.0
    keys = ctx.memory_keys(state, 1, 1)
    assert keys[0].shape == (1, 32, DIM) and bool(keys[1].all())
    assert ctx.memory_keys(state, 0, 1) is None and ctx.memory_keys(state, 20, 1) is None
    # zero-init registration + read: with memory but no prior the output is the plain readout's
    state.entries[0]['present'] = torch.tensor([False])          # prior absent, memory tokens masked
    state.entries[0]['geo_valid'] = torch.ones(1, 32, dtype=torch.bool)
    with torch.no_grad():
        ref = call(plain, encoding(plain))[0]
        got = call(v4, encoding(v4), Context3DStep(state, 1))[0]
    torch.testing.assert_close(got, ref)
    # gradients reach the registration blocks once the read is non-zero
    state.entries[0]['present'] = torch.tensor([True])
    torch.nn.init.normal_(ctx.read_out.weight, std=0.1)
    for block in ctx.reg_blocks:
        torch.nn.init.normal_(block.to_out.weight, std=0.1)
    v4.train()
    reg, _ = call(v4, encoding(v4), Context3DStep(state, 1))
    reg.sum().backward()
    assert ctx.reg_blocks[0].to_q.weight.grad.abs().sum() > 0 and ctx.pos_mem.weight.grad.abs().sum() > 0


def test_geometry_memory_needs_geometry():
    with pytest.raises(ValueError):
        Context3D(dim=DIM, token_dim=TOK, geo_memory=True)
    with pytest.raises(ValueError):
        UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, rot_prior='residual',
                      scale_head=True)


# ---------------------------------------------------------------------------------------------- tracker stream
def test_tracker_stream_writes_reads_and_trains(monkeypatch):
    """Native tracker + v4 lift over a 3-frame clip: frame 0 is the plain readout, later frames start from the
    stored prior (the previous frame's rotation and size), the last frame is not written, gradients reach ctx3d."""
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=256, dim=64, in_depth=1, cross_depth=1, rot_prior='residual')
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift)
    branch.native_frozen = False
    K3 = torch.tensor([[[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]])
    boxes = torch.tensor([[.1, .2, .55, .7], [.4, .3, .9, .8]])
    trunk, depth = torch.randn(3, 8, 4, 4), torch.rand(3, 1, 4, 4) + 1
    images = [torch.linspace(-1, 1, 3*56*56).reshape(1, 3, 56, 56) * (1 + .1 * t) for t in range(3)]

    def run(gt=None):
        state = branch.new_state(2, 'cpu', num_frames=3)
        enc = lift.encode(trunk, depth, K3.expand(3, 3, 3), (56, 56))
        frames = []
        for t in range(3):
            branch.lift_context = (enc, t)
            frames.append(branch.step(images[t], state, intrinsics=K3, initial_boxes=boxes if t == 0 else None,
                                      memory_gt=gt))
        branch.lift_context = None
        return frames, state

    branch.eval()
    with torch.no_grad():
        frames, state = run()
    assert len(state.ctx3d) == 2 and [e['t'] for e in state.ctx3d.entries] == [0, 1]
    for t in (1, 2):
        prev, cur = frames[t - 1]['regression3d'], frames[t]['regression3d']
        present = state.ctx3d.entries[t - 1]['present']
        R_prev = rotation_6d_to_matrix(prev[:, 6:12])
        R_cur = rotation_6d_to_matrix(cur[:, 6:12])
        torch.testing.assert_close(R_cur[present], R_prev[present], atol=1e-4, rtol=0)
    branch.train()
    gt = (torch.cat([torch.tensor([[0., 0., 3., .5, 1., 1.5]]).expand(2, 6), quat(torch.eye(3).numpy()).expand(2, 4)], 1),
          torch.ones(2, dtype=torch.bool))
    frames, _ = run(gt=gt)
    sum(f['regression3d'].sum() for f in frames).backward()
    assert lift.ctx3d.drot[-1].weight.grad.abs().sum() > 0 and lift.ctx3d.prior2emb[-1].weight.grad.abs().sum() > 0


def test_single_frame_streams_are_not_written(monkeypatch):
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=256, dim=64, in_depth=1, cross_depth=1, rot_prior='residual')
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift).eval()
    K3 = torch.tensor([[[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]])
    state = branch.new_state(1, 'cpu', num_frames=1)
    branch.lift_context = (lift.encode(torch.randn(1, 8, 4, 4), torch.rand(1, 1, 4, 4) + 1, K3, (56, 56)), 0)
    with torch.no_grad():
        branch.step(torch.zeros(1, 3, 56, 56), state, intrinsics=K3, initial_boxes=torch.tensor([[.1, .2, .5, .6]]))
    assert len(state.ctx3d) == 0


# ---------------------------------------------------------------------------------------------- LingBot + checkpoints
def test_lingbot_readout_passes_depth_map_masks_and_context():
    from wilddet3d.unified.lingbot_lift import LingbotLift
    from test_unified_lingbot import FakeBackend, HW as LHW
    from test_unified_mask_cond import readout
    from test_unified_mask_anchor import scene as lscene
    torch.manual_seed(0)
    plain = LingbotLift(backend=FakeBackend(), readout='boxer', head_opts=dict(depth_anchor=True)).eval()
    torch.manual_seed(0)
    lift = LingbotLift(backend=FakeBackend(), readout='boxer',
                       head_opts=dict(depth_anchor=True, geo_points='pointnet2', rot_prior='residual')).eval()
    missing, unexpected = lift.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('readout3d.ctx3d.') for k in missing)
    assert lift.wants_masks('tracker') and not lift.wants_masks('detector')
    depth, mask = lscene()
    boxes, index, tokens = torch.tensor([[10., 10., 52., 52.]]), torch.tensor([0]), torch.randn(1, 256)
    with torch.no_grad():
        enc = readout(lift, depth)
        assert enc.readout.depth_map is not None and enc.readout.intrinsics is not None
        step = Context3DStep(lift.readout3d.ctx3d.new_state(), 0)
        got = lift.lift(enc, index, boxes, tokens, LHW, 'tracker', masks=mask, context=step)[0]
        ref = plain.lift(readout(plain, depth), index, boxes, tokens, LHW, 'tracker', masks=mask)[0]
    torch.testing.assert_close(got, ref)
    assert step.geo is not None and bool(step.geo['has'][0])


def test_a_v3_checkpoint_loads_into_a_v4_model(tmp_path):
    from wilddet3d.unified.build import load_unified_weights
    torch.manual_seed(0)
    v3 = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, memory3d='points')
    v4 = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, geo_points='pointnet2',
                       rot_prior='residual', geo_memory=True)
    old, new = torch.nn.Module(), torch.nn.Module()
    old.lift, new.lift = v3, v4
    path = tmp_path / 'v3.ckpt'
    torch.save({'state_dict': {'model.' + k: v for k, v in old.state_dict().items()}}, path)
    load_unified_weights(new, path)
    torch.testing.assert_close(new.lift.boxer.input2emb.weight, v3.boxer.input2emb.weight)
