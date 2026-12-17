"""3D memory of the tracker's 3D readout (wilddet3d/unified/memory3d.py), on CPU without checkpoints."""
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from wilddet3d.unified.lift3d import UnifiedLift3D
from wilddet3d.unified.memory3d import (Memory3D, Memory3DTeacherSchedule, box_features, box_frame_coords,
                                        object_points)
from wilddet3d.wt3d.boxes import corners

DIM, TOK, SIDE, PATCH = 64, 16, 6, 14
HW = (SIDE * PATCH, SIDE * PATCH)
K = torch.tensor([[50., 0, 40], [0, 50., 42], [0, 0, 1]])


def box(center, wlh, R):
    q = Rotation.from_matrix(R).as_quat()                  # xyzw
    return torch.tensor([*center, *wlh, q[3], q[0], q[1], q[2]], dtype=torch.float32)


def lifts(mode, seed=0):
    """(plain lift, lift with memory) sharing every plain-lift weight."""
    torch.manual_seed(seed)
    plain = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2).eval()
    torch.manual_seed(seed + 1)
    mem = UnifiedLift3D(feat_dim=8, token_dim=TOK, dim=DIM, in_depth=1, cross_depth=2, memory3d=mode).eval()
    missing, unexpected = mem.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('mem3d.') for k in missing)
    return plain, mem


def encoding(lift, seed=1):
    torch.manual_seed(seed)
    trunk = torch.randn(1, 8, SIDE, SIDE)
    depth = torch.rand(1, 1, SIDE, SIDE) * 4 + 1
    return lift.encode(trunk, depth, K[None], HW)


def frame_inputs(O=2, seed=2):
    g = torch.Generator().manual_seed(seed)
    anchors = torch.tensor([[.1, .1, .5, .6], [.4, .3, .9, .9]])[:O]
    masks = torch.full((O, 1, *HW), -1.)
    for o, a in enumerate(anchors):
        x0, y0, x1, y1 = (a * HW[0]).long().tolist()
        masks[o, 0, y0:y1, x0:x1] = 1.
    boxes = torch.stack([box([0.3 * o, 0.1, 3. + o], [1., 2., .5], Rotation.random(random_state=o).as_matrix())
                         for o in range(O)])
    return dict(h=torch.randn(O, TOK, generator=g), boxes=boxes, anchors=anchors,
                quality=torch.full((O,), .7), mask_logits=masks)


def write(mem, state, t, enc, present=(True, True), depth=None, **over):
    kw = frame_inputs(len(present))
    kw.update(over)
    mem.write(state, t, present=torch.tensor(present), tokens=enc.tokens[0],
              depth=enc.depth[0, 0] if depth is None else depth, K=K, patch=float(PATCH), **kw)


def read(lift, enc, mem_state, t, memory=True):
    anchors = frame_inputs()['anchors']
    tokens = torch.randn(2, TOK, generator=torch.Generator().manual_seed(9))
    hook = (lambda q: lift.mem3d.read(q, mem_state, t, anchors)) if memory else None
    return lift.lift(enc, torch.zeros(2, dtype=torch.long), anchors * HW[0], tokens, HW, 'tracker',
                     memory=hook, return_features=True)


def nonzero_out(lift):
    torch.manual_seed(5)
    torch.nn.init.normal_(lift.mem3d.out.weight, std=0.5)


# ---------------------------------------------------------------------------- geometry


def test_box_frame_coords_put_every_corner_on_the_unit_box():
    rng = np.random.default_rng(0)
    for i in range(5):
        R = Rotation.random(random_state=i).as_matrix()
        c, wlh = rng.normal(size=3) + [0, 0, 5], rng.uniform(.2, 3, size=3)
        b = box(c, wlh, R)
        pts = corners(c, wlh[[0, 2, 1]], R)                 # wt3d corners take [W, H, L]
        local = box_frame_coords(torch.tensor(pts, dtype=torch.float32)[None], b[None])[0]
        assert torch.allclose(local.abs(), torch.full_like(local, .5), atol=1e-4)
    assert torch.allclose(box_frame_coords(b[None, None, :3], b[None])[0], torch.zeros(1, 3), atol=1e-5)


def test_object_points_back_project_patch_depth_inside_the_mask():
    depth = torch.full((SIDE, SIDE), 2.)
    depth[0, 0] = -1                                          # missing patch inside the mask
    frac = torch.zeros(1, SIDE, SIDE)
    frac[0, :3, :3] = 1.
    frac[0, 3, :3] = .3                                       # mostly outside: eroded away (>= 3 core patches)
    b = box([0, 0, 2], [1, 1, 1], np.eye(3))[None]
    feats, valid, octant, glob, has = object_points(frac, depth, K, PATCH, b, budget=16)
    assert has.all() and valid.sum() == 8                     # 9 core patches minus the missing one
    ys, xs = torch.nonzero(frac[0] >= .5, as_tuple=True)
    keep = depth[ys, xs] > 0
    u, v = (xs[keep] + .5) * PATCH, (ys[keep] + .5) * PATCH
    expected = torch.stack([(u - 40) / 50 * 2, (v - 42) / 50 * 2, torch.full_like(u, 2.)], -1)
    centroid = expected.mean(0)
    rel = expected - centroid
    scale = rel.pow(2).sum(-1).mean().sqrt()
    got = feats[0][valid[0], :3] * scale
    assert torch.allclose(got.sort(0).values, rel.sort(0).values, atol=1e-4)
    assert torch.allclose(glob[0, 1], centroid[2].log(), atol=1e-5)
    assert feats.shape == (1, 16, 7) and torch.equal(feats[~valid], torch.zeros_like(feats[~valid]))
    # no depth anywhere: no points
    _, valid0, _, glob0, has0 = object_points(frac, torch.full((SIDE, SIDE), -1.), K, PATCH, b, budget=16)
    assert not has0.any() and not valid0.any() and torch.equal(glob0, torch.zeros_like(glob0))


def test_box_features_are_finite_and_rotation_sensitive():
    b = frame_inputs()['boxes']
    f = box_features(b, torch.rand(2, 4), torch.rand(2))
    assert torch.isfinite(f).all() and f.shape == (2, 3 * 17 + 3 + 6 + 4 + 1)
    turned = b.clone()
    turned[:, 6:] = torch.tensor([0., 0, 1, 0])
    assert not torch.allclose(box_features(turned, torch.rand(2, 4), torch.rand(2))[:, 57:63], f[:, 57:63])


# ---------------------------------------------------------------------------- read / write


def geo_inputs(O=2, P=40, width=512, seed=3, has=(True, True)):
    """A v4 geometry-branch output (Context3DStep.geo): PointNet++ tokens and their camera-frame positions."""
    g = torch.Generator().manual_seed(seed)
    boxes = frame_inputs(O)['boxes']
    xyz = boxes[:, None, :3] + 0.3 * torch.randn(O, P, 3, generator=g)
    return dict(feats=torch.randn(O, P, width, generator=g), xyz=xyz, has=torch.tensor(has[:O]))



@pytest.mark.parametrize('mode', ['summary', 'points', 'scene', 'geo'])
@torch.no_grad()
def test_zero_initialised_memory_reproduces_the_plain_lift_exactly(mode):
    plain, lift = lifts(mode)
    enc = encoding(plain)
    state = lift.mem3d.new_state()
    for t in range(3):
        write(lift.mem3d, state, t, enc, **({'geo': geo_inputs(seed=t)} if mode == 'geo' else {}))
    reg0, q0, h0 = read(plain, enc, None, 3, memory=False)
    reg1, q1, h1 = read(lift, enc, state, 3)
    assert torch.equal(reg0, reg1) and torch.equal(q0, q1) and torch.equal(h0, h1)


@torch.no_grad()
def test_objects_only_read_their_own_last_frames_and_absent_frames_are_not_stored():
    _, lift = lifts('points')
    nonzero_out(lift)
    lift.mem3d.max_frames = 2
    enc = encoding(lift)
    state = lift.mem3d.new_state()
    write(lift.mem3d, state, 0, enc)
    write(lift.mem3d, state, 1, enc, present=(True, False))
    write(lift.mem3d, state, 2, enc)
    write(lift.mem3d, state, 3, enc)
    base = read(lift, enc, state, 4)[0]

    def perturbed(entry, obj):
        saved = state.entries[entry]['tokens'].clone()
        state.entries[entry]['tokens'][obj] += torch.randn_like(saved[obj])   # (a constant shift is LayerNorm-invariant)
        out = read(lift, enc, state, 4)[0]
        state.entries[entry]['tokens'].copy_(saved)
        return out

    out = perturbed(3, 1)                                  # object 1's newest frame: only object 1 changes
    assert torch.equal(out[0], base[0]) and not torch.allclose(out[1], base[1])
    out = perturbed(1, 1)                                  # object 1 absent at t=1: never read
    assert torch.equal(out, base)
    out = perturbed(1, 0)                                  # object 0: t=1 is older than its last 2 frames
    assert torch.equal(out, base)
    out = perturbed(0, 1)                                  # object 1: last 2 written frames are t=2,3
    assert torch.equal(out, base)
    assert not torch.equal(perturbed(2, 0)[0], base[0])


@torch.no_grad()
def test_scene_tokens_are_shared_and_missing_depth_only_drops_geometry():
    _, lift = lifts('scene')
    nonzero_out(lift)
    enc = encoding(lift)
    state = lift.mem3d.new_state()
    write(lift.mem3d, state, 0, enc, present=(False, False))
    assert not state.entries[0]['valid'].any()             # nothing stored per object ...
    base = read(lift, enc, state, 1)[0]
    state.entries[0]['scene'] += torch.randn_like(state.entries[0]['scene'])   # ... but the scene tokens reach every object
    out = read(lift, enc, state, 1)[0]
    assert not torch.allclose(out[0], base[0]) and not torch.allclose(out[1], base[1])
    write(lift.mem3d, state, 1, enc, depth=torch.full((SIDE, SIDE), -1.))
    valid = state.entries[1]['valid']
    assert valid[:, :2].all() and not valid[:, 2:].any()   # summary tokens kept, geometry tokens masked
    assert torch.isfinite(read(lift, enc, state, 2)[0]).all()


def test_gradient_reaches_the_previous_frame_features():
    _, lift = lifts('points')
    nonzero_out(lift)
    lift.train()
    enc = encoding(lift)
    state = lift.mem3d.new_state()
    h = torch.randn(2, TOK, requires_grad=True)
    write(lift.mem3d, state, 0, enc, h=h)
    reg, _, _ = read(lift, enc, state, 1)
    reg.sum().backward()
    assert h.grad is not None and h.grad.abs().sum() > 0
    assert lift.mem3d.points.mlp[0].weight.grad.abs().sum() > 0


@torch.no_grad()
def test_teacher_forcing_stores_gt_boxes_only_in_training_where_valid():
    _, lift = lifts('summary')
    enc = encoding(lift)
    kw = frame_inputs()
    gt = kw['boxes'].clone()
    gt[:, 2] += 5.
    expected_gt = lift.mem3d.box_mlp(box_features(gt, kw['anchors'], kw['quality'])) + lift.mem3d.kind.weight[1]
    expected_pred = lift.mem3d.box_mlp(box_features(kw['boxes'], kw['anchors'], kw['quality'])) + lift.mem3d.kind.weight[1]
    valid = torch.tensor([True, False])
    for training, p, want in [(True, 1., [expected_gt[0], expected_pred[1]]), (True, 0., list(expected_pred)),
                              (False, 1., list(expected_pred))]:
        lift.mem3d.train(training)
        lift.mem3d.teacher_prob = p
        state = lift.mem3d.new_state()
        write(lift.mem3d, state, 0, enc, gt=(gt, valid))
        stored = state.entries[0]['tokens'][:, 0]
        assert torch.allclose(stored, torch.stack(want), atol=1e-6)


def test_teacher_schedule_decays_to_zero():
    _, lift = lifts('summary')
    holder = torch.nn.Module()
    holder.lift = lift
    schedule = Memory3DTeacherSchedule(.5, .3)

    class Trainer:
        estimated_stepping_batches = 100
    trainer = Trainer()
    for step, p in [(0, .5), (15, .25), (30, 0.), (90, 0.)]:
        trainer.global_step = step
        schedule.on_train_batch_start(trainer, holder, None, 0)
        assert lift.mem3d.teacher_prob == pytest.approx(p)


# ---------------------------------------------------------------------------- wiring


def test_tracker_stream_memory_starts_exact_and_trains(monkeypatch):
    """Native tracker + lift over a 3-frame clip: zero-init memory = no memory; then gradients reach it."""
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    torch.manual_seed(0)
    lift = UnifiedLift3D(feat_dim=8, token_dim=256, dim=64, in_depth=1, cross_depth=1, memory3d='scene')
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift)
    branch.native_frozen = False
    branch.tracker.requires_grad_(True)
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
        with_mem, state = run()
        memory = lift.mem3d
        lift.mem3d = None
        try:
            without, _ = run()
        finally:
            lift.mem3d = memory
    assert len(state.mem3d) == 3 and state.mem3d.entries[1]['scene'].shape == (16, 64)
    for a, b in zip(with_mem, without):
        assert torch.equal(a['regression3d'], b['regression3d']) and torch.equal(a['mask_logits'], b['mask_logits'])
    nonzero_out(lift)
    branch.train()
    frames, _ = run(gt=(torch.zeros(2, 10), torch.zeros(2, dtype=torch.bool)))
    sum(f['regression3d'].sum() for f in frames).backward()
    assert lift.mem3d.out.weight.grad.abs().sum() > 0 and lift.mem3d.points.mlp[0].weight.grad.abs().sum() > 0
    assert lift.mem3d.scene_pos.grad.abs().sum() > 0


def test_connector_hands_memory_targets_only_when_enabled():
    from wilddet3d.training.connectors import TaskDataConnector
    targets = dict(boxes3d_cam=torch.randn(2, 3, 10), valid3d_components=torch.ones(2, 3, 4, dtype=torch.bool),
                   rotation_valid=torch.tensor([[True, False, True], [True, True, True]]))
    targets['valid3d_components'][1, 2, 0] = False
    batch = dict(task='video_3d', clips=[dict(inputs=dict(images=1), targets=targets),
                                        dict(inputs=dict(images=2), targets=dict())])
    plain = TaskDataConnector()(batch)['inputs']
    assert plain == [dict(images=1), dict(images=2)]
    inputs = TaskDataConnector(memory_targets=True)(batch)['inputs']
    assert inputs[1] == dict(images=2) and inputs[0]['images'] == 1
    assert torch.equal(inputs[0]['memory_targets']['valid'], torch.tensor([[True, False, True], [True, True, False]]))
    assert inputs[0]['memory_targets']['boxes3d_cam'] is targets['boxes3d_cam']


def test_init_checkpoint_allows_a_new_memory(tmp_path):
    from wilddet3d.unified.build import load_unified_weights
    plain, lift = lifts('points')
    old, new = torch.nn.Module(), torch.nn.Module()
    old.lift, new.lift = plain, lift
    path = tmp_path / 'old.ckpt'
    torch.save({'state_dict': {'model.' + k: v for k, v in old.state_dict().items()}}, path)
    load_unified_weights(new, path)
    assert torch.equal(new.lift.boxer.input2emb.weight, plain.boxer.input2emb.weight)


@torch.no_grad()
def test_geo_mode_stores_geometry_branch_tokens_in_the_stored_box_frame():
    _, lift = lifts('geo')
    mem = lift.mem3d
    enc = encoding(lift)
    state = mem.new_state()
    geo = geo_inputs(has=(True, False))
    write(mem, state, 0, enc, geo=geo)
    e = state.entries[0]
    assert e['tokens'].shape[1] == 2 + mem.geo_tokens            # box + appearance + PointNet++ tokens
    assert e['valid'][0].all() and e['valid'][1, :2].all() and not e['valid'][1, 2:].any()
    # the point tokens see their positions in the stored box: moving box and points together changes nothing
    shift = torch.tensor([0.7, -0.2, 1.5])
    moved = dict(geo, xyz=geo['xyz'] + shift)
    boxes = frame_inputs()['boxes'].clone()
    boxes[:, :3] += shift
    write(mem, state, 1, enc, geo=moved, boxes=boxes)
    assert torch.allclose(state.entries[1]['tokens'][:, 2:], e['tokens'][:, 2:], atol=1e-4)
    assert not torch.allclose(state.entries[1]['tokens'][:, 0], e['tokens'][:, 0])   # the box token does move
    # without a geometry output (no depth) only the summary tokens are stored
    write(mem, state, 2, enc)
    assert state.entries[2]['tokens'].shape[1] == 2


def test_geo_mode_gradient_reaches_the_geometry_branch_tokens():
    _, lift = lifts('geo')
    nonzero_out(lift)
    lift.train()
    enc = encoding(lift)
    state = lift.mem3d.new_state()
    geo = geo_inputs()
    geo['feats'].requires_grad_(True)
    write(lift.mem3d, state, 0, enc, geo=geo)
    reg, _, _ = read(lift, enc, state, 1)
    reg.sum().backward()
    assert geo['feats'].grad is not None and geo['feats'].grad.abs().sum() > 0


def test_memory_time_steps_or_seconds(monkeypatch):
    """UNIFIED_MEM3D_TIME: the 3D memory's time is the step index (default) or timestamp x 2 (a 2 fps step count)."""
    from types import SimpleNamespace
    from wilddet3d.unified.tracker_branch import memory_time
    state = SimpleNamespace(frame_idx=5, time_s=1.5)
    monkeypatch.delenv('UNIFIED_MEM3D_TIME', raising=False)
    assert memory_time(state) == 5
    monkeypatch.setenv('UNIFIED_MEM3D_TIME', 'seconds')
    assert memory_time(state) == 3.0
    assert memory_time(SimpleNamespace(frame_idx=5)) == 5          # no timestamp: the step index


@torch.no_grad()
def test_seconds_time_equals_steps_at_2fps_and_differs_at_other_rates():
    """A 2 fps stream gives the same memory read with step times (0,1,2 -> 3) and second-based times (0,.5,1 s
    -> 1.5 s, x2); at 6 fps the same steps span a third of the time and the read changes."""
    _, lift = lifts('points')
    nonzero_out(lift)
    enc = encoding(lift)
    out = {}
    for name, times, now in (('steps', (0, 1, 2), 3), ('seconds_2fps', (0., 1., 2.), 3.), ('seconds_6fps', (0., 1/3, 2/3), 1.)):
        state = lift.mem3d.new_state()
        for t in times:
            write(lift.mem3d, state, t, enc)
        out[name] = read(lift, enc, state, now)[0]
    assert torch.equal(out['steps'], out['seconds_2fps'])
    assert not torch.allclose(out['steps'], out['seconds_6fps'])
