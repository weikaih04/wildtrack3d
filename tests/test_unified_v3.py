"""v3 configuration (2026-10-22) end to end on the native tracker stream (CPU, stand-ins): LingBot + Boxer readout with
the minimal-clean depth conditioning, mask anchor, mask condition and the 'points' 3D memory read by the Boxer query."""
import torch

from wilddet3d.unified.lingbot_lift import LingbotLift

from test_unified_lingbot import FakeBackend
from test_unified_memory3d import nonzero_out

V3 = dict(readout='boxer', memory3d='points', readout_token_depth=False, readout_depth_tokens=True,
          readout_depth_query=True, readout_latents=True, mask_anchor='all', detector_fusion=False, latent_align=False,
          head_opts=dict(depth_anchor=True, mask_cond='both'))


def test_v3_lift_layout():
    lift = LingbotLift(backend=FakeBackend(), **V3)
    assert lift.mem3d is not None and lift.mem3d.dim == lift.readout3d.boxer.dim == 768
    assert lift.fusion is None and lift.readout3d.boxer.in_dim == 1024 + 6
    assert lift.wants_masks('tracker') and lift.wants_masks('detector')


def test_v3_tracker_stream_memory_starts_exact_and_trains(monkeypatch):
    from test_native_mask_v2_integration import native_model
    from wilddet3d.unified.tracker_branch import UnifiedTrackerBranch
    torch.manual_seed(0)
    lift = LingbotLift(backend=FakeBackend(), **V3)
    branch = UnifiedTrackerBranch(native_model(monkeypatch), lift)
    branch.native_frozen = False
    branch.tracker.requires_grad_(True)
    HW = (56, 56)
    K3 = torch.tensor([[[48., 0, 28.], [0, 51., 28.], [0, 0, 1.]]])
    boxes = torch.tensor([[.1, .2, .55, .7], [.4, .3, .9, .8]])
    trunk = torch.randn(3, 1024, 4, 4)
    images = [torch.linspace(-1, 1, 3 * 56 * 56).reshape(1, 3, 56, 56) * (1 + .1 * t) for t in range(3)]

    def run(gt=None):
        state = branch.new_state(2, 'cpu', num_frames=3)
        enc = lift.encode(torch.cat(images), None, K3.expand(3, 3, 3), HW)
        enc = lift.readout_encode(enc, trunk, K3.expand(3, 3, 3), HW)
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
    assert len(state.mem3d) == 3
    assert state.mem3d.entries[0]['tokens'].shape[-1] == 768          # written from the Boxer encoding
    for a, b in zip(with_mem, without):
        assert torch.equal(a['regression3d'], b['regression3d']) and torch.equal(a['mask_logits'], b['mask_logits'])
    nonzero_out(lift)
    branch.train()
    frames, _ = run(gt=(torch.zeros(2, 10), torch.zeros(2, dtype=torch.bool)))
    sum(f['regression3d'].sum() for f in frames).backward()
    assert lift.mem3d.out.weight.grad.abs().sum() > 0 and lift.mem3d.points.mlp[0].weight.grad.abs().sum() > 0
    r = lift.readout3d
    assert r.mask_bias_scale.grad is not None and r.mask2emb[-1].weight.grad is not None
