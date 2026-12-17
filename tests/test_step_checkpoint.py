"""Per-frame activation checkpointing of the clip loop (UNIFIED_STEP_CKPT, wilddet3d/unified/s2.py): a stateful toy
stream gives the same outputs, final state and gradients with and without it."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from wilddet3d.unified import s2


class ToyStream(s2.UnifiedStream):
    """Recurrent step that reads and rewrites its state like the tracker: a memory list, a dict of past outputs,
    a frame counter and random draws."""

    def __init__(self):
        self.model = nn.Linear(4, 4)
        self.model.train()

    def _step(self, image, state, **kwargs):
        memory = sum(state.memory[-2:]) if state.memory else torch.zeros(4)
        out = torch.tanh(self.model(image[0] + memory)) * (1 + 0.1 * torch.rand(4))
        state.memory.append(out)
        state.outputs[state.frame_idx] = {'out': out}
        for f in [f for f in state.outputs if f < state.frame_idx - 1]:
            del state.outputs[f]
        state.frame_idx += 1
        return {'out': out}


def _run(monkeypatch, ckpt):
    monkeypatch.setenv('UNIFIED_STEP_CKPT', '1' if ckpt else '0')
    torch.manual_seed(0)
    stream = ToyStream()
    images = torch.randn(6, 1, 4, requires_grad=True)
    state = SimpleNamespace(frame_idx=0, memory=[], outputs={})
    torch.manual_seed(1)
    outs = [stream.step(images[t], state, encoded=('features', 'encoding'), frame_index=t)['out'] for t in range(6)]
    loss = torch.stack(outs).square().sum()
    loss.backward()
    grads = [p.grad.clone() for p in stream.model.parameters()] + [images.grad.clone()]
    return torch.stack(outs).detach(), state, grads


def test_checkpointed_steps_match(monkeypatch):
    plain_out, plain_state, plain_grads = _run(monkeypatch, False)
    ckpt_out, ckpt_state, ckpt_grads = _run(monkeypatch, True)
    assert torch.allclose(plain_out, ckpt_out)
    assert ckpt_state.frame_idx == plain_state.frame_idx == 6
    assert sorted(ckpt_state.outputs) == sorted(plain_state.outputs) == [4, 5]
    assert len(ckpt_state.memory) == 6
    for a, b in zip(plain_grads, ckpt_grads):
        assert torch.allclose(a, b, atol=1e-6)


def test_snapshot_copies_containers_not_tensors():
    t = torch.zeros(2)
    state = SimpleNamespace(memory=[t], outputs={0: {'x': t}}, inner=SimpleNamespace(entries=[t]))
    copy = s2._snapshot(state)
    copy.memory.append(t), copy.outputs.pop(0), copy.inner.entries.clear()
    assert len(state.memory) == 1 and 0 in state.outputs and len(state.inner.entries) == 1
    assert copy.memory[0] is t


def test_off_by_default(monkeypatch):
    monkeypatch.delenv('UNIFIED_STEP_CKPT', raising=False)
    assert not s2.step_checkpointing()
