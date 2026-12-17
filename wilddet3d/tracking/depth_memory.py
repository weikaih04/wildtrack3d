"""Explicit shared depth channel for the existing SAM decoupled memory attention.

No attention/slot-selection/positional-encoding code is forked. The original
tracker runs on a temporary view whose spatial memory has C+1 channels and
whose pointer tokens have a zero extra channel. Only K/V input projections
are widened. Persistent entries keep ONE [1,1,h,w] FP32 depth map per frame.
"""
from dataclasses import replace

import torch
from torch import nn
from wilddet3d.depth.optional_depth import encode_patch_depth


class DepthLinear(nn.Module):
    """Pretrained visual projection plus an independent encoded-depth residual.

    Input depth is already log1p encoded by depth_state_view, with missing and
    pointer channels zero. The base module retains its exact parameters and
    requires_grad flags; the bias-free depth projection starts at zero.
    """
    def __init__(self, source):
        super().__init__()
        self.base = source
        self.in_features = source.in_features + 1
        self.out_features = source.out_features
        self.depth_proj = nn.Linear(1, source.out_features, bias=False,
                                    device=source.weight.device, dtype=source.weight.dtype)
        nn.init.zeros_(self.depth_proj.weight)

    @classmethod
    def from_linear(cls, source):
        if isinstance(source, cls):
            raise ValueError("memory attention already has a depth channel")
        return cls(source)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("expected explicit C+1 memory channels")
        # Restore the original visual activation layout after C+1 concatenation
        # to limit differences in CUDA/TF32 GEMM kernel selection.
        visual = x[..., :-1]
        if visual.ndim == 3:
            # SAM concatenates sequence-first then transposes to batch-first.
            # Preserve that layout too, not just the matrix's column stride.
            visual = visual.transpose(0, 1).contiguous().transpose(0, 1)
        else:
            visual = visual.contiguous()
        base, delta = self.base(visual), self.depth_proj(x[..., -1:])
        observer = getattr(self, '_fusion_observer', None)
        if observer is not None:
            observer(base, delta, x[..., -1:])
        return base + delta


class CheckpointableLayer(nn.Module):
    """Expose explicit arguments for SAM's signature-based checkpoint wrapper.

    The official layer.forward uses *args/**kwargs, which that wrapper cannot
    bind when checkpointing is enabled. Delegate all math to the original layer.
    """
    def __init__(self, core):
        super().__init__()
        self.core = core

    @property
    def cross_attn_k_proj(self):
        return self.core.cross_attn_k_proj

    @property
    def cross_attn_v_proj(self):
        return self.core.cross_attn_v_proj

    @property
    def self_attn_q_proj(self):
        return self.core.self_attn_q_proj

    def forward(self, image, tgt, memory_image, memory, image_pos=None,
                query_pos=None, memory_image_pos=None, memory_pos=None,
                num_k_exclude_rope=0):
        return self.core(image=image, tgt=tgt, memory_image=memory_image,
                         memory=memory, image_pos=image_pos, query_pos=query_pos,
                         memory_image_pos=memory_image_pos, memory_pos=memory_pos,
                         num_k_exclude_rope=num_k_exclude_rope)


def extend_memory_attention(encoder):
    """Change only historical memory K/V projections, leaving image Q/K intact."""
    from sam3.model.decoder import TransformerEncoderDecoupledCrossAttention
    if not isinstance(encoder, TransformerEncoderDecoupledCrossAttention) or not encoder.batch_first:
        raise ValueError("expected SAM multiplex decoupled batch-first memory encoder")
    for layer in encoder.layers:
        if not isinstance(layer.cross_attn_k_proj, nn.Linear) or isinstance(layer.cross_attn_k_proj, DepthLinear):
            raise ValueError("unsupported or already extended memory projection")
    for i, layer in enumerate(encoder.layers):
        layer.cross_attn_k_proj = DepthLinear.from_linear(layer.cross_attn_k_proj)
        layer.cross_attn_v_proj = DepthLinear.from_linear(layer.cross_attn_v_proj)
        encoder.layers[i] = CheckpointableLayer(layer)


def depth_state_view(state, dim):
    """Transient C+1 view; preserve bank order, frame ages, IDs and graph edges.

    No persistent depth replication across multiplex buckets. The original
    tracker still chooses spatial frames/pointers and performs RoPE padding.
    """
    augmented = []
    for entry in state.entries:
        if 'depth' not in entry:
            raise ValueError('state is missing explicit depth; start a fresh depth-tracker state')
        memory, ptr, depth = entry['memory'], entry['ptr'], entry['depth']
        if memory.shape[1] != dim or ptr.shape[-1] != dim:
            raise ValueError("persistent learned memory must retain C channels")
        if depth.shape != (1, 1, *memory.shape[-2:]) or depth.dtype != torch.float32:
            raise ValueError("one shared FP32 depth grid is required per frame")
        # An expanded view is read-only. Concatenation creates only transient
        # attention inputs, not object-specific depth caches.
        augmented.append(dict(entry,
            memory=torch.cat((memory, encode_patch_depth(depth).to(memory.dtype).expand(memory.shape[0], -1, -1, -1)), 1),
            ptr=torch.cat((ptr, ptr.new_zeros(*ptr.shape[:-1], 1)), -1)))
    return replace(state, entries=augmented)


def commit_depth_state(state, temporary, depth):
    """Keep the original C-channel entries selected by SAM, plus the new frame."""
    previous = {entry['frame_idx']: entry for entry in state.entries}
    latest = dict(temporary.entries[-1], depth=depth.clone())
    state.entries = [previous[entry['frame_idx']] for entry in temporary.entries[:-1]] + [latest]
    state.frame_idx = temporary.frame_idx
    state.reference_boxes = temporary.reference_boxes


def detach_state(state):
    """Explicit truncated-BPTT boundary; inference uses no_grad instead."""
    for entry in state.entries:
        for key, value in entry.items():
            if isinstance(value, torch.Tensor):
                entry[key] = value.detach()
    if state.reference_boxes is not None:
        state.reference_boxes = state.reference_boxes.detach()
    return state
