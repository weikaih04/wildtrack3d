"""Shared 3D lifting for detector queries and tracker object tokens.

One Boxer encode per image ([ViT trunk 1024 | patch depth | Plücker rays] →
768 → 2 self-attention layers), then per-object queries
query2emb(normalised xmin,xmax,ymin,ymax) + token2emb[source](256-d object vector)
→ 6 cross-attention layers → 256 → WildDet 3D regression + 3D quality branches.

Everything except the two token projections is shared by the detector and the
tracker. Boxer queries never attend to each other, so all queries of one image
(any number of prompts, both sources) are evaluated in one batched call against
that image's encoding; padding queries are discarded.

Optional depth pathways (off by default; Boxer's raw metre column is kept unless token_depth=False, which drops
it from the input tokens - the depth then only enters through the optional pathways / the depth anchor):
- depth_tokens: each patch token also gets MLP(log depth, validity, Fourier(log depth)),
  added after input2emb. Boxer feeds metres through the same linear layer as the image
  features and regresses metres; here the 3D head regresses log depth, and a metre column
  next to 1024 SAM3.1 channels stayed at its initial weight (depth_diag.py, 2026-10-09).
- depth_query: each query gets MLP(box depth statistics): mean log depth and valid-patch
  coverage of the input depth over its 2D box and over the box's central half, read with
  integral images on the patch grid.
Optional dense depth head (dense_depth): LayerNorm + Linear on every encoded patch token
predicts that patch's log depth (metres), supervised by the GT depth map (UnifiedS1Loss). With
patch depth input it is depth completion, so the encoding has to carry the input depth.
Box depth only enters as input: the regression output always means the absolute log depth, with or
without input depth (no residual re-parametrisation whose meaning would switch with depth
availability). Both MLPs end in a zero-initialised layer, so they start as the plain lift.

Optional decoupled scale (scale_head, MoGe-2 style: relative geometry + one metric scale): every
image gets a log scale s; the per-object head regresses depth and size in units of s and lift()
adds s to the log-depth and log-size entries of the regression, so the returned regression, its
decoding and every loss keep their metric meaning. The input depth is divided by its per-image
median m (valid patches) before it reaches the patch tokens, the box statistics and the memory, so
that branch is scale-free; log s = log m (when the image has input depth) + MLP(mean encoded token,
log m, validity), the MLP's last layer zero-initialised. Without input depth s comes from the image
alone. LiftEncoding.log_scale carries s; lift(..., return_relative=True) also returns the regression
before the scale is added (for scale-invariant losses on relative-depth data).

Unified-head switches (2026-10-20, all off by default = the plain readout above):
- depth_anchor: object log depth = log(anchor) + residual. The anchor is the median valid patch depth
  in the central half of the 2D box (the full box if the centre has none; the dense head's prediction
  if the box has no valid patch). With the LingBot backend the patch depth is LingBot's depth map, so
  RGB and RGB-D inputs share the anchor path. The residual comes from a new zero-initialised MLP, so
  the start is depth = anchor; the returned regression keeps its absolute meaning (log depth x
  depth_scale), so the coder and every loss are unchanged (the residual learns log(gt / anchor)).
  Objects without any anchor keep the head's absolute log depth. lift(..., anchor=(log anchor, has)) overrides
  the patch anchor where ``has`` (the LingBot path's full-resolution mask anchor, lingbot_lift.mask_log_anchor).
- source_pool / source_drop: the query also gets the mean encoded token over the box cells
  (LayerNorm + zero-init Linear), and in training each object's source token term (token2emb) is
  dropped with probability source_drop, so the detector's and the tracker's queries of one object
  converge to the same box-and-image query.
- box_attn_bias: the 6 cross-attention layers add scale_l * [cell inside the 1.25x-enlarged box] to
  the attention logits (one learnable scale per layer, init box_attn_bias_init): a soft locality prior.
- mask_cond (lift(..., masks=[Q,h,w] predicted mask logits or bool)): the object's 2D mask as a
  condition. 'bias': the cross-attention logits get mask_scale_l * (fraction of the cell inside the mask), one
  learnable scale per layer initialised at 0 (where to look). 'emb': the mask cropped to the 2D box and resized
  to MASK_EMB_SIDE^2 goes through an MLP (last layer zero-initialised) added to the query (the object's shape).
  'both': the two. Objects without a mask (masks None, e.g. o2m detector queries) get neither term.

v4 3D context (wilddet3d/unified/context3d.py, ``ctx3d``, all off by default): for tracked objects
(lift(..., context=Context3DStep)) the query reads the object's PointNet++ point tokens from the full-resolution
depth map inside its predicted mask (geo_points; needs LiftEncoding.depth_map / intrinsics and the masks) and the
point tokens of its past frames (geo_memory), and with a stored rotation / size prior (rot_prior='residual') the
regression becomes a residual of that prior. The new modules are zero-initialised: with no prior the outputs equal
the plain readout's.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from wilddet3d.head.boxer_lift import BoxerLift, boxer_query_tokens

SOURCES = ('detector', 'tracker')
FOURIER = (1.0, 2.0, 4.0)
MASK_CONDS = ('off', 'bias', 'emb', 'both')
MASK_EMB_SIDE = 16


class LiftEncoding(NamedTuple):
    tokens: torch.Tensor        # [B, N, dim] Boxer encoding
    depth: torch.Tensor         # [B, 1, fH, fW] input patch depth, metres, -1 missing
    log_depth: torch.Tensor | None = None   # [B, 1, fH, fW] dense head prediction (dense_depth)
    log_scale: torch.Tensor | None = None   # [B] metric log scale (scale_head); depth is then relative to it
    intrinsics: torch.Tensor | None = None  # [B, 3, 3] input-pixel K (v4 geometry / angular-size prior)
    depth_map: torch.Tensor | None = None   # [B, 1, H, W] full-resolution metric depth, <=0 none (v4 geometry)


def _fourier(x):
    return torch.cat([torch.cat([torch.sin(f * x), torch.cos(f * x)], -1) for f in FOURIER], -1)


def _depth_mlp(in_dim, dim):
    mlp = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    return mlp


def normalize_depth(depth_patch):
    """(relative patch depth, log median [B], has depth [B]): depth [B,1,fH,fW] metres (<=0 missing)
    divided by its per-image median over valid patches; images without depth keep -1 and median 0."""
    d = depth_patch.detach().float()
    valid = d > 0
    logd = torch.where(valid, d.clamp_min(1e-6).log(), torch.full_like(d, float('nan')))
    has = valid.flatten(1).any(1)
    m = torch.where(has, logd.flatten(1).nanmedian(1).values, torch.zeros_like(has, dtype=d.dtype))
    rel = torch.where(valid, d / m.exp()[:, None, None, None], torch.full_like(d, -1.))
    return rel, m, has.float()


def box_depth_stats(depth, image_index, boxes_xyxy_px, image_hw):
    """Per box [Q,6]: (mean log depth, any valid, coverage) over the full box and its central half.

    depth [B,1,fH,fW] metres (-1 / <=0 missing); boxes in input pixels. A box covers every
    patch it touches (at least one); mean log depth is 0 where no patch is valid.
    """
    B, _, fH, fW = depth.shape
    H, W = image_hw
    valid = (depth[:, 0] > 0).float()
    logd = torch.where(depth[:, 0] > 0, depth[:, 0].clamp_min(1e-3).log(), torch.zeros_like(valid))
    def integral(x):
        return nn.functional.pad(x.cumsum(1).cumsum(2), (1, 0, 1, 0))
    S_v, S_d = integral(valid), integral(logd)
    boxes = boxes_xyxy_px.float()
    centre, half = (boxes[:, :2] + boxes[:, 2:]) / 2, (boxes[:, 2:] - boxes[:, :2]) / 4
    out = []
    for b in (boxes, torch.cat([centre - half, centre + half], -1)):
        x0 = (b[:, 0] / W * fW).floor().clamp(0, fW - 1).long()
        y0 = (b[:, 1] / H * fH).floor().clamp(0, fH - 1).long()
        x1 = torch.maximum((b[:, 2] / W * fW).ceil().clamp(0, fW).long(), x0 + 1)
        y1 = torch.maximum((b[:, 3] / H * fH).ceil().clamp(0, fH).long(), y0 + 1)
        def area_sum(S):
            return S[image_index, y1, x1] - S[image_index, y0, x1] - S[image_index, y1, x0] + S[image_index, y0, x0]
        n_valid, sum_d = area_sum(S_v), area_sum(S_d)
        cells = ((x1 - x0) * (y1 - y0)).float()
        mean = torch.where(n_valid > 0.5, sum_d / n_valid.clamp_min(1), torch.zeros_like(sum_d))
        out += [mean, (n_valid > 0.5).float(), n_valid / cells]
    return torch.stack(out, -1)


def box_cell_mask(boxes_xyxy_px, image_hw, grid_hw, scale=1.0):
    """[Q, fH*fW] bool: grid cells touched by each box scaled by ``scale`` about its centre (at least one)."""
    H, W = image_hw
    fH, fW = grid_hw
    b = boxes_xyxy_px.float()
    c, h = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]) / 2 * scale
    b = torch.cat([c - h, c + h], -1)
    x0 = (b[:, 0] / W * fW).floor().clamp(0, fW - 1).long()
    y0 = (b[:, 1] / H * fH).floor().clamp(0, fH - 1).long()
    x1 = torch.maximum((b[:, 2] / W * fW).ceil().clamp(0, fW).long(), x0 + 1)
    y1 = torch.maximum((b[:, 3] / H * fH).ceil().clamp(0, fH).long(), y0 + 1)
    xs = torch.arange(fW, device=b.device)
    ys = torch.arange(fH, device=b.device)
    inx = (xs[None] >= x0[:, None]) & (xs[None] < x1[:, None])
    iny = (ys[None] >= y0[:, None]) & (ys[None] < y1[:, None])
    return (iny[:, :, None] & inx[:, None, :]).flatten(1)


def box_log_anchor(depth, image_index, boxes_xyxy_px, image_hw, log_depth=None):
    """(log anchor depth [Q] metres, has anchor [Q] bool): median valid patch depth in the central half of
    the box, else in the full box, else (``log_depth`` [B,1,fH,fW] given) the median predicted log depth
    over the full box."""
    grid = tuple(depth.shape[-2:])
    d = depth[:, 0].float().flatten(1)[image_index]                       # [Q, N]
    logd = torch.where(d > 0, d.clamp_min(1e-3).log(), torch.full_like(d, float('nan')))
    out = torch.zeros(len(image_index), device=d.device)
    has = torch.zeros(len(image_index), dtype=torch.bool, device=d.device)
    for scale in (0.5, 1.0):
        cells = box_cell_mask(boxes_xyxy_px, image_hw, grid, scale)
        vals = torch.where(cells, logd, torch.full_like(logd, float('nan')))
        ok = torch.isfinite(vals).any(1) & ~has
        out = torch.where(ok, vals.nanmedian(1).values.nan_to_num(0.), out)
        has = has | ok
    if log_depth is not None:
        cells = box_cell_mask(boxes_xyxy_px, image_hw, grid, 1.0)
        pred = log_depth[:, 0].float().flatten(1)[image_index]
        vals = torch.where(cells, pred, torch.full_like(pred, float('nan')))
        out = torch.where(has, out, vals.nanmedian(1).values)
        has = torch.ones_like(has)
    return out, has


def _biased_attention(attn, x, y, bias):
    """Boxer's Attention.forward (wilddet3d/head/boxer_lift.py, kept verbatim there) with an additive
    [B, N_q, N_kv] logit bias shared by the heads."""
    x, y = attn.norm(x), attn.norm(y)
    q, k, v = attn.to_q(x), attn.to_k(y), attn.to_v(y)
    B, N_q, _ = q.shape
    N_kv = k.shape[1]
    q = q.view(B, N_q, attn.heads, -1).transpose(1, 2)
    k = k.view(B, N_kv, attn.heads, -1).transpose(1, 2)
    v = v.view(B, N_kv, attn.heads, -1).transpose(1, 2)
    out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None].to(q.dtype))
    return attn.to_out(out.transpose(1, 2).contiguous().view(B, N_q, -1))


def _biased_layer(attn, ff, x, y, layer_bias):
    x = _biased_attention(attn, x, y, layer_bias) + x
    return ff(x) + x


def biased_cross_attention(block, x, y, bias, scales=None):
    """AttentionBlockV2.forward(x, y) with bias * scales[layer] added to every layer's attention logits; ``bias``
    may also be a list of (bias, scales) pairs, summed.

    UNIFIED_LIFT_ATTN_CKPT=1 (memory only): each layer (attention + feed-forward) is recomputed in the
    backward pass instead of keeping its activations (K/V of every image token per layer and call). Same operations in
    the same order, so outputs and gradients match the default (checked in tests/test_lift_attn_ckpt.py); default off."""
    import os
    terms = [(bias, scales)] if scales is not None else list(bias)
    ckpt = os.environ.get('UNIFIED_LIFT_ATTN_CKPT') == '1' and torch.is_grad_enabled()
    for i, (attn, ff) in enumerate(block.layers):
        layer_bias = sum(b * s[i] for b, s in terms)
        if ckpt:
            from torch.utils.checkpoint import checkpoint
            x = checkpoint(_biased_layer, attn, ff, x, y, layer_bias, use_reentrant=False)
        else:
            x = _biased_layer(attn, ff, x, y, layer_bias)
    return x


def mask_cell_fraction(masks, grid):
    """[Q,h,w] mask logits (>0 inside) or bool -> [Q, fH*fW] fraction of each grid cell inside the mask."""
    m = (masks if masks.dtype == torch.bool else masks > 0).float()[:, None]
    return nn.functional.adaptive_avg_pool2d(m, grid).flatten(1)


def mask_in_box(masks, boxes_xyxy_px, image_hw, side=MASK_EMB_SIDE):
    """[Q,h,w] masks (logits or bool, any resolution of the image) cropped to each 2D box (input pixels) and
    resampled (bilinear on the 0/1 mask) to [Q, side*side] in [0, 1]."""
    m = (masks if masks.dtype == torch.bool else masks > 0).float()[:, None]
    H, W = image_hw
    b = boxes_xyxy_px.float()
    t = (torch.arange(side, device=m.device, dtype=torch.float32) + 0.5) / side          # cell centres in the box
    xs = (b[:, 0:1] + t[None] * (b[:, 2:3] - b[:, 0:1])) / W * 2 - 1                     # [Q,side] normalised
    ys = (b[:, 1:2] + t[None] * (b[:, 3:4] - b[:, 1:2])) / H * 2 - 1
    grid = torch.stack([xs[:, None, :].expand(-1, side, -1), ys[:, :, None].expand(-1, -1, side)], -1)
    out = nn.functional.grid_sample(m, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return out.flatten(1)


class UnifiedLift3D(nn.Module):
    def __init__(self, *, feat_dim=1024, token_dim=256, dim=768, in_depth=2, cross_depth=6, box_coder=None,
                 depth_tokens=False, depth_query=False, dense_depth=False, memory3d='off', scale_head=False,
                 depth_anchor=False, source_pool=False, source_drop=0.0, box_attn_bias=False, box_attn_bias_init=1.0,
                 token_depth=True, mask_cond='off', geo_points='off', rot_prior='off', geo_memory=False,
                 rot_prior_noise=(0.5, 10.0, 0.1)):
        super().__init__()
        if depth_anchor and scale_head:
            raise ValueError('depth_anchor and scale_head both re-parametrise the depth; pick one')
        if rot_prior != 'off' and scale_head:
            raise ValueError('rot_prior re-parametrises the size, which scale_head offsets; pick one')
        from wilddet3d.head import Det3DHead, Det3DCoder
        self.boxer = BoxerLift(feat_dim, dim=dim, in_depth=in_depth, cross_depth=cross_depth,
                               query_mode='box', out_dim=token_dim, with_depth=token_depth)
        self.token2emb = nn.ModuleDict({s: nn.Linear(token_dim, dim) for s in SOURCES})
        self.box_coder = box_coder or Det3DCoder(canonical_rotation=True)
        self.head = Det3DHead(embed_dims=token_dim, num_decoder_layer=1, as_two_stage=False,
                              box_coder=self.box_coder, use_camera_prompt=False, use_depth_prompt=False)
        self.depth2emb = _depth_mlp(2 + 2 * len(FOURIER), dim) if depth_tokens else None
        self.boxdepth2emb = _depth_mlp(6 + 4 * len(FOURIER), dim) if depth_query else None
        self.dense_depth_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1)) if dense_depth else None
        self.scale_mlp = None
        if scale_head:
            self.scale_mlp = nn.Sequential(nn.Linear(dim + 2 + 2 * len(FOURIER), dim), nn.GELU(), nn.Linear(dim, 1))
            nn.init.zeros_(self.scale_mlp[-1].weight)
            nn.init.zeros_(self.scale_mlp[-1].bias)
            # log scale offsets on the regression: log depth (index 2) and log sizes (3:6), coder units
            offset = torch.zeros(self.box_coder.reg_dims)
            offset[2], offset[3:6] = self.box_coder.depth_scale, self.box_coder.dim_scale
            self.register_buffer('scale_offset', offset, persistent=False)
        # Unified-head switches (module docstring); None / 0 = off, and then no parameters are created.
        self.depth_residual = None
        if depth_anchor:
            self.depth_residual = nn.Sequential(nn.Linear(token_dim, token_dim), nn.ReLU(), nn.Linear(token_dim, 1))
            nn.init.zeros_(self.depth_residual[-1].weight)
            nn.init.zeros_(self.depth_residual[-1].bias)
        self.pool2emb = None
        if source_pool:
            self.pool2emb = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            nn.init.zeros_(self.pool2emb[1].weight)
            nn.init.zeros_(self.pool2emb[1].bias)
        if not 0.0 <= float(source_drop) < 1.0:
            raise ValueError(f'source_drop must be in [0, 1), not {source_drop}')
        self.source_drop = float(source_drop)
        self.box_bias_scale = nn.Parameter(torch.full((cross_depth,), float(box_attn_bias_init))) if box_attn_bias else None
        if mask_cond not in MASK_CONDS:
            raise ValueError(f'mask_cond must be one of {MASK_CONDS}, not {mask_cond!r}')
        self.mask_cond = mask_cond
        self.mask_bias_scale = (nn.Parameter(torch.zeros(cross_depth)) if mask_cond in ('bias', 'both') else None)
        self.mask2emb = _depth_mlp(MASK_EMB_SIDE * MASK_EMB_SIDE, dim) if mask_cond in ('emb', 'both') else None
        # Separate 3D memory of tracked objects (wilddet3d/unified/memory3d.py); read by the tracker only.
        self.mem3d = None
        if memory3d not in (None, 'off'):
            from .memory3d import Memory3D
            self.mem3d = Memory3D(memory3d, dim=dim, token_dim=token_dim)
        # v4 3D context of tracked objects (wilddet3d/unified/context3d.py); None when every part is off.
        self.ctx3d = None
        if geo_points != 'off' or rot_prior != 'off' or geo_memory:
            from .context3d import Context3D
            self.ctx3d = Context3D(dim=dim, token_dim=token_dim, geo=geo_points, prior=rot_prior,
                                   geo_memory=geo_memory, prior_noise=tuple(rot_prior_noise))

    def wants_masks(self, source):
        """Whether lift() reads the objects' predicted masks for ``source`` (the v4 point cloud of tracked objects)."""
        return source == 'tracker' and self.ctx3d is not None and self.ctx3d.geo_on

    def encode(self, trunk, depth_patch, intrinsics, image_hw, extra_tokens=None):
        """trunk [B,C,72,72] (detached inside unless boxer.trunk_grad), depth [B,1,72,72] metres (-1 missing), K [B,3,3].
        extra_tokens: optional [B,72*72,dim] added to the input tokens before the self-attention (LingBot latents)."""
        boxer = self.boxer
        if self.scale_mlp is not None:
            depth_patch, log_m, has_depth = normalize_depth(depth_patch)
        tokens = boxer.input2emb(boxer.tokens(trunk, depth_patch, intrinsics, image_hw))
        if self.depth2emb is not None:
            d = depth_patch.detach().float().flatten(1)[..., None]                 # [B,N,1]
            valid = (d > 0).float()
            logd = torch.where(d > 0, d.clamp_min(1e-3).log(), torch.zeros_like(d))
            feats = torch.cat([logd, valid, _fourier(logd) * valid], -1)
            tokens = tokens + self.depth2emb(feats.to(tokens.dtype))
        if extra_tokens is not None:
            tokens = tokens + extra_tokens.to(tokens.dtype)
        if boxer.in_depth > 0:
            tokens = boxer.self_attn(tokens)
        log_scale = None
        if self.scale_mlp is not None:
            m = (log_m * has_depth)[:, None]
            feats = torch.cat([tokens.float().mean(1), m, has_depth[:, None], _fourier(m) * has_depth[:, None]], -1)
            log_scale = log_m * has_depth + self.scale_mlp(feats.to(tokens.dtype)).float()[:, 0]
        log_depth = None
        if self.dense_depth_head is not None:
            B, _, fH, fW = depth_patch.shape
            log_depth = self.dense_depth_head(tokens).float().transpose(1, 2).reshape(B, 1, fH, fW)
            if log_scale is not None:
                log_depth = log_depth + log_scale[:, None, None, None]
        return LiftEncoding(tokens, depth_patch.detach(), log_depth, log_scale, intrinsics.detach().float())

    def lift(self, encoding, image_index, boxes_xyxy_px, tokens, image_hw, source, memory=None,
             return_features=False, return_relative=False, anchor=None, masks=None, context=None):
        """Per-object 3D readout.

        encoding LiftEncoding (or a bare [B,N,dim] tensor: no depth statistics); image_index [Q]
        long; boxes [Q,4] input pixels (detached); tokens [Q,token_dim]. Returns regression
        [Q,reg_dims] and quality logits [Q,1] (and the [Q,token_dim] output features with
        ``return_features``). ``memory``: optional callable query [Q,dim] -> query [Q,dim] applied
        before the image cross-attention (the tracker's 3D memory read). With scale_head the
        regression includes the image's metric scale; ``return_relative`` appends the regression
        without it. ``context``: the tracked frame's Context3DStep (v4 3D context; tracker only).
        """
        if source not in SOURCES:
            raise ValueError(f'unknown token source {source!r}')
        if anchor is not None and self.depth_residual is None:
            raise ValueError('an external depth anchor needs depth_anchor=True')
        enc, depth = (encoding.tokens, encoding.depth) if isinstance(encoding, LiftEncoding) else (encoding, None)
        log_scale = encoding.log_scale if isinstance(encoding, LiftEncoding) else None
        if (self.scale_mlp is not None) != (log_scale is not None):
            raise ValueError('scale_head needs the LiftEncoding returned by encode() (and only then has a log scale)')
        Q = len(image_index)
        if Q == 0:
            z = tokens.sum() * 0 + enc.sum() * 0
            if log_scale is not None:
                z = z + log_scale.sum() * 0
            empty = (z.new_zeros(0, self.box_coder.reg_dims) + z, z.new_zeros(0, 1) + z)
            if return_features:
                empty = empty + (z.new_zeros(0, tokens.shape[-1]) + z,)
            return empty + (empty[0],) if return_relative else empty
        with torch.no_grad():
            box_tokens = boxer_query_tokens(boxes_xyxy_px.detach().float(), image_hw)
        source_term = self.token2emb[source](tokens)
        if self.source_drop > 0 and self.training:
            keep = torch.rand(Q, device=source_term.device) >= self.source_drop
            source_term = source_term * keep[:, None].to(source_term.dtype)
        query = self.boxer.query2emb(box_tokens) + source_term
        if self.boxdepth2emb is not None:
            if depth is None:
                raise ValueError('depth_query needs the LiftEncoding returned by encode()')
            with torch.no_grad():
                stats = box_depth_stats(depth, image_index, boxes_xyxy_px.detach(), image_hw)
                logs = stats[:, [0, 3]]
                feats = torch.cat([stats, _fourier(logs) * stats[:, [1, 1, 4, 4]].repeat(1, len(FOURIER))], -1)
            query = query + self.boxdepth2emb(feats.to(query.dtype))
        if masks is not None and len(masks) != Q:
            raise ValueError(f'{len(masks)} masks for {Q} objects')
        if self.mask2emb is not None and masks is not None:
            with torch.no_grad():
                shape = mask_in_box(masks.detach(), boxes_xyxy_px.detach(), image_hw)
            query = query + self.mask2emb(shape.to(query.dtype))
        # Group by image: [B, Qmax, dim]; queries are independent under cross-attention.
        B = enc.shape[0]
        counts = torch.bincount(image_index, minlength=B)
        qmax = int(counts.max())
        order = torch.argsort(image_index, stable=True)
        rank = torch.empty_like(order)
        starts = torch.cumsum(counts, 0) - counts
        rank[order] = torch.arange(Q, device=order.device) - starts[image_index[order]]
        grid = (depth.shape[-2], depth.shape[-1]) if depth is not None else None
        if (self.pool2emb is not None or self.box_bias_scale is not None) and grid is None:
            raise ValueError('source_pool / box_attn_bias need the LiftEncoding returned by encode()')
        if self.pool2emb is not None:
            with torch.no_grad():
                cells = box_cell_mask(boxes_xyxy_px.detach(), image_hw, grid).float()
                cells = (cells / cells.sum(1, keepdim=True)).to(enc.dtype)
                weights = cells.new_zeros(B, qmax, cells.shape[1])
                weights[image_index, rank] = cells
            pooled = torch.bmm(weights, enc)[image_index, rank]
            query = query + self.pool2emb(pooled)
        if memory is not None:
            query = memory(query)
        prior = None
        ctx = self.ctx3d if source == 'tracker' else None
        if ctx is not None:
            state, t = (context.state, context.t) if context is not None else (None, 0)
            prior = ctx.prior(state, t, Q, query.device)
            if prior is not None:
                query = query + ctx.prior_embedding(prior, query.dtype)
            geo = None
            if ctx.geo_on and masks is not None and isinstance(encoding, LiftEncoding) \
                    and encoding.depth_map is not None and encoding.intrinsics is not None:
                geo = ctx.geometry(enc, encoding.depth_map, image_index, masks, encoding.intrinsics, image_hw)
            mem_keys = ctx.memory_keys(state, t, Q)
            if geo is not None or mem_keys is not None:
                query = ctx.read(query, geo, mem_keys)
            if context is not None:
                context.geo = geo
        bias_terms = []
        if self.box_bias_scale is not None:
            with torch.no_grad():
                cells = box_cell_mask(boxes_xyxy_px.detach(), image_hw, grid, 1.25).float()
                attn_bias = cells.new_zeros(B, qmax, cells.shape[1])
                attn_bias[image_index, rank] = cells
            bias_terms.append((attn_bias, self.box_bias_scale))
        if self.mask_bias_scale is not None and masks is not None:
            fH, fW = grid if grid is not None else (int(round(enc.shape[1] ** 0.5)),) * 2
            with torch.no_grad():
                frac = mask_cell_fraction(masks.detach(), (fH, fW))
                mask_bias = frac.new_zeros(B, qmax, frac.shape[1])
                mask_bias[image_index, rank] = frac
            bias_terms.append((mask_bias, self.mask_bias_scale))
        grouped = query.new_zeros(B, qmax, query.shape[-1])
        grouped[image_index, rank] = query
        if not bias_terms:
            out = self.boxer.out_proj(self.boxer.cross_attn(grouped, enc))[image_index, rank]
        else:
            out = biased_cross_attention(self.boxer.cross_attn, grouped, enc, bias_terms)
            out = self.boxer.out_proj(out)[image_index, rank]
        relative = self.head.reg_branches[0](out)
        if self.depth_residual is not None:
            if depth is None:
                raise ValueError('depth_anchor needs the LiftEncoding returned by encode()')
            with torch.no_grad():
                log_dense = encoding.log_depth if isinstance(encoding, LiftEncoding) else None
                log_anchor, has_anchor = box_log_anchor(depth, image_index, boxes_xyxy_px.detach(), image_hw, log_dense)
                if anchor is not None:      # e.g. the full-resolution mask anchor; the patch anchor elsewhere
                    ext, ok = anchor
                    log_anchor = torch.where(ok, ext.to(log_anchor), log_anchor)
                    has_anchor = has_anchor | ok
            anchored = self.box_coder.depth_scale * log_anchor + self.depth_residual(out).float()[:, 0]
            col = torch.where(has_anchor, anchored, relative[:, 2].float()).to(relative.dtype)
            relative = torch.cat([relative[:, :2], col[:, None], relative[:, 3:]], 1)
        if prior is not None:
            Ks = encoding.intrinsics if isinstance(encoding, LiftEncoding) else None
            if getattr(self.box_coder, 'angular_dims', False) and Ks is None:
                raise ValueError('the size prior with angular sizes needs LiftEncoding.intrinsics')
            K = Ks[image_index] if Ks is not None else None
            relative = ctx.residual(relative, out, prior, K, self.box_coder)
        reg = relative if log_scale is None else relative + log_scale[image_index, None].to(relative.dtype) * self.scale_offset
        result = (reg, self.head.conf_branches[0](out)) + ((out,) if return_features else ())
        return result + (relative,) if return_relative else result
