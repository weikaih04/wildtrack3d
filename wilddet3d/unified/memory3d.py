"""Per-object 3D memory for the tracker's 3D readout (UnifiedLift3D, source='tracker').

SAM3.1's own memory (spatial mask memory + object pointers) stays untouched: it is the 2D
tracking path. This module is a separate, 3D-only memory read by the lift. Before a tracked
object's lift query reads the current image, it cross-attends to that object's own past 3D
state (and, in mode 'scene', to coarse whole-frame tokens shared by every object). The output
projection is zero-initialised, so a model with the memory starts exactly as the plain lift.

Modes (cumulative; UNIFIED_MEM3D):
  summary  per written frame 2 tokens: the 3D box (projected centre / log depth with Fourier
           features, log dims, 6D rotation, 2D anchor, quality) and the appearance (the lift
           output feature h + the lift encoding mean-pooled inside the predicted mask).
  points   + 4 geometry tokens per written frame from the object's point cloud: patches inside
           the predicted mask with input depth, back-projected with K. Each point carries its
           centroid-relative camera coordinates (scale-normalised) and its coordinates in the
           frame's 3D box (p_box = R^T (p - c) / extents: invariant to camera motion, but tied
           to that box). Shared point MLP, then max / mean / per-octant (box frame) max pooling
           into 4 tokens (the Grounded Action Model detection-token encoder, arXiv 2609.23863,
           with a mask crop instead of a 3D-box crop and box-frame octants).
  scene    + 16 whole-frame tokens per frame (lift encoding pooled to 4x4), shared by every
           object: background context to sense the camera motion between frames.
  geo      (v6b; not cumulative with points / scene) summary + ``geo_tokens`` PointNet++ point
           tokens per written frame, taken from the v4 geometry branch of that frame (UNIFIED_GEO_POINTS, which
           must be on): the first ``geo_tokens`` centres of its last set-abstraction level (a random subset in
           training, a fixed one in eval), each with its position in the frame's stored 3D box. Unlike the v4
           geometry memory these are read here, by the separate memory cross-attention, together with the box
           token, before the query reads the current frame's geometry.

Writing: a frame is written for an object only when the tracker predicts it present
(object_score_logits > 0); scene tokens are written every frame. Each object reads its last
``max_frames`` written frames, so an object that left the view keeps its pre-exit state, with
the time gap encoded. Box / anchor / point coordinates are stored detached (geometry enters as
input only); h and the pooled encodings keep their graph inside a training clip.
Teacher forcing (training): with probability ``teacher_prob`` (scheduled by
``Memory3DTeacherSchedule``) an object's stored box is the GT box of that frame.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

MODES = ('off', 'summary', 'points', 'scene', 'geo')
FOURIER_FREQS = 8
POINT_FEATS = 7      # p_cent / scale (3), p_box (3), log z - log z_centroid (1)
POINT_GLOBALS = 3    # log scale, log centroid z, fraction of the point budget used


def sine_embed(x, dim, temperature=10000.0):
    """[...] -> [..., dim] 1D sine/cosine embedding (SAM's get_1d_sine_pe)."""
    half = dim // 2
    freqs = temperature ** (2 * (torch.arange(half, device=x.device, dtype=torch.float32) // 2) / half)
    angles = x.float()[..., None] / freqs
    return torch.cat([angles.sin(), angles.cos()], -1)


def fourier(x, freqs=FOURIER_FREQS):
    """[..., C] -> [..., C * 2 * freqs] (GAM's gamma on box centres)."""
    scales = (2.0 ** torch.arange(freqs, device=x.device, dtype=torch.float32)) * math.pi
    angles = x.float()[..., None] * scales
    return torch.cat([angles.sin(), angles.cos()], -1).flatten(-2)


def quat_to_matrix(q):
    """[..., 4] wxyz -> [..., 3, 3]."""
    q = F.normalize(q.float(), dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], -1).reshape(*q.shape[:-1], 3, 3)


def box_frame_coords(points, boxes):
    """points [O,P,3] camera metres, boxes [O,10] (centre, W L H, wxyz) -> [O,P,3] box coordinates.

    Box-local axes follow wilddet3d/wt3d/boxes.py: local x spans L, y spans H, z spans W, so the
    box surface is at +-0.5 on every axis."""
    R = quat_to_matrix(boxes[:, 6:])
    extents = boxes[:, [4, 5, 3]].float().clamp_min(1e-3)
    local = torch.einsum('opi,oij->opj', points.float() - boxes[:, None, :3].float(), R)
    return local / extents[:, None]


def box_features(boxes, anchors, quality):
    """[O,10] box, [O,4] normalised xyxy anchor, [O] quality prob -> [O, 3*2*F + 3 + 3 + 6 + 4 + 1]."""
    boxes = boxes.float()
    z = boxes[:, 2].clamp_min(1e-3)
    centre = torch.stack([boxes[:, 0] / z, boxes[:, 1] / z, z.log()], -1)
    R = quat_to_matrix(boxes[:, 6:])
    rot6d = R[:, :, :2].transpose(1, 2).reshape(-1, 6)
    return torch.cat([centre, fourier(centre), boxes[:, 3:6].clamp_min(1e-3).log(), rot6d,
                      anchors.float(), quality.float()[:, None]], -1)


def object_points(mask72, depth, K, patch, boxes, budget, jitter=False):
    """Point cloud of each object from the patch depth inside its mask.

    mask72 [O,fH,fW] fraction of each patch inside the predicted mask; depth [fH,fW] metres
    (<=0 missing); K [3,3] input-pixel intrinsics; boxes [O,10] the frame's 3D boxes (for p_box).
    Patches at least half inside the mask are used (a one-patch erosion against background
    depth), any overlap if fewer than 3 qualify. Returns per-point features [O,P,7], validity
    [O,P], octant index [O,P], globals [O,3] and has_points [O] (>= 1 point).
    """
    O, fH, fW = mask72.shape
    frac = mask72.reshape(O, -1).float()
    d = depth.reshape(-1).float()
    has_d = (d > 0)[None]
    core = (frac >= 0.5) & has_d
    loose = (frac > 0) & has_d
    sel = torch.where((core.sum(1, keepdim=True) >= 3), core, loose)
    P = min(budget, fH * fW)
    score = frac + (torch.rand_like(frac) * 1e-3 if jitter else 0)
    score = torch.where(sel, score, torch.full_like(score, -1.))
    top, idx = score.topk(P, dim=1)
    valid = top >= 0
    ys, xs = torch.div(idx, fW, rounding_mode='floor'), idx % fW
    u, v = (xs.float() + 0.5) * patch, (ys.float() + 0.5) * patch
    z = d[idx].clamp_min(1e-3)
    K = K.float()
    pts = torch.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)   # [O,P,3]
    w = valid.float()[..., None]
    n = w.sum(1).clamp_min(1)
    centroid = (pts * w).sum(1) / n
    rel = (pts - centroid[:, None]) * w
    scale = ((rel.pow(2).sum(-1, keepdim=True) * w).sum(1) / n).sqrt().clamp_min(1e-2)      # [O,1]
    p_box = box_frame_coords(pts, boxes).clamp(-1.5, 1.5) * w
    logz = (z.log() - centroid[:, 2:].clamp_min(1e-3).log())[..., None]
    feats = torch.cat([rel / scale[:, None], p_box, logz], -1) * w
    octant = ((p_box[..., 0] > 0).long() * 4 + (p_box[..., 1] > 0).long() * 2 + (p_box[..., 2] > 0).long())
    has_points = valid.any(1)
    glob = torch.cat([scale.log(), centroid[:, 2:].clamp_min(1e-3).log(), n / P], -1) * has_points[:, None].float()
    return feats, valid, octant, glob, has_points


class PointTokenEncoder(nn.Module):
    """Shared point MLP -> max, mean and 8 octant max pools -> ``tokens`` tokens of width dim."""

    def __init__(self, dim, hidden=128, width=256, tokens=4):
        super().__init__()
        self.tokens, self.dim = tokens, dim
        self.mlp = nn.Sequential(nn.Linear(POINT_FEATS, hidden), nn.GELU(), nn.Linear(hidden, width))
        self.out = nn.Sequential(nn.LayerNorm(10 * width + POINT_GLOBALS), nn.Linear(10 * width + POINT_GLOBALS, tokens * dim))

    def forward(self, feats, valid, octant, glob):
        x = self.mlp(feats)                                                   # [O,P,C]
        neg = torch.finfo(x.dtype).min
        def masked_max(m):
            y = torch.where(m[..., None], x, torch.full_like(x, neg)).amax(1)
            return torch.where(m.any(1)[:, None], y, torch.zeros_like(y))
        mean = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        pools = [masked_max(valid), mean] + [masked_max(valid & (octant == k)) for k in range(8)]
        out = self.out(torch.cat(pools + [glob.to(x.dtype)], -1))
        return out.view(len(x), self.tokens, self.dim)


class MaskedCrossBlock(nn.Module):
    """Boxer-style pre-norm cross-attention + feed-forward, with a key padding mask."""

    def __init__(self, dim, heads, mlp_mult=4):
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_k = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mlp_mult), nn.GELU(), nn.Linear(dim * mlp_mult, dim))

    def forward(self, x, y, key_mask):
        """x [B,Nq,D], y [B,Nk,D], key_mask [B,Nk] bool (True = attend; every row has one)."""
        B, Nq, D = x.shape
        q = self.to_q(self.norm_q(x)).view(B, Nq, self.heads, -1).transpose(1, 2)
        yk = self.norm_k(y)
        k = self.to_k(yk).view(B, y.shape[1], self.heads, -1).transpose(1, 2)
        v = self.to_v(yk).view(B, y.shape[1], self.heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        x = x + self.to_out(out.transpose(1, 2).reshape(B, Nq, D))
        return x + self.ff(x)


class Memory3DState:
    """Per-clip / per-stream memory: a list of frame entries (bounded to ``max_entries``)."""

    def __init__(self, max_entries=64):
        self.entries, self.max_entries = [], int(max_entries)

    def __len__(self):
        return len(self.entries)

    def add(self, entry):
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)


class Memory3D(nn.Module):
    KINDS = ('null', 'box', 'appearance', 'geometry', 'scene')

    def __init__(self, mode, *, dim=768, token_dim=256, depth=2, max_frames=8, point_budget=256,
                 geometry_tokens=4, scene_grid=4, max_entries=64, geo_width=512, geo_tokens=16):
        super().__init__()
        if mode not in MODES[1:]:
            raise ValueError(f'unknown 3D memory mode {mode!r}')
        self.mode, self.dim = mode, dim
        self.use_points, self.use_scene = mode in ('points', 'scene'), mode == 'scene'
        self.max_frames, self.point_budget, self.max_entries = int(max_frames), int(point_budget), int(max_entries)
        self.scene_grid = int(scene_grid)
        n_box = 3 * (1 + 2 * FOURIER_FREQS) + 3 + 6 + 4 + 1
        self.box_mlp = nn.Sequential(nn.Linear(n_box, dim), nn.GELU(), nn.Linear(dim, dim))
        self.h_proj = nn.Linear(token_dim, dim)
        self.enc_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.kind = nn.Embedding(len(self.KINDS), dim)
        self.time_proj = nn.Linear(dim, dim)
        self.anchor_proj = nn.Linear(6, dim)
        if self.use_points:
            self.points = PointTokenEncoder(dim, tokens=geometry_tokens)
        self.use_geo, self.geo_tokens = mode == 'geo', int(geo_tokens)
        if self.use_geo:
            self.geo_proj = nn.Sequential(nn.LayerNorm(geo_width), nn.Linear(geo_width, dim))
            self.geo_pos = nn.Linear(3 * (1 + 2 * FOURIER_FREQS), dim)
        if self.use_scene:
            self.scene_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
            self.scene_pos = nn.Parameter(torch.zeros(scene_grid * scene_grid, dim))
            nn.init.normal_(self.scene_pos, std=0.02)
        self.blocks = nn.ModuleList([MaskedCrossBlock(dim, dim // 64) for _ in range(depth)])
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.teacher_prob = 0.0          # set during training by Memory3DTeacherSchedule

    def new_state(self):
        return Memory3DState(self.max_entries)

    # ------------------------------------------------------------------ write
    def write(self, state, t, *, h, boxes, anchors, quality, present, tokens, depth, mask_logits, K,
              patch, gt=None, geo=None):
        """Store frame t. h [O,token_dim] lift output; boxes [O,10] decoded 3D boxes; anchors [O,4]
        normalised xyxy; quality [O] prob; present [O] bool; tokens [N,dim] the frame's lift
        encoding; depth [fH,fW] input patch depth (<=0 missing); mask_logits [O,1,H,W]; K [3,3];
        gt optional (boxes3d [O,10], valid [O]) for teacher forcing; geo (mode 'geo') the frame's v4 geometry
        branch output: feats [O,P,C] PointNet++ tokens, xyz [O,P,3] their camera-frame positions (metres), has [O]."""
        boxes = boxes.detach().float()
        if gt is not None and self.training and self.teacher_prob > 0:
            gt_boxes, gt_valid = gt
            swap = gt_valid.bool() & (torch.rand(len(boxes), device=boxes.device) < self.teacher_prob)
            boxes = torch.where(swap[:, None], gt_boxes.to(boxes), boxes)
        anchors = anchors.detach().float()
        fH, fW = depth.shape[-2:]
        frac = F.adaptive_avg_pool2d((mask_logits.detach()[:, :1] > 0).float(), (fH, fW))[:, 0]   # [O,fH,fW]
        dt = tokens.dtype
        w = frac.reshape(len(frac), -1).to(dt)
        pooled = (w @ tokens) / w.sum(1, keepdim=True).clamp_min(1e-6)                       # [O,dim]
        obj = [self.box_mlp(box_features(boxes, anchors, quality.detach()).to(dt)) + self.kind.weight[1],
               self.h_proj(h.to(dt)) + self.enc_proj(pooled) + self.kind.weight[2]]
        valid = [present, present]
        if self.use_points:
            feats, pvalid, octant, glob, has_points = object_points(
                frac, depth, K, patch, boxes, self.point_budget, jitter=self.training)
            geo = self.points(feats.to(dt), pvalid, octant, glob) + self.kind.weight[3]
            obj += list(geo.unbind(1))
            valid += [present & has_points] * geo.shape[1]
        if self.use_geo and geo is not None:
            M = min(self.geo_tokens, geo['feats'].shape[1])
            pos = box_frame_coords(geo['xyz'][:, :M].float(), boxes).clamp(-2., 2.)       # [O,M,3] in the stored box
            g = self.geo_proj(geo['feats'][:, :M].to(dt)) + self.geo_pos(torch.cat([pos, fourier(pos)], -1).to(dt))
            obj += list((g + self.kind.weight[3]).unbind(1))
            valid += [present & geo['has'].bool()] * M
        entry = dict(t=int(t), tokens=torch.stack(obj, 1), valid=torch.stack(valid, 1), anchors=anchors)
        if self.use_scene:
            grid = tokens.reshape(fH, fW, -1).permute(2, 0, 1)[None]
            scene = F.adaptive_avg_pool2d(grid.float(), self.scene_grid)[0].flatten(1).t().to(dt)   # [S,dim]
            entry['scene'] = self.scene_proj(scene) + self.scene_pos.to(dt) + self.kind.weight[4]
        state.add(entry)

    # ------------------------------------------------------------------ read
    def has_memory(self, state):
        return state is not None and len(state) > 0

    def read(self, query, state, t, anchors):
        """query [O,dim] lift queries of frame t; anchors [O,4] normalised xyxy. Returns query + memory."""
        entries = state.entries
        O, dt = len(query), query.dtype
        written = torch.stack([e['valid'][:, 0] for e in entries])                           # [E,O]
        after = written.flip(0).long().cumsum(0).flip(0)                                     # written entries at or after e
        keep = written & (after <= self.max_frames)                                          # last max_frames per object
        anchors = anchors.detach().float()
        size = (anchors[:, 2:] - anchors[:, :2]).clamp_min(1e-4)
        keys, masks = [self.kind.weight[0].to(dt).expand(O, 1, -1)], [torch.ones(O, 1, dtype=torch.bool, device=query.device)]
        for i, e in enumerate(entries):
            gap = torch.full((1,), float(t - e['t']), device=query.device)
            time = self.time_proj(sine_embed(gap / self.max_frames, self.dim).to(dt))        # [1,dim]
            a = e['anchors']
            delta = torch.cat([a - anchors, ((a[:, 2:] - a[:, :2]).clamp_min(1e-4) / size).log()], -1)
            keys.append(e['tokens'] + time[:, None] + self.anchor_proj(delta.to(dt))[:, None])
            masks.append(e['valid'] & keep[i][:, None])
        if self.use_scene:
            for e in entries[-self.max_frames:]:
                gap = torch.full((1,), float(t - e['t']), device=query.device)
                time = self.time_proj(sine_embed(gap / self.max_frames, self.dim).to(dt))
                keys.append((e['scene'] + time)[None].expand(O, -1, -1))
                masks.append(torch.ones(O, e['scene'].shape[0], dtype=torch.bool, device=query.device))
        y, m = torch.cat(keys, 1), torch.cat(masks, 1)
        x = query[:, None]
        for block in self.blocks:
            x = block(x, y, m)
        return query + self.out(x[:, 0] - query)


class Memory3DTeacherSchedule:
    """Lightning callback: teacher_prob = start * max(0, 1 - step / (fraction * total steps))."""

    def __init__(self, start=0.5, fraction=0.3):
        self.start, self.fraction = float(start), float(fraction)

    def _set(self, trainer, pl_module):
        total = max(1, int(getattr(trainer, 'estimated_stepping_batches', 1) or 1))
        p = self.start * max(0.0, 1.0 - trainer.global_step / max(1.0, self.fraction * total))
        for module in pl_module.modules():
            if isinstance(module, Memory3D):
                module.teacher_prob = p

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._set(trainer, pl_module)


def teacher_schedule_callback(start=0.5, fraction=0.3):
    """The schedule as a lightning Callback subclass instance (lightning imported lazily)."""
    from lightning.pytorch.callbacks import Callback

    class _Schedule(Memory3DTeacherSchedule, Callback):
        pass
    return _Schedule(start, fraction)
