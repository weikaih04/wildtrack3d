"""v4 3D context of the Boxer readout (``UnifiedLift3D.ctx3d``, design "v4").

Three parts, each off by default and zero-initialised where it touches the v3 path, all read by a tracked object's
query before the image cross-attention (detector queries are unchanged):

- geometry ('pointnet2', UNIFIED_GEO_POINTS): the object's point cloud from the full-resolution depth map inside its
  predicted mask (eroded by one mask pixel against edge bleeding; the uneroded mask when too few cells remain).
  ``n_points`` points (random cells + sub-pixel offsets in training, a fixed hash order in eval; repeated when the
  object has fewer cells), back-projected with the input-pixel K, centred on the median point and divided by the
  median distance to it. Per point: the readout encoding token of its 72x72 cell. A pure-torch PointNet++ MSG
  encoder (GenPose++'s Pointnet2ClsMSGFus layout: three set-abstraction levels 512 / 256 / 128 centres, two radii
  each, the image feature concatenated at every level; first-N centres instead of farthest point sampling,
  k nearest within the radius instead of ball query, LayerNorm instead of BatchNorm, radii in units of the object
  scale) gives 128 point tokens + 1 global token (scale, distance, ray direction) per object. The query reads them
  with two cross-attention blocks whose output projection is zero-initialised.
- rotation / size prior ('residual', UNIFIED_ROT_PRIOR): the memory keeps each object's last predicted rotation
  and size (or, in training, the GT of that frame perturbed by a random rotation |N(0, sigma)| and with
  probability p_flip a 90/180/270 degree turn about a box axis). With a prior the query gets
  MLP(rotation, log size, frame gap, quality) (zero-init) and the regression becomes R_t = dR R_prev,
  size_t = size_prev exp(d): dR from MLP(readout feature, 6D of R_abs R_prev^T, gap) added to the identity 6D,
  d from MLP(readout feature, gap), both zero-initialised, so with a prior the first prediction is the prior.
  The result is written back into the regression as the coder encodes it (6D rotation, log size; angular sizes
  use the frame's own depth, detached), so every loss and decoding is unchanged. Without a prior (first frame,
  single images) the head regresses the absolute pose as before.
  'refine' anchors on the frame's own absolute prediction instead: R_t = dR R_abs, size_t = size_abs exp(d), dR from
  MLP(readout feature, 6D of R_prev R_abs^T, gap), d from MLP(readout feature, log size_prev - log size_abs, gap),
  both zero-initialised, so the head starts as the absolute head and learns how far to move towards the prior.
  ('residual' starts as a copy of the prior: S2 v4 epoch 1 doubled the rotation error with it, 2026-10-28.)
- geometry memory (UNIFIED_GEO_MEMORY=1, needs geometry): every written frame keeps ``mem_tokens`` of the object's
  point tokens with their positions in that frame's stored box (the box the prior holds), so the current point
  tokens (camera frame) cross-attend to them (registration blocks, zero-init) and the query reads both.

The memory is written after each tracked frame (tracker_branch), read on later frames of the same stream.
"""
from __future__ import annotations

import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from wilddet3d.ops.rotation import axis_angle_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix

from .memory3d import MaskedCrossBlock, box_frame_coords, fourier, quat_to_matrix, sine_embed

GEO_MODES = ('off', 'pointnet2')
PRIOR_MODES = ('off', 'residual', 'refine')
POINT_FEAT = 128
# (centres, radii in object-scale units, neighbours, MLP widths per radius); output widths 192 / 384 / 512
SA_LEVELS = ((512, (0.25, 0.5), (16, 32), ((64, 64, 64), (64, 64, 128))),
             (256, (0.5, 1.0), (16, 32), ((128, 128, 128), (128, 128, 256))),
             (128, (1.0, 2.0), (16, 32), ((256, 256, 256), (256, 256, 256))))
POS_FREQS = 6
GAP_DIM = 16
IDENTITY_6D = (1., 0., 0., 0., 1., 0.)
KINDS = ('null', 'point', 'global', 'memory')


def _zero(linear):
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


def _mlp(widths):
    layers = []
    for a, b in zip(widths[:-1], widths[1:]):
        layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
    return nn.Sequential(*layers)


def _gather(x, idx):
    """x [Q,P,C], idx [Q,...] -> [Q,...,C]."""
    Q = x.shape[0]
    flat = idx.reshape(Q, -1)
    out = x.gather(1, flat[..., None].expand(-1, -1, x.shape[-1]))
    return out.reshape(*idx.shape, x.shape[-1])


def _hash01(n, device):
    """Fixed pseudo-random order of n cells (eval sampling), in [0, 1)."""
    i = torch.arange(n, device=device, dtype=torch.int64)
    return ((i * 2654435761 + 12345) % 4294967296).float() / 4294967296.


def posenc(x):
    """[..., 3] -> [..., 3 + 3 * 2 * POS_FREQS]."""
    return torch.cat([x.float(), fourier(x.float() / 4, POS_FREQS)], -1)


def matrix_to_quat(R):
    from vis4d.op.geometry.rotation import matrix_to_quaternion
    return matrix_to_quaternion(R)


def sample_object_points(depth_map, image_index, masks, K, image_hw, n_points=1024, min_cells=16, jitter=False):
    """Each object's point cloud from the full-resolution depth inside its mask.

    depth_map [B,1,Hd,Wd] metres (<=0 none); image_index [Q]; masks [Q,h,w] logits (>0 inside) or bool at any
    resolution of the input image; K [B,3,3] input-pixel intrinsics; image_hw the input size. Returns xyz [Q,P,3]
    camera metres, uv [Q,P,2] input pixels and has [Q] (at least ``min_cells`` mask cells with depth)."""
    Q, h, w = masks.shape
    H, W = image_hw
    Hd, Wd = depth_map.shape[-2:]
    dev = masks.device
    m = (masks if masks.dtype == torch.bool else masks > 0).float()[:, None]
    inside = m[:, 0] > 0.5
    eroded = (-F.max_pool2d(-m, 3, 1, 1))[:, 0] > 0.5
    rows = ((torch.arange(h, device=dev) + 0.5) / h * Hd).long().clamp(max=Hd - 1)
    cols = ((torch.arange(w, device=dev) + 0.5) / w * Wd).long().clamp(max=Wd - 1)
    centre_depth = depth_map[:, 0].float()[:, rows][:, :, cols][image_index]               # [Q,h,w]
    ok = centre_depth > 0
    cand = eroded & ok
    cand = torch.where((cand.flatten(1).sum(1) >= min_cells)[:, None, None], cand, inside & ok).flatten(1)
    n = cand.sum(1)
    has = n >= min_cells
    score = torch.rand(Q, h * w, device=dev) if jitter else _hash01(h * w, dev)[None].expand(Q, -1)
    score = torch.where(cand, score, torch.full_like(score, -1.))
    top = score.topk(min(n_points, h * w), dim=1).indices                                   # candidates first
    j = torch.arange(n_points, device=dev)[None] % n.clamp_min(1)[:, None]
    cell = top.gather(1, j)                                                                  # [Q,P]
    cy, cx = (cell // w).float(), (cell % w).float()
    off = torch.rand(Q, n_points, 2, device=dev) if jitter else torch.full((Q, n_points, 2), 0.5, device=dev)
    v, u = (cy + off[..., 0]) / h * H, (cx + off[..., 1]) / w * W
    r = (v / H * Hd).long().clamp(0, Hd - 1)
    c = (u / W * Wd).long().clamp(0, Wd - 1)
    z = depth_map[:, 0].float()[image_index[:, None], r, c]
    z = torch.where(z > 0, z, centre_depth.flatten(1).gather(1, cell))
    Kq = K.float()[image_index]
    x = (u - Kq[:, None, 0, 2]) / Kq[:, None, 0, 0] * z
    y = (v - Kq[:, None, 1, 2]) / Kq[:, None, 1, 1] * z
    xyz = torch.stack([x, y, z], -1) * has[:, None, None].float()
    return xyz, torch.stack([u, v], -1), has


def normalise_points(xyz):
    """(centred / scaled xyz, centre [Q,3] = median point, scale [Q] = median distance to it)."""
    centre = xyz.median(dim=1).values
    rel = xyz - centre[:, None]
    scale = rel.norm(dim=-1).median(dim=1).values.clamp_min(1e-3)
    return rel / scale[:, None, None], centre, scale


class SetAbstractionMSG(nn.Module):
    """One PointNet++ multi-scale set abstraction level (centres = the first ``npoint`` points)."""

    def __init__(self, npoint, radii, nsamples, in_dim, widths):
        super().__init__()
        self.npoint, self.radii, self.nsamples = npoint, tuple(radii), tuple(nsamples)
        self.branches = nn.ModuleList(_mlp((in_dim + 3,) + tuple(w)) for w in widths)
        self.out_dim = sum(w[-1] for w in widths)

    def forward(self, xyz, feats):
        S = min(self.npoint, xyz.shape[1])
        centres = xyz[:, :S]
        d2 = torch.cdist(centres.float(), xyz.float()).pow(2)                                 # [Q,S,P]
        out = []
        for radius, k, mlp in zip(self.radii, self.nsamples, self.branches):
            k = min(k, xyz.shape[1])
            dk, idx = d2.topk(k, dim=-1, largest=False)
            idx = torch.where(dk <= radius * radius, idx, idx[..., :1])                      # pad with the nearest
            rel = (_gather(xyz, idx) - centres[:, :, None]) / radius
            h = torch.cat([rel.to(feats.dtype), _gather(feats, idx)], -1)
            out.append(mlp(h).amax(2))
        return centres, torch.cat(out, -1)


class PointNet2Tokens(nn.Module):
    """PointNet++ MSG (image feature fused at every level) -> per-centre features of the last level."""

    def __init__(self, point_feat=POINT_FEAT, levels=SA_LEVELS):
        super().__init__()
        self.levels = nn.ModuleList()
        prev = 0
        for npoint, radii, nsamples, widths in levels:
            sa = SetAbstractionMSG(npoint, radii, nsamples, prev + point_feat, widths)
            self.levels.append(sa)
            prev = sa.out_dim
        self.out_dim = prev

    def forward(self, xyz, image_feats):
        feats = image_feats
        for i, sa in enumerate(self.levels):
            if i:
                feats = torch.cat([feats, image_feats[:, :xyz.shape[1]]], -1)
            xyz, feats = sa(xyz, feats)
        return xyz, feats


class Context3DState:
    """Per-stream memory: frame entries (prior + optional geometry), bounded to ``max_entries``."""

    def __init__(self, max_entries=64):
        self.entries, self.max_entries = [], int(max_entries)

    def __len__(self):
        return len(self.entries)

    def add(self, entry):
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)


class Context3DStep:
    """One tracked frame: the stream state and frame index lift() reads; lift() leaves the geometry for write()."""

    def __init__(self, state, t):
        self.state, self.t = state, int(t)
        self.geo = None


class Context3D(nn.Module):
    def __init__(self, *, dim=768, token_dim=256, geo='off', prior='off', geo_memory=False, n_points=1024,
                 mem_tokens=32, max_frames=8, prior_noise=(0.5, 10.0, 0.1), read_depth=2):
        super().__init__()
        if geo not in GEO_MODES:
            raise ValueError(f'geometry must be one of {GEO_MODES}, not {geo!r}')
        if prior not in PRIOR_MODES:
            raise ValueError(f'rotation prior must be one of {PRIOR_MODES}, not {prior!r}')
        if geo_memory and geo == 'off':
            raise ValueError('the geometry memory needs the geometry tokens (UNIFIED_GEO_POINTS)')
        if len(prior_noise) == 3:
            prior_noise = (*prior_noise, 0.0)
        if (len(prior_noise) != 4 or not 0 <= prior_noise[0] <= 1 or prior_noise[1] < 0 or not 0 <= prior_noise[2] <= 1
                or prior_noise[3] < 0):
            raise ValueError(f'prior_noise = (P(GT prior), sigma degrees, P(flip)[, sigma log size]), not {prior_noise}')
        self.dim, self.geo_on, self.prior_on, self.geo_memory = dim, geo != 'off', prior != 'off', bool(geo_memory)
        self.n_points, self.mem_tokens, self.max_frames = int(n_points), int(mem_tokens), int(max_frames)
        self.prior_noise = tuple(float(x) for x in prior_noise)
        self.prior_mode = prior
        # inference-only ablation (UNIFIED_CTX3D_EVAL_OFF=prior,memory,geo): skip reading those parts in eval mode
        self.eval_off = {x for x in os.environ.get('UNIFIED_CTX3D_EVAL_OFF', '').split(',') if x}
        if not self.eval_off <= {'prior', 'memory', 'geo'}:
            raise ValueError(f'UNIFIED_CTX3D_EVAL_OFF takes prior / memory / geo, not {sorted(self.eval_off)}')
        heads = max(1, dim // 64)
        if self.geo_on:
            self.feat_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, POINT_FEAT))
            self.encoder = PointNet2Tokens()
            width = self.encoder.out_dim
            self.tok_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
            self.pos_cur = nn.Linear(3 + 6 * POS_FREQS, dim)
            self.glob_proj = nn.Sequential(nn.LayerNorm(width + 5), nn.Linear(width + 5, dim))
            self.kind = nn.Embedding(len(KINDS), dim)
            self.read_blocks = nn.ModuleList(MaskedCrossBlock(dim, heads) for _ in range(read_depth))
            self.read_out = _zero(nn.Linear(dim, dim))
        if self.geo_memory:
            self.pos_mem = nn.Linear(3 + 6 * POS_FREQS, dim)
            self.time_proj = nn.Linear(dim, dim)
            self.reg_blocks = nn.ModuleList(MaskedCrossBlock(dim, heads) for _ in range(read_depth))
            for block in self.reg_blocks:          # start as the identity: the current tokens are unchanged
                _zero(block.to_out)
                _zero(block.ff[-1])
        if self.prior_on:
            n = 6 + 3 + GAP_DIM + 1
            self.prior2emb = nn.Sequential(nn.Linear(n, dim), nn.GELU(), _zero(nn.Linear(dim, dim)))
            self.drot = nn.Sequential(nn.Linear(token_dim + 6 + GAP_DIM, token_dim), nn.GELU(),
                                      _zero(nn.Linear(token_dim, 6)))
            size_in = token_dim + GAP_DIM + (3 if prior == 'refine' else 0)
            self.dsize = nn.Sequential(nn.Linear(size_in, token_dim), nn.GELU(),
                                       _zero(nn.Linear(token_dim, 3)))
            self.register_buffer('identity6d', torch.tensor(IDENTITY_6D), persistent=False)

    def new_state(self):
        return Context3DState()

    def _gap(self, gap):
        return sine_embed(gap.float() / self.max_frames, GAP_DIM)

    # ------------------------------------------------------------------ geometry
    def geometry(self, enc, depth_map, image_index, masks, K, image_hw):
        """Point tokens of each object. enc [B,N,dim] readout encoding (square grid). Returns a dict: tokens
        [Q,1+S,dim] (global first), valid [Q,1+S], feats [Q,S,C] / xyz [Q,S,3] (camera metres) of the last-level
        centres, has [Q]."""
        xyz, uv, has = sample_object_points(depth_map, image_index, masks, K, image_hw, self.n_points,
                                            jitter=self.training)
        unit, centre, scale = normalise_points(xyz)
        B, N, _ = enc.shape
        g = int(round(N ** 0.5))
        H, W = image_hw
        cell = ((uv[..., 1] / H * g).long().clamp(0, g - 1) * g + (uv[..., 0] / W * g).long().clamp(0, g - 1))
        feats = self.feat_proj(enc.reshape(B * N, -1)[image_index[:, None] * N + cell])     # [Q,P,128]
        centres, f = self.encoder(unit.to(feats.dtype), feats)
        dt = f.dtype
        tokens = self.tok_proj(f) + self.pos_cur(posenc(centres).to(dt)) + self.kind.weight[1]
        dist = centre.norm(dim=-1).clamp_min(1e-3)
        glob = torch.cat([f.amax(1), scale.log()[:, None].to(dt), dist.log()[:, None].to(dt),
                          (centre / dist[:, None]).to(dt)], -1)
        glob = self.glob_proj(glob) + self.kind.weight[2]
        tokens = torch.cat([glob[:, None], tokens], 1)
        valid = has[:, None].expand(-1, tokens.shape[1])
        metres = centre[:, None] + centres.float() * scale[:, None, None]
        return dict(tokens=tokens, valid=valid, feats=f, xyz=metres, has=has)

    def memory_keys(self, state, t, Q):
        """Memory point tokens [Q,M,dim] and validity of the last ``max_frames`` written frames, or None."""
        if state is None or not self.geo_memory or (not self.training and 'memory' in self.eval_off):
            return None
        toks, masks = [], []
        for e in state.entries[-self.max_frames:]:
            gap = t - e['t']
            if 'geo_feats' not in e or not 0 < gap <= self.max_frames or len(e['present']) != Q:
                continue
            f = e['geo_feats']
            time = self.time_proj(sine_embed(f.new_full((1,), gap / self.max_frames), self.dim).to(f.dtype))
            toks.append(self.tok_proj(f) + self.pos_mem(posenc(e['geo_box']).to(f.dtype)) + self.kind.weight[3] + time)
            masks.append(e['geo_valid'] & e['present'][:, None])
        if not toks:
            return None
        return torch.cat(toks, 1), torch.cat(masks, 1)

    def read(self, query, geo, memory):
        """query [Q,dim] + cross-attention to [null | current point tokens (registered to the memory) | memory]."""
        if not self.training and 'geo' in self.eval_off:     # ablation: the whole 3D-context read off
            return query
        Q, dt = len(query), query.dtype
        keys = [self.kind.weight[0].to(dt).expand(Q, 1, -1)]
        masks = [torch.ones(Q, 1, dtype=torch.bool, device=query.device)]
        if memory is not None:
            mem, mem_valid = memory[0].to(dt), memory[1]
        if geo is not None:
            cur = geo['tokens'].to(dt)
            if memory is not None:
                reg_keys = torch.cat([keys[0], mem], 1)
                reg_mask = torch.cat([masks[0], mem_valid], 1)
                for block in self.reg_blocks:
                    cur = block(cur, reg_keys, reg_mask)
            keys.append(cur)
            masks.append(geo['valid'])
        if memory is not None:
            keys.append(mem)
            masks.append(mem_valid)
        y, m = torch.cat(keys, 1), torch.cat(masks, 1)
        x = query[:, None]
        for block in self.read_blocks:
            x = block(x, y, m)
        return query + self.read_out(x[:, 0] - query)

    # ------------------------------------------------------------------ prior
    def prior(self, state, t, Q, device):
        """Each object's most recent stored rotation / size within ``max_frames``: dict(R [Q,3,3], dims [Q,3] metres,
        gap [Q], quality [Q], has [Q]), or None when no object has one."""
        if state is None or not self.prior_on or (not self.training and 'prior' in self.eval_off):
            return None
        R = torch.eye(3, device=device).expand(Q, 3, 3)
        dims = torch.ones(Q, 3, device=device)
        gap, quality = torch.zeros(Q, device=device), torch.zeros(Q, device=device)
        has = torch.zeros(Q, dtype=torch.bool, device=device)
        for e in state.entries:                                    # chronological: later entries override
            g = t - e['t']
            if not 0 < g <= self.max_frames or len(e['present']) != Q:
                continue
            ok = e['present']
            R = torch.where(ok[:, None, None], e['R'], R)
            dims = torch.where(ok[:, None], e['dims'], dims)
            gap = torch.where(ok, torch.full_like(gap, float(g)), gap)
            quality = torch.where(ok, e['quality'], quality)
            has = has | ok
        if not bool(has.any()):
            return None
        return dict(R=R, dims=dims, gap=gap, quality=quality, has=has)

    def prior_embedding(self, prior, dtype):
        feats = torch.cat([matrix_to_rotation_6d(prior['R']), prior['dims'].clamp_min(1e-3).log(),
                           self._gap(prior['gap']), prior['quality'][:, None]], -1)
        return self.prior2emb(feats.to(dtype)) * prior['has'][:, None].to(dtype)

    def residual(self, reg, out, prior, K, box_coder):
        """reg [Q,12] (coder units) -> rotation dR R_prev and size size_prev exp(d) for objects with a prior
        ('refine': dR R_abs and size_abs exp(d))."""
        if self.prior_mode == 'refine':
            return self._refine(reg, out, prior, K, box_coder)
        has, R_prev = prior['has'], prior['R'].float()
        dt = out.dtype
        gapf = self._gap(prior['gap'])
        R_abs = rotation_6d_to_matrix(reg[:, 6:12].float())
        rel = matrix_to_rotation_6d(R_abs @ R_prev.transpose(-1, -2))
        d6 = self.identity6d + self.drot(torch.cat([out, rel.to(dt), gapf.to(dt)], -1)).float()
        rot6 = matrix_to_rotation_6d(rotation_6d_to_matrix(d6) @ R_prev)
        log_dims = prior['dims'].float().clamp_min(1e-3).log() + self.dsize(torch.cat([out, gapf.to(dt)], -1)).float()
        dims = log_dims * box_coder.dim_scale
        if getattr(box_coder, 'angular_dims', False):
            from wilddet3d.head.coder_3d import ANGULAR_REF
            z = (reg[:, 2].float() / box_coder.depth_scale).exp().detach()
            f = torch.sqrt(K[:, 0, 0].float() * K[:, 1, 1].float()) / ANGULAR_REF
            dims = dims + box_coder.dim_scale * (f / z).log()[:, None]
        new = torch.cat([reg[:, :3], dims.to(reg.dtype), rot6.to(reg.dtype)], 1)
        return torch.where(has[:, None], new, reg)

    def _refine(self, reg, out, prior, K, box_coder):
        has, R_prev = prior['has'], prior['R'].float()
        dt = out.dtype
        gapf = self._gap(prior['gap'])
        R_abs = rotation_6d_to_matrix(reg[:, 6:12].float())
        rel = matrix_to_rotation_6d(R_prev @ R_abs.transpose(-1, -2))
        d6 = self.identity6d + self.drot(torch.cat([out, rel.to(dt), gapf.to(dt)], -1)).float()
        rot6 = matrix_to_rotation_6d(rotation_6d_to_matrix(d6) @ R_abs)
        log_abs = reg[:, 3:6].float() / box_coder.dim_scale                  # metres, unless angular
        if getattr(box_coder, 'angular_dims', False):
            from wilddet3d.head.coder_3d import ANGULAR_REF
            z = (reg[:, 2].float() / box_coder.depth_scale).exp().detach()
            f = torch.sqrt(K[:, 0, 0].float() * K[:, 1, 1].float()) / ANGULAR_REF
            log_abs = log_abs - (f / z).log()[:, None]
        dlog = prior['dims'].float().clamp_min(1e-3).log() - log_abs
        d = self.dsize(torch.cat([out, dlog.to(dt), gapf.to(dt)], -1)).float()
        dims = reg[:, 3:6].float() + box_coder.dim_scale * d
        new = torch.cat([reg[:, :3], dims.to(reg.dtype), rot6.to(reg.dtype)], 1)
        return torch.where(has[:, None], new, reg)

    # ------------------------------------------------------------------ write
    def _training_prior(self, R, dims, gt):
        """Training: per object with GT, with P(GT prior) its GT box (the equivalent representative nearest to the
        prediction) turned by a random rotation of angle |N(0, sigma)| and its size scaled by exp(N(0, sigma_size))
        per axis (without it the head learns to copy a GT size and keeps the first frame's size at test, S2 v4
        2026-10-28: ASE flat over epochs 1-2); then with P(flip) a 90/180/270 degree turn
        about a random box axis (a wrong prior the image has to overrule)."""
        p_gt, sigma, p_flip, sigma_size = (*self.prior_noise, 0.0)[:4]
        O, dev = len(R), R.device
        if gt is not None and p_gt > 0:
            from wilddet3d.data.rotation_continuity import equivalent_boxes
            gt_boxes, gt_valid = gt
            gt_boxes = gt_boxes.to(dev).float()
            use = gt_valid.to(dev).bool() & (torch.rand(O, device=dev) < p_gt)
            if bool(use.any()):
                cands = torch.stack([equivalent_boxes(gt_boxes, j) for j in range(4)])            # [4,O,10]
                Rc = quat_to_matrix(cands[..., 6:])
                best = (Rc * R[None]).sum((-1, -2)).argmax(0)
                pick = cands[best, torch.arange(O, device=dev)]
                axis = F.normalize(torch.randn(O, 3, device=dev), dim=-1)
                angle = torch.randn(O, device=dev).abs() * math.radians(sigma)
                Rg = axis_angle_to_matrix(axis * angle[:, None]) @ quat_to_matrix(pick[:, 6:])
                R = torch.where(use[:, None, None], Rg, R)
                gt_dims = pick[:, 3:6] * (torch.randn(O, 3, device=dev) * sigma_size).exp()
                dims = torch.where(use[:, None], gt_dims, dims)
        if p_flip > 0:
            flip = torch.rand(O, device=dev) < p_flip
            if bool(flip.any()):
                axis = F.one_hot(torch.randint(0, 3, (O,), device=dev), 3).float()
                angle = torch.randint(1, 4, (O,), device=dev).float() * (math.pi / 2)
                R = torch.where(flip[:, None, None], R @ axis_angle_to_matrix(axis * angle[:, None]), R)
        return R, dims

    def write(self, state, t, *, boxes, quality, present, step=None, gt=None):
        """Store frame t. boxes [O,10] the frame's predicted boxes in the regression's own representative (centre,
        W L H, wxyz; decoded with canonicalize=False); quality [O] prob; present [O] bool; step the frame's
        Context3DStep (geometry); gt (boxes3d [O,10], valid [O]) of this frame for the training prior."""
        boxes = boxes.detach().float()
        R, dims = quat_to_matrix(boxes[:, 6:]), boxes[:, 3:6].clamp_min(1e-3)
        if self.training and self.prior_on:      # the noisy training prior only exists for the prior
            R, dims = self._training_prior(R, dims, gt)
        entry = dict(t=int(t), R=R, dims=dims, quality=quality.detach().float(), present=present.bool())
        geo = None if step is None else step.geo
        if self.geo_memory and geo is not None:
            M = min(self.mem_tokens, geo['feats'].shape[1])
            stored = torch.cat([boxes[:, :3], dims, matrix_to_quat(R)], -1)
            entry.update(geo_feats=geo['feats'][:, :M],
                         geo_box=box_frame_coords(geo['xyz'][:, :M], stored).clamp(-2., 2.),
                         geo_valid=geo['has'][:, None].expand(-1, M))
        state.add(entry)
