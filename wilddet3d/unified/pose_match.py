"""Model-free relative 6D pose by cross-view token matching (PANY-style task on the unified model).

One clip = frame 0 (the anchor: the reference view whose object frame defines the pose) followed by
optional assist views and query frames (or consecutive video frames when tracking). For every frame the
3D readout encoding gives one token per 14 px cell of the 1008 canvas ([T, 72*72, dim], LingBot depth
and camera rays already inside). PoseMatchHead

1. takes the tokens of the object's cells in every frame (a cell is the object's if the object mask
   covers it), tags them anchor / other, and runs a small transformer over the tokens of ALL frames
   jointly (multi-view context, like VGGT's global attention but over object tokens only);
2. projects them to L2-normalised descriptors.

Matching a frame to the anchor is a softmax over the anchor's object cells plus a learned "no match"
(dustbin) logit; the loss is cross-entropy against ground-truth correspondences (``gt_correspondence``:
cell centre back-projected with GT depth, moved by the GT relative pose, projected into the anchor and
checked against the anchor's depth for visibility). At inference ``solve_relative_pose`` turns the
matches into 3D-3D pairs with depth (sensor or LingBot) and fits the anchor<-frame rigid transform
with weighted RANSAC + Umeyama.

Conventions: poses are object-in-camera (X_cam = R X_obj + t). The relative transform T_rel maps
frame-t camera points of the object to anchor camera points: X_a = R_rel X_t + t_rel, with
R_rel = R_a R_t^T, t_rel = t_a - R_rel t_t. Given the anchor's absolute pose, the frame's pose is
T_t = T_rel^{-1} T_a.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class PoseMatchHead(nn.Module):
    def __init__(self, in_dim=768, dim=256, desc_dim=128, layers=2, heads=8, max_tokens=1024, dustbin=1.0,
                 temperature=0.1):
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.frame_emb = nn.Parameter(torch.zeros(2, dim))           # 0 = anchor, 1 = any other frame
        nn.init.normal_(self.frame_emb, std=0.02)
        block = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, activation='gelu', batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.desc = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, desc_dim))
        self.dustbin = nn.Parameter(torch.tensor(float(dustbin)))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(temperature)))
        self.max_tokens = int(max_tokens)

    def select(self, cell_masks, generator=None):
        """Object cells per frame: list of LongTensor indices into the T x N token grid, at most
        max_tokens per frame (random subset in training, evenly strided at eval)."""
        out = []
        for m in cell_masks:
            idx = torch.nonzero(m.flatten(), as_tuple=False)[:, 0]
            if len(idx) > self.max_tokens:
                if self.training:
                    keep = torch.randperm(len(idx), generator=generator, device='cpu')[:self.max_tokens].to(idx.device)
                    idx = idx[keep.sort().values]
                else:
                    idx = idx[torch.linspace(0, len(idx) - 1, self.max_tokens, device=idx.device).round().long()]
            out.append(idx)
        return out

    def forward(self, tokens, cell_masks, generator=None):
        """tokens [T, N, in_dim]; cell_masks [T, fh, fw] bool (object cells). Returns dict(indices: list[T] of
        [M_t] cell ids, desc: list[T] of [M_t, desc_dim] unit descriptors, dustbin, temperature)."""
        T = tokens.shape[0]
        indices = self.select(cell_masks, generator)
        x = self.in_proj(tokens)
        parts, frame_of = [], []
        for t, idx in enumerate(indices):
            parts.append(x[t, idx] + self.frame_emb[0 if t == 0 else 1])
            frame_of.append(torch.full((len(idx),), t, device=x.device, dtype=torch.long))
        seq = torch.cat(parts, 0)[None]                                  # [1, sum M, dim]: all frames jointly
        if seq.shape[1]:
            seq = self.blocks(seq)
        desc = F.normalize(self.desc(seq[0]).float(), dim=-1)
        splits = [len(i) for i in indices]
        return dict(indices=indices, desc=list(desc.split(splits, 0)), dustbin=self.dustbin,
                    temperature=self.log_temperature.exp(), num_frames=T)

    @staticmethod
    def scores(out, t, a=0):
        """[M_t, M_a + 1] matching logits of frame t's cells against frame a's cells (+ dustbin column)."""
        d_t, d_a = out['desc'][t], out['desc'][a]
        s = d_t @ d_a.T / out['temperature']
        return torch.cat([s, out['dustbin'].to(s.dtype).expand(len(s), 1)], 1)


def cell_masks_from(masks, grid=72, min_fraction=0.25):
    """[T, H, W] bool/float masks (or logits > 0) -> [T, grid, grid] cells whose area is >= min_fraction object."""
    m = masks.float() if masks.dtype == torch.bool else (masks > 0).float()
    return F.adaptive_avg_pool2d(m[:, None], grid)[:, 0] >= min_fraction


def cell_centers(grid, image_hw, device):
    """[grid*grid, 2] (u, v) pixel centres of the token cells."""
    H, W = image_hw
    v, u = torch.meshgrid((torch.arange(grid, device=device) + 0.5) * H / grid,
                          (torch.arange(grid, device=device) + 0.5) * W / grid, indexing='ij')
    return torch.stack([u.flatten(), v.flatten()], -1)


def cell_depth(depth, masks, grid=72):
    """Median-free robust cell depth: mean of valid (> 0) depth over the object's pixels in each cell.
    depth [T,1,H,W] metres (<= 0 invalid), masks [T,H,W] bool -> [T, grid*grid] (0 = none)."""
    valid = (depth[:, 0] > 0) & masks
    s = F.adaptive_avg_pool2d(torch.where(valid, depth[:, 0], torch.zeros_like(depth[:, 0]))[:, None], grid)[:, 0]
    n = F.adaptive_avg_pool2d(valid.float()[:, None], grid)[:, 0]
    return torch.where(n > 0, s / n.clamp_min(1e-9), torch.zeros_like(s)).flatten(1)


def backproject(uv, z, K):
    """uv [M,2] pixels, z [M] metres, K [3,3] -> [M,3] camera points."""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * z
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * z
    return torch.stack([x, y, z], -1)


def relative_pose(R_a, t_a, R_t, t_t):
    """Anchor <- frame transform of an object seen with poses (R_a, t_a) and (R_t, t_t)."""
    R = R_a @ R_t.transpose(-1, -2)
    return R, t_a - (R @ t_t[..., None])[..., 0]


@torch.no_grad()
def gt_correspondence(out, t, depth, masks, K, R_rel, t_rel, image_hw, grid=72, a=0, rel_tol=0.03, abs_tol=0.01):
    """Target anchor slot for every selected cell of frame t: index into out['indices'][a] (the matching
    anchor cell), len(anchor cells) for the dustbin (occluded / outside the anchor's object), -1 = ignore
    (no GT depth at the cell). depth [T,1,H,W] GT metres, masks [T,H,W] bool GT, K [T,3,3]."""
    zc = cell_depth(depth, masks, grid)
    centers = cell_centers(grid, image_hw, depth.device)
    idx_t, idx_a = out['indices'][t], out['indices'][a]
    z = zc[t, idx_t]
    target = torch.full((len(idx_t),), -1, dtype=torch.long, device=depth.device)
    has = z > 0
    if not bool(has.any()):
        return target
    X = backproject(centers[idx_t], z.clamp_min(1e-6), K[t].float())
    Xa = X @ R_rel.float().T + t_rel.float()
    uv = torch.stack([Xa[:, 0] / Xa[:, 2] * K[a, 0, 0] + K[a, 0, 2], Xa[:, 1] / Xa[:, 2] * K[a, 1, 1] + K[a, 1, 2]], -1)
    H, W = image_hw
    col = (uv[:, 0] * grid / W).floor().long()
    row = (uv[:, 1] * grid / H).floor().long()
    inside = (Xa[:, 2] > 0) & (col >= 0) & (col < grid) & (row >= 0) & (row < grid)
    cell = (row.clamp(0, grid - 1) * grid + col.clamp(0, grid - 1))
    za = zc[a, cell]
    visible = inside & (za > 0) & ((za - Xa[:, 2]).abs() <= torch.maximum(rel_tol * Xa[:, 2], torch.full_like(za, abs_tol)))
    # position of the matched cell among the anchor's selected cells
    lookup = torch.full((grid * grid,), -1, dtype=torch.long, device=depth.device)
    lookup[idx_a] = torch.arange(len(idx_a), device=depth.device)
    slot = lookup[cell]
    matched = visible & (slot >= 0)
    target[has] = len(idx_a)                         # dustbin unless matched
    target[has & matched] = slot[has & matched]
    return target


def match_loss(out, targets_per_frame, frames=None):
    """Mean cross-entropy of frame->anchor matching over cells with a target (>= 0), summed over frames.
    targets_per_frame: {t: LongTensor} from gt_correspondence. Returns (loss, stats)."""
    total, count, correct, matched = 0., 0, 0, 0
    zero = out['desc'][0].sum() * 0 + out['dustbin'] * 0 + out['temperature'] * 0
    for t, target in targets_per_frame.items():
        if frames is not None and t not in frames:
            continue
        keep = target >= 0
        if not bool(keep.any()):
            continue
        logits = PoseMatchHead.scores(out, t)[keep]
        tgt = target[keep]
        total = total + F.cross_entropy(logits, tgt, reduction='sum')
        count += int(keep.sum())
        real = tgt < logits.shape[1] - 1
        matched += int(real.sum())
        correct += int((logits.argmax(1)[real] == tgt[real]).sum())
    loss = (total / max(count, 1)) if count else zero
    return loss + zero, dict(match_cells=count, match_real=matched, match_acc=correct / max(matched, 1))


def umeyama(src, dst, w=None):
    """Weighted rigid (no scale) fit dst ~ R src + t. src/dst [..., M, 3], w [..., M]."""
    if w is None:
        w = torch.ones(src.shape[:-1], device=src.device, dtype=src.dtype)
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    mu_s = (w[..., None] * src).sum(-2)
    mu_d = (w[..., None] * dst).sum(-2)
    cov = ((dst - mu_d[..., None, :]) * w[..., None]).transpose(-1, -2) @ (src - mu_s[..., None, :])
    U, _, Vh = torch.linalg.svd(cov)
    d = torch.sign(torch.det(U @ Vh))
    S = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = U @ S @ Vh
    return R, mu_d - (R @ mu_s[..., None])[..., 0]


@torch.no_grad()
def ransac_umeyama(src, dst, w=None, iters=512, thresh=0.01, generator=None):
    """Weighted RANSAC over 3-point minimal sets, then a weighted Umeyama refit on the inliers of the
    best hypothesis. Returns (R, t, inlier mask)."""
    M = len(src)
    if M < 3:
        raise ValueError('need >= 3 correspondences')
    w = torch.ones(M, device=src.device) if w is None else w.float().clamp_min(0)
    p = (w / w.sum()).cpu()
    picks = torch.multinomial(p.expand(iters, M), 3, replacement=False, generator=generator).to(src.device)
    R, t = umeyama(src[picks].double(), dst[picks].double())
    err = (torch.einsum('hij,mj->hmi', R, src.double()) + t[:, None] - dst.double()[None]).norm(dim=-1)
    score = ((err < thresh).double() * w.double()[None]).sum(1)
    best = int(score.argmax())
    inliers = err[best] < thresh
    if int(inliers.sum()) < 3:
        inliers = torch.ones_like(inliers)
    R, t = umeyama(src[inliers].double(), dst[inliers].double(), w[inliers].double())
    for _ in range(2):                                  # re-select inliers with the refit, refit again
        e = (src.double() @ R.T + t - dst.double()).norm(dim=-1)
        new = e < thresh
        if int(new.sum()) < 3 or torch.equal(new, inliers):
            break
        inliers = new
        R, t = umeyama(src[inliers].double(), dst[inliers].double(), w[inliers].double())
    return R.float(), t.float(), inliers


@torch.no_grad()
def solve_relative_pose(out, t, depth, K, image_hw, grid=72, a=0, min_prob=0.2, mutual=True, thresh=0.01,
                        iters=512, generator=None):
    """Anchor <- frame-t rigid transform from the matches. depth [T,1,H,W] metres used for the 3D points
    (sensor depth or LingBot's prediction; whole-cell valid mean). Returns dict(R, t, inliers, matches)
    or None when fewer than 3 usable matches."""
    logits = PoseMatchHead.scores(out, t, a)
    prob = logits.softmax(1)[:, :-1]
    conf, j = prob.max(1)
    keep = conf >= min_prob
    if mutual:
        back = PoseMatchHead.scores(out, a, t).softmax(1)[:, :-1].argmax(1)
        keep &= back[j] == torch.arange(len(j), device=j.device)
    zc = cell_depth(depth, torch.ones_like(depth[:, 0], dtype=torch.bool), grid)
    centers = cell_centers(grid, image_hw, depth.device)
    ct, ca = out['indices'][t][keep], out['indices'][a][j[keep]]
    zt, za = zc[t, ct], zc[a, ca]
    ok = (zt > 0) & (za > 0)
    if int(ok.sum()) < 3:
        return None
    src = backproject(centers[ct[ok]], zt[ok], K[t].float())
    dst = backproject(centers[ca[ok]], za[ok], K[a].float())
    R, tr, inliers = ransac_umeyama(src, dst, conf[keep][ok], iters=iters, thresh=thresh, generator=generator)
    return dict(R=R, t=tr, inliers=int(inliers.sum()), matches=int(ok.sum()))


def masked_points(depth, mask, K, max_points=4096, generator=None):
    """[M,3] camera points of the valid depth pixels inside mask (depth [H,W] metres, mask [H,W] bool),
    uniformly subsampled to at most max_points."""
    v, u = torch.nonzero(mask & (depth > 0), as_tuple=True)
    if len(v) > max_points:
        keep = torch.randperm(len(v), generator=generator)[:max_points].to(v.device)
        v, u = v[keep], u[keep]
    uv = torch.stack([u.float() + 0.5, v.float() + 0.5], -1)
    return backproject(uv, depth[v, u].float(), K.float())


@torch.no_grad()
def icp_refine(src, dst, R, t, iters=100, max_dist=0.02, min_pairs=30):
    """Trimmed point-to-point ICP of src (frame points) onto dst (anchor points) from the initial
    anchor <- frame transform (R, t); pairs farther than max_dist are dropped (partial overlap between
    views). Returns (R, t, inlier fraction of src)."""
    R, t = R.double(), t.double()
    src, dst = src.double(), dst.double()
    frac = 0.
    for _ in range(iters):
        moved = src @ R.T + t
        d, j = torch.cdist(moved, dst).min(1)
        keep = d < max_dist
        frac = float(keep.float().mean())
        if int(keep.sum()) < min_pairs:
            break
        R_new, t_new = umeyama(src[keep], dst[j[keep]])
        done = (R_new - R).abs().max() < 1e-6 and (t_new - t).abs().max() < 1e-7
        R, t = R_new, t_new
        if done:
            break
    return R.float(), t.float(), frac


def quat_wxyz_to_matrix(q):
    """[..., 4] (w, x, y, z) -> [..., 3, 3]."""
    q = F.normalize(q.float(), dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def clip_pose_loss(head, tokens, pose_targets, depth, K, image_hw, max_objects=4, generator=None):
    """Matching loss of one training clip. tokens [T, N, dim] (the 3D readout encoding of every frame);
    pose_targets: dict(masks [T,O,H,W] bool GT, mask_valid [T,O], boxes3d [T,O,10] = centre, size, wxyz,
    valid [T,O]); depth [T,1,H,W] GT metres (<= 0 invalid); K [T,3,3]. Frame 0 is the anchor; every
    object that is valid with a mask on frame 0 and on >= 1 later frame contributes (at most
    max_objects, the first ones). Returns (loss, stats); the loss touches every head parameter."""
    grid = int(round(tokens.shape[1] ** 0.5))
    if grid * grid != tokens.shape[1]:
        raise ValueError('pose matching needs a square token grid')
    usable = pose_targets['valid'] & pose_targets['mask_valid']
    usable = usable & pose_targets['masks'].flatten(2).any(-1)
    objects = [o for o in range(usable.shape[1]) if bool(usable[0, o]) and bool(usable[1:, o].any())][:max_objects]
    zero = sum(p.sum() * 0 for p in head.parameters())
    total, stats = zero, dict(match_cells=0, match_real=0, match_acc=0., pose_objects=len(objects))
    accs = []
    for o in objects:
        masks = pose_targets['masks'][:, o] & usable[:, o, None, None]
        out = head(tokens, cell_masks_from(masks, grid), generator=generator)
        box = pose_targets['boxes3d'][:, o].float()
        R, c = quat_wxyz_to_matrix(box[:, 6:10]), box[:, :3]
        targets = {}
        for t in range(1, len(box)):
            if not bool(usable[t, o]):
                continue
            R_rel, t_rel = relative_pose(R[0], c[0], R[t], c[t])
            targets[t] = gt_correspondence(out, t, depth, masks, K, R_rel, t_rel, image_hw, grid)
        loss, st = match_loss(out, targets)
        total = total + loss / max(len(objects), 1)
        stats['match_cells'] += st['match_cells']
        stats['match_real'] += st['match_real']
        accs.append(st['match_acc'])
    stats['match_acc'] = sum(accs) / len(accs) if accs else 0.
    return total, stats
