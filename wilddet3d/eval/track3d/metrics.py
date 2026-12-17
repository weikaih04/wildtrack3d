"""Prompted 3D tracking metrics (docs/TRACK3D_EVAL_DESIGN.md §4–5).

``frame_table`` turns one GT video plus aligned predictions into per (track, frame) primitives,
computed once; every metric below is an aggregation of that table:

A  Success AUC_3D (+ scale-aligned)       — headline, presence-aware, track-macro
B  normalized precision, ray/lateral error — localisation
C  ATE / AOE / ASE on true positives        — error decomposition (nuScenes-style)
D  presence P/R/F1, absent false positives, re-detection, track loss
E  temporal: acceleration / rotation-rate error w.r.t. GT motion, flips, size stability
F  2D Success AUC (when predictions carry 2D boxes)

Scored frames are the frames after each track's prompt frame that are not ``ignore`` and whose
presence is known. A GT-present frame is scored in A only if it has a usable 3D box
(``valid3D`` and an allowed ``box3d_source``). The scale-aligned (SA) variant multiplies every
predicted centre and size of a video by one factor s = median(|c_gt| / |c_pred|).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as G
from wilddet3d.wt3d.schema import ABSENT, PRESENT, SOURCE, UNKNOWN


@dataclass(frozen=True)
class MetricConfig:
    iou_thresholds: tuple = tuple(np.round(np.arange(0.05, 0.501, 0.05), 2))
    np_thresholds: tuple = tuple(np.round(np.arange(0.05, 1.0001, 0.05), 2))
    iou2d_thresholds: tuple = tuple(np.round(np.arange(0.0, 1.0001, 0.05), 2))
    presence_threshold: float = 0.5
    frame_stride: int = 1            # score every k-th stored frame after each prompt (prompt row + k*stride);
                                     # 0 = auto: protocol.frame_stride per dataset (~2 FPS, the training rule)
    gt_sources: tuple = ('measured', 'manual')
    match_diag: float = 1.0          # C: a true positive has centre error < match_diag GT diagonals
    redetect_window_s: float = 1.0
    lost_min_s: float = 1.0
    flip_deg: float = 45.
    min_track_frames_temporal: int = 3
    bootstrap: int = 1000
    seed: int = 0
    distance_bins: tuple = (0., 2., 5., 20., np.inf)
    size_bins: tuple = (0., 0.3, 1., 3., np.inf)
    visibility_bins: tuple = (0., 0.4, 0.7, 1.0001)
    length_bins_s: tuple = (0., 5., 20., np.inf)


COLUMNS_FLOAT = ('t_s', 'score', 'iou', 'iou_sa', 'err', 'err_sa', 'ray', 'lateral', 'e_rel', 'dist',
                 'aoe', 'aoe_canonical', 'aoe_wd', 'ase', 'ase_wd', 'iou2d', 'visibility', 'vol_pred', 'vol_gt')


@dataclass
class Table:
    """Concatenated per-frame rows plus per-track metadata (all numpy)."""
    rows: dict
    tracks: dict
    videos: list = field(default_factory=list)

    def __len__(self):
        return len(self.rows.get('track', ()))


def _video_scale(video, aligned, usable, pred_ok):
    a = video.arrays
    sel = usable & pred_ok
    if not sel.any():
        return 1.
    gt = np.linalg.norm(a['center_cam'][sel].astype(np.float64), axis=-1)
    pr = np.linalg.norm(aligned.center_cam[sel], axis=-1)
    ok = pr > 1e-6
    return float(np.median(gt[ok]/pr[ok])) if ok.any() else 1.


def frame_table(video, aligned, config=MetricConfig(), video_index=0, track_offset=0):
    """Per (scored track, frame) primitives for one video. Returns (rows dict, tracks dict, info)."""
    a = video.arrays
    F, N = video.num_frames, video.num_tracks
    frames = a['frame_index']
    presence = a['presence'].astype(np.int64)
    allowed = np.isin(a['box3d_source'], [SOURCE[s] for s in config.gt_sources])
    gt3d_all = (presence == PRESENT) & a['valid3D'] & allowed
    if any(t.get('prompt') is None for t in video.meta['tracks']):
        raise ValueError(f'{video.video_id}: unprompted tracks cannot be scored; call schema.prompted_view first')
    prompt_frame = np.array([t['prompt']['frame_index'] for t in video.meta['tracks']])
    prompt_row = np.array([int(np.flatnonzero(frames == f)[0]) for f in prompt_frame])
    offset = np.arange(F)[:, None] - prompt_row[None, :]
    on_grid = (offset > 0) & (offset % max(1, int(config.frame_stride)) == 0)
    scored = on_grid & ~a['ignore'] & (presence != UNKNOWN)
    pred_visible = aligned.score >= config.presence_threshold
    pred_box = pred_visible & aligned.has_box3d
    usable = scored & gt3d_all & aligned.has_box3d
    scale = _video_scale(video, aligned, scored & gt3d_all, pred_box)

    # GT diagonal per track: median over frames with a valid 3D box.
    dims_gt = a['dimensions'].astype(np.float64)
    diag = np.full(N, np.nan)
    for j in range(N):
        valid = a['valid3D'][:, j]
        if valid.any():
            diag[j] = float(np.median(np.linalg.norm(dims_gt[valid, j], axis=-1)))

    out = {name: np.full((F, N), np.nan) for name in COLUMNS_FLOAT}
    out['t_s'][:] = a['timestamp_s'][:, None]
    out['score'][:] = aligned.score
    out['visibility'][:] = np.where(a['visibility'] >= 0, a['visibility'], np.nan)
    rr, cc = np.nonzero(usable)
    if len(rr):
        cg, dg, Rg = a['center_cam'][rr, cc].astype(np.float64), dims_gt[rr, cc], a['R_cam'][rr, cc].astype(np.float64)
        cp, dp, Rp = aligned.center_cam[rr, cc], aligned.dimensions[rr, cc], aligned.R_cam[rr, cc]
        out['iou'][rr, cc] = G.iou3d(cp, dp, Rp, cg, dg, Rg)
        out['iou_sa'][rr, cc] = G.iou3d(cp*scale, dp*scale, Rp, cg, dg, Rg)
        err = np.linalg.norm(cp - cg, axis=-1)
        out['err'][rr, cc] = err
        out['err_sa'][rr, cc] = np.linalg.norm(cp*scale - cg, axis=-1)
        along, lateral = G.ray_decomposition(cp, cg)
        out['ray'][rr, cc], out['lateral'][rr, cc] = along, lateral
        out['dist'][rr, cc] = np.linalg.norm(cg, axis=-1)
        out['e_rel'][rr, cc] = err/np.maximum(out['dist'][rr, cc], 1e-9)
        # Primary AOE: angle between the two box solids (valid for any axis labelling, incl. 6D
        # datasets whose model frames are not gravity-aligned). WildDet3D's canonical form only
        # resolves symmetry when H is vertical; it is kept as the secondary AOE_canonical.
        out['aoe'][rr, cc] = G.symmetric_aoe_deg(Rp, dp, Rg, dg)
        out['aoe_canonical'][rr, cc] = G.canonical_aoe_deg(Rp, dp, Rg, dg)
        out['aoe_wd'][rr, cc] = G.wilddet3d_aoe_deg(Rp, Rg)
        out['ase'][rr, cc] = G.canonical_scale_error(dp, dg)
        out['ase_wd'][rr, cc] = G.wilddet3d_scale_error(dp, dg)
        out['vol_pred'][rr, cc] = np.prod(dp, -1)
        out['vol_gt'][rr, cc] = np.prod(dg, -1)
    gt_box2d = np.where((a['bbox2D_tight'] != -1).any(-1, keepdims=True), a['bbox2D_tight'], a['bbox2D_trunc'])
    has_pred2d = (aligned.bbox2D != -1).any(-1)
    if has_pred2d.any():
        sel = scored & (presence == PRESENT) & (gt_box2d != -1).any(-1)
        r2, c2 = np.nonzero(sel)
        out['iou2d'][r2, c2] = G.iou2d(aligned.bbox2D[r2, c2], gt_box2d[r2, c2])

    rows_r, rows_c = np.nonzero(scored.T)  # track-major order: (column, row) pairs sorted by track then time
    cols, rws = rows_r, rows_c
    rows = {name: values[rws, cols] for name, values in out.items()}
    rows.update(
        video=np.full(len(cols), video_index), track=cols + track_offset, row=rws, frame_index=frames[rws],
        present=presence[rws, cols] == PRESENT, absent=presence[rws, cols] == ABSENT,
        gt3d=gt3d_all[rws, cols], visible=pred_visible[rws, cols], pred_box=pred_box[rws, cols],
        has_box3d=aligned.has_box3d[rws, cols], diag=diag[cols], has_pred2d=has_pred2d[rws, cols],
        center_pred=aligned.center_cam[rws, cols], center_gt=a['center_cam'][rws, cols].astype(np.float64),
        R_pred=aligned.R_cam[rws, cols], R_gt=a['R_cam'][rws, cols].astype(np.float64),
        dims_pred=aligned.dimensions[rws, cols], dims_gt=dims_gt[rws, cols], scale=np.full(len(cols), scale))

    # Track metadata.
    dynamic = np.full(N, -1)
    if 'world_from_camera' in a:
        pose = a['world_from_camera'].astype(np.float64)
        for j in range(N):
            valid = a['valid3D'][:, j]
            if valid.sum() >= 2 and np.isfinite(diag[j]):
                world = np.einsum('fij,fj->fi', pose[valid, :3, :3], a['center_cam'][valid, j]) + pose[valid, :3, 3]
                spread = np.linalg.norm(world - np.median(world, 0), axis=-1).max()
                dynamic[j] = int(spread > 0.5*diag[j])
    tracks = dict(
        video=np.full(N, video_index), track_id=np.array(video.track_ids), diag=diag, dynamic=dynamic,
        category=np.array([t.get('category_name') or '' for t in video.meta['tracks']], dtype=object),
        length_s=np.array([float(np.ptp(a['timestamp_s'][scored[:, j]])) if scored[:, j].any() else 0.
                           for j in range(N)]),
        scored_frames=scored.sum(0), gt3d_frames=(scored & gt3d_all).sum(0))
    info = dict(video_id=video.video_id, dataset=video.meta['dataset'], scale=scale,
                unmatched_prediction_tracks=aligned.unmatched_tracks,
                coverage=float(aligned.covered[scored].mean()) if scored.any() else 0.)
    return rows, tracks, info


def build_table(pairs, config=MetricConfig()):
    """[(Video, Aligned)] -> Table. Track ids become global indices in video order."""
    parts, offset = [], 0
    for i, (video, aligned) in enumerate(pairs):
        rows, tracks, info = frame_table(video, aligned, config, video_index=i, track_offset=offset)
        parts.append((rows, tracks, info))
        offset += video.num_tracks
    rows, tracks = {}, {}
    for r, t, _ in parts:
        for name, value in r.items():
            rows.setdefault(name, []).append(value)
        for name, value in t.items():
            tracks.setdefault(name, []).append(value)
    rows = {k: np.concatenate(v) for k, v in rows.items()} if parts else {}
    tracks = {k: np.concatenate(v) for k, v in tracks.items()} if parts else {}
    return Table(rows=rows, tracks=tracks, videos=[p[2] for p in parts])


# ----------------------------------------------------------------------------------------------
# Aggregations. Each returns plain floats; NaN when undefined.

def row_mean(matrix):
    """Mean over the non-NaN entries of each row; NaN for all-NaN rows (no warnings)."""
    matrix = np.asarray(matrix, np.float64)
    if matrix.ndim != 2 or not len(matrix):
        return np.zeros(len(matrix))
    valid = ~np.isnan(matrix)
    counts = valid.sum(1)
    sums = np.where(valid, matrix, 0.).sum(1)
    return np.where(counts > 0, sums/np.maximum(counts, 1), np.nan)


def _mean(x):
    x = np.asarray(x, np.float64)
    return float(np.mean(x)) if x.size else float('nan')


def _median(x):
    x = np.asarray(x, np.float64)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else float('nan')


def _track_macro(track, values, mask=None):
    """Mean over tracks of the per-track mean of values (rows with NaN or mask False excluded)."""
    values = np.asarray(values, np.float64)
    keep = ~np.isnan(values) if mask is None else (mask & ~np.isnan(values))
    if not keep.any():
        return float('nan'), np.zeros(0), np.zeros(0, int)
    ids, inverse = np.unique(track[keep], return_inverse=True)
    sums = np.bincount(inverse, weights=values[keep])
    counts = np.bincount(inverse)
    per_track = sums/counts
    return float(per_track.mean()), per_track, ids


def tracks_with_3d(rows):
    """Bool per row: its track has at least one scored present frame with usable 3D GT."""
    track = rows['track']
    if not len(track):
        return np.zeros(0, bool)
    good = np.unique(track[rows['present'] & rows['gt3d']])
    return np.isin(track, good)


def success_matrix(rows, config, iou_key='iou', include_absent=False):
    """[rows, thresholds] success: present+gt3d -> visible & box & IoU >= tau; (absent -> not visible).

    By default only GT-present frames are scored: datasets differ wildly in how often objects are out
    of view (static indoor scans: ~90 % absent object-frames), so counting correct "absent" answers
    would make the headline incomparable; presence is measured separately (group D).
    ``include_absent`` gives the presence-aware variant (LaSOT/VOT-LT style). Tracks without any
    present frame with usable 3D GT are never scored.
    """
    th = np.asarray(config.iou_thresholds)
    iou = np.nan_to_num(rows[iou_key], nan=0.)
    hit = (rows['pred_box'] & rows['has_box3d'])[:, None] & (iou[:, None] >= th[None])
    absent_ok = ~rows['visible']
    success = np.where(rows['absent'][:, None], absent_ok[:, None], hit).astype(np.float64)
    scored = ((rows['absent'] & include_absent) | (rows['present'] & rows['gt3d'])) & tracks_with_3d(rows)
    success[~scored] = np.nan
    return success


def group_a(rows, config):
    out = {}
    for key, name in (('iou', ''), ('iou_sa', '_SA')):
        success = success_matrix(rows, config, key)
        per_row = row_mean(success)
        out[f'AUC{name}'], per_track, ids = _track_macro(rows['track'], per_row)
        if not name:
            out['_auc_per_track'] = (ids, per_track)
            th = list(np.round(config.iou_thresholds, 2))
            for tau in (0.25, 0.5):
                if tau in th:
                    out[f'Success@{tau}'] = _track_macro(rows['track'], success[:, th.index(tau)])[0]
            pres = rows['present'] & rows['gt3d']
            # 3D quality where the 2D track is right (IoU2D >= 0.5): separates the 3D estimate from 2D tracking
            ok2d = pres & (np.nan_to_num(rows['iou2d']) >= 0.5)
            out['AUC_given_2D'] = _track_macro(rows['track'], per_row, ok2d)[0]
            out['mean_IoU3D'] =_track_macro(rows['track'], np.where(rows['pred_box'], np.nan_to_num(rows['iou']), 0.), pres)[0]
    aware = row_mean(success_matrix(rows, config, 'iou', include_absent=True))
    out['AUC_presence_aware'] = _track_macro(rows['track'], aware)[0]
    return out


def group_b(rows, config):
    out = {}
    pres = rows['present'] & rows['gt3d']
    for key, name in (('err', ''), ('err_sa', '_SA')):
        e = np.where(rows['pred_box'] & rows['has_box3d'], rows[key]/rows['diag'], np.inf)
        e = np.where(pres, e, np.nan)
        curve = []
        for delta in config.np_thresholds:
            curve.append(_track_macro(rows['track'], np.where(np.isnan(e), np.nan, (e < delta).astype(float)))[0])
        out[f'NP_AUC{name}'] = _mean(curve)
        th = list(np.round(config.np_thresholds, 2))
        for delta in (0.25, 0.5):
            if delta in th:
                out[f'NP@{delta}{name}'] = curve[th.index(delta)]
    tp = pres & rows['pred_box']
    out['ray_abs_med'] = _median(np.abs(rows['ray'][tp])/rows['diag'][tp])
    out['ray_bias_med'] = _median(rows['ray'][tp]/rows['diag'][tp])
    out['lateral_med'] = _median(rows['lateral'][tp]/rows['diag'][tp])
    out['e_rel_med'] = _median(rows['e_rel'][tp])
    return out


def true_positives(rows, config, key='err'):
    """Present frames with usable 3D GT, a visible predicted box and centre error < match_diag diagonals."""
    pres = rows['present'] & rows['gt3d'] & rows['pred_box']
    with np.errstate(invalid='ignore'):
        return pres & (rows[key]/rows['diag'] < config.match_diag)


def group_c(rows, config):
    tp = true_positives(rows, config)
    tp_sa = true_positives(rows, config, 'err_sa')
    pres = rows['present'] & rows['gt3d']
    aoe = rows['aoe'][tp]
    return {
        'TP_fraction': float(tp.sum()/max(pres.sum(), 1)),
        'ATE': _median(rows['err'][tp]/rows['diag'][tp]),
        'ATE_SA': _median(rows['err_sa'][tp_sa]/rows['diag'][tp_sa]),
        'ATE_m': _median(rows['err'][tp]),
        'AOE': _median(aoe),
        'AOE_mean': _mean(aoe) if aoe.size else float('nan'),
        'Acc@15deg': float((aoe < 15).mean()) if aoe.size else float('nan'),
        'Acc@30deg': float((aoe < 30).mean()) if aoe.size else float('nan'),
        'AOE_canonical': _median(rows['aoe_canonical'][tp]),
        'AOE_wilddet3d_mean_norm': _mean(rows['aoe_wd'][tp]/180.) if tp.any() else float('nan'),
        'ASE': _mean(rows['ase'][tp]) if tp.any() else float('nan'),
        'ASE_wilddet3d': _mean(rows['ase_wd'][tp]) if tp.any() else float('nan'),
    }


def _runs(mask):
    """(start, end) index pairs of True runs in a 1D bool array (end exclusive)."""
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return list(zip(edges[::2], edges[1::2]))


def group_d(rows, config):
    out = {}
    known = rows['present'] | rows['absent']
    track = rows['track']
    # Presence precision/recall curves (VOT-LT style: average over tracks, then F).
    grid = np.linspace(0.01, 1, 100)  # never 0: frames without a prediction (score 0) are never visible
    prec, rec = [], []
    _, dense = np.unique(track[known], return_inverse=True)
    T = int(dense.max()) + 1 if len(dense) else 0
    present_k, absent_k, score_k = rows['present'][known], rows['absent'][known], rows['score'][known]
    positives = np.bincount(dense, weights=present_k, minlength=T)
    for tau in grid:
        visible = score_k >= tau
        tp = np.bincount(dense, weights=visible & present_k, minlength=T)
        fp = np.bincount(dense, weights=visible & absent_k, minlength=T)
        predicted = tp + fp > 0
        prec.append(float(np.mean(tp[predicted]/(tp + fp)[predicted])) if predicted.any() else float('nan'))
        rec.append(float(np.mean(tp[positives > 0]/positives[positives > 0])) if (positives > 0).any() else float('nan'))
    prec, rec = np.array(prec), np.array(rec)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = 2*prec*rec/(prec + rec)
    best = int(np.nanargmax(f)) if np.isfinite(f).any() else 0
    at = int(np.argmin(np.abs(grid - config.presence_threshold)))
    out.update({'presence_F1max': float(f[best]) if np.isfinite(f[best]) else float('nan'),
                'presence_F1max_threshold': float(grid[best]),
                'presence_P': float(prec[at]), 'presence_R': float(rec[at]),
                'presence_F1': float(f[at]) if np.isfinite(f[at]) else float('nan'),
                'absent_frames': int(rows['absent'].sum())})
    out['absent_FP_rate'] = float(rows['visible'][rows['absent']].mean()) if rows['absent'].any() else float('nan')
    # Re-detection and track loss per track (rows are time-ordered within a track).
    success = row_mean(success_matrix(rows, config))
    event_scores, lost_time, gt3d_time = [], 0., 0.
    starts = np.flatnonzero(np.r_[True, track[1:] != track[:-1]]) if len(track) else []
    ends = list(starts[1:]) + [len(track)] if len(track) else []
    for s, e in zip(starts, ends):
        present, absent, t = rows['present'][s:e], rows['absent'][s:e], rows['t_s'][s:e]
        ok3d = present & rows['gt3d'][s:e]
        absent_times = t[absent]
        for k in range(1, e - s):
            if present[k] and absent[k - 1]:
                # The window ends at the next disappearance, so one frame never serves two events.
                later = absent_times[absent_times > t[k]]
                end = min(t[k] + config.redetect_window_s, later[0] - 1e-9) if len(later) else t[k] + config.redetect_window_s
                window = ok3d & (t >= t[k]) & (t <= end)
                if window.any():
                    event_scores.append(float(np.mean(success[s:e][window])))
        # Track loss: maximal runs of consecutive scored rows that are GT-present with 3D and where
        # the prediction fails entirely (no visible box or IoU 0). Any other row (absent, success,
        # present without 3D GT) ends a run. Duration = span + one frame period (median spacing).
        if ok3d.any():
            fail = ok3d & ~(rows['pred_box'][s:e] & (np.nan_to_num(rows['iou'][s:e]) > 0))
            period = float(np.median(np.diff(t))) if e - s > 1 else 0.
            gt3d_time += int(ok3d.sum())
            for a, b in _runs(fail):
                if t[b - 1] - t[a] + period >= config.lost_min_s - 1e-6:
                    lost_time += b - a
    out['redetect_events'] = len(event_scores)
    out['redetect_AUC'] = _mean(event_scores) if event_scores else float('nan')
    out['lost_fraction'] = lost_time/gt3d_time if gt3d_time else float('nan')
    out['lost_fraction_2d'] = _lost_2d(rows, config)
    return out


def _lost_2d(rows, config):
    """Track loss judged in 2D: runs >= lost_min_s of present frames (with a GT 2D box) where the
    tracker is not visible or its 2D box does not overlap. Separates 2D tracking failure from 3D
    localisation failure (``lost_fraction`` uses 3D IoU). NaN when predictions carry no 2D boxes."""
    if not rows['has_pred2d'].any():
        return float('nan')
    track, t = rows['track'], rows['t_s']
    has_gt2d = rows['present'] & ~np.isnan(rows['iou2d'])
    lost, total = 0, 0
    starts = np.flatnonzero(np.r_[True, track[1:] != track[:-1]]) if len(track) else []
    ends = list(starts[1:]) + [len(track)] if len(track) else []
    for s, e in zip(starts, ends):
        ok = has_gt2d[s:e]
        if not ok.any():
            continue
        fail = ok & ~(rows['visible'][s:e] & (np.nan_to_num(rows['iou2d'][s:e]) > 0))
        period = float(np.median(np.diff(t[s:e]))) if e - s > 1 else 0.
        total += int(ok.sum())
        for a, b in _runs(fail):
            if t[s:e][b - 1] - t[s:e][a] + period >= config.lost_min_s - 1e-6:
                lost += b - a
    return lost/total if total else float('nan')


def _accel(x, t):
    """Second time-derivative over consecutive triples: x [K, D], t [K] -> [K-2, D]."""
    dt1, dt2 = t[1:-1] - t[:-2], t[2:] - t[1:-1]
    v1, v2 = (x[1:-1] - x[:-2])/dt1[:, None], (x[2:] - x[1:-1])/dt2[:, None]
    return 2*(v2 - v1)/(dt1 + dt2)[:, None]


def _motion_increments(R, dims):
    """Camera-frame rotation increments R'(t+1) R(t)^T after aligning each box to its predecessor.

    Each next box is relabelled by the symmetry (``G.symmetric_aoe_deg`` rule: relabellings whose
    extents match, then the smallest angle) closest to the previous box, so representation flips
    of the same solid are not motion.
    """
    prev_R, next_R = R[:-1], R[1:]
    local_prev, local_next = dims[:-1, ::-1], dims[1:, ::-1]
    absG = np.abs(G.CUBE_GROUP)
    permuted = np.einsum('gji,kj->kgi', absG, local_next)
    mismatch = np.abs(np.log(np.maximum(permuted, G.EPS)/np.maximum(local_prev[:, None], G.EPS))).max(-1)
    allowed = mismatch <= mismatch.min(-1, keepdims=True) + np.log(1.05)
    candidates = np.einsum('kij,gjl->kgil', next_R, G.CUBE_GROUP)
    angles = G.geodesic_deg(candidates, prev_R[:, None])
    best = np.where(allowed, angles, np.inf).argmin(-1)
    aligned = candidates[np.arange(len(best)), best]
    return np.einsum('kij,klj->kil', aligned, prev_R)


def group_e(rows, config):
    """Temporal consistency relative to the GT motion, aggregated per track (RMS), median over tracks."""
    track, t = rows['track'], rows['t_s']
    valid = rows['present'] & rows['gt3d'] & rows['pred_box']
    jitter, rot_rate, flips, pairs, size_cv = [], [], 0, 0, []
    starts = np.flatnonzero(np.r_[True, track[1:] != track[:-1]]) if len(track) else []
    ends = list(starts[1:]) + [len(track)] if len(track) else []
    for s, e in zip(starts, ends):
        v = valid[s:e]
        accel_err, rate_err = [], []
        for a, b in _runs(v):
            a, b = a + s, b + s
            if b - a >= 2:
                q_pred = _motion_increments(rows['R_pred'][a:b], rows['dims_pred'][a:b])
                q_gt = _motion_increments(rows['R_gt'][a:b], rows['dims_gt'][a:b])
                discrepancy = G.geodesic_deg(q_pred, q_gt)
                flips += int((discrepancy > config.flip_deg).sum())
                pairs += len(discrepancy)
                rate_err.append(discrepancy/np.diff(t[a:b]))
            if b - a >= 3:
                acc_p = _accel(rows['center_pred'][a:b], t[a:b])
                acc_g = _accel(rows['center_gt'][a:b], t[a:b])
                accel_err.append(np.linalg.norm(acc_p - acc_g, axis=-1)/rows['diag'][a])
        if accel_err:
            jitter.append(float(np.sqrt(np.mean(np.concatenate(accel_err)**2))))
        if rate_err:
            rot_rate.append(float(np.sqrt(np.mean(np.concatenate(rate_err)**2))))
        idx = np.flatnonzero(v) + s
        if len(idx) >= config.min_track_frames_temporal:
            vp, vg = rows['vol_pred'][idx], rows['vol_gt'][idx]
            size_cv.append(abs(np.std(vp)/np.mean(vp) - np.std(vg)/np.mean(vg)))
    return {'center_jitter': _median(jitter), 'center_jitter_mean': _mean(jitter) if jitter else float('nan'),
            'rotation_rate_error': _median(rot_rate), 'flip_rate': flips/pairs if pairs else float('nan'),
            'size_cv_gap': _mean(size_cv) if size_cv else float('nan'), 'temporal_tracks': len(jitter)}


def group_f(rows, config):
    if not rows['has_pred2d'].any():
        return {}
    th = np.asarray(config.iou2d_thresholds)
    iou = np.nan_to_num(rows['iou2d'], nan=0.)
    hit = rows['visible'][:, None] & (iou[:, None] > th[None]) & (rows['present'][:, None])  # IoU > tau, as OTB/got10k
    hit = hit & ~np.isnan(rows['iou2d'])[:, None]
    success = np.where(rows['absent'][:, None], (~rows['visible'])[:, None], hit).astype(float)
    scored = rows['absent'] | (rows['present'] & ~np.isnan(rows['iou2d']))
    success[~scored] = np.nan
    per_row = row_mean(success)
    return {'AUC_2D': _track_macro(rows['track'], per_row)[0],
            'mean_IoU2D': _mean(np.nan_to_num(rows['iou2d'][rows['present'] & ~np.isnan(rows['iou2d'])]))}


def composite(summary):
    """WTS = AUC/2 + (four quality terms)/8; an undefined term (e.g. no true positives) scores 0."""
    def good(x):          # higher is better, in [0, 1]
        return float(np.clip(x, 0, 1)) if x is not None and np.isfinite(x) else 0.

    def bad(x):           # error in [0, 1]: term = 1 - error
        return 1 - float(np.clip(x, 0, 1)) if x is not None and np.isfinite(x) else 0.
    aoe = summary.get('AOE', np.nan)
    terms = [bad(summary.get('ATE', np.nan)), bad(summary.get('ASE', np.nan)),
             bad(aoe/90. if aoe is not None else np.nan), good(summary.get('presence_F1max', np.nan))]
    auc = summary.get('AUC', np.nan)
    return 0.5*(auc if np.isfinite(auc) else 0.) + 0.125*sum(terms)


def summarize(table, config=MetricConfig()):
    rows = table.rows
    if not len(table):
        return {'scored_frames': 0}
    out = {'videos': len(table.videos), 'tracks': int(len(np.unique(rows['track']))),
           'scored_frames': int(len(rows['track'])), 'present_3d_frames': int((rows['present'] & rows['gt3d']).sum()),
           'absent_frames': int(rows['absent'].sum())}
    a = group_a(rows, config)
    a.pop('_auc_per_track', None)
    out.update(a)
    out.update(group_b(rows, config))
    out.update(group_c(rows, config))
    out.update(group_d(rows, config))
    out.update(group_e(rows, config))
    out.update(group_f(rows, config))
    out['WTS'] = composite(out)
    return out


def subset(table, mask):
    rows = {k: v[mask] for k, v in table.rows.items()}
    return Table(rows=rows, tracks=table.tracks, videos=table.videos)


def strata(table, config=MetricConfig()):
    """Headline metrics per stratum (frame-level strata use frame-weighted AUC)."""
    rows, tracks = table.rows, table.tracks
    out = {}

    def frame_scores(mask):
        sub = {k: v[mask] for k, v in rows.items()}
        if not len(sub['track']):
            return None
        success = success_matrix(sub, config)
        per_row = row_mean(success)
        tp = true_positives(sub, config)
        return {'frames': int(mask.sum()), 'AUC_frames': _mean(per_row[~np.isnan(per_row)]),
                'ATE': _median(sub['err'][tp]/sub['diag'][tp]), 'AOE': _median(sub['aoe'][tp]),
                'TP_fraction': float(tp.sum()/max((sub['present'] & sub['gt3d']).sum(), 1))}

    def binned(name, values, edges, unit):
        result = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (values >= lo) & (values < hi)
            label = f'{lo:g}-{hi:g}{unit}' if np.isfinite(hi) else f'>={lo:g}{unit}'
            stats = frame_scores(mask)
            if stats:
                result[label] = stats
        out[name] = result

    # Distance of the GT box (present frames only; absent frames carry no distance).
    dist = np.linalg.norm(rows['center_gt'], axis=-1)
    binned('distance', np.where(rows['present'] & rows['gt3d'], dist, np.nan), config.distance_bins, 'm')
    binned('size', rows['diag'], config.size_bins, 'm')
    binned('visibility', np.where(rows['present'], rows['visibility'], np.nan), config.visibility_bins, '')
    track_of_row = rows['track']
    binned('track_length', tracks['length_s'][track_of_row], config.length_bins_s, 's')
    motion = {}
    for value, label in ((0, 'static'), (1, 'dynamic')):
        stats = frame_scores(tracks['dynamic'][track_of_row] == value)
        if stats:
            motion[label] = stats
    out['motion'] = motion
    categories = tracks['category'][track_of_row]
    names, counts = np.unique(categories[categories != ''], return_counts=True)
    out['category'] = {str(n): frame_scores(categories == n) for n in names[np.argsort(-counts)][:20]}
    return out


def per_video_values(table, config=MetricConfig()):
    """Per video: track-level means (AUC, AUC_SA, NP_AUC) and pooled TP errors (ATE, AOE, ASE).

    Track-macro and pooled-median metrics of any multiset of videos are exact functions of these,
    so ``bootstrap`` never recomputes geometry.
    """
    rows = table.rows
    auc_row = row_mean(success_matrix(rows, config, 'iou'))
    auc_sa_row = row_mean(success_matrix(rows, config, 'iou_sa'))
    pres = rows['present'] & rows['gt3d']
    e = np.where(rows['pred_box'] & rows['has_box3d'], rows['err']/rows['diag'], np.inf)
    deltas = np.asarray(config.np_thresholds)
    np_row = np.where(pres, (e[:, None] < deltas[None]).mean(1), np.nan)
    tp = true_positives(rows, config)
    out = []
    for v in np.unique(rows['video']):
        sel = rows['video'] == v
        item = {}
        for name, values in (('AUC', auc_row), ('AUC_SA', auc_sa_row), ('NP_AUC', np_row)):
            item[name] = _track_macro(rows['track'][sel], values[sel])[1]
        item['ATE'] = (rows['err'][sel & tp]/rows['diag'][sel & tp])
        item['AOE'] = rows['aoe'][sel & tp]
        item['ASE'] = rows['ase'][sel & tp]
        out.append(item)
    return out


def from_video_values(items):
    """Headline metrics of a multiset of videos from ``per_video_values`` items."""
    cat = lambda k: np.concatenate([i[k] for i in items]) if items else np.zeros(0)
    return {'AUC': _mean(cat('AUC')), 'AUC_SA': _mean(cat('AUC_SA')), 'NP_AUC': _mean(cat('NP_AUC')),
            'ATE': _median(cat('ATE')), 'AOE': _median(cat('AOE')),
            'ASE': _mean(cat('ASE')) if len(cat('ASE')) else float('nan')}


def bootstrap(table, config=MetricConfig()):
    """95% percentile CIs of the headline metrics, resampling videos with replacement."""
    items = per_video_values(table, config)
    if len(items) < 2 or config.bootstrap <= 0:
        return {}
    rng = np.random.default_rng(config.seed)
    draws = [from_video_values([items[i] for i in rng.integers(0, len(items), len(items))])
             for _ in range(config.bootstrap)]
    return {k: [float(np.nanpercentile([d[k] for d in draws], 2.5)), float(np.nanpercentile([d[k] for d in draws], 97.5))]
            for k in draws[0]}
