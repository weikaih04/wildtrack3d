"""Kalman post-processing of WT3D video predictions (per track, on the track's own prediction grid).

Each track is predicted on its own grid: its prompt frame + k*stride (``wt3d.protocol.video_frame_stride``);
rows off that grid are left untouched. Along the grid, per track:

- centre: constant-velocity Kalman filter in scale-free coordinates (x/z, y/z, log z), so the same noise
  settings fit a cup at 0.5 m and a car at 50 m; measurement noise (``sigma_uv``, ``sigma_logz``), white
  acceleration process noise (``accel_uv``, ``accel_logz``, per second^2). An innovation beyond the
  chi-square gate (3 dof) re-initialises the filter at the measurement (re-detection / identity change).
- size: per-axis random walk on log dimensions (scalar Kalman, ``sigma_logdim`` / ``walk_logdim``).
- rotation: each measurement is first re-expressed as the one of the four equivalent cuboid
  representatives (k*90 deg about the local height axis, W/L swapped for odd k) closest to the filtered
  rotation, then blended into it on the quaternion (``rot_gain``).
- dropouts: after a track has been shown, up to ``coast`` consecutive grid frames with no shown box
  (presence < 0.5 or no 3D box) are filled with the filter's prediction at presence ``coast_score``
  (2D box = image-clipped projection of that 3D box).
- ``fill_between``: frames between two grid frames get the constant-velocity extrapolation of the last
  filtered state (for display; the evaluator scores grid frames only).

``mode='causal'`` uses only past frames (deployable online); ``mode='smooth'`` adds a Rauch-Tung-Striebel
backward pass on the centre (offline, uses future frames).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ...data.rotation_continuity import EQUIVALENCES, matrix_to_quat, quat_to_matrix
from ...wt3d.boxes import box2d_from_3d
from ...wt3d.protocol import video_frame_stride

GATE_3DOF = 16.27       # chi-square 99.9 %


@dataclass
class KalmanConfig:
    mode: str = 'causal'
    sigma_uv: float = 0.006
    sigma_logz: float = 0.06
    accel_uv: float = 0.15
    accel_logz: float = 0.3
    sigma_logdim: float = 0.08
    walk_logdim: float = 0.01
    rot_gain: float = 0.8
    coast: int = 0
    coast_score: float = 0.5
    fill_between: bool = False
    threshold: float = 0.5


def _to_obs(c):
    z = max(float(c[2]), 1e-3)
    return np.array([c[0]/z, c[1]/z, np.log(z)])


def _from_obs(o):
    z = float(np.exp(o[2]))
    return np.array([o[0]*z, o[1]*z, z])


def _closest_equivalent(R_ref, R, dims):
    """Representative of (R, dims [W,H,L]) closest to R_ref: R·Ry(k·90°), W/L swapped for odd k."""
    best = None
    for k in range(4):
        Rk = R @ EQUIVALENCES[k]
        angle = np.arccos(np.clip((np.trace(R_ref.T @ Rk) - 1) / 2, -1, 1))
        if best is None or angle < best[0]:
            best = (angle, Rk, dims[[2, 1, 0]] if k % 2 else dims)
    return best[1], best[2]


def _blend_rotation(R_f, R_m, gain):
    qf, qm = matrix_to_quat(R_f), matrix_to_quat(R_m)
    if np.dot(qf, qm) < 0:
        qm = -qm
    q = (1-gain)*qf + gain*qm
    return quat_to_matrix(q / np.linalg.norm(q))


def _cv_matrices(dt, cfg):
    F = np.eye(6); F[:3, 3:] = dt*np.eye(3)
    a = np.array([cfg.accel_uv, cfg.accel_uv, cfg.accel_logz])**2
    Q = np.zeros((6, 6))
    Q[:3, :3] = np.diag(a*dt**4/4); Q[:3, 3:] = Q[3:, :3] = np.diag(a*dt**3/2); Q[3:, 3:] = np.diag(a*dt**2)
    return F, Q


def filter_track(times, shown, centers, dims, rots, cfg):
    """One track along its grid. Returns (center, dims, R, coasted, state) arrays; rows never shown and not
    coasted keep their input values; ``state[t]`` is the filtered centre state [o, do/dt] after step t (None
    before the first measurement)."""
    T = len(times)
    out_c, out_d, out_R = centers.copy(), dims.copy(), rots.copy()
    coasted = np.zeros(T, bool)
    state = [None]*T
    H = np.hstack([np.eye(3), np.zeros((3, 3))])
    Rm = np.diag([cfg.sigma_uv, cfg.sigma_uv, cfg.sigma_logz])**2
    x = P = None; logd = Pd = None; R_f = None; misses = 0; last_t = None
    xs, Ps, xps, Pps, Fs, used, restart = [], [], [], [], [], [], []      # for the RTS pass
    for t in range(T):
        if t and x is not None:
            state[t-1] = x.copy()
        if x is not None:
            dt = max(float(times[t] - last_t), 1e-3)
            F, Q = _cv_matrices(dt, cfg)
            x, P = F @ x, F @ P @ F.T + Q
            Pd = Pd + cfg.walk_logdim**2 * dt
            last_t = times[t]
            xps.append(x.copy()); Pps.append(P.copy()); Fs.append(F)
        restarted = False
        if shown[t]:
            z = _to_obs(centers[t])
            Rk, dk = (_closest_equivalent(R_f, rots[t], dims[t]) if R_f is not None else (rots[t], dims[t]))
            if x is None:
                x = np.concatenate([z, np.zeros(3)]); P = np.diag(np.r_[np.diag(Rm), [0.5, 0.5, 1.0]])
                logd, Pd = np.log(dk), np.full(3, cfg.sigma_logdim**2); R_f = Rk; last_t = times[t]
                xps.append(x.copy()); Pps.append(P.copy()); Fs.append(np.eye(6)); restarted = True
            else:
                y = z - H @ x; S = H @ P @ H.T + Rm
                if y @ np.linalg.solve(S, y) > GATE_3DOF:      # re-detection far away: restart
                    x = np.concatenate([z, np.zeros(3)]); P = np.diag(np.r_[np.diag(Rm), [0.5, 0.5, 1.0]])
                    logd, Pd, R_f = np.log(dk), np.full(3, cfg.sigma_logdim**2), Rk
                    restarted = True
                else:
                    K = P @ H.T @ np.linalg.inv(S)
                    x = x + K @ y; P = (np.eye(6) - K @ H) @ P
                    g = Pd / (Pd + cfg.sigma_logdim**2)
                    logd = logd + g*(np.log(dk) - logd); Pd = (1-g)*Pd
                    R_f = _blend_rotation(R_f, Rk, cfg.rot_gain)
            misses = 0
            out_c[t], out_d[t], out_R[t] = _from_obs(x[:3]), np.exp(logd), R_f
            xs.append(x.copy()); Ps.append(P.copy()); used.append(t); restart.append(restarted)
        elif x is not None and misses < cfg.coast:
            misses += 1
            out_c[t], out_d[t], out_R[t] = _from_obs(x[:3]), np.exp(logd), R_f
            coasted[t] = True
            xs.append(x.copy()); Ps.append(P.copy()); used.append(t); restart.append(False)
        elif x is not None:
            misses += 1
            xs.append(x.copy()); Ps.append(P.copy()); used.append(None); restart.append(False)
    if x is not None:
        state[T-1] = x.copy()
    if cfg.mode == 'smooth' and len(xs) > 1:
        # Rauch-Tung-Striebel on the centre state over the filtered steps (xs[i] follows prediction xps[i])
        sx = [None]*len(xs); sx[-1] = xs[-1]; sP = Ps[-1]
        for i in range(len(xs)-2, -1, -1):
            if restart[i+1]:                       # filter re-initialised at i+1: independent backward chain
                sx[i], sP = xs[i], Ps[i]; continue
            F, Pp = Fs[i+1], Pps[i+1]
            C = Ps[i] @ F.T @ np.linalg.pinv(Pp)
            sx[i] = xs[i] + C @ (sx[i+1] - xps[i+1]); sP = Ps[i] + C @ (sP - Pp) @ C.T
        for i, t in enumerate(used):
            if t is not None and (shown[t] or coasted[t]):
                out_c[t] = _from_obs(sx[i][:3])
    return out_c, out_d, out_R, coasted, state


def smooth_prediction(pred, video, cfg=None):
    """VideoPrediction -> filtered copy (see module doc). ``video``: the prompted GT view (prompt frames,
    timestamps; no GT boxes are read)."""
    cfg = cfg or KalmanConfig()
    out = copy.deepcopy(pred)
    stride = video_frame_stride(video)
    a = video.arrays
    stamp = {int(f): float(s) for f, s in zip(a['frame_index'], a['timestamp_s'])}
    gt_order = {int(f): i for i, f in enumerate(a['frame_index'])}
    pred_rows = {int(f): i for i, f in enumerate(pred.frame_index)}
    prompts = {int(t['track_id']): int(t['prompt']['frame_index']) for t in video.meta['tracks']}
    for j, tid in enumerate(pred.track_id):
        if int(tid) not in prompts or prompts[int(tid)] not in gt_order:
            continue
        p0 = gt_order[prompts[int(tid)]]
        grid_frames = [int(f) for f in a['frame_index'][p0::stride]]
        rows = np.array([pred_rows[f] for f in grid_frames if f in pred_rows])
        if len(rows) < 2:
            continue
        times = np.array([stamp[int(pred.frame_index[r])] for r in rows])
        shown = (np.nan_to_num(pred.presence_score[rows, j]) >= cfg.threshold) & pred.has_box3d[rows, j]
        c, d, R, coasted, state = filter_track(times, shown, pred.center_cam[rows, j].astype(np.float64),
                                        pred.dimensions[rows, j].astype(np.float64),
                                        pred.R_cam[rows, j].astype(np.float64), cfg)
        out.center_cam[rows, j], out.dimensions[rows, j], out.R_cam[rows, j] = c, d, R
        if cfg.fill_between:
            # frames between two grid frames: constant-velocity extrapolation of the last filtered state
            # (past information only); presence copied from that grid frame. Not scored by the evaluator.
            on = (shown | coasted)
            for g in range(len(rows) - 1):
                if not on[g] or state[g] is None:
                    continue
                for k in range(rows[g] + 1, rows[g + 1]):
                    dt = stamp[int(pred.frame_index[k])] - times[g]
                    o = state[g][:3] + state[g][3:] * dt
                    out.center_cam[k, j] = _from_obs(o) if cfg.mode == 'causal' else c[g] + (_from_obs(o) - _from_obs(state[g][:3]))
                    out.dimensions[k, j], out.R_cam[k, j] = d[g], R[g]
                    out.presence_score[k, j] = max(float(np.nan_to_num(pred.presence_score[rows[g], j])), cfg.threshold)
                    out.has_box3d[k, j] = True
        if coasted.any():
            r = rows[coasted]
            out.presence_score[r, j] = np.maximum(np.nan_to_num(out.presence_score[r, j]), cfg.coast_score)
            out.has_box3d[r, j] = True
            if out.bbox2D is not None:     # coasted 2D box = image-clipped projection of the coasted 3D box
                height, width = video.image_hw
                for k in r:
                    K = video.K(gt_order[int(pred.frame_index[k])])
                    _, trunc, _ = box2d_from_3d(out.center_cam[k, j], out.dimensions[k, j], out.R_cam[k, j], K, width, height)
                    out.bbox2D[k, j] = trunc
    out.meta = dict(out.meta, kalman=dict(cfg.__dict__))
    return out
