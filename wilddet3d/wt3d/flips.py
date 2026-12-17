"""Axis-naming flips in WildTrack3D pseudo-label tracks (SA-V label packages) -> one naming per track.

A cuboid has 24 equivalent namings (proper signed permutations G of its local axes, extents permuted
with it): ``R -> R G``, local extents ``(x, y, z) -> |G|^T (x, y, z)``; the physical box is identical.
The per-frame WildDet3D labels pick a naming per image (W <= L, yaw in [0, 180)), and the package's
RTS smoother then interpolates between two namings of one box: the label spins ~90/180 deg in < 1 s
while the object stands still (verified on 60 videos, 2026-10-25: manual review judged nearly all detected
spins fake, including the ones the raw per-frame predictions called "turn-like").

``name_track`` (world frame, dense 24 fps package rows):

1. unwrap: every frame takes the naming closest to the previous frame's (removes one-frame jumps);
   after a gap a residual > ``GAP_DEG`` starts a new segment (the object turned while unseen).
2. smoothed flips: frames a < b <= a + ``WINDOW`` (source frames, same segment) with rotation(a -> b)
   > ``TURN_DEG`` whose end, renamed by the best non-identity G, is within ``RESIDUAL_DEG`` of the
   start AND is the start box: no axes swapped (a 180 deg turn maps any box onto itself), or the
   swapped extents are within ``MIN_ASPECT`` at both ends (the box is ~symmetric under that 90 deg
   turn), or the corners agree (``same_box``). Frames >= b are renamed by G (the physical box never
   changes); frames strictly between a and b are the spin -> ``transition`` (rotation_valid = False,
   box kept as labelled).

Every detected spin is treated as fake. A real turn of a near-symmetric box gets the same treatment;
its boxes are unchanged and only its naming differs (and its rotation is unsupervised for <= 1 s).
"""
from __future__ import annotations

import itertools

import numpy as np

METHOD = 'sav_flip_rename_v1'
WINDOW, TURN_DEG, RESIDUAL_DEG, MATCH, GAP_DEG, MIN_ASPECT = 24, 60.0, 20.0, 0.15, 30.0, 1.3
SIGNS = np.array(list(itertools.product([-.5, .5], repeat=3)))


def _perms():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            G = np.zeros((3, 3))
            G[list(p), range(3)] = s
            if np.linalg.det(G) > 0:
                out.append(G)
    out.sort(key=lambda G: -np.trace(G))      # identity first
    return np.array(out)


PERMS = _perms()                              # [24, 3, 3]


def geodesic_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


def rename(R, ext, G):
    """Same physical box, other naming: R -> R G, local extents (x, y, z) -> |G|^T ext."""
    return R @ G, np.abs(G).T @ ext


def corners(R, ext):
    return (SIGNS * ext) @ R.T


def same_box(Ra, ea, Rb, eb):
    """Centred corner sets equal within ``MATCH`` of the diagonal."""
    d = np.linalg.norm(corners(Ra, ea)[:, None] - corners(Rb, eb)[None], axis=-1).min(1).max()
    return bool(d < MATCH * np.linalg.norm(ea))


def _closest(Rprev, R):
    """Index of the naming of R closest to Rprev (max trace of Rprev^T R G)."""
    return int(np.argmax(np.einsum('ij,kji->k', Rprev.T @ R, PERMS)))


def _is_naming_flip(Ra, ea, Rb, eb):
    """-> k of the renaming G that turns the end (Rb, eb) into the start box, or None (a real turn)."""
    k = min(range(1, 24), key=lambda k: geodesic_deg(Ra, Rb @ PERMS[k]))
    Rk, ek = rename(Rb, eb, PERMS[k])
    if geodesic_deg(Ra, Rk) >= RESIDUAL_DEG:
        return None
    swapped = [i for i in range(3) if abs(PERMS[k][i, i]) < 0.5]
    if not swapped:
        return k                                                  # 180 deg: any box maps onto itself
    if max(ea[swapped]) < MIN_ASPECT * min(ea[swapped]) and max(ek[swapped]) < MIN_ASPECT * min(ek[swapped]):
        return k                                                  # ~symmetric under the 90 deg turn
    return k if same_box(Ra, ea, Rk, ek) else None


def name_track(frames, R_world, ext, window=WINDOW):
    """frames [T] (source frame index), R_world [T,3,3] box -> world, ext [T,3] local (x, y, z) extents;
    ``window`` = source frames per second (WINDOW is SA-V's 24 fps).

    -> dict(G [T,3,3] renaming per frame (R_world[t] @ G[t] is the track naming), transition [T] bool,
    segment [T] int, episodes [(frame_a, frame_b, deg)], gap_breaks)."""
    frames = np.asarray(frames)
    if len(frames) > 1 and np.any(np.diff(frames) <= 0):
        raise ValueError('frames must be strictly increasing')
    T = len(frames)
    G = np.repeat(np.eye(3)[None], T, 0)
    R = np.asarray(R_world, np.float64).copy()
    E = np.asarray(ext, np.float64).copy()
    transition = np.zeros(T, bool)
    segment = np.zeros(T, int)
    episodes, gap_breaks = [], 0
    for t in range(1, T):
        k = _closest(R[t - 1], R[t])
        G[t] = PERMS[k]
        R[t], E[t] = rename(R[t], E[t], PERMS[k])
        segment[t] = segment[t - 1]
        if frames[t] != frames[t - 1] + 1 and geodesic_deg(R[t - 1], R[t]) > GAP_DEG:
            segment[t] += 1
            gap_breaks += 1
    a = 0
    while a < T - 2:
        found = None
        for b in range(a + 2, T):
            if frames[b] - frames[a] > window or segment[b] != segment[a]:
                break
            if geodesic_deg(R[a], R[b]) <= TURN_DEG:
                continue
            k = _is_naming_flip(R[a], E[a], R[b], E[b])
            if k is not None:
                found = (b, k)
                break
        if found is None:
            a += 1
            continue
        b, k = found
        episodes.append((int(frames[a]), int(frames[b]), geodesic_deg(R[a], R[b])))
        transition[a + 1:b] = True
        G[b:] = G[b:] @ PERMS[k]
        for t in range(b, T):
            R[t], E[t] = rename(R[t], E[t], PERMS[k])
        a = b
    return dict(G=G, transition=transition, segment=segment, episodes=episodes, gap_breaks=gap_breaks)
