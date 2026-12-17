"""3D box tracks for SAIL-VOS 3D objects from their per-frame meshes (no object frame is released).

Vertex correspondence. GTA dumps the drawables of a ped / vehicle (head, torso, legs, accessories, doors ...) in a
frame-dependent order: the total vertex count stays the same while blocks are permuted, so the raw vertex index is
not a correspondence. Connected components keep their internal vertex order, so a component is identified by
(n_vertices, n_faces, hash of its local face list); components whose signature is unique in the frame are matched
across frames (repeated ones such as hair cards are dropped). On 1,897 peds this brings the torso registration
residual from 4.6 cm to 0.7 cm (median).

Rigid objects (props, vehicles): one gravity-aligned box is fitted in a reference frame (minimum-area rectangle of the
xy hull x z extent, local x = long side) and carried to every other frame with the robust Kabsch rotation and
translation of the matched vertices. Dimensions stay fixed and the rotation is the full 3D one (vehicles tilt up to
~9 deg on slopes, held props rotate freely). Per-frame minimum-area rectangles flip 180 deg in 15.7 % and jump by
other angles in 2.4 % of vehicle frames, which the clip_start rotation policy would mark invalid.

People: the torso (40-75 % of body height, within 22 cm of the pelvis axis) is registered rigidly to a reference frame
(frame-to-reference, not frame-to-frame, so no temporal smoothness is assumed). The lateral axis is the axial mean of
the shoulder line (area-uniform surface samples at 78-84 % height; vertex density is dominated by hands and face, so
vertex-based slices are not used) over all standing frames mapped into the reference frame; facing = its normal,
local x. Each frame's box is gravity-aligned at the registered yaw with extents re-fitted to that frame's mesh.
Front / back (sign of local x) does not matter for the WildDet3D coder (W <= L, yaw in [0, 180)); it is set by a
toe + knee vote and reported in info['facing'] for other uses.
"""
import collections, hashlib

import numpy as np


# ------------------------------------------------------------------ mesh io / correspondence
def read_obj(path):
    """Vertices (N, 3) and triangles (M, 3, 0-based) of a SAIL-VOS 3D (trimesh-exported) mesh.obj."""
    t = open(path).read(); i = t.find('\nv '); j = t.find('\nf ', i)
    V = np.array(t[i:j].replace('v', ' ').split(), float).reshape(-1, 3)
    F = np.array(t[j:].replace('f', ' ').split(), np.int64).reshape(-1, 3) - 1
    return V, F


def unique_components(V, F):
    """{signature: vertex indices (in component order)} for components whose signature is unique in this mesh."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    g = sp.coo_matrix((np.ones(len(F) * 3), (F.ravel(), F[:, [1, 2, 0]].ravel())), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    order = np.argsort(lab, kind='stable'); vb = np.flatnonzero(np.diff(lab[order])) + 1
    fl = lab[F[:, 0]]; forder = np.argsort(fl, kind='stable'); fb = np.flatnonzero(np.diff(fl[forder])) + 1
    faces_of = dict(zip(fl[forder][np.r_[0, fb]], np.split(F[forder], fb)))
    comps = collections.defaultdict(list)
    for vi in np.split(order, vb):
        ff = faces_of.get(lab[vi[0]])
        if ff is None:
            continue
        remap = np.full(vi.max() + 1, -1); remap[vi] = np.arange(len(vi))
        comps[(len(vi), len(ff), hashlib.md5(remap[ff].astype(np.int32).tobytes()).hexdigest()[:12])].append(vi)
    return {k: v[0] for k, v in comps.items() if len(v) == 1}


def surface_samples(V, F, n=6000, seed=0):
    """Area-uniform points on the mesh surface."""
    tri = V[F]; ar = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed); k = rng.choice(len(F), n, p=ar / ar.sum()); u = rng.random((n, 2))
    flip = u.sum(1) > 1; u[flip] = 1 - u[flip]
    return tri[k, 0] + u[:, :1] * (tri[k, 1] - tri[k, 0]) + u[:, 1:] * (tri[k, 2] - tri[k, 0])


def correspondences(frames, min_frac=0.5, max_per_comp=150):
    """frames: list of dicts with 'V' (world vertices) and 'comps' (unique_components), or None.
    Returns (C list of (P, 3) arrays, M list of (P,) bool masks): the same P points in every frame."""
    have = [f for f in frames if f is not None]
    cnt = collections.Counter(k for f in have for k in f['comps'])
    keys = sorted(k for k, m in cnt.items() if m >= min_frac * len(have) and k[0] >= 8)
    sub = [np.linspace(0, k[0] - 1, min(k[0], max_per_comp)).astype(int) for k in keys]
    P = sum(len(s) for s in sub); C, M = [], []
    for f in frames:
        if f is None:
            C.append(None); M.append(None); continue
        c = np.zeros((P, 3)); m = np.zeros(P, bool); o = 0
        for k, s in zip(keys, sub):
            if k in f['comps']:
                c[o:o + len(s)] = f['V'][f['comps'][k][s]]; m[o:o + len(s)] = True
            o += len(s)
        C.append(c); M.append(m)
    return C, M


# ------------------------------------------------------------------ geometry
def robust_kabsch(A, B, keep=0.7, iters=3):
    """Rotation R and translation t with B ~ A @ R.T + t, refitted on the `keep` fraction of best points."""
    w = np.ones(len(A), bool)
    for _ in range(iters):
        ca, cb = A[w].mean(0), B[w].mean(0)
        U, _, Vt = np.linalg.svd((A[w] - ca).T @ (B[w] - cb))
        d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
        r = np.linalg.norm((A - ca) @ R.T + cb - B, axis=1); w = r <= np.quantile(r, keep)
    return R, cb - R @ ca, float(r[w].mean())


def box_corners(lo, hi):
    """8 corners, index bits (x, y, z) -> (lo/hi); corners 4..7 are the local +x face."""
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def box_at_yaw(X, yaw):
    """Gravity-aligned box of points X at a given yaw: (corners_world 8x3, R_world 3x3)."""
    R = rz(yaw); q = X @ R
    return box_corners(q.min(0), q.max(0)) @ R.T, R


def min_area_yaw(X):
    """Yaw of the long side of the minimum-area rectangle of X's xy convex hull (rotating calipers)."""
    from scipy.spatial import ConvexHull
    xy = X[:, :2]
    try:
        xy = xy[ConvexHull(xy).vertices]
    except Exception:
        pass
    best = None
    for i in range(len(xy)):
        e = xy[(i + 1) % len(xy)] - xy[i]
        if np.linalg.norm(e) < 1e-9:
            continue
        a = np.arctan2(e[1], e[0]); q = xy @ rz(a)[:2, :2]; ext = np.ptp(q, 0)
        if best is None or ext[0] * ext[1] < best[0]:
            best = (ext[0] * ext[1], a if ext[0] >= ext[1] else a + np.pi / 2)
    return best[1] if best else 0.0


def _band(X, lo, hi):
    z = X[:, 2]; zl, h = z.min(), np.ptp(z)
    return X[(z >= zl + lo * h) & (z <= zl + hi * h)]


def _shoulder_facing(S):
    """Facing line (unit xy, sign arbitrary) = normal to the shoulder line of area-uniform samples S."""
    P = _band(S, 0.78, 0.84)[:, :2]
    if len(P) < 30:
        return None
    P = P[np.linalg.norm(P - np.median(P, 0), axis=1) < 0.3]
    if len(P) < 30:
        return None
    lr = np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, 1]
    return np.array([-lr[1], lr[0]])


def _front_votes(S, fwd):
    """+1 / -1 votes that fwd is the front: feet extend further forward than back from the ankles; knees sit in
    front of the ankle-hip line. Each cue matches walking direction in ~85 % of frames on SAIL-VOS 3D."""
    z = S[:, 2]; zl, h = z.min(), np.ptp(z); lr = np.array([fwd[1], -fwd[0]])
    side = np.sign((S[:, :2] - S[:, :2].mean(0)) @ lr); toe = 0.0
    for sg in (-1, 1):
        A = S[(z > zl + 0.07 * h) & (z < zl + 0.13 * h) & (side == sg)][:, :2]
        F = S[(z < zl + 0.06 * h) & (side == sg)][:, :2] @ fwd
        if len(A) and len(F):
            a = A.mean(0) @ fwd; toe += (F.max() - a) - (a - F.min())
    K, Ak, Hp = _band(S, 0.25, 0.32), _band(S, 0.07, 0.13), _band(S, 0.45, 0.55)
    knee = (K[:, :2].mean(0) - 0.5 * (Ak[:, :2].mean(0) + Hp[:, :2].mean(0))) @ fwd if len(K) and len(Ak) and len(Hp) else 0
    return [np.sign(toe), np.sign(knee)]


# ------------------------------------------------------------------ tracks
def _fallback(V, yaw_near):
    """Frame without enough matched vertices (LOD switch): min-area yaw candidate (k * 90 deg) closest to the
    nearest registered frame's yaw."""
    cand = min_area_yaw(V) + np.arange(4) * np.pi / 2
    return cand[np.argmin(np.abs(np.angle(np.exp(1j * (cand - yaw_near)))))]


def rigid_track(frames, min_pts=30):
    """frames: list of dicts {'V': world vertices (z up), 'comps': unique_components} or None.
    Returns list of dict(corners 8x3, R 3x3, registered bool) or None, and info."""
    C, M = correspondences(frames)
    idx = [i for i, f in enumerate(frames) if f is not None]
    if not idx:
        return [None] * len(frames), {}
    ref = max(idx, key=lambda i: (M[i].sum(), -abs(i - idx[len(idx) // 2])))
    yaw = min_area_yaw(frames[ref]['V']); R0 = rz(yaw); q = frames[ref]['V'] @ R0
    corners0 = box_corners(q.min(0), q.max(0)) @ R0.T
    out = [None] * len(frames); res = []
    for i in idx:
        m = M[ref] & M[i]
        if m.sum() >= min_pts:
            R, t, r = robust_kabsch(C[ref][m], C[i][m], keep=0.9); res.append(r)
            out[i] = dict(corners=corners0 @ R.T + t, R=R @ R0, registered=True)
    for i in idx:
        if out[i] is None:
            near = min((j for j in idx if out[j] is not None and out[j]['registered']), key=lambda j: abs(j - i), default=None)
            Ry = out[near]['R'] if near is not None else R0
            c, R = box_at_yaw(frames[i]['V'], _fallback(frames[i]['V'], np.arctan2(Ry[1, 0], Ry[0, 0])))
            out[i] = dict(corners=c, R=R, registered=False)
    return out, dict(ref=ref, residual_cm=100 * float(np.median(res)) if res else None,
                     registered=sum(o['registered'] for o in out if o) / len(idx))


def person_track(frames, min_pts=30, stand_h=1.3):
    """frames: list of dicts {'V', 'comps', 'S' (surface_samples)} or None. Returns like rigid_track; boxes are
    gravity-aligned at the registered torso yaw, local +x = facing."""
    C, M = correspondences(frames)
    idx = [i for i, f in enumerate(frames) if f is not None]
    if not idx:
        return [None] * len(frames), {}
    h = {i: np.ptp(frames[i]['S'][:, 2]) for i in idx}
    stand = [i for i in idx if h[i] > stand_h]
    pool = stand or idx
    best = max(M[i].sum() for i in pool); good = [i for i in pool if M[i].sum() >= 0.9 * best]
    ref = good[len(good) // 2]; Sr, Cr = frames[ref]['S'], C[ref]; zl, hr = Sr[:, 2].min(), h[ref]
    pc = np.median(_band(Sr, 0.45, 0.55)[:, :2], 0)
    tor = M[ref] & (Cr[:, 2] > zl + 0.40 * hr) & (Cr[:, 2] < zl + 0.75 * hr) & (np.linalg.norm(Cr[:, :2] - pc, axis=1) < 0.22)
    Rs = {}
    for i in idx:
        m = tor & M[i]
        if m.sum() >= min_pts:
            Rs[i] = robust_kabsch(Cr[m], C[i][m])[0]
    acc = 0j                                            # axial mean of shoulder facing lines in the reference frame
    for i in (stand or idx):
        a = _shoulder_facing(frames[i]['S']) if i in Rs else None
        if a is not None:
            v = Rs[i].T @ np.r_[a, 0]; z = complex(v[0], v[1]); acc += (z / abs(z)) ** 2
    f0 = np.array([np.cos(np.angle(acc) / 2), np.sin(np.angle(acc) / 2)]) if acc else np.array([np.cos(min_area_yaw(frames[ref]['V']) + np.pi / 2), np.sin(min_area_yaw(frames[ref]['V']) + np.pi / 2)])
    fwd = lambda i: (lambda v: v[:2] / np.linalg.norm(v[:2]))(Rs[i] @ np.r_[f0, 0])
    votes = [v for i in stand if i in Rs for v in _front_votes(frames[i]['S'], fwd(i)) if v]
    agree = abs(np.mean(votes)) if votes else 0.0
    if votes and np.sum(votes) < 0:
        f0 = -f0
    yaws = {i: np.arctan2(*fwd(i)[::-1]) for i in Rs}
    out = [None] * len(frames)
    for i in idx:
        reg = i in yaws
        if not reg:
            near = min(yaws, key=lambda j: abs(j - i), default=None)
            yaws[i] = _fallback(frames[i]['V'], yaws[near] if near is not None else np.arctan2(f0[1], f0[0]))
        c, R = box_at_yaw(frames[i]['V'], yaws[i]); out[i] = dict(corners=c, R=R, registered=reg)
    # 85 % per-cue accuracy; with agreement >= 0.3 the per-person vote matches walking direction in ~86 % of people
    return out, dict(ref=ref, registered=len(Rs) / len(idx), standing=len(stand) / len(idx),
                     facing='vote' if agree >= 0.3 else 'unknown', facing_agree=float(agree))


def load_object_frames(mesh_dir, frame_ids, Rt_of, person=False):
    """Read <mesh_dir>/<frame:06d>_mesh/mesh.obj for each frame id, transform OpenGL camera -> z-up GTA world with
    the frame's camera Rt (3x4), and build the per-frame dicts used by rigid_track / person_track."""
    import os
    frames = []
    for fi in frame_ids:
        p = os.path.join(mesh_dir, f'{fi:06d}_mesh', 'mesh.obj')
        if not os.path.exists(p):
            frames.append(None); continue
        V, F = read_obj(p); Rt = Rt_of(fi); Vw = (Rt[:, :3].T @ (V - Rt[:, 3]).T).T
        f = dict(V=Vw, comps=unique_components(V, F))
        if person:
            f['S'] = surface_samples(Vw, F, seed=fi)
        frames.append(f)
    return frames
