"""Full-resolution depth store (``wilddet3d.wt3d.full_depth``) and its loader option.

Checks: the log-uint16 code; a written native-resolution (``original``, dense) store, read through the
loader's resize, pools (``patch_depth``) to the 72x72 cache of the same maps; a sparse store keeps
every LiDAR point the loader's splat can place; the ``vggt_saved`` reader equals ``register_vggt_depth`` + the same
resize/pad; the ``write_depth_cache`` tee leaves the cache unchanged; ``WT3DClipDataset`` /
``frame_inputs`` give ``depth_full`` in the RGB geometry (padding 0, same hflip and depth dropout,
clip starts on stored frames), and nothing changes without the option.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests'))

from wilddet3d.wt3d import full_depth as FD  # noqa: E402
from wilddet3d.data.native_preprocessing import centerpad_preprocessing  # noqa: E402

REL = np.log(1e5)/65535/2 + 1e-6     # max relative error of the code (half a step)


def _maps(hw, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        d = rng.uniform(0.3, 40., hw).astype(np.float32)
        d[rng.random(hw) < 0.2] = np.nan
        d[:5] = 0.
        out.append(d)
    return out


def test_code_round_trip():
    d = np.array([0.005, 0.01, 0.0100001, 0.5, 3.3, 999., 2000., 0., -1., np.nan, np.inf], np.float32)
    q = FD.encode(d)
    assert q.dtype == np.uint16
    assert (q[:7] >= 1).all() and (q[7:] == 0).all()
    back = FD.decode(q)
    assert (back[7:] == 0).all()
    ref = np.clip(d[:7], 0.01, 1000.)
    # half a step everywhere except at the 0.01 m floor, which is coded 1 (0 = invalid): one step there
    assert np.all(np.abs(back[3:7]-ref[3:])/ref[3:] <= REL) and np.all(np.abs(back[:3]-ref[:3])/ref[:3] <= 2*REL)
    x = np.exp(np.random.default_rng(1).uniform(np.log(0.0101), np.log(1000.), 100000)).astype(np.float32)
    assert (np.abs(FD.decode(FD.encode(x))-x)/x).max() <= REL


@pytest.mark.parametrize('hw', [(300, 500), (480, 270), (256, 256)])
def test_store_pools_to_the_72_cache(tmp_path, hw):
    from wilddet3d.data.native_depth_cache import pool_original_depth
    from wilddet3d.depth.optional_depth import patch_depth
    spec = centerpad_preprocessing(list(hw))
    maps, frames = _maps(hw, 3), [0, 4, 8]
    FD.write_full_depth(tmp_path/'v', 'vid', frames, maps, hw, source={'t': 1})
    full, avail = FD.read_full_depth(tmp_path/'v', video_id='vid', preprocessing=spec, frames=[0, 4, 5, 8])
    assert full.shape == (4, 1, 1008, 1008) and avail == [True, True, False, True]
    assert (full[2] == 0).all()
    rh, rw = spec['resized_hw']
    left, right, top, bottom = spec['padding']
    pad = torch.ones(1008, 1008, dtype=torch.bool)
    pad[top:top+rh, left:left+rw] = False
    assert (full[:, 0][:, pad] == 0).all()
    keep = full[[0, 1, 3]]
    p, c = patch_depth(keep, keep > 0, torch.empty(3, 1, 72, 72), (1008, 1008))
    for k, m in enumerate(maps):
        ref_p, ref_c = pool_original_depth(m, list(hw), preprocessing=spec)
        assert np.array_equal(c[k, 0].numpy(), ref_c)
        ok = ref_c > 0
        assert np.all(np.abs(p[k, 0].numpy()[ok]-ref_p[ok])/ref_p[ok] <= REL)


def test_vggt_saved_layout_matches_register_vggt_depth(tmp_path):
    from wilddet3d.data.vggt_native_depth import register_vggt_depth
    hw, saved, scale = (720, 1280), (384, 688), 2.75
    spec = centerpad_preprocessing(list(hw))
    rng = np.random.default_rng(3)
    raw = rng.uniform(0.2, 9., saved).astype(np.float16)
    raw[rng.random(saved) < 0.1] = 0
    metres = raw.astype(np.float32)*np.float32(scale)
    d = tmp_path/'sav_x'
    d.mkdir()
    FD.write_png(d/'12.png', FD.encode(np.where(metres > 0, metres, np.nan)))
    FD.write_meta(d, dict(format=FD.FORMAT, video_id='sav_x', layout='vggt_saved', units='camera_z_meters',
                          source_hw=list(hw), saved_hw=list(saved), metric_scale=scale, frames=[12]))
    full, avail = FD.read_full_depth(d, video_id='sav_x', preprocessing=spec, frames=[12])
    original, _ = register_vggt_depth(raw, source_hw=list(hw), metric_scale=scale, source_units='model_up_to_scale')
    ref = FD.aligned_resized(original, spec)
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    got = full[0, 0, top:top+rh, left:left+rw].numpy()
    assert avail == [True] and np.array_equal(got > 0, ref > 0)
    ok = ref > 0
    assert np.all(np.abs(got[ok]-ref[ok])/ref[ok] <= REL)


def test_tee_keeps_the_cache_and_writes_the_grid(tmp_path, monkeypatch):
    from wilddet3d.wt3d import depth as D
    hw, frames = (120, 160), [0, 4, 8, 12, 16]
    maps = _maps(hw, len(frames), seed=5)
    plain = D.write_depth_cache(tmp_path/'plain.npz', 'vid', frames, iter(maps), hw, source={'a': 1})
    conv = tmp_path/'conv'
    monkeypatch.setenv('WT3D_FULL_DEPTH_WRITE', str(tmp_path/'full'))
    monkeypatch.setenv('WT3D_FULL_DEPTH_WRITE_FROM', str(conv))
    monkeypatch.setenv('WT3D_FULL_DEPTH_WRITE_STRIDE', '8')
    teed = D.write_depth_cache(conv/'wt3d_v1'/'ds'/'train'/'depth'/'vid.npz', 'vid', frames, iter(maps), hw,
                               source={'a': 1})
    a, b = D.read_depth_cache(plain['path']), D.read_depth_cache(teed['path'])
    assert a[0] == b[0] and all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))
    meta = FD.read_meta(tmp_path/'full'/'ds'/'train'/'vid')
    assert meta['frames'] == [0, 8, 16] and meta['layout'] == 'original' and meta['kind'] == 'dense'
    assert sorted(p.name for p in (tmp_path/'full'/'ds'/'train'/'vid').glob('*.png')) == ['0.png', '16.png', '8.png']


def _store_for(video_split, video_id, store, frames, value):
    """Constant-depth store (value(frame)) for a synthetic WT3D video."""
    from wilddet3d.wt3d import schema as S
    video = S.read_video(next((video_split/'videos').glob('*.npz')))
    hw = tuple(video.image_hw)
    maps = [np.full(hw, value(f), np.float32) for f in frames]
    FD.write_full_depth(FD.video_dir(store, video.meta['dataset'], video.meta['split'], video_id),
                        video_id, frames, maps, hw, source={})
    return centerpad_preprocessing(list(hw))


def test_clip_dataset_depth_full(tmp_path):
    pytest.importorskip('vis4d')
    from test_wt3d_clip import _synthetic_video
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    from wilddet3d.data.video_flip import _mirror_columns
    split = _synthetic_video(tmp_path/'syn'/'train'/'videos'/'syn_0.npz', with_masks=True)
    store = tmp_path/'full'
    spec = _store_for(split, 'syn_0', store, [1, 2, 3], lambda f: 1.+f)   # frame 0 not stored
    kw = dict(clip_length=3, random_start=True, rotation_policy='per_frame', seed=3)
    base = WT3DClipDataset([split], tmp_path, **kw)
    with_full = WT3DClipDataset([split], tmp_path, full_depth_root=store, **kw)
    s0, s1 = base[0], with_full[0]
    assert 'depth_full' not in s0['inputs'] and 'depth_full_available' not in s0['meta']
    full = s1['inputs']['depth_full']
    frames = s1['inputs']['source_frame_indices'].tolist()
    assert frames == [1, 2, 3]                            # the start covered by stored maps is preferred
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    for k, f in enumerate(frames):
        inner = full[k, 0, top:top+rh, left:left+rw]
        assert torch.allclose(inner, torch.full_like(inner, 1.+f), rtol=REL)
        assert full[k, 0].sum() == pytest.approx(inner.sum().item())     # padding is 0
    assert s1['meta']['depth_full_available'] == [True, True, True]
    # hflip: the same column mirror as the RGB
    flip = WT3DClipDataset([split], tmp_path, full_depth_root=store, hflip_probability=1.0, **kw)[0]
    assert torch.equal(flip['inputs']['depth_full'], _mirror_columns(full, left, rw))
    assert torch.equal(flip['inputs']['images'], _mirror_columns(s1['inputs']['images'], left, rw))
    # all-frame depth dropout also clears depth_full
    drop = WT3DClipDataset([split], tmp_path, full_depth_root=store, depth_dropout=True, **kw)
    ds = [drop[(0, e, 0)] for e in range(8)]
    for s in ds:
        dropped = torch.tensor(s['meta']['depth_dropped'])
        assert (s['inputs']['depth_full'][dropped] == 0).all()
        assert s['meta']['depth_full_available'] == (~dropped).tolist()


def test_frame_inputs_and_images_view(tmp_path):
    pytest.importorskip('vis4d')
    from test_wt3d_clip import _synthetic_video
    from wilddet3d.wt3d import schema as S
    from wilddet3d.wt3d.model_inputs import frame_inputs
    split = _synthetic_video(tmp_path/'syn'/'train'/'videos'/'syn_0.npz', with_masks=True)
    store = tmp_path/'full'
    _store_for(split, 'syn_0', store, [0, 2], lambda f: 2.)
    video = S.read_video(split/'videos'/'syn_0.npz')
    x = frame_inputs(video, [0, 1, 2], tmp_path, full_depth_root=store)
    assert x['depth_full'].shape == (3, 1, 1008, 1008) and x['depth_full_available'].tolist() == [True, False, True]
    assert (x['depth_full'][1] == 0).all()
    off = frame_inputs(video, [0, 1, 2], tmp_path, full_depth_root=store, use_depth=False)
    assert (off['depth_full'] == 0).all() and not off['depth_full_available'].any()
    assert 'depth_full' not in frame_inputs(video, [0], tmp_path)


def test_tee_count_mismatch_leaves_no_meta(tmp_path, monkeypatch):
    from wilddet3d.wt3d import depth as D
    hw, frames = (60, 80), [0, 1, 2]
    conv = tmp_path/'conv'
    monkeypatch.setenv('WT3D_FULL_DEPTH_WRITE', str(tmp_path/'full'))
    monkeypatch.setenv('WT3D_FULL_DEPTH_WRITE_FROM', str(conv))
    out = conv/'wt3d_v1'/'ds'/'train'/'depth'/'vid.npz'
    store = tmp_path/'full'/'ds'/'train'/'vid'
    FD.write_full_depth(store, 'vid', [0], _maps(hw, 1), hw, source={})      # an older complete store
    for n in (2, 4):                                                          # too few / too many maps
        with pytest.raises(ValueError):
            D.write_depth_cache(out, 'vid', frames, iter(_maps(hw, n)), hw, source={})
        assert FD.read_meta(store) is None and not out.exists()


def test_uncovered_starts_remain_candidates(tmp_path):
    pytest.importorskip('vis4d')
    from test_wt3d_clip import _synthetic_video
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    split = _synthetic_video(tmp_path/'syn'/'train'/'videos'/'syn_0.npz', with_masks=True)
    store = tmp_path/'full'
    _store_for(split, 'syn_0', store, [0, 1], lambda f: 1.)      # no 3-frame clip is fully covered
    s = WT3DClipDataset([split], tmp_path, full_depth_root=store, clip_length=3, random_start=False,
                        rotation_policy='per_frame')[0]
    assert s['meta']['depth_full_available'] == [True, True, False]


def test_splat_keeps_sparse_points():
    hw = (1280, 1920)
    spec = centerpad_preprocessing(list(hw))
    rng = np.random.default_rng(0)
    d = np.full(hw, np.nan, np.float32)
    idx = rng.choice(hw[0]*hw[1], 20000, replace=False)
    d.flat[idx] = rng.uniform(1, 80, len(idx))
    near, splat = FD.aligned_resized(d, spec), FD.splat_resized(d, spec)
    assert splat.shape == tuple(spec['resized_hw'])
    assert (splat > 0).sum() > 0.9*len(idx) > 2*(near > 0).sum()
    # every splatted value is the minimum of the original points landing there
    r, c = np.unravel_index(idx, hw)
    rr = ((r+0.5)*spec['resized_hw'][0]/hw[0]).astype(int)
    cc = ((c+0.5)*spec['resized_hw'][1]/hw[1]).astype(int)
    ref = np.full(spec['resized_hw'], np.inf, np.float32)
    np.minimum.at(ref, (rr, cc), d.flat[idx])
    ref[~np.isfinite(ref)] = 0
    assert np.array_equal(splat, ref)


def test_sparse_store_reads_by_splat(tmp_path):
    hw = (1280, 1920)
    spec = centerpad_preprocessing(list(hw))
    rng = np.random.default_rng(2)
    d = np.full(hw, np.nan, np.float32)
    idx = rng.choice(hw[0]*hw[1], 30000, replace=False)
    d.flat[idx] = rng.uniform(1, 80, len(idx))
    meta = FD.write_full_depth(tmp_path/'w', 'w', [0], [d], hw, source={}, kind='sparse')
    assert meta['kind'] == 'sparse' and meta['source_hw'] == list(hw)
    full, avail = FD.read_full_depth(tmp_path/'w', video_id='w', preprocessing=spec, frames=[0])
    rh, rw = spec['resized_hw']
    left, _, top, _ = spec['padding']
    got = full[0, 0, top:top+rh, left:left+rw].numpy()
    ref = FD.splat_resized(FD.decode(FD.encode(d)), spec)
    assert avail == [True] and np.array_equal(got, ref)
    assert (got > 0).sum() > 0.95*len(idx) > 3*(FD.aligned_resized(d, spec) > 0).sum()
    assert full[0, 0].count_nonzero() == (got > 0).sum()          # nothing in the padding
