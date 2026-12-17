"""Temporal augmentation of training clips (WT3DClipDataset(temporal=...), data/wt3d_clip.py::parse_temporal):
per-clip frame rate, irregular gaps and time reversal on a synthetic 12 fps video whose object moves along x."""
import numpy as np
import pytest
import torch

from wilddet3d.wt3d import masks as MK
from wilddet3d.wt3d import schema as S

FPS, F = 12., 72          # 6 s of video


def _video(root):
    from PIL import Image
    from wilddet3d.wt3d import boxes as B
    path = root / 'syn' / 'train' / 'videos' / 'syn_0.npz'
    H, W = 120, 160
    a = S.empty_track_arrays(F, 1)
    K = np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]], np.float32)
    a['center_cam'][:, 0, 0] = np.linspace(-0.6, 0.6, F)        # x grows with time: the order is readable
    a['center_cam'][:, 0, 2] = 4.
    a['dimensions'][:, 0] = [0.4, 0.6, 0.8]
    a['R_cam'][:, 0] = np.eye(3)
    a['valid3D'][:] = True
    a['valid3D_components'][:] = True
    a['box3d_source'][:] = S.SOURCE['manual']
    proj, trunc, _ = B.box2d_from_3d(a['center_cam'], a['dimensions'], a['R_cam'], K, W, H)
    a['bbox2D_proj'], a['bbox2D_trunc'] = proj.astype(np.float32), trunc.astype(np.float32)
    a['presence'][:] = 1
    entries = []
    for t in range(F):
        x1, y1, x2, y2 = np.round(a['bbox2D_trunc'][t, 0]).astype(int)
        mask = np.zeros((H, W), bool)
        mask[y1:y2, x1:x2] = True
        a['bbox2D_tight'][t, 0] = B.mask_box(mask)
        entries.append((t, 0, MK.encode(mask)))
    a['mask_rle'], a['mask_index'] = MK.pack(entries)
    frames = np.arange(F, dtype=np.int64)
    a.update(frame_index=frames, timestamp_s=frames / FPS, K=K)
    frame_dir = path.parent / 'frames'
    frame_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for t in range(F):
        p = frame_dir / f'{t}.png'
        Image.fromarray(np.full((H, W, 3), t, np.uint8)).save(p)
        paths.append(str(p))
    a['frame_path'] = np.array(paths)
    meta = dict(schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id='syn_0', dataset='syn', split='train',
                license='test', gt_quality='synthetic',
                source=dict(kind='frames', width=W, height=H, native_fps=FPS, time_base='native_fps'),
                camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='none'),
                tracks=[dict(track_id=0, category_name='box', prompt=None)], modalities={}, provenance=dict(converter='test'))
    info, _ = S.write_video(path, meta, a)
    S.write_index(path.parent.parent, [dict(info, path=f'videos/{path.name}')])
    return path.parent.parent


def _dataset(tmp_path, temporal, clip_length=8):
    pytest.importorskip('vis4d')
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    split = _video(tmp_path)
    return WT3DClipDataset([split], tmp_path, clip_length=clip_length, sampling_fps=2., temporal=temporal,
                           rotation_policy='per_frame')


def _frames(sample):
    return np.asarray(sample['inputs']['source_frame_indices']).tolist()


def test_parse_temporal():
    from wilddet3d.data.wt3d_clip import parse_temporal
    assert parse_temporal(None) is None and parse_temporal('') is None
    t = parse_temporal('fps=1:1,2:2,6:1;jitter=0.3;jitter_range=0.5:1.5;reverse=0.5;until_epoch=9')
    assert t['fps'].tolist() == [1., 2., 6.] and np.allclose(t['weights'], [.25, .5, .25])
    assert (t['jitter'], t['jitter_range'], t['reverse'], t['until_epoch']) == (0.3, (0.5, 1.5), 0.5, 9)
    for bad in ('fps=0:1', 'fps=2:0', 'fps=2:1;jitter=2', 'fps=2:1;jitter_range=1.5:0.5'):
        with pytest.raises(ValueError):
            parse_temporal(bad)


def test_off_is_unchanged(tmp_path):
    plain = _dataset(tmp_path / 'a', None)
    same = _dataset(tmp_path / 'b', None)
    for i in range(4):
        assert _frames(plain[(0, i, 0)]) == _frames(same[(0, i, 0)])
    assert np.diff(_frames(plain[0])).tolist() == [6] * 7              # 2 fps on a 12 fps video


@pytest.mark.parametrize('fps,step', [(6., 2), (3., 4), (12., 1), (1., 10)])
def test_frame_rate(tmp_path, fps, step):
    # 1 fps needs 7 x 12 = 84 frames: the video has 72, so the largest stride that fits one clip (10: 70 < 72) is used
    ds = _dataset(tmp_path, dict(fps={fps: 1.}))
    for i in range(3):
        assert set(np.diff(_frames(ds[(0, i, 0)])).tolist()) == {step}


def test_frame_rate_mixture_and_curriculum(tmp_path):
    ds = _dataset(tmp_path, dict(fps={2.: 1., 6.: 1.}, until_epoch=2))
    steps = {np.diff(_frames(ds[(0, e, k)]))[0] for e in (0, 1) for k in range(20)}
    assert steps == {2, 6}
    assert {np.diff(_frames(ds[(0, 2, k)]))[0] for k in range(10)} == {6}     # after until_epoch: plain 2 fps


def test_reverse(tmp_path):
    ds = _dataset(tmp_path, dict(fps={2.: 1.}, reverse=1.))
    sample = ds[0]
    frames = _frames(sample)
    assert np.all(np.diff(frames) == -6)
    stamps = np.asarray(sample['inputs']['timestamps_s'])
    assert np.allclose(np.diff(stamps), 0.5)                                     # the clip's clock runs forward
    x = sample['targets']['boxes3d_cam'][:, 0, 0].numpy()
    assert np.all(np.diff(x) < 0)                                                # the object now moves towards -x
    assert sample['inputs']['object_ids'] == [0]


def test_jitter(tmp_path):
    ds = _dataset(tmp_path, dict(fps={2.: 1.}, jitter=1., jitter_range=(0.5, 1.5)))
    seen = set()
    for i in range(10):
        gaps = np.diff(_frames(ds[(0, i, 0)]))
        assert len(gaps) == 7 and gaps.min() >= 3 and gaps.max() <= 9           # 6 x [0.5, 1.5]
        seen.update(gaps.tolist())
    assert len(seen) > 3                                                         # irregular, not one stride


def test_inputs_match_frames(tmp_path):
    """Image t of the synthetic video has gray value t: the decoded clip follows the sampled (reversed) frames."""
    ds = _dataset(tmp_path, dict(fps={6.: 1.}, reverse=1., jitter=1.))
    sample = ds[0]
    frames = _frames(sample)
    images = sample['inputs']['images']
    assert images.shape[0] == len(frames) == 8
    means = images.float().flatten(1).mean(1)
    order = np.argsort(np.argsort(means.numpy()))
    assert order.tolist() == np.argsort(np.argsort(frames)).tolist()            # brightness order = frame order
    assert torch.isfinite(sample['targets']['boxes3d_cam']).all()
