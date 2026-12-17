"""Masks (RLE packing), depth (point projection, training-format cache) and frame loading."""
import numpy as np
import pytest

from wilddet3d.wt3d import depth as D
from wilddet3d.wt3d import masks as M
from wilddet3d.wt3d import schema as S
from wilddet3d.wt3d.frames import load_frames
from wilddet3d.eval.track3d.synthetic import make_video


def test_mask_pack_unpack_round_trip():
    rng = np.random.default_rng(0)
    meta, arrays = make_video(num_frames=5, num_tracks=2, width=64, height=48)
    truth, entries = {}, []
    for row, col in [(0, 1), (2, 0), (4, 1), (1, 0)]:
        mask = rng.random((48, 64)) > 0.7
        truth[(row, col)] = mask
        entries.append((row, col, M.encode(mask)))
    blob, index = M.pack(entries)
    assert index[:, :2].tolist() == [[0, 1], [1, 0], [2, 0], [4, 1]]  # sorted
    arrays.update(mask_rle=blob, mask_index=index)
    video = S.Video(meta, S.normalize_arrays(arrays, 2))
    for key, mask in truth.items():
        assert np.array_equal(M.unpack(video, *key), mask)
    assert M.unpack(video, 3, 0) is None
    assert S.validate(meta, arrays).errors == []


def test_counts_from_rle_accepts_uncompressed_and_checks_size():
    mask = np.zeros((6, 5), bool)
    mask[1:3, 2:4] = True
    # Column-major run lengths: zeros, ones, ... for a 6x5 mask.
    flat = mask.flatten(order='F').astype(int)
    runs, value, count = [], 0, 0
    for v in flat:
        if v == value:
            count += 1
        else:
            runs.append(count)
            value, count = v, 1
    runs.append(count)
    counts = M.counts_from_rle({'size': [6, 5], 'counts': runs}, 6, 5)
    assert np.array_equal(M.decode_counts(counts, 6, 5), mask)
    with pytest.raises(ValueError, match='size'):
        M.counts_from_rle({'size': [5, 5], 'counts': runs}, 6, 5)
    with pytest.raises(ValueError):
        M.pack([(0, 0, b'')])


def test_points_to_depth_nearest_and_pixel_floor():
    K = np.array([[10., 0, 0], [0, 10, 0], [0, 0, 1]])
    points = np.array([[0.599, 0.0, 1.0],    # u = 5.99 -> column 5
                       [0.6, 0.0, 1.0],      # u = 6.0 -> column 6
                       [1.2, 0.0, 2.0],      # same pixel as previous (u = 6.0), farther
                       [0.1, 0.1, -1.0],     # behind the camera
                       [100., 0, 1.0]])      # outside
    depth = D.points_to_depth(points, K, 4, 8)
    assert depth.dtype == np.float32 and depth.shape == (4, 8)
    assert depth[0, 5] == pytest.approx(1.0) and depth[0, 6] == pytest.approx(1.0)
    assert np.isnan(depth).sum() == 4*8 - 2


def test_depth_cache_matches_training_reader_dense_and_sparse(tmp_path):
    from wilddet3d.data.native_depth_cache import read_native_depth
    from wilddet3d.data.native_preprocessing import centerpad_preprocessing, padding_patch_coverage

    # 1008x1008 source: no resize, no padding, so cell (i, j) is pixels [14i, 14i+14) x [14j, 14j+14).
    dense = np.full((1008, 1008), 5., np.float32)
    sparse = np.full((1008, 1008), np.nan, np.float32)
    sparse[0, 0], sparse[13, 13], sparse[20, 30] = 2., 4., 7.
    info = D.write_depth_cache(tmp_path/'d.npz', 'vid', [4, 8], [dense, sparse], (1008, 1008), source=dict(kind='test'))
    spec = centerpad_preprocessing([1008, 1008])
    depth, coverage = read_native_depth(tmp_path/'d.npz', video_id='vid', preprocessing=spec, frames=[4, 6, 8])
    assert np.allclose(depth[0, 0], 5.) and np.allclose(coverage[0, 0].numpy(), padding_patch_coverage(spec))
    assert (coverage[1] == 0).all() and (depth[1] == -1).all()  # frame 6 has no depth
    assert depth[2, 0, 0, 0] == pytest.approx(3.) and coverage[2, 0, 0, 0] == pytest.approx(2/196)
    assert depth[2, 0, 1, 2] == pytest.approx(7.) and coverage[2, 0, 1, 2] == pytest.approx(1/196)
    assert (coverage[2] > 0).sum() == 2
    assert info['frames_with_depth'] == 2 and info['sha256'] == S.sha256_file(tmp_path/'d.npz')


def test_depth_cache_wide_image_uses_centerpad_geometry(tmp_path):
    from wilddet3d.data.native_depth_cache import read_native_depth
    from wilddet3d.data.native_preprocessing import centerpad_preprocessing, padding_patch_coverage

    hw = (375, 1242)  # KITTI-like
    D.write_depth_cache(tmp_path/'d.npz', 'k', [0], [np.full(hw, 10., np.float32)], hw, source={})
    spec = centerpad_preprocessing(list(hw))
    depth, coverage = read_native_depth(tmp_path/'d.npz', video_id='k', preprocessing=spec, frames=[0])
    assert np.allclose(coverage[0, 0].numpy(), padding_patch_coverage(spec), atol=1e-6)
    assert np.allclose(depth[0, 0][coverage[0, 0] > 0], 10.)


def test_depth_cache_errors(tmp_path):
    with pytest.raises(ValueError, match='registered'):
        D.write_depth_cache(tmp_path/'a.npz', 'v', [0], [np.ones((10, 10), np.float32)], (12, 10), source={})
    with pytest.raises(ValueError, match='increasing'):
        D.write_depth_cache(tmp_path/'a.npz', 'v', [3, 3], [np.ones((10, 10), np.float32)]*2, (10, 10), source={})
    with pytest.raises(ValueError, match='one depth map'):
        D.write_depth_cache(tmp_path/'a.npz', 'v', [0, 1], [np.ones((10, 10), np.float32)], (10, 10), source={})
    assert not (tmp_path/'a.npz').exists()


def test_load_frames_from_images(tmp_path):
    meta, arrays = make_video(num_frames=4, num_tracks=2, frame_root=tmp_path)
    video = S.Video(meta, S.normalize_arrays(arrays, 2))
    images = load_frames(video, [2, 0], root=tmp_path)
    assert [im.shape for im in images] == [(480, 640, 3)]*2 and images[0].dtype == np.uint8
    meta['source']['width'] = 320
    with pytest.raises(ValueError, match='annotations use'):
        load_frames(S.Video(meta, video.arrays), [0], root=tmp_path)


def test_load_frames_from_video_file(tmp_path):
    av = pytest.importorskip('av')
    path = tmp_path/'clip.mp4'
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        for i in range(30):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 8*i, np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    meta, arrays = make_video(num_frames=4, num_tracks=1, width=64, height=48,
                              K=np.array([[40., 0, 32], [0, 40, 24], [0, 0, 1]], np.float32), seed=3,
                              tracks=None)
    meta['source'].update(kind='video', path=str(path), native_fps=24.)
    arrays.pop('frame_path')
    arrays['frame_index'] = np.array([0, 5, 12, 29])
    arrays['timestamp_s'] = arrays['frame_index']/24.
    video = S.Video(meta, S.normalize_arrays(arrays, 1))
    images = load_frames(video, [3, 1])
    assert abs(images[0].mean() - 8*29) < 6 and abs(images[1].mean() - 8*5) < 6


def test_load_frames_applies_source_rotation(tmp_path):
    """A sideways-stored frame (e.g. 3RScan) is turned upright by source.rotation (degrees clockwise)."""
    from PIL import Image
    from wilddet3d.wt3d.frames import load_frames
    stored = np.zeros((4, 6, 3), np.uint8)          # stored 6 wide x 4 high
    stored[0, 0] = 255                               # top-left marker
    Image.fromarray(stored).save(tmp_path/'f.png')
    for rotation, marker in ((90, (0, 3)), (270, (5, 0)), (180, (3, 5))):
        hw = (6, 4) if rotation in (90, 270) else (4, 6)
        video = S.Video(meta=dict(source=dict(kind='frames', rotation=rotation, height=hw[0], width=hw[1])),
                        arrays=dict(frame_path=np.array([str(tmp_path/'f.png')]), frame_index=np.array([0])))
        image = load_frames(video, [0])[0]
        assert image.shape[:2] == hw and image[marker][0] == 255, rotation


def test_sampling_fps_base():
    assert S.sampling_fps_base(dict(time_base='native_fps', native_fps=24.)) == 24.
    assert S.sampling_fps_base(dict(time_base='sensor', native_fps=9.9983)) == 10.
    assert S.sampling_fps_base(dict(time_base='sensor', native_fps=9.9983, nominal_fps=6)) == 6.
    assert S.sampling_fps_base(dict(time_base='nominal', native_fps=8.)) == 8.
