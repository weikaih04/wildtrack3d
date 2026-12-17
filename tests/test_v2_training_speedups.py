"""Keyframe-seek decoding parity and skip-invalid replacement for unattended V2 runs."""
from fractions import Fraction

import numpy as np
import pytest

av = pytest.importorskip('av')

from wilddet3d.data.clip_ops import decode_video_frames, decode_video_frames_seek
from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset


def write_video(path, frames=72, size=(64, 48), gop=12):
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=24)
        stream.width, stream.height, stream.pix_fmt = size[0], size[1], 'yuv420p'
        stream.codec_context.gop_size = gop
        stream.options = {'bf': '2'}
        for i in range(frames):
            image = np.zeros((size[1], size[0], 3), np.uint8)
            image[..., 0] = (i * 7) % 256
            image[(i * 3) % size[1], :, 1] = 255
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.mark.parametrize('indices', [[0, 12, 24], [5, 17, 29, 41], [30, 34, 38, 42, 46, 50, 54, 58], [71], [13, 14, 15]])
def test_seek_decoder_matches_sequential_reference(tmp_path, indices):
    path = tmp_path/'clip.mp4'
    write_video(path)
    a = decode_video_frames(path, indices, source_hw=[48, 64])
    b = decode_video_frames_seek(path, indices, source_hw=[48, 64])
    assert np.array_equal(a.source_frame_indices, b.source_frame_indices)
    assert np.array_equal(a.timestamps_s, b.timestamps_s)
    assert a.metadata['pts_origin_s'] == b.metadata['pts_origin_s']
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a.images, b.images))


def test_seek_decoder_rejects_frames_past_the_end(tmp_path):
    path = tmp_path/'clip.mp4'
    write_video(path, frames=20)
    with pytest.raises(ValueError):
        decode_video_frames_seek(path, [10, 30], source_hw=[48, 64])


def test_skip_invalid_replaces_failing_sample_deterministically():
    ds = NativeMaskVideoDataset.__new__(NativeMaskVideoDataset)
    ds.records = [dict(video_id=f'v{i}') for i in range(10)]
    ds.skipped = []
    calls = []

    def build(item):
        index = item[0] if isinstance(item, tuple) else item
        calls.append(index)
        if index == 3:
            raise ValueError('no clip start has a visible object')
        return dict(index=index, item=item)

    ds._build = build
    sample = ds._build_or_replace((3, 2, 0))
    assert calls == [3, (3 + 7919) % 10] and sample['item'] == ((3 + 7919) % 10, 2, 0)
    assert ds.skipped and ds.skipped[0]['video_id'] == 'v3'


def test_skip_invalid_gives_up_after_eight_failures():
    ds = NativeMaskVideoDataset.__new__(NativeMaskVideoDataset)
    ds.records = [dict(video_id=f'v{i}') for i in range(10)]
    ds.skipped = []

    def build(item):
        raise ValueError('broken')

    ds._build = build
    with pytest.raises(RuntimeError, match='eight consecutive'):
        ds._build_or_replace(1)
    assert len(ds.skipped) == 8
