"""Vis4D integration: Track3DVideoDataset samples and Track3DEvaluator end to end."""
import numpy as np
import pytest

pytest.importorskip('vis4d')
from vis4d.data.const import AxisMode  # noqa: E402
from vis4d.data.const import CommonKeys as K  # noqa: E402

from wilddet3d.data.datasets.track3d_video import Track3DVideoDataset  # noqa: E402
from wilddet3d.wt3d import boxes as B  # noqa: E402
from wilddet3d.wt3d import depth as D  # noqa: E402
from wilddet3d.eval.track3d.evaluator import Track3DEvaluator  # noqa: E402
from wilddet3d.wt3d.schema import PRESENT, read_index, write_index, write_video  # noqa: E402
from wilddet3d.eval.track3d.synthetic import make_video  # noqa: E402


@pytest.fixture
def split(tmp_path):
    rows = []
    for i in range(2):
        meta, arrays = make_video(video_id=f'v{i}', seed=i, num_frames=9, num_tracks=3, frame_root=tmp_path)
        frames = arrays['frame_index']
        depth = [np.full((480, 640), 5. + f, np.float32) for f in range(len(frames))]
        info = D.write_depth_cache(tmp_path/'gt'/'depth'/f'v{i}.npz', f'v{i}', frames, depth, (480, 640), source={})
        meta['modalities']['depth'] = dict(format=info['format'], path=f'gt/depth/v{i}.npz', sha256=info['sha256'])
        written, _ = write_video(tmp_path/'gt'/'videos'/f'v{i}.npz', meta, arrays, check_files=True, root=tmp_path)
        rows.append(dict(written, path=f'videos/v{i}.npz'))
    write_index(tmp_path/'gt', rows)
    return tmp_path


def test_frame_mode_samples(split):
    ds = Track3DVideoDataset([split/'gt'], root=split)
    assert len(ds) == 18 and list(ds.video_mapping['video_to_indices']) == ['v0', 'v1']
    assert ds.video_mapping['video_to_frame_ids']['v0'] == sorted(ds.video_mapping['video_to_frame_ids']['v0'])
    video = ds.videos[0]
    for index in ds.video_mapping['video_to_indices']['v0']:
        data = ds[index]
        row = video.row(data[K.frame_ids])
        a = video.arrays
        assert data[K.images].shape == (1, 480, 640, 3) and data[K.axis_mode] == AxisMode.OPENCV
        present = a['presence'][row] == PRESENT
        assert list(data[K.boxes2d_track_ids]) == list(np.asarray(video.track_ids)[present])
        # boxes3d are exactly the Vis4D form of the stored Omni3D fields
        keep = a['valid3D'][row] & (a['presence'][row] != 0)
        c, d, R = B.from_vis4d(data[K.boxes3d])
        assert np.allclose(c, a['center_cam'][row][keep], atol=1e-5) and np.allclose(d, a['dimensions'][row][keep], atol=1e-5)
        assert np.allclose(R, a['R_cam'][row][keep], atol=1e-5)
        assert data['depth_patches'].shape == (1, 72, 72)
        assert np.allclose(data['depth_patches'][data['depth_coverage'] > 0], 5. + row)
    first = ds[ds.video_mapping['video_to_indices']['v0'][0]]
    assert len(first['prompt_track_ids']) >= 1 and first['prompt_boxes2d'].shape[1] == 4


def test_prompt_clip_mode(split):
    ds = Track3DVideoDataset([split/'gt'], mode='prompt_clip', frame_stride=2, root=split, load_images=False)
    sample = ds[0]
    frames = [f[K.frame_ids] for f in sample['frames']]
    assert frames[0] == sample['prompt_frame_id'] and np.all(np.diff(frames) == 6)  # stored every 3, stride 2
    assert K.images not in sample['frames'][0]


def test_evaluator_with_oracle_predictions_and_gather(split):
    ds = Track3DVideoDataset([split/'gt'], root=split, load_images=False)
    evaluator = Track3DEvaluator([split/'gt'])
    halves = [Track3DEvaluator([split/'gt']), Track3DEvaluator([split/'gt'])]
    for index in range(len(ds)):
        data = ds[index]
        video = ds.videos[0] if data[K.sequence_names] == 'v0' else ds.videos[1]
        row = video.row(data[K.frame_ids])
        a = video.arrays
        present = a['presence'][row] == PRESENT
        boxes = B.to_vis4d(a['center_cam'][row], a['dimensions'][row], a['R_cam'][row])
        boxes[~a['valid3D'][row]] = np.nan
        args = ([data[K.sequence_names]], [data[K.frame_ids]], [np.asarray(video.track_ids)],
                [present.astype(float)], [boxes], [np.where(present[:, None], a['bbox2D_tight'][row], -1)])
        evaluator.process_batch(*args)
        halves[index % 2].process_batch(*args)
    logs, text = evaluator.evaluate('track3d')
    assert logs['synthetic/test/AUC'] == pytest.approx(1) and logs['synthetic/test/ATE'] == pytest.approx(0, abs=1e-5)
    assert '| synthetic/test |' in text
    # Simulated two-rank gather gives the identical result.
    merged = Track3DEvaluator([split/'gt'])
    merged.gather(lambda records: [halves[0]._records, halves[1]._records])
    assert merged.evaluate('track3d')[0] == logs
    evaluator.save('track3d', split/'out')
    assert len(list((split/'out'/'predictions').glob('*.npz'))) == 2 and (split/'out'/'report.json').exists()
