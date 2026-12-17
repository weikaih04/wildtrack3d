"""WT3D-Video format: round trips, defaults, every validator rule, index and atomic writes."""
import copy
import json

import numpy as np
import pytest

from wilddet3d.wt3d import schema as S
from wilddet3d.eval.track3d.synthetic import make_video


@pytest.fixture
def video():
    return make_video(num_frames=10, num_tracks=3, seed=1)


def test_synthetic_video_is_valid(video):
    meta, arrays = video
    report = S.validate(meta, arrays)
    assert report.errors == []
    assert report.warnings.get('bbox2D_proj_inconsistent_with_3d', 0) == 0
    assert report.warnings.get('tight_box_outside_projected_3d', 0) == 0
    assert report.stats['presence_counts']['0'] > 0  # occluded frame exists


def test_write_read_round_trip(tmp_path, video):
    meta, arrays = video
    info, report = S.write_video(tmp_path/'v.npz', meta, arrays)
    assert info['sha256'] == S.sha256_file(tmp_path/'v.npz') and info['num_tracks'] == 3
    loaded = S.read_video(tmp_path/'v.npz', validate_file=True)
    assert loaded.meta == json.loads(json.dumps(meta))
    for name, value in S.normalize_arrays(arrays, 3).items():
        assert loaded.arrays[name].dtype == value.dtype and np.array_equal(loaded.arrays[name], value), name
    assert loaded.num_frames == 10 and loaded.track_ids == [10, 11, 12]
    assert loaded.row(int(arrays['frame_index'][4])) == 4 and loaded.column(11) == 1
    with pytest.raises(KeyError):
        loaded.row(1)


def test_optional_fields_get_documented_defaults(video):
    meta, arrays = video
    for name in ('visibility', 'truncation', 'behind_camera', 'ignore', 'lidar_pts', 'depth_error', 'bbox2D_proj'):
        arrays.pop(name)
    out = S.normalize_arrays(arrays, 3)
    assert (out['visibility'] == -1).all() and (out['lidar_pts'] == -1).all() and not out['ignore'].any()
    assert (out['bbox2D_proj'] == -1).all() and out['lidar_pts'].dtype == np.int32
    assert S.validate(meta, out).errors == []


def test_dtype_casting_is_same_kind_only(video):
    meta, arrays = video
    arrays['center_cam'] = arrays['center_cam'].astype(np.float64)
    arrays['presence'] = arrays['presence'].astype(np.int64)
    out = S.normalize_arrays(arrays, 3)
    assert out['center_cam'].dtype == np.float32 and out['presence'].dtype == np.int8
    bad = dict(arrays, valid3D=arrays['valid3D'].astype(np.uint8))
    with pytest.raises(S.ValidationError, match='boolean'):
        S.normalize_arrays(bad, 3)
    with pytest.raises(S.ValidationError, match='integer'):
        S.normalize_arrays(dict(arrays, presence=arrays['presence'].astype(np.float32)), 3)
    with pytest.raises(S.ValidationError, match='unknown array'):
        S.normalize_arrays(dict(arrays, surprise=np.zeros(3)), 3)


def _set(name, fn):
    def mutate(meta, arrays):
        arrays[name] = fn(arrays[name].copy())
    return mutate


def _meta(fn):
    def mutate(meta, arrays):
        fn(meta)
    return mutate


def _first_present(arrays, column=0):
    return int(np.flatnonzero(arrays['presence'][:, column] == S.PRESENT)[0])


def _reflect(arrays):
    arrays['R_cam'] = arrays['R_cam'].copy()
    arrays['R_cam'][2, 0] = np.diag([1., 1., -1.])


def _absent_with_tight(arrays):
    arrays['presence'] = arrays['presence'].copy()
    arrays['presence'][0, 0] = S.ABSENT
    arrays['bbox2D_tight'] = arrays['bbox2D_tight'].copy()
    arrays['bbox2D_tight'][0, 0] = [10, 10, 50, 50]


def _present_without_box(arrays):
    row = 3  # occluded row: tight missing; also drop trunc
    arrays['presence'] = arrays['presence'].copy()
    arrays['presence'][row, 1] = S.PRESENT
    arrays['bbox2D_trunc'] = arrays['bbox2D_trunc'].copy()
    arrays['bbox2D_trunc'][row, 1] = -1


def _tight_outside(arrays):
    row = _first_present(arrays)
    arrays['bbox2D_tight'] = arrays['bbox2D_tight'].copy()
    arrays['bbox2D_tight'][row + 1, 0] = [600, 400, 700, 470]


CASES = {
    'schema version': (_meta(lambda m: m.update(schema_version=2)), 'schema'),
    'unsafe id': (_meta(lambda m: m.update(video_id='../x')), 'video_id'),
    'gt quality': (_meta(lambda m: m.update(gt_quality='gold')), 'gt_quality'),
    'no license': (_meta(lambda m: m.update(license='')), 'license'),
    'distorted camera': (_meta(lambda m: m['camera'].update(undistorted=False)), 'pinhole'),
    'bad time base': (_meta(lambda m: m['source'].update(time_base='wall')), 'time_base'),
    'frames not increasing': (_set('frame_index', lambda a: a[::-1].copy()), 'frame_index'),
    'timestamp vs fps': (_set('timestamp_s', lambda a: a + 0.01), 'native_fps'),
    'focal': (_set('K', lambda a: a * np.array([[-1, 1, 1], [1, 1, 1], [1, 1, 1]], np.float32)), 'pinhole'),
    'presence value': (_set('presence', lambda a: np.where(a == 1, 2, a).astype(np.int8)), 'presence'),
    'valid3D without component': (_set('valid3D_components', lambda a: np.concatenate([a[..., :3], ~a[..., 3:]], -1)), 'valid3D'),
    'center without depth': (lambda m, a: (a.__setitem__('valid3D', np.zeros_like(a['valid3D'])),
                                           a.__setitem__('valid3D_components', np.stack([a['valid3D_components'][..., 0], ~a['valid3D_components'][..., 1], a['valid3D_components'][..., 2], a['valid3D_components'][..., 3]], -1))), 'depth'),
    'negative dims': (_set('dimensions', lambda a: -a), 'dimensions'),
    'negative depth': (_set('center_cam', lambda a: a * np.array([1, 1, -1], np.float32)), 'depth'),
    'reflection': (lambda m, a: _reflect(a), 'proper rotation'),
    'source none': (_set('box3d_source', lambda a: np.zeros_like(a)), 'box3d_source'),
    'absent with tight': (lambda m, a: _absent_with_tight(a), 'absent'),
    'present without box': (lambda m, a: _present_without_box(a), 'present objects'),
    'tight outside image': (lambda m, a: _tight_outside(a), 'outside the image'),
    'inverted box': (_set('bbox2D_proj', lambda a: a[..., [2, 3, 0, 1]].copy()), 'x2>x1'),
    'visibility range': (_set('visibility', lambda a: a + 3), 'visibility'),
    'lidar pts': (_set('lidar_pts', lambda a: a - 5), 'lidar_pts'),
    'prompt frame missing': (_meta(lambda m: m['tracks'][0]['prompt'].update(frame_index=999)), 'prompt frame'),
    'prompt bbox mismatch': (_meta(lambda m: m['tracks'][0]['prompt'].update(bbox2D=[0, 0, 5, 5])), 'prompt bbox2D'),
    'prompt source': (_meta(lambda m: m['tracks'][0]['prompt'].update(source='mask')), 'prompt needs'),
    'duplicate track': (_meta(lambda m: m['tracks'][1].update(track_id=m['tracks'][0]['track_id'])), 'unique'),
    'no tracks': (_meta(lambda m: m.update(tracks=[])), 'tracks'),
    'missing frame path': (lambda m, a: a.pop('frame_path'), 'frame_path'),
    'pose not rigid': (lambda m, a: a.__setitem__('world_from_camera', np.tile(np.diag([2., 1, 1, 1]), (len(a['frame_index']), 1, 1))), 'rigid'),
    'mask index': (lambda m, a: a.update(mask_rle=np.zeros(4, np.uint8), mask_index=np.array([[0, 7, 0, 4]])), 'mask_index'),
    'mask offsets': (lambda m, a: a.update(mask_rle=np.zeros(4, np.uint8), mask_index=np.array([[0, 0, 2, 9]])), 'offsets'),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_validator_rejects(name, video, tmp_path):
    meta, arrays = copy.deepcopy(video[0]), {k: v.copy() for k, v in video[1].items()}
    mutate, needle = CASES[name]
    mutate(meta, arrays)
    report = S.validate(meta, arrays)
    assert report.errors, name
    assert any(needle in e for e in report.errors), (name, report.errors)
    with pytest.raises(S.ValidationError):
        S.write_video(tmp_path/'bad.npz', meta, arrays)
    assert list(tmp_path.iterdir()) == []  # nothing written, no temporary left


def test_prompt_presence_rule(video):
    meta, arrays = copy.deepcopy(video[0]), {k: v.copy() for k, v in video[1].items()}
    row = S.Video(meta, arrays).row(meta['tracks'][0]['prompt']['frame_index'])
    arrays['presence'][row, 0] = S.UNKNOWN
    arrays['bbox2D_tight'][row, 0] = -1
    assert any('present at its prompt' in e for e in S.validate(meta, arrays).errors)


def test_soft_warnings_count_geometric_inconsistency(video):
    meta, arrays = copy.deepcopy(video[0]), {k: v.copy() for k, v in video[1].items()}
    arrays['bbox2D_proj'][5, 0] += np.array([60, 0, 60, 0], np.float32)
    rows = np.flatnonzero(arrays['presence'][:, 1] == S.PRESENT)
    arrays['bbox2D_tight'][rows[-1], 1] = [0, 0, 4, 4]
    report = S.validate(meta, arrays)
    assert report.errors == []
    assert report.warnings['bbox2D_proj_inconsistent_with_3d'] == 1
    assert report.warnings['tight_box_outside_projected_3d'] >= 1


def test_warning_present_before_prompt(video):
    meta, arrays = copy.deepcopy(video[0]), {k: v.copy() for k, v in video[1].items()}
    rows = np.flatnonzero(arrays['presence'][:, 0] == S.PRESENT)
    later = int(rows[1])
    meta['tracks'][0]['prompt'] = dict(frame_index=int(arrays['frame_index'][later]), source='bbox2D_tight',
                                       bbox2D=arrays['bbox2D_tight'][later, 0].tolist())
    report = S.validate(meta, arrays)
    assert report.errors == [] and report.warnings['present_before_prompt'] == 1


def test_check_files(tmp_path):
    meta, arrays = make_video(num_frames=6, num_tracks=2, frame_root=tmp_path)
    assert S.validate(meta, arrays, check_files=True, root=tmp_path).errors == []
    (tmp_path/str(arrays['frame_path'][0])).unlink()
    assert any('missing frame' in e for e in S.validate(meta, arrays, check_files=True, root=tmp_path).errors)
    meta['modalities']['depth'] = dict(path='nope.npz', format='x', sha256='0')
    assert any('depth cache' in e for e in S.validate(meta, arrays, check_files=True, root=tmp_path).errors)


def test_index_round_trip_and_verification(tmp_path):
    rows = []
    for i in range(3):
        meta, arrays = make_video(video_id=f'v{i}', num_frames=6, num_tracks=2, seed=i)
        info, _ = S.write_video(tmp_path/'videos'/f'v{i}.npz', meta, arrays)
        rows.append(dict(info, path=f'videos/v{i}.npz'))
    S.write_index(tmp_path, rows[::-1])
    loaded = S.read_index(tmp_path, verify=True)
    assert [r['video_id'] for r in loaded] == ['v0', 'v1', 'v2']
    assert [v.video_id for v in S.iter_videos(tmp_path)] == ['v0', 'v1', 'v2']
    with open(tmp_path/'videos'/'v1.npz', 'ab') as stream:
        stream.write(b'x')
    with pytest.raises(S.ValidationError, match='sha256'):
        S.read_index(tmp_path, verify=True)
    with pytest.raises(ValueError, match='duplicate'):
        S.write_index(tmp_path, rows + rows[:1])
    with pytest.raises(ValueError, match='relative'):
        S.write_index(tmp_path, [dict(rows[0], path='/abs/v0.npz')])


def test_read_rejects_other_schema(tmp_path):
    np.savez(tmp_path/'x.npz', meta_json=np.array(json.dumps({'schema': 'other'})))
    with pytest.raises(S.ValidationError, match='not a wt3d_video'):
        S.read_video(tmp_path/'x.npz')


def test_video_accessors_with_per_frame_intrinsics(video):
    meta, arrays = video
    arrays = dict(arrays, K=np.tile(arrays['K'], (len(arrays['frame_index']), 1, 1)))
    v = S.Video(meta, S.normalize_arrays(arrays, 3))
    assert v.K(2).shape == (3, 3)
    with pytest.raises(ValueError):
        v.K()
    assert S.validate(meta, arrays).errors == []
