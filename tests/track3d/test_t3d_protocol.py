"""Shared prompt rule wt3d_prompt_v2: eligibility conditions, mask gates, re-prompting, track removal, masks."""
import numpy as np
import pytest

from wilddet3d.wt3d import masks as MK
from wilddet3d.wt3d import protocol as PR
from wilddet3d.wt3d import schema as S
from wilddet3d.eval.track3d.synthetic import make_video


def base(**kw):
    meta, arrays = make_video(num_frames=10, num_tracks=3, seed=2, occlude=False, **kw)
    return meta, S.normalize_arrays(arrays, 3)


def first_present(arrays, j):
    return int(np.flatnonzero(arrays['presence'][:, j] == S.PRESENT)[0])


@pytest.mark.parametrize('condition', ['small', 'truncated', 'occluded', 'no3d', 'smoothed', 'absent'])
def test_each_condition_blocks_the_first_frame(condition):
    meta, a = base()
    r = first_present(a, 0)
    if condition == 'small':
        x1, y1 = a['bbox2D_tight'][r, 0, :2]
        a['bbox2D_tight'][r, 0] = [x1, y1, x1 + 19.9, y1 + 40]
    elif condition == 'truncated':
        a['truncation'][r, 0] = 0.6
    elif condition == 'occluded':
        a['visibility'][r, 0] = 0.4
    elif condition == 'no3d':
        a['valid3D'][r, 0] = False
    elif condition == 'smoothed':
        a['box3d_source'][r, 0] = S.SOURCE['smoothed']
    elif condition == 'absent':
        a['presence'][r, 0] = S.ABSENT
        a['bbox2D_tight'][r, 0] = -1
    eligible = PR.eligible_rows(a, 0)
    assert not eligible[r] and eligible[r + 1]
    assert PR.choose_prompt(a, 0)['frame_index'] == int(a['frame_index'][r + 1])


def test_unknown_visibility_and_truncation_pass_and_trunc_box_is_used_without_tight():
    meta, a = base()
    a['visibility'][:] = -1
    a['truncation'][:] = -1
    r = first_present(a, 1)
    assert PR.eligible_rows(a, 1)[r]
    a['bbox2D_tight'][:, 1] = -1
    prompt = PR.choose_prompt(a, 1)
    assert prompt['source'] == 'bbox2D_trunc' and prompt['bbox2D'] == pytest.approx(a['bbox2D_trunc'][r, 1].tolist())


def test_apply_rule_moves_drops_and_keeps_masks_consistent(tmp_path):
    meta, a = base()
    entries, truth = [], {}
    rng = np.random.default_rng(0)
    for row in range(10):
        for col in range(3):
            mask = rng.random((480, 640)) > 0.995      # noise plus the solid box interior (passes the v2 mask gates)
            x1, y1, x2, y2 = np.round(a['bbox2D_tight'][row, col]).astype(int)
            mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
            entries.append((row, col, MK.encode(mask)))
            truth[(row, col)] = mask
    a['mask_rle'], a['mask_index'] = MK.pack(entries)
    a['valid3D'][:, 1] = False                       # track 1 can never be prompted
    a['valid3D_components'][:, 1] = False
    a['box3d_source'][:, 1] = S.SOURCE['none']
    r = first_present(a, 2)
    a['truncation'][r, 2] = 0.9                      # track 2 moves one frame later
    new_meta, new_arrays, dropped = PR.apply_prompt_rule(meta, a, keep_unprompted=False)
    assert dropped == [meta['tracks'][1]['track_id']]
    assert [t['track_id'] for t in new_meta['tracks']] == [meta['tracks'][0]['track_id'], meta['tracks'][2]['track_id']]
    assert new_meta['tracks'][1]['prompt']['frame_index'] == int(a['frame_index'][r + 1])
    assert new_meta['provenance']['prompt_rule'] == PR.PROMPT_RULE
    info, report = S.write_video(tmp_path/'v.npz', new_meta, new_arrays)
    video = S.read_video(tmp_path/'v.npz', validate_file=True)
    for row in range(10):
        assert np.array_equal(MK.unpack(video, row, 0), truth[(row, 0)])
        assert np.array_equal(MK.unpack(video, row, 1), truth[(row, 2)])   # old column 2 -> new column 1


def test_video_without_promptable_tracks_is_removed():
    meta, a = base()
    a['valid3D'][:] = False
    assert PR.apply_prompt_rule(meta, a, keep_unprompted=False)[0] is None


def test_default_keeps_unprompted_tracks_and_eval_view_drops_them(tmp_path):
    meta, a = base()
    entries, truth = [], {}
    rng = np.random.default_rng(1)
    for row in range(10):
        for col in range(3):
            mask = rng.random((480, 640)) > 0.995      # noise plus the solid box interior (passes the v2 mask gates)
            x1, y1, x2, y2 = np.round(a['bbox2D_tight'][row, col]).astype(int)
            mask[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
            entries.append((row, col, MK.encode(mask)))
            truth[(row, col)] = mask
    a['mask_rle'], a['mask_index'] = MK.pack(entries)
    a['valid3D'][:, 1] = False                       # track 1 can never be prompted
    a['valid3D_components'][:, 1] = False
    a['box3d_source'][:, 1] = S.SOURCE['none']
    new_meta, new_arrays, unprompted = PR.apply_prompt_rule(meta, a)
    assert unprompted == [meta['tracks'][1]['track_id']]
    assert [t['track_id'] for t in new_meta['tracks']] == [t['track_id'] for t in meta['tracks']]
    assert new_meta['tracks'][1]['prompt'] is None and new_meta['tracks'][0]['prompt'] is not None
    S.write_video(tmp_path/'v.npz', new_meta, new_arrays)
    video = S.read_video(tmp_path/'v.npz', validate_file=True)
    view = S.prompted_view(video)
    assert view.track_ids == [meta['tracks'][0]['track_id'], meta['tracks'][2]['track_id']]
    assert view.arrays['presence'].shape[1] == 2 and video.arrays['presence'].shape[1] == 3
    for row in range(10):
        assert np.array_equal(MK.unpack(view, row, 1), truth[(row, 2)])
        assert np.array_equal(MK.unpack(video, row, 1), truth[(row, 1)])
    # all unprompted -> the evaluation view is empty, the file is still a valid training video
    a['valid3D'][:] = False
    m2, a2, _ = PR.apply_prompt_rule(meta, a)
    S.write_video(tmp_path/'w.npz', m2, a2)
    assert S.prompted_view(S.read_video(tmp_path/'w.npz')) is None


def test_rle_area_matches_pycocotools():
    from pycocotools import mask as mask_utils
    rng = np.random.default_rng(3)
    for density in (0., 0.001, 0.3, 0.97, 1.):
        mask = rng.random((61, 83)) < density
        counts = MK.encode(mask)
        assert MK.rle_area(counts) == int(mask.sum()) == int(mask_utils.area({'size': [61, 83], 'counts': counts}))


@pytest.mark.parametrize('case,eligible', [('solid', True), ('few_pixels', False), ('scattered', False), ('missing', False)])
def test_mask_gates_block_degenerate_prompt_masks(case, eligible):
    """v2: with stored masks, the prompt frame needs >= 64 mask pixels filling >= 5% of the prompt box."""
    meta, a = base()
    r = first_present(a, 0)
    x1, y1 = np.floor(a['bbox2D_tight'][r, 0, :2]).astype(int)
    x1, y1 = min(x1, 500), min(y1, 340)
    a['bbox2D_tight'][r, 0] = [x1, y1, x1 + 100, y1 + 100]
    mask = np.zeros((480, 640), bool)
    if case == 'solid':
        mask[y1:y1+30, x1:x1+30] = True                    # 900 px, 9% of the box
    elif case == 'few_pixels':
        mask[y1, x1] = mask[y1+99, x1+99] = True           # SAIL-VOS case: two corner pixels
    elif case == 'scattered':
        mask[y1:y1+100:5, x1:x1+100:5] = True              # 400 px but 4% fill
    entries = [] if case == 'missing' else [(r, 0, MK.encode(mask))]
    a['mask_rle'], a['mask_index'] = MK.pack(entries)
    assert bool(PR.eligible_rows(a, 0)[r]) == eligible
    assert PR.mask_areas(a, 1)[r] == 0
    assert PR.mask_areas({k: v for k, v in a.items() if k != 'mask_index'}, 0) is None
