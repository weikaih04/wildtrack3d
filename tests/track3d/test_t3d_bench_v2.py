"""Benchmark v2: prompt rule wt3d_prompt_v3 (earliest frame, only an 8 px floor), eval-time re-prompting,
the fast / full suites and their group means, and AUC_given_2D."""
import math

import numpy as np
import pytest

from wilddet3d.eval.track3d import metrics as M
from wilddet3d.eval.track3d.synthetic import make_video
from wilddet3d.wt3d import protocol as PR
from wilddet3d.wt3d import schema as S
from wilddet3d.wt3d import suites as SU


def base():
    meta, arrays = make_video(num_frames=10, num_tracks=3, seed=2, occlude=False)
    return meta, S.normalize_arrays(arrays, 3)


def first_present(arrays, j):
    return int(np.flatnonzero(arrays['presence'][:, j] == S.PRESENT)[0])


@pytest.mark.parametrize('condition', ['small', 'truncated', 'occluded'])
def test_v3_prompts_at_first_appearance_where_v2_waits(condition):
    meta, a = base()
    r = first_present(a, 0)
    if condition == 'small':          # 10 px short side: below v2's 20 px, above v3's 8 px floor
        x1, y1 = a['bbox2D_tight'][r, 0, :2]
        a['bbox2D_tight'][r, 0] = [x1, y1, x1 + 10, y1 + 40]
    elif condition == 'truncated':
        a['truncation'][r, 0] = 0.9
    else:
        a['visibility'][r, 0] = 0.1
    assert PR.choose_prompt(a, 0)['frame_index'] == int(a['frame_index'][r + 1])
    assert PR.choose_prompt(a, 0, PR.EVAL_PROMPT_RULE)['frame_index'] == int(a['frame_index'][r])


@pytest.mark.parametrize('condition', ['tiny', 'no3d', 'smoothed'])
def test_v3_still_needs_measured_3d_and_8px(condition):
    meta, a = base()
    r = first_present(a, 0)
    if condition == 'tiny':
        x1, y1 = a['bbox2D_tight'][r, 0, :2]
        a['bbox2D_tight'][r, 0] = [x1, y1, x1 + 7.9, y1 + 40]
    elif condition == 'no3d':
        a['valid3D'][r, 0] = False
    else:
        a['box3d_source'][r, 0] = S.SOURCE['smoothed']
    assert PR.choose_prompt(a, 0, PR.EVAL_PROMPT_RULE)['frame_index'] == int(a['frame_index'][r + 1])


def test_eval_view_reprompts_tracks_unprompted_at_conversion(tmp_path):
    meta, a = base()
    r = first_present(a, 1)
    a['truncation'][:, 1] = 0.9                      # v2 never prompts track 1; v3 does, at its first frame
    meta, a, unprompted = PR.apply_prompt_rule(meta, a)
    assert unprompted == [meta['tracks'][1]['track_id']]
    S.write_video(tmp_path / 'v.npz', meta, a)
    video = S.read_video(tmp_path / 'v.npz')
    assert S.prompted_view(video, rule='stored').num_tracks == 2
    view = S.prompted_view(video)
    assert view.num_tracks == 3
    assert view.meta['tracks'][1]['prompt']['frame_index'] == int(a['frame_index'][r])
    assert view.meta['provenance']['prompt_rule'] == PR.EVAL_PROMPT_RULE
    with pytest.raises(ValueError):
        S.prompted_view(video, rule='v9')


def test_suites_fast_is_capped_full_suite_is_uncapped_and_groups_are_disjoint():
    full, fast = SU.splits('full'), SU.splits('fast')
    assert [s for s, _ in full] == [s for s, _ in fast]
    assert all(n is None for _, n in full)
    assert dict(fast)['ca1m/val'] == 30 and dict(fast)['sav/heldout'] is None
    a = {s for v in SU.GROUP_A.values() for s in v}
    b = {s for v in SU.GROUP_B.values() for s in v}
    assert not a & b and set(SU.FAST_CAP) == a | b
    with pytest.raises(ValueError):
        SU.splits('quick')


def test_group_means_average_splits_per_dataset_and_skip_pseudo_gt():
    datasets = {s: {'AUC': 0.5} for v in SU.GROUP_A.values() for s in v}
    datasets['sav/heldout'] = {'AUC': 0.9}           # pseudo GT: shown, not averaged
    datasets['waymo/val'] = {'AUC': 0.1}
    datasets.update({s: {'AUC': 0.2} for v in SU.GROUP_B.values() for s in v})
    datasets['dynopets/uope56'] = {'AUC': 0.4}
    g = SU.group_means(datasets)
    assert g['A']['datasets']['sav'] == 0.9 and 'sav' not in g['A']['mean_over']
    assert g['A']['mean'] == pytest.approx((0.5 * 6 + 0.1) / 7)
    assert g['B']['datasets']['dynopets'] == pytest.approx(0.3)
    assert g['B']['mean'] == pytest.approx((0.2 * 4 + 0.3) / 5)
    del datasets['hot3d/train']
    g = SU.group_means(datasets)
    assert g['B']['missing'] == ['hot3d'] and math.isnan(g['B']['mean'])


def test_auc_given_2d_scores_only_frames_with_a_correct_2d_box():
    from wilddet3d.eval.track3d import predictions as P
    meta, arrays = make_video(num_frames=12, num_tracks=1, seed=0, occlude=False)
    video = S.prompted_view(S.Video(meta=meta, arrays=S.normalize_arrays(arrays, 1)))
    a = video.arrays
    present = a['presence'] == S.PRESENT
    pred = P.empty(video.video_id, a['frame_index'], video.track_ids, with_bbox2d=True)
    pred.presence_score[:] = np.where(present, 1., 0.)
    pred.has_box3d[:] = a['valid3D']
    pred.center_cam[:] = a['center_cam']
    pred.dimensions[:] = a['dimensions']
    pred.R_cam[:] = a['R_cam']
    pred.bbox2D[:] = np.where(present[..., None], a['bbox2D_tight'], -1)
    rows = np.flatnonzero(present[:, 0])
    bad = rows[len(rows) // 2:]
    pred.bbox2D[bad, 0] += 2000.                     # 2D box wrong (IoU 0) on the second half ...
    pred.center_cam[bad, 0] += 50.                   # ... and the 3D box wrong there too
    config = M.MetricConfig(frame_stride=1, bootstrap=0)
    summary = M.summarize(M.build_table([(video, P.align(pred, video))], config), config)
    assert summary['AUC'] < 0.9
    assert summary['AUC_given_2D'] == pytest.approx(1.0)
