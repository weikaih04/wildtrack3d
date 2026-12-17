"""Independent review: each test pins a suspected bug in the prompted 3D tracking evaluation.

Every test here is expected to FAIL on the reviewed code and pass once the bug is fixed.
"""
import copy
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wilddet3d.eval.track3d import metrics as M
from wilddet3d.eval.track3d import predictions as P
from wilddet3d.wt3d import schema as S
from wilddet3d.eval.track3d.evaluate import evaluate_videos
from wilddet3d.wt3d.schema import ABSENT, PRESENT, Video, normalize_arrays
from wilddet3d.eval.track3d.synthetic import make_video

CFG = M.MetricConfig(bootstrap=0)


def video(num_frames=20, num_tracks=3, seed=0, fps=10., **kw):
    meta, arrays = make_video(num_frames=num_frames, num_tracks=num_tracks, seed=seed, fps=fps, **kw)
    return Video(meta, normalize_arrays(arrays, num_tracks))


def oracle(v):
    a = v.arrays
    pred = P.empty(v.video_id, a['frame_index'], v.track_ids, with_bbox2d=True)
    present = a['presence'] == PRESENT
    pred.presence_score[:] = present
    pred.has_box3d[:] = a['valid3D']
    pred.center_cam[:] = a['center_cam']
    pred.dimensions[:] = a['dimensions']
    pred.R_cam[:] = a['R_cam']
    pred.bbox2D[:] = np.where(present[..., None], a['bbox2D_tight'], -1)
    return pred


def run(v, pred, config=CFG):
    preds = pred if isinstance(pred, dict) else {v.video_id: pred}
    return evaluate_videos([v], preds, config, with_bootstrap=False, with_strata=False)['summary']


def spinning_video(rate_rad_s, num_frames=20, fps=10.):
    """One box at a fixed position spinning about the camera y axis (W != L)."""
    t = np.arange(num_frames)/fps
    center = np.tile([0., 0., 6.], (num_frames, 1, 1))
    dims = np.tile([1., 1., 2.], (num_frames, 1, 1))
    R = Rotation.from_euler('y', (rate_rad_s*t)[:, None]).as_matrix()[:, None]
    meta, arrays = make_video(num_frames=num_frames, num_tracks=1, fps=fps, tracks=(center, dims, R), occlude=False)
    return Video(meta, normalize_arrays(arrays, 1))


# ------------------------------------------------------------------------------------------------
# 1. Composite score: undefined TP errors (no true positives) are scored as PERFECT.

def test_wts_counts_undefined_tp_errors_as_worst():
    # metrics.py composite(): clip01(nan) -> 0, so 1 - clip01(nan) = 1 (best). nuScenes NDS uses 1 (worst).
    nothing = {'AUC': 0., 'ATE': math.nan, 'ASE': math.nan, 'AOE': math.nan, 'presence_F1max': 0.}
    assert M.composite(nothing) == pytest.approx(0.)


def test_empty_submission_does_not_rank_near_a_real_tracker():
    v = video()
    empty = run(v, {})
    a = v.arrays
    pred = oracle(v)
    diag = np.array([np.median(np.linalg.norm(a['dimensions'][:, j], axis=-1)) for j in range(v.num_tracks)])
    pred.center_cam += (0.3*diag)[None, :, None]*np.array([1., 0, 0])   # every box 0.3 diagonals off
    real = run(v, pred)
    # Today: empty WTS 0.52 vs real 0.57 — an empty prediction file is almost as good as a tracker.
    assert empty['WTS'] < 0.5*real['WTS']


# ------------------------------------------------------------------------------------------------
# 2. Presence F1max sweeps tau = 0 with ``score >= tau``: missing predictions (score 0, documented as
#    "predicted absent") then count as "visible", so a submission with NO predictions gets F1max ~0.97.

def test_presence_f1max_of_empty_submission_is_not_high():
    s = run(video(), {})
    assert not (s['presence_F1max'] > 0.), (s['presence_F1max'], s['presence_F1max_threshold'])


# ------------------------------------------------------------------------------------------------
# 3. ATE_SA is computed on the TPs of the *unaligned* error, so a pure global scale error (which
#    the SA variant exists to remove) leaves ATE_SA undefined (NaN) while AUC_SA / NP_AUC_SA are 1.

def test_scale_aligned_ate_is_defined_and_zero_for_a_pure_scale_error():
    v = video()
    pred = oracle(v)
    pred.center_cam *= 2.
    pred.dimensions *= 2.
    s = run(v, pred)
    assert s['AUC_SA'] == pytest.approx(1) and s['NP_AUC_SA'] == pytest.approx(1)
    assert s['ATE_SA'] == pytest.approx(0, abs=1e-6)


# ------------------------------------------------------------------------------------------------
# 4. rotation_rate_error compares only the MAGNITUDES of consecutive relative rotations, so a box
#    spinning the wrong way at the right speed has zero rotation-rate error (design: difference of
#    the adjacent-frame relative rotations w.r.t. GT motion).

def test_rotation_rate_error_sees_wrong_spin_direction():
    v = spinning_video(0.5)                    # GT: +0.5 rad/s about y
    pred = oracle(v)
    t = v.arrays['timestamp_s']
    pred.R_cam[:, 0] = Rotation.from_euler('y', (-0.5*t)[:, None]).as_matrix()   # same speed, opposite direction
    s = run(v, pred)
    assert s['rotation_rate_error'] > 30.      # true discrepancy is 1 rad/s = 57 deg/s


# ------------------------------------------------------------------------------------------------
# 5. Track-loss runs are formed over the GT-present subsequence, so two isolated one-frame misses
#    on either side of a long (correctly reported) absence are counted as one >= 1 s loss.

def test_track_loss_does_not_bridge_an_absence():
    meta, arrays = make_video(num_frames=40, num_tracks=1, fps=10., occlude=False)
    arrays['presence'][15:30, 0] = ABSENT      # 1.5 s out of view
    arrays['bbox2D_tight'][15:30, 0] = -1
    v = Video(meta, normalize_arrays(arrays, 1))
    assert S.validate(meta, arrays).errors == []
    pred = oracle(v)
    pred.has_box3d[14, 0] = False              # 0.1 s miss before the absence
    pred.has_box3d[30, 0] = False              # 0.1 s miss after re-appearance
    s = run(v, pred)
    assert s['lost_fraction'] == pytest.approx(0.)


# ------------------------------------------------------------------------------------------------
# 6. 2D Success uses IoU >= tau with tau = 0 included, so a visible prediction whose box misses the
#    object entirely (or has no box at all) earns 1/21 per frame. got10k/pysot (the design's
#    cross-check) use IoU > tau on linspace(0, 1, 21).

def test_auc2d_gives_no_credit_for_zero_overlap():
    v = video(occlude=False)
    pred = oracle(v)
    pred.bbox2D[..., [0, 2]] += 5000.          # visible, but the 2D boxes never overlap the GT
    s = run(v, pred)
    assert s['AUC_2D'] == pytest.approx(0.)


# ------------------------------------------------------------------------------------------------
# 7. Validator crashes (AttributeError) instead of reporting an error for a non-object provenance.

def test_validator_reports_non_object_provenance():
    meta, arrays = make_video(num_frames=6, num_tracks=2)
    meta['provenance'] = 'convert_x.py'
    report = S.validate(meta, arrays)
    assert any('provenance' in e for e in report.errors)


# ------------------------------------------------------------------------------------------------
# 8. VideoPrediction.check() indexes with has_box3d as given; an integer (uint8) mask from an
#    external npz becomes fancy indexing over frames 0/1, so invalid boxes elsewhere pass validation.

def test_prediction_check_validates_every_box_for_integer_masks(tmp_path):
    v = video()
    pred = oracle(v)
    pred.center_cam[5, 0] = np.nan             # invalid box flagged as present below
    meta = dict(schema='wt3d_pred', schema_version=1, video_id=v.video_id)
    np.savez(tmp_path/f'{v.video_id}.npz', meta_json=np.array(json.dumps(meta)),
             frame_index=pred.frame_index, track_id=pred.track_id, presence_score=pred.presence_score,
             has_box3d=pred.has_box3d.astype(np.uint8), center_cam=pred.center_cam,
             dimensions=pred.dimensions, R_cam=pred.R_cam)
    with pytest.raises(ValueError):
        P.read_predictions(tmp_path)


# ------------------------------------------------------------------------------------------------
# 9. evaluate_videos on an empty video list raises KeyError (Table.__len__ on rows == {}).

def test_evaluate_videos_with_no_videos():
    result = evaluate_videos([], {}, CFG, with_bootstrap=False)
    assert result['summary']['scored_frames'] == 0


# ------------------------------------------------------------------------------------------------
# 10. Track loss ">= 1 s" uses step = min(diff(t)), which float rounding puts just below the frame
#     period, so a run of exactly 1 s (10 frames at 10 fps) is usually NOT counted.

def test_track_loss_counts_a_run_of_exactly_one_second():
    v = video(num_frames=40, num_tracks=1, fps=10., occlude=False)
    pred = oracle(v)
    prompt = v.row(v.meta['tracks'][0]['prompt']['frame_index'])
    present = np.flatnonzero(v.arrays['presence'][:, 0] == PRESENT)
    scored = present[present > prompt]
    pred.has_box3d[scored[5:15], 0] = False     # 10 consecutive frames = 1.0 s at 10 fps
    s = run(v, pred)
    assert s['lost_fraction'] == pytest.approx(10/len(scored))


# ------------------------------------------------------------------------------------------------
# 11. A track with no usable 3D GT on its present frames still enters the headline AUC through its
#     ABSENT frames only, so "predict nothing" scores AUC = 1 on it (and WTS ~1.0 on such a video).
#     With sparse measured 3D (SA-V: measured-only GT) absent frames are over-weighted the same way.

def test_tracks_without_3d_gt_do_not_reward_empty_predictions():
    v = video()
    arrays = {k: x.copy() for k, x in v.arrays.items()}
    arrays['valid3D'][:] = False                # no usable 3D GT anywhere
    v = Video(v.meta, arrays)
    s = run(v, {})
    assert not (s['AUC'] > 0.5), s['AUC']        # today: 1.0


# ------------------------------------------------------------------------------------------------
# 12. box2d_from_3d marks a projection missing when only x1 == -1 (the sentinel test should be
#     all four == -1, as box_present does), dropping a visible box whose left edge is at u = -1.

def test_box2d_from_3d_keeps_a_box_whose_left_edge_projects_to_minus_one():
    from wilddet3d.wt3d import boxes as B
    K = np.eye(3)
    # Axis-aligned box: L = 3 along x, W = 1 along z, centre z = 2 -> front-left corner (-1.5, ., 1.5): u = -1.
    proj, trunc, _ = B.box2d_from_3d(np.array([0., 0., 2.]), np.array([1., 1., 3.]), np.eye(3), K, 4, 4)
    assert B.box_present(proj) and proj[0] == pytest.approx(-1.) and B.box_present(trunc)
