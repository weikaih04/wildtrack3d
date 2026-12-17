"""Golden tests: metric values that are known exactly for constructed predictions."""
import copy
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from wilddet3d.eval.track3d import metrics as M
from wilddet3d.eval.track3d import predictions as P
from wilddet3d.eval.track3d.evaluate import evaluate, evaluate_videos, render_markdown, write_report
from wilddet3d.wt3d.schema import ABSENT, PRESENT, Video, normalize_arrays, write_index, write_video
from wilddet3d.eval.track3d.synthetic import make_tracks, make_video

CFG = replace(M.MetricConfig(), bootstrap=50)


def video(num_frames=20, num_tracks=3, seed=0, fps=10., **kw):
    meta, arrays = make_video(num_frames=num_frames, num_tracks=num_tracks, seed=seed, fps=fps, **kw)
    return Video(meta, normalize_arrays(arrays, num_tracks))


def oracle(v, *, score_absent=0.):
    """Predictions equal to the GT (score 1 when present, score_absent otherwise)."""
    a = v.arrays
    pred = P.empty(v.video_id, a['frame_index'], v.track_ids, with_bbox2d=True)
    present = a['presence'] == PRESENT
    pred.presence_score[:] = np.where(present, 1., score_absent)
    pred.has_box3d[:] = a['valid3D']
    pred.center_cam[:] = a['center_cam']
    pred.dimensions[:] = a['dimensions']
    pred.R_cam[:] = a['R_cam']
    pred.bbox2D[:] = np.where(present[..., None], a['bbox2D_tight'], -1)
    return pred


def run(v, pred, config=CFG):
    videos = v if isinstance(v, list) else [v]
    preds = pred if isinstance(pred, dict) else {v.video_id: pred}
    return evaluate_videos(videos, preds, config, with_bootstrap=False)['summary']


def test_perfect_predictions_score_perfectly():
    v = video()
    s = run(v, oracle(v))
    assert s['absent_frames'] > 0
    # 2D success follows got10k/OTB (IoU > tau, tau in 0..1): a perfect frame fails only tau = 1.
    assert 20/21 - 1e-9 <= s['AUC_2D'] < 1 and s['mean_IoU2D'] == pytest.approx(1)
    for key in ('AUC', 'AUC_SA', 'AUC_presence_aware', 'Success@0.5', 'NP_AUC', 'TP_fraction', 'presence_F1max',
                'presence_F1', 'mean_IoU3D', 'WTS'):
        assert s[key] == pytest.approx(1, abs=1e-6), key
    for key in ('ATE', 'ATE_SA', 'AOE', 'AOE_canonical', 'ASE', 'absent_FP_rate', 'lost_fraction', 'flip_rate',
                'center_jitter', 'rotation_rate_error', 'size_cv_gap'):
        assert s[key] == pytest.approx(0, abs=1e-5), key
    assert s['redetect_events'] == 3 and s['redetect_AUC'] == pytest.approx(1)


def test_center_offset_gives_exact_precision_curve_and_ate():
    v = video()
    pred = oracle(v)
    a = v.arrays
    diag = np.array([np.median(np.linalg.norm(a['dimensions'][:, j], axis=-1)) for j in range(v.num_tracks)])
    direction = np.array([1., 0, 0])
    pred.center_cam += (0.12*diag)[None, :, None]*direction
    s = run(v, pred)
    assert s['ATE'] == pytest.approx(0.12, abs=1e-5)
    assert s['NP_AUC'] == pytest.approx(18/20, abs=1e-6)   # thresholds 0.05 and 0.10 fail
    assert s['NP@0.25'] == pytest.approx(1) and s['AUC'] < 1
    assert s['center_jitter'] == pytest.approx(0, abs=1e-4)  # a constant offset is not jitter (float32 noise only)


def test_global_scale_is_removed_by_scale_alignment():
    v = video()
    pred = oracle(v)
    pred.center_cam *= 1.3
    pred.dimensions *= 1.3
    s = run(v, pred)
    assert s['AUC'] < 0.9
    assert s['AUC_SA'] == pytest.approx(1, abs=1e-6) and s['ATE_SA'] == pytest.approx(0, abs=1e-6)


def test_box_relabelling_is_not_an_error():
    v = video()
    pred = oracle(v)
    pred.R_cam[:] = pred.R_cam @ Rotation.from_euler('y', 90, degrees=True).as_matrix().astype(np.float32)
    pred.dimensions[:] = pred.dimensions[..., [2, 1, 0]]
    s = run(v, pred)
    assert s['AUC'] == pytest.approx(1, abs=1e-6)
    assert s['AOE_canonical'] == pytest.approx(0, abs=1e-4)
    assert s['AOE'] == pytest.approx(0, abs=1e-3)   # WildDet3D canonicalisation resolves the W/L swap
    assert s['flip_rate'] == 0


def test_always_visible_is_penalised_on_absent_frames():
    v = video()
    pred = oracle(v, score_absent=1.)
    s = run(v, pred)
    assert s['absent_FP_rate'] == pytest.approx(1)
    assert s['AUC'] == pytest.approx(1)                 # headline: present frames only
    assert s['AUC_presence_aware'] < 1 and s['presence_P'] < 1 and s['presence_R'] == pytest.approx(1)


def test_no_predictions():
    v = video()
    s = run(v, {})
    rows = M.build_table([(v, P.align(None, v))], CFG).rows
    assert s['AUC'] == 0 and s['TP_fraction'] == 0 and np.isnan(s['ATE'])
    # Presence-aware variant: only absent frames succeed -> track-macro share of absent scored frames.
    expected = np.mean([rows['absent'][rows['track'] == j].mean() for j in np.unique(rows['track'])])
    assert s['AUC_presence_aware'] == pytest.approx(expected)
    assert s['presence_R'] == 0


def test_prompt_and_earlier_frames_are_not_scored():
    v = video()
    pred = oracle(v)
    for j, track in enumerate(v.meta['tracks']):
        row = v.row(track['prompt']['frame_index'])
        pred.presence_score[:row + 1, j] = 0
        pred.has_box3d[:row + 1, j] = False
    assert run(v, pred)['AUC'] == pytest.approx(1)


def test_jitter_and_real_flips_are_detected_but_symmetries_are_not():
    v = video(num_frames=30)
    rng = np.random.default_rng(0)
    noisy = oracle(v)
    noisy.center_cam += rng.normal(0, 0.05, noisy.center_cam.shape).astype(np.float32)
    assert run(v, noisy)['center_jitter'] > 1
    sym = oracle(v)
    sym.R_cam[1::2] = sym.R_cam[1::2] @ Rotation.from_euler('z', 180, degrees=True).as_matrix().astype(np.float32)
    s = run(v, sym)
    assert s['flip_rate'] == 0 and s['rotation_rate_error'] == pytest.approx(0, abs=1e-3) and s['AUC'] == pytest.approx(1)
    flip = oracle(v)
    flip.R_cam[1::2] = flip.R_cam[1::2] @ Rotation.from_euler('y', 90, degrees=True).as_matrix().astype(np.float32)
    s = run(v, flip)
    assert s['flip_rate'] > 0.5 and s['rotation_rate_error'] > 100


def test_track_loss_counts_runs_of_at_least_one_second():
    v = video(num_frames=40, num_tracks=1, fps=10., occlude=False)
    pred = oracle(v)
    rows = np.flatnonzero(v.arrays['presence'][:, 0] == PRESENT)
    pred.has_box3d[rows[10:25], 0] = False          # 15 frames = 1.4 s at 10 fps
    pred.has_box3d[rows[30:33], 0] = False          # 3 frames: too short to count
    s = run(v, pred)
    scored = rows[rows > v.row(v.meta['tracks'][0]['prompt']['frame_index'])]
    assert s['lost_fraction'] == pytest.approx(15/len(scored))


def test_redetection_after_occlusion():
    v = video(num_frames=20, num_tracks=1)
    pred = oracle(v)
    assert v.arrays['presence'][3, 0] == ABSENT and v.arrays['presence'][4, 0] == PRESENT
    pred.has_box3d[4:6, 0] = False                  # misses the first 2 frames after re-appearance
    s = run(v, pred)
    window = (v.arrays['timestamp_s'] >= v.arrays['timestamp_s'][4]) & (v.arrays['timestamp_s'] <= v.arrays['timestamp_s'][4] + 1.)
    expected = (window.sum() - 2)/window.sum()
    assert s['redetect_events'] == 1 and s['redetect_AUC'] == pytest.approx(expected)


def test_temporal_metrics_are_in_physical_units():
    results = []
    for fps in (10., 30.):
        n = int(3*fps)
        tracks = make_tracks(n, 1, seed=4, fps=fps)
        meta, arrays = make_video(num_frames=n, num_tracks=1, fps=fps, tracks=tracks, occlude=False)
        v = Video(meta, normalize_arrays(arrays, 1))
        pred = oracle(v)
        t = v.arrays['timestamp_s']
        pred.center_cam[:, 0, 0] += (0.5*0.4*t**2).astype(np.float32)   # constant extra acceleration 0.4 m/s^2
        diag = np.median(np.linalg.norm(v.arrays['dimensions'][:, 0], axis=-1))
        results.append(run(v, pred)['center_jitter']*diag)
    assert results[0] == pytest.approx(0.4, rel=1e-3) and results[1] == pytest.approx(0.4, rel=1e-3)


def test_alignment_ignores_extra_frames_and_reports_unknown_tracks():
    v = video()
    pred = oracle(v)
    extra = P.empty(v.video_id, np.r_[pred.frame_index, 9999], [*v.track_ids, 77])
    extra.presence_score[:-1, :-1] = pred.presence_score
    extra.has_box3d[:-1, :-1] = pred.has_box3d
    extra.center_cam[:-1, :-1] = pred.center_cam
    extra.dimensions[:-1, :-1] = pred.dimensions
    extra.R_cam[:-1, :-1] = pred.R_cam
    aligned = P.align(extra, v)
    assert aligned.unmatched_tracks == [77]
    assert run(v, extra)['AUC'] == pytest.approx(1)


def test_prediction_files_round_trip(tmp_path):
    v = video()
    pred = oracle(v)
    P.write_prediction(tmp_path/'npz'/f'{v.video_id}.npz', pred)
    loaded = P.read_predictions(tmp_path/'npz')[v.video_id]
    assert np.array_equal(loaded.R_cam, pred.R_cam) and np.array_equal(loaded.presence_score, pred.presence_score)
    lines = []
    import json
    for i, f in enumerate(pred.frame_index):
        for j, t in enumerate(pred.track_id):
            row = dict(video_id=v.video_id, frame_index=int(f), track_id=int(t), presence_score=float(pred.presence_score[i, j]))
            if pred.has_box3d[i, j]:
                row.update(center_cam=pred.center_cam[i, j].tolist(), dimensions=pred.dimensions[i, j].tolist(),
                           R_cam=pred.R_cam[i, j].tolist())
            lines.append(json.dumps(row))
    (tmp_path/'p.jsonl').write_text('\n'.join(lines))
    from_json = P.read_predictions(tmp_path/'p.jsonl')[v.video_id]
    assert run(v, from_json)['AUC'] == pytest.approx(1)
    bad = copy.deepcopy(pred)
    bad.R_cam[0, 0] = np.diag([1, 1, -1])
    bad.has_box3d[0, 0] = True
    with pytest.raises(ValueError, match='proper-rotation'):
        bad.check()


def test_bootstrap_identity_draw_matches_summary_and_ci_brackets():
    videos = [video(seed=s) for s in range(6)]
    rng = np.random.default_rng(1)
    preds = {}
    for v in videos:
        p = oracle(v)
        p.center_cam += rng.normal(0, 0.3, p.center_cam.shape).astype(np.float32)
        preds[v.video_id] = p
    table = M.build_table([(v, P.align(preds[v.video_id], v)) for v in videos], CFG)
    summary = M.summarize(table, CFG)
    identity = M.from_video_values(M.per_video_values(table, CFG))
    for key in identity:
        assert identity[key] == pytest.approx(summary[key], nan_ok=True, abs=1e-9), key
    ci = M.bootstrap(table, replace(CFG, bootstrap=200))
    assert ci['AUC'][0] <= summary['AUC'] <= ci['AUC'][1]


def test_strata_partition_present_frames():
    v = video(num_frames=30, num_tracks=4)
    table = M.build_table([(v, P.align(oracle(v), v))], CFG)
    st = M.strata(table, CFG)
    present3d = int((table.rows['present'] & table.rows['gt3d']).sum())
    assert sum(b['frames'] for b in st['distance'].values()) == present3d
    assert sum(b['frames'] for b in st['size'].values()) == len(table)


def test_evaluate_report_end_to_end(tmp_path):
    rows = []
    for i in range(3):
        meta, arrays = make_video(video_id=f'v{i}', seed=i, num_frames=15)
        info, _ = write_video(tmp_path/'gt'/'videos'/f'v{i}.npz', meta, arrays)
        rows.append(dict(info, path=f'videos/v{i}.npz'))
    write_index(tmp_path/'gt', rows)
    from wilddet3d.wt3d.schema import iter_videos
    preds = {v.video_id: oracle(v) for v in iter_videos(tmp_path/'gt')}
    report = evaluate([tmp_path/'gt'], preds, CFG)
    result = report['datasets']['synthetic/test']
    assert result['summary']['AUC'] == pytest.approx(1) and result['ci95']['AUC'] == [pytest.approx(1)]*2
    assert report['macro']['AUC'] == pytest.approx(1)
    write_report(report, tmp_path/'r.json', tmp_path/'r.md')
    assert '| synthetic/test | synthetic | 3 |' in (tmp_path/'r.md').read_text()
    from wilddet3d.eval.track3d import cli
    for i, (vid, p) in enumerate(preds.items()):
        P.write_prediction(tmp_path/'pred'/f'{vid}.npz', p)
    cli.main(['--gt', str(tmp_path/'gt'), '--pred', str(tmp_path/'pred'), '--out', str(tmp_path/'c.json'),
              '--bootstrap', '20'])
    assert (tmp_path/'c.json').exists()


def test_frame_stride_scores_only_the_prompt_grid():
    v = video(num_frames=24, num_tracks=2)
    pred = oracle(v)
    for j, track in enumerate(v.meta['tracks']):
        p = v.row(track['prompt']['frame_index'])
        off_grid = [r for r in range(v.num_frames) if r > p and (r - p) % 3]
        pred.presence_score[off_grid, j] = 0          # a 1/3-rate method predicts nothing in between
        pred.has_box3d[off_grid, j] = False
    assert run(v, pred, replace(CFG, frame_stride=3))['AUC'] == pytest.approx(1)
    assert run(v, pred)['AUC'] < 0.8
    rows = M.build_table([(v, P.align(pred, v))], replace(CFG, frame_stride=3)).rows
    for j, track in enumerate(v.meta['tracks']):
        p = v.row(track['prompt']['frame_index'])
        assert set((rows['row'][rows['track'] == j] - p) % 3) == {0}


def test_lost_fraction_2d_separates_2d_tracking_from_3d_failure():
    v = video(num_frames=40, num_tracks=1, fps=10., occlude=False)
    pred = oracle(v)
    rows = np.flatnonzero(v.arrays['presence'][:, 0] == PRESENT)
    pred.center_cam[rows[10:25], 0, 2] += 50.     # 3D box far away for 1.5 s, 2D box still correct
    s = run(v, pred)
    prompt = v.row(v.meta['tracks'][0]['prompt']['frame_index'])
    scored = rows[rows > prompt]
    assert s['lost_fraction'] == pytest.approx(15/len(scored)) and s['lost_fraction_2d'] == pytest.approx(0)
    pred.bbox2D[rows[10:25], 0] += 4000.           # now the 2D box is lost too
    assert run(v, pred)['lost_fraction_2d'] == pytest.approx(15/len(scored))
