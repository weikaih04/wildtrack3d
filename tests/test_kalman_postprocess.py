"""Kalman post-processing of WT3D predictions (wilddet3d.eval.track3d.kalman)."""
from types import SimpleNamespace

import numpy as np
import pytest

from wilddet3d.data.rotation_continuity import EQUIVALENCES
from wilddet3d.eval.track3d import kalman
from wilddet3d.eval.track3d.kalman import KalmanConfig, smooth_prediction
from wilddet3d.eval.track3d.predictions import VideoPrediction

F, STRIDE = 41, 2          # grid rows 0, 2, ..., 40 (21 grid frames), 10 FPS -> 0.2 s per grid step


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def make(noise=0.0, seed=0, prompt=0):
    rng = np.random.default_rng(seed)
    t = np.arange(F) / 10.0
    truth = np.stack([0.5 + 0.4*t, 0.2 + 0*t, 8.0 - 1.0*t], 1)                    # constant velocity
    center = truth * np.exp(rng.normal(0, noise, (F, 1)))                         # depth-like noise
    center[:, :2] += rng.normal(0, noise*0.3, (F, 2)) * center[:, 2:3]
    pred = VideoPrediction(video_id='v', frame_index=np.arange(F), track_id=np.array([7]),
                           presence_score=np.ones((F, 1), np.float32), has_box3d=np.ones((F, 1), bool),
                           center_cam=center[:, None].astype(np.float32),
                           dimensions=np.tile([[[1.0, 1.5, 3.0]]], (F, 1, 1)).astype(np.float32),
                           R_cam=np.tile(_ry(0.3)[None, None], (F, 1, 1, 1)).astype(np.float32),
                           bbox2D=np.tile([[[100., 100., 200., 200.]]], (F, 1, 1)).astype(np.float32))
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    video = SimpleNamespace(arrays=dict(frame_index=np.arange(F), timestamp_s=t), image_hw=(480, 640), K=lambda row: K,
                            meta=dict(tracks=[dict(track_id=7, prompt=dict(frame_index=prompt))]))
    return pred, video, truth


@pytest.fixture(autouse=True)
def fixed_stride(monkeypatch):
    monkeypatch.setattr(kalman, 'video_frame_stride', lambda video: STRIDE)


def test_noise_is_reduced_on_grid_and_off_grid_rows_are_untouched():
    pred, video, truth = make(noise=0.05)
    out = smooth_prediction(pred, video, KalmanConfig())
    grid = np.arange(0, F, STRIDE)
    raw_err = np.linalg.norm(pred.center_cam[grid, 0] - truth[grid], axis=1)[5:].mean()
    kf_err = np.linalg.norm(out.center_cam[grid, 0] - truth[grid], axis=1)[5:].mean()
    assert kf_err < 0.8 * raw_err
    off = np.setdiff1d(np.arange(F), grid)
    np.testing.assert_array_equal(out.center_cam[off], pred.center_cam[off])
    np.testing.assert_array_equal(out.presence_score[off], pred.presence_score[off])


def test_noise_free_constant_velocity_is_kept():
    pred, video, truth = make(noise=0.0)
    out = smooth_prediction(pred, video, KalmanConfig())
    grid = np.arange(0, F, STRIDE)
    assert np.abs(out.center_cam[grid, 0] - truth[grid]).max() < 0.05


def test_causal_output_ignores_future_frames():
    pred, video, _ = make(noise=0.05)
    a = smooth_prediction(pred, video, KalmanConfig())
    pred.center_cam[30:] += 5.0
    b = smooth_prediction(pred, video, KalmanConfig())
    np.testing.assert_allclose(a.center_cam[:30], b.center_cam[:30])


def test_coasting_fills_short_dropouts_only():
    pred, video, _ = make()
    pred.presence_score[[10, 12], 0] = 0.1           # 2 grid misses -> coasted
    pred.presence_score[[20, 22, 24], 0] = 0.1       # 3 grid misses -> 2 coasted, third stays hidden
    out = smooth_prediction(pred, video, KalmanConfig(coast=2))
    shown = (out.presence_score[:, 0] >= .5) & out.has_box3d[:, 0]
    assert shown[[10, 12, 20, 22]].all() and not shown[24]
    b = out.bbox2D[10, 0]
    assert b[2] > b[0] >= 0 and b[3] > b[1] >= 0 and b[2] <= 640 and b[3] <= 480     # projected 2D box
    np.testing.assert_array_equal(out.bbox2D[24, 0], pred.bbox2D[24, 0])
    off = smooth_prediction(pred, video, KalmanConfig(coast=0))
    assert not ((off.presence_score[:, 0] >= .5)[[10, 12, 20, 22, 24]]).any()


def test_equivalent_representative_flip_does_not_rotate_the_box():
    pred, video, _ = make()
    pred.R_cam[20, 0] = pred.R_cam[20, 0] @ EQUIVALENCES[1]          # same cuboid, other representative
    pred.dimensions[20, 0] = pred.dimensions[20, 0][[2, 1, 0]]
    out = smooth_prediction(pred, video, KalmanConfig())
    np.testing.assert_allclose(out.R_cam[20, 0], pred.R_cam[18, 0], atol=1e-5)
    np.testing.assert_allclose(out.dimensions[20, 0], [1.0, 1.5, 3.0], atol=1e-5)


def test_far_redetection_restarts_the_filter():
    pred, video, _ = make()
    pred.center_cam[24:, 0, 0] += 6.0                                # identity jump of 6 m sideways
    out = smooth_prediction(pred, video, KalmanConfig())
    np.testing.assert_allclose(out.center_cam[24, 0], pred.center_cam[24, 0], atol=1e-4)


def test_late_prompt_grid_and_output_is_valid():
    pred, video, _ = make(prompt=5)
    out = smooth_prediction(pred, video, KalmanConfig()).check()
    np.testing.assert_array_equal(out.center_cam[[0, 2, 4, 6]], pred.center_cam[[0, 2, 4, 6]])   # off its grid
    assert out.meta['kalman']['mode'] == 'causal'


def test_rts_smoother_beats_causal_filter_on_noise():
    errs = {'causal': [], 'smooth': []}
    for seed in range(10):
        pred, video, truth = make(noise=0.05, seed=seed)
        grid = np.arange(0, F, STRIDE)
        for mode in errs:
            out = smooth_prediction(pred, video, KalmanConfig(mode=mode))
            errs[mode].append(np.linalg.norm(out.center_cam[grid, 0] - truth[grid], axis=1).mean())
    assert np.mean(errs['smooth']) < np.mean(errs['causal'])


def test_fill_between_extrapolates_off_grid_frames_and_leaves_grid_unchanged():
    pred, video, truth = make(noise=0.0)
    base = smooth_prediction(pred, video, KalmanConfig())
    out = smooth_prediction(pred, video, KalmanConfig(fill_between=True))
    grid = np.arange(0, F, STRIDE)
    np.testing.assert_allclose(out.center_cam[grid], base.center_cam[grid])
    off = np.arange(11, F - 1, STRIDE)                       # between converged grid frames
    assert np.abs(out.center_cam[off, 0] - truth[off]).max() < 0.05
    assert (out.presence_score[off, 0] >= .5).all() and out.has_box3d[off, 0].all()
    # a hidden grid frame is not extrapolated from
    pred.presence_score[20, 0] = 0.1
    out = smooth_prediction(pred, video, KalmanConfig(fill_between=True))
    assert not (out.presence_score[21, 0] >= .5 and np.allclose(out.center_cam[21, 0], out.center_cam[20, 0]))
