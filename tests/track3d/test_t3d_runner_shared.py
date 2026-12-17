"""Scheduling of WildTrack3DRunner._predict_shared with a fake tracker (no GPU, no checkpoint).

The real-model bit-identity against the per-group path is checked on GPU by
outputs/track3d_eval/tools/shared_check/shared_check.py; here we pin down the bookkeeping: every frame
is encoded once, every prompt group is stepped exactly on its own rows in order, only a group's first
frame carries the prompt and the interactive neck, and outputs land in the group's columns.
"""
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from wilddet3d.eval.track3d import runners as RN  # noqa: E402
from wilddet3d.wt3d.schema import Video  # noqa: E402
from wilddet3d.eval.track3d.synthetic import make_video  # noqa: E402


class FakeNative:
    def __init__(self):
        self.encoded = []

    def _prepare_backbone_features_per_frame(self, image, ids, *, need_interactive_out, need_propagation_out):
        self.encoded.append((float(image.tensors[0, 0, 0, 0]), need_interactive_out))
        feats = {'sam2_backbone_out': {'row': float(image.tensors[0, 0, 0, 0]), 'interactive': need_interactive_out}}
        if need_interactive_out:
            feats['interactive'] = {'row': float(image.tensors[0, 0, 0, 0])}
        return image.tensors, feats


class FakeTracker:
    def __init__(self):
        self.tracker = FakeNative()
        self.calls = []

    def new_state(self, n, device, ids, *, num_frames):
        return SimpleNamespace(ids=list(ids), frame_idx=0, num_frames=num_frames)

    def track_step(self, image, state, *, initial_boxes, encoded, **kw):
        row = float(image[0, 0, 0, 0])
        _, feats = encoded
        assert feats['sam2_backbone_out']['row'] == row
        assert feats['sam2_backbone_out']['interactive'] == (initial_boxes is not None)  # same call as per-group
        self.calls.append(dict(ids=tuple(state.ids), row=row, first=initial_boxes is not None,
                               interactive='interactive' in feats, frame_idx=state.frame_idx))
        assert (state.frame_idx == 0) == (initial_boxes is not None)
        state.frame_idx += 1
        assert state.frame_idx <= state.num_frames
        n = len(state.ids)
        boxes = torch.tensor([[0.1, 0.1, 0.5, 0.5]] * n)
        return dict(object_score_logits=torch.full((n, 1), 2.0), boxes2d=boxes, head_executed=False)


def _runner():
    r = RN.WildTrack3DRunner.__new__(RN.WildTrack3DRunner)
    r.torch, r.device, r.use_depth, r.dtype = torch, 'cpu', False, torch.float32
    r.tracker, r._verified, r.provenance = FakeTracker(), {}, dict(checkpoint='fake')

    def inputs(video, rows, root):
        h, w = video.image_hw
        spec = dict(image_size=1008, scale_xy=(1.0, 1.0), padding=(0, 0, 0, 0), source_hw=(h, w))
        images = torch.stack([torch.full((3, 4, 4), float(r)) for r in rows])
        n = len(rows)
        return (images, torch.eye(3).expand(n, 3, 3), torch.ones(n, dtype=torch.bool), torch.full((n, 1, 72, 72), -1.),
                torch.zeros(n, 1, 72, 72), spec)
    r._inputs = inputs
    return r


@pytest.fixture(autouse=True)
def fake_sam3(monkeypatch):
    mod = types.ModuleType('sam3.model.data_misc')
    mod.NestedTensor = lambda t, m: SimpleNamespace(tensors=t, mask=m)
    monkeypatch.setitem(sys.modules, 'sam3', types.ModuleType('sam3'))
    monkeypatch.setitem(sys.modules, 'sam3.model', types.ModuleType('sam3.model'))
    monkeypatch.setitem(sys.modules, 'sam3.model.data_misc', mod)


def _video_with_prompts(prompt_rows, num_frames=11):
    meta, arrays = make_video(num_frames=num_frames, num_tracks=len(prompt_rows), seed=3, occlude=False)
    for track, row in zip(meta['tracks'], prompt_rows):
        track['prompt']['frame_index'] = int(arrays['frame_index'][row])
    return Video(meta, arrays)


@pytest.mark.parametrize('stride,chunk', [(1, 64), (2, 3), (3, 2)])
def test_each_frame_encoded_once_and_groups_follow_their_rows(stride, chunk):
    v = _video_with_prompts([0, 4, 4, 5], num_frames=11)
    r = _runner()
    pred = r.predict(v, frame_stride=stride, chunk=chunk, shared_backbone=True)
    groups = RN.prompt_groups(v)
    expected_rows = sorted(set().union(*(range(p, v.num_frames, stride) for p in groups)))
    enc = r.tracker.tracker.encoded
    # propagation-only encode once per row that any group continues on, interactive once per group start
    continued = {x for p in groups for x in range(p, v.num_frames, stride) if x != p}
    assert sorted(row for row, inter in enc if not inter) == sorted(float(x) for x in continued)
    assert sorted(row for row, inter in enc if inter) == sorted(float(p) for p in groups)
    assert [row for row, _ in enc] == sorted(row for row, _ in enc)  # time order
    assert len(enc) == len(set(enc))
    for p, cols in groups.items():
        ids = tuple(v.track_ids[c] for c in cols)
        calls = [c for c in r.tracker.calls if c['ids'] == ids]
        assert [c['row'] for c in calls] == [float(x) for x in range(p, v.num_frames, stride)]
        assert [c['frame_idx'] for c in calls] == list(range(len(calls)))
        assert [c['first'] for c in calls] == [True] + [False] * (len(calls) - 1)
        assert [c['interactive'] for c in calls] == [True] + [False] * (len(calls) - 1)
        for c in cols:
            scored = np.flatnonzero(pred.presence_score[:, c] > 0)
            assert scored.tolist() == list(range(p, v.num_frames, stride))
            assert pred.presence_score[p, c] == 1.0  # prompt frame is given
    assert pred.meta['shared_backbone'] is True


# A prompt box that vanishes after the fixed resize skips only that track. Real case:
# sailvos3d_mp_intro_mcs_17_a9__1, track 316 -- a 2-pixel mask whose tight box is 24x53 px; after the
# x0.7875 resize the mask is empty, and the runner used to fail the whole shot.

def _video_skip(prompt_rows, num_frames=9):
    meta, arrays = make_video(num_frames=num_frames, num_tracks=len(prompt_rows), seed=5, occlude=False)
    for track, row in zip(meta['tracks'], prompt_rows):
        track['prompt']['frame_index'] = int(arrays['frame_index'][row])
    return Video(meta, arrays)


def _hide(monkeypatch, video, hidden_ids):
    real = RN.object_box

    def object_box(v, geometry, row, column):
        if int(v.track_ids[column]) in hidden_ids:
            return np.zeros(4, np.float32), True, False, None
        return real(v, geometry, row, column)
    monkeypatch.setattr(RN, 'object_box', object_box)


def test_runnable_groups_drops_only_the_vanished_track(monkeypatch):
    v = _video_skip([0, 0, 3, 3])
    ids = [int(t) for t in v.track_ids]
    _hide(monkeypatch, v, {ids[1], ids[2], ids[3]})
    groups, skipped = RN.runnable_groups(v)
    assert sorted(skipped) == sorted(ids[1:])
    assert list(groups) == [0]  # the row-3 group lost all its tracks and is not run
    columns, boxes = groups[0]
    assert columns == [0] and boxes.shape == (1, 4) and (boxes >= 0).all() and (boxes <= 1).all()


def test_nothing_skipped_reproduces_the_plain_groups():
    v = _video_skip([0, 2, 2, 5])
    groups, skipped = RN.runnable_groups(v)
    assert skipped == []
    assert {r: c for r, (c, _) in groups.items()} == RN.prompt_groups(v)


@pytest.mark.parametrize('shared', [True, False])
def test_skipped_track_gets_an_empty_prediction_and_the_rest_run(monkeypatch, shared):
    v = _video_skip([0, 0, 4])
    ids = [int(t) for t in v.track_ids]
    _hide(monkeypatch, v, {ids[1]})
    r = _runner()
    if not shared:  # the per-group path calls track_step without ``encoded``
        step = r.tracker.track_step
        r.tracker.track_step = lambda image, state, *, initial_boxes, **kw: step(
            image, state, initial_boxes=initial_boxes,
            encoded=(None, {'sam2_backbone_out': {'row': float(image[0, 0, 0, 0]), 'interactive': initial_boxes is not None}}))
    pred = r.predict(v, frame_stride=1, chunk=4, shared_backbone=shared)
    assert pred.meta['skipped_tracks'] == [ids[1]]
    assert (pred.presence_score[:, 1] == 0).all() and not pred.has_box3d[:, 1].any()
    assert (pred.bbox2D[:, 1] == -1).all()
    assert (pred.presence_score[0:, 0] > 0).all() and (pred.presence_score[4:, 2] > 0).all()
    assert {c['ids'] for c in r.tracker.calls} == {(v.track_ids[0],), (v.track_ids[2],)}


def test_real_sailvos_shot_skips_track_316():
    from pathlib import Path
    from wilddet3d.wt3d.schema import read_video, prompted_view
    from wilddet3d.wt3d.schema import data_root
    path = data_root() / 'wt3d_v1/sailvos3d/heldout/videos/sailvos3d_mp_intro_mcs_17_a9__1.npz'
    if not path.exists():
        pytest.skip('benchmark data not available')
    v = read_video(path)
    column = [int(t) for t in v.track_ids].index(316)
    v.meta['tracks'][column]['prompt'] = dict(frame_index=35, source='bbox2D_tight', bbox2D=[554., 329., 578., 382.])
    v = prompted_view(v)  # the wt3d_prompt_v1 prompt (rule v2 no longer chooses this frame)
    groups, skipped = RN.runnable_groups(v)
    assert skipped == [316]
    assert sum(len(c) for c, _ in groups.values()) == len(v.track_ids) - 1
