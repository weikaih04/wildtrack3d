"""Small independent metric oracles and full-checkpoint metadata tests."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tools import evaluate_video_training as evaluation


def metric_fixture():
    t, o = 3, 2
    box = torch.tensor([0., 0., 5., 2., 3., 2., 1., 0., 0., 0.])
    sample = dict(inputs=dict(images=torch.zeros(t, 3, 100, 200), object_ids=[7, 42],
                             source_frame_indices=torch.tensor([0, 4, 12]),
                             timestamps_s=torch.tensor([0., 1/6, .5], dtype=torch.float64),
                             intrinsics=torch.tensor([[100., 0, 100], [0, 100., 50], [0, 0, 1]]).repeat(t, 1, 1),
                             camera_valid=torch.ones(t, dtype=torch.bool),
                             depth_patches=torch.arange(1., 17).reshape(1, 1, 4, 4).repeat(t, 1, 1, 1),
                             depth_coverage=torch.ones(t, 1, 4, 4), preprocessing={'image_size': 100}),
                  targets=dict(boxes2d_xyxy_px=torch.tensor([0., 0., 100., 100.]).repeat(t, o, 1),
                               box2d_valid=torch.ones(t, o, dtype=torch.bool),
                               visibility_known=torch.ones(t, o, dtype=torch.bool), visible=torch.ones(t, o, dtype=torch.bool),
                               boxes3d_cam=box.repeat(t, o, 1), valid3d_components=torch.ones(t, o, 4, dtype=torch.bool),
                               has_measurement=torch.ones(t, o, dtype=torch.bool), segment_id=torch.zeros(t, o, dtype=torch.int64)),
                  meta=dict(video_id='metric_fixture', schema_version='wildtrack_video_clip_v1', depth_units='camera_z_meters'))
    sample['targets']['visibility_known'][2, 0] = False
    sample['targets']['visible'][2, 0] = False
    sample['targets']['box2d_valid'][2, 0] = False
    sample['targets']['has_measurement'][1, 0] = False
    sample['targets']['valid3d_components'][2, 1, 0] = False
    frames = []
    for step, offsets in enumerate([[[3, 4, 0], [0, 0, 2]], [[999, 0, 0], [0, 0, 3]], [[999, 0, 0], [0, 0, 4]]]):
        predicted = box.repeat(o, 1)
        predicted[:, :3] += torch.tensor(offsets)
        boxes2d = torch.tensor([[0., 0., .5, 1.], [0., 0., .5, 1.]])
        if step == 0: boxes2d.zero_()  # Trivial prompt score must not affect IoU.
        if step == 1: boxes2d[0, 2] = .25
        if step == 2: boxes2d[1, 3] = .5
        frames.append(dict(boxes2d=boxes2d, boxes3d=predicted, head_executed=True))
    return sample, frames


def test_metrics_use_measured_visible_components_and_object_frame_denominators():
    sample, frames = metric_fixture()
    prediction = evaluation.format_predictions(sample, frames)
    metrics = evaluation.metric_totals(sample, prediction)
    assert metrics['visible_iou_2d'] == dict(sum=2., count=3, mean=2/3)
    assert metrics['measured_visible_center_error_m'] == dict(sum=10., count=3, mean=10/3)
    assert metrics['measured_visible_depth_error_m'] == dict(sum=9., count=4, mean=9/4)
    assert 'boxes3d' in prediction['frames'][0] and 'boxes3d_cam' not in prediction['frames'][0]
    prediction['frames'][1]['source_frame_index'] = 8
    with pytest.raises(ValueError, match='frame/PTS mismatch'):
        evaluation.metric_totals(sample, prediction)


def test_missing_head_cannot_silently_remove_valid_errors():
    sample, frames = metric_fixture()
    frames[0]['head_executed'] = False
    with pytest.raises(ValueError, match='head missing'):
        evaluation.metric_totals(sample, evaluation.format_predictions(sample, frames))


def test_shuffle_preserves_coverage_missingness_and_original_inputs():
    sample, _ = metric_fixture()
    sample['inputs']['depth_coverage'][..., 0, :] = 0
    sample['inputs']['depth_patches'][..., 0, :] = -1
    original = sample['inputs']['depth_patches'].clone()
    shuffled = evaluation.depth_ablation(sample, 'shuffled_depth', 23)
    again = evaluation.depth_ablation(sample, 'shuffled_depth', 23)
    torch.testing.assert_close(shuffled['inputs']['depth_coverage'], sample['inputs']['depth_coverage'])
    torch.testing.assert_close(again['inputs']['depth_patches'], shuffled['inputs']['depth_patches'])
    torch.testing.assert_close(sample['inputs']['depth_patches'], original)
    assert not torch.equal(shuffled['inputs']['depth_patches'], original)
    assert torch.all(shuffled['inputs']['depth_patches'][..., 0, :] == -1)
    torch.testing.assert_close(shuffled['inputs']['depth_patches'].flatten(1).sort().values, original.flatten(1).sort().values)
    missing = evaluation.depth_ablation(sample, 'missing_depth')
    assert torch.all(missing['inputs']['depth_patches'] == -1) and not missing['inputs']['depth_coverage'].any()


class ToyRouter(nn.Module):
    def __init__(self, phase='head'):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
        self.initialization, self.phase = {'identity': 'fixture'}, phase
        self.video_model = SimpleNamespace(box_coder=SimpleNamespace(center_scale=10, canonical_rotation=True))


def checkpoint_fixture():
    runtime = dict(initialization={'identity': 'fixture'}, phase='head',
                   model_coder=dict(center_scale=10, canonical_rotation=True),
                   loss_coder=dict(center_scale=10, canonical_rotation=True))
    metadata = dict(source_sha256='source-fixture', seed=17, clip_length=3,
                    model_config_json=json.dumps(dict(class_path='test_video_eval.ToyRouter', init_args={'phase': 'head'})),
                    data_config_json=json.dumps(dict(train_dataloader=dict(class_path='wilddet3d.training.data.build_task_loaders',
                        init_args=dict(manifest='fixture.jsonl', rgb_root='rgb', cache_root='cache', seed=17, clip_length=3)))))
    return dict(wildtrack_training=dict(version=1, metadata=metadata, runtime=runtime),
                state_dict={'model.weight': torch.tensor([7.]), 'loss_module.unused': torch.tensor(1.)}, global_step=64)


def test_checkpoint_restores_sampling_fps_and_rejects_mismatched_metadata():
    checkpoint = checkpoint_fixture()
    metadata = checkpoint['wildtrack_training']['metadata']
    configuration = json.loads(metadata['data_config_json'])
    configuration['train_dataloader']['init_args']['sampling_fps'] = 2.
    metadata['data_config_json'] = json.dumps(configuration)
    metadata['sampling_fps'] = 2.
    _, _, data = evaluation.checkpoint_configs(checkpoint)
    assert data['sampling_fps'] == 2.
    metadata['sampling_fps'] = 6.
    with pytest.raises(ValueError, match='sampling_fps differs'):
        evaluation.checkpoint_configs(checkpoint)


@pytest.mark.parametrize('version', [1, 2])
def test_full_checkpoint_instantiates_config_and_strict_model_state(tmp_path, monkeypatch, version):
    path = tmp_path/'toy.ckpt'
    checkpoint = checkpoint_fixture()
    checkpoint['wildtrack_training']['version'] = version
    torch.save(checkpoint, path)
    monkeypatch.setattr(evaluation, 'current_source_digest', lambda: 'source-fixture')
    model, data, _, provenance = evaluation.load_model(path)
    assert not model.training and model.weight.item() == 7
    assert data['clip_length'] == 3 and provenance['global_step'] == 64
    assert len(provenance['checkpoint_sha256']) == 64 and not provenance['warnings']


@pytest.mark.parametrize('damage,match', [('missing_metadata', 'complete WildTrack'), ('unknown_version', 'complete WildTrack'), ('bad_json', 'malformed'),
    ('seed_mismatch', 'seed differs'), ('wrong_runtime', 'runtime phase'), ('wrong_coder', 'coder'), ('missing_weight', 'Missing key')])
def test_checkpoint_contract_rejects_mismatches(tmp_path, monkeypatch, damage, match):
    checkpoint = checkpoint_fixture()
    saved = checkpoint['wildtrack_training']
    if damage == 'missing_metadata': checkpoint.pop('wildtrack_training')
    elif damage == 'unknown_version': saved['version'] = 99
    elif damage == 'bad_json': saved['metadata']['model_config_json'] = '{'
    elif damage == 'seed_mismatch': saved['metadata']['seed'] = 99
    elif damage == 'wrong_runtime': saved['runtime']['phase'] = 'adapter'
    elif damage == 'wrong_coder': saved['runtime']['model_coder']['center_scale'] = 11
    elif damage == 'missing_weight': checkpoint['state_dict'] = {'model.extra': torch.zeros(1)}
    path = tmp_path/'bad.ckpt'
    torch.save(checkpoint, path)
    monkeypatch.setattr(evaluation, 'current_source_digest', lambda: 'source-fixture')
    with pytest.raises((ValueError, RuntimeError), match=match): evaluation.load_model(path)


def test_changed_source_is_recorded_warning_for_evaluation(tmp_path, monkeypatch):
    path = tmp_path/'toy.ckpt'; torch.save(checkpoint_fixture(), path)
    monkeypatch.setattr(evaluation, 'current_source_digest', lambda: 'changed-source')
    with pytest.warns(UserWarning, match='source digest differs'):
        _, _, _, provenance = evaluation.load_model(path)
    assert provenance['evaluation_source_sha256'] == 'changed-source'


def test_fake_router_predictions_render_and_aggregate_without_clip_mean_bias(tmp_path):
    sample, frames = metric_fixture()
    second = deepcopy(sample)
    second['targets']['box2d_valid'][1:] = False
    second['targets']['has_measurement'][:] = False
    class Router(nn.Module):
        def __init__(self): super().__init__(); self.calls = 0
        def forward(self, task, inputs):
            assert not self.training and task == 'video_3d' and len(inputs) == 1
            self.calls += 1
            return {'clips': [frames]}
    model = Router()
    # Render real artifacts from fake predictions, exercising the exact boxes3d bridge.
    totals = evaluation.evaluate_clips(model, [sample, second], tmp_path, precision='fp32', render=True)
    assert model.calls == 6
    for mode in evaluation.ABLATIONS:
        assert totals[mode]['visible_iou_2d'] == dict(sum=2., count=3, mean=2/3)
        assert totals[mode]['measured_visible_center_error_m']['count'] == 3
        folder = tmp_path/mode/'clip_0000'
        prediction = json.loads((folder/'predictions.json').read_text())
        report = json.loads((folder/'report.json').read_text())
        assert prediction['object_ids'] == [7, 42]
        assert prediction['frames'][2]['source_frame_index'] == 12
        assert report['predictions_present'] and (folder/'montage.png').is_file() and (folder/'clip.mp4').is_file()
