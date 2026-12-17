"""Horizontal flip keeps RGB, masks, 2D boxes, intrinsics, depth and 3D boxes consistent."""
import numpy as np
import pytest
import torch

pytest.importorskip('scipy')

from wilddet3d.data.native_preprocessing import centerpad_preprocessing, padding_patch_coverage
from wilddet3d.data.rotation_continuity import matrix_to_quat, quat_to_matrix
from wilddet3d.data.video_flip import hflip_sample, mirror_center


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def make_sample(source_hw=(848, 480), T=2):
    spec = centerpad_preprocessing(list(source_hw))
    left, width = spec['padding'][0], spec['resized_hw'][1]
    g = torch.Generator().manual_seed(0)
    images = torch.zeros(T, 3, 1008, 1008)
    images[..., left:left + width] = torch.rand(T, 3, 1008, width, generator=g)
    masks = torch.zeros(T, 1, 1008, 1008, dtype=torch.bool)
    masks[:, 0, 300:500, left + 10:left + 90] = True
    boxes2d = torch.tensor([float(left + 10), 300., float(left + 90), 500.]).expand(T, 1, 4).clone()
    K = torch.tensor([[500., 0., 400.], [0., 500., 504.], [0., 0., 1.]]).expand(T, 3, 3).clone()
    q = matrix_to_quat(rot_y(0.3) @ np.array([[1, 0, 0], [0, np.cos(.1), -np.sin(.1)], [0, np.sin(.1), np.cos(.1)]]))
    box = torch.tensor([0.4, 0.1, 3.0, 0.5, 0.9, 1.2, *q], dtype=torch.float32)
    coverage = torch.as_tensor(padding_patch_coverage(spec), dtype=torch.float32).expand(T, 72, 72).clone()
    depth = torch.where(coverage > 0, torch.rand(T, 72, 72, generator=g) + 1, torch.full((T, 72, 72), -1.))
    return dict(
        inputs=dict(images=images, intrinsics=K, preprocessing=spec, depth_patches=depth, depth_coverage=coverage,
                    initial_boxes=boxes2d[0] / 1008),
        targets=dict(masks=masks, boxes2d_xyxy_px=boxes2d, box2d_valid=torch.ones(T, 1, dtype=torch.bool),
                     boxes3d_cam=box.expand(T, 1, 10).clone(), valid3d_components=torch.ones(T, 1, 4, dtype=torch.bool)),
        meta=dict(video_id='v', rotation_policy='per_frame'))


def corners(b):
    w, l, h = b[3:6].tolist()
    s = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return s * np.array([l, h, w]) / 2 @ quat_to_matrix(b[6:].double().numpy()).T + b[:3].double().numpy()


@pytest.mark.parametrize('source_hw', [(848, 480), (1280, 576), (1080, 1920)])
def test_projection_and_padding_consistent_after_flip(source_hw):
    s = make_sample(source_hw)
    f = hflip_sample(s)
    spec = s['inputs']['preprocessing']
    c, left, width = mirror_center(spec), spec['padding'][0], spec['resized_hw'][1]
    a, b = corners(s['targets']['boxes3d_cam'][0, 0]), corners(f['targets']['boxes3d_cam'][0, 0])
    assert np.allclose(np.sort(a * [-1, 1, 1], 0), np.sort(b, 0), atol=1e-5)
    u = (a @ s['inputs']['intrinsics'][0].double().numpy().T)
    u2 = (b @ f['inputs']['intrinsics'][0].double().numpy().T)
    assert np.allclose(np.sort(c - u[:, 0] / u[:, 2]), np.sort(u2[:, 0] / u2[:, 2]), atol=1e-3)
    xs = torch.nonzero(f['targets']['masks'][0, 0].any(0)).flatten()
    assert float(xs.min()) == float(f['targets']['boxes2d_xyxy_px'][0, 0, 0])
    assert float(xs.max() + 1) == float(f['targets']['boxes2d_xyxy_px'][0, 0, 2])
    assert torch.equal(f['inputs']['images'][..., :left], s['inputs']['images'][..., :left])
    assert torch.equal(f['inputs']['images'][..., left + width:], s['inputs']['images'][..., left + width:])
    assert (f['inputs']['depth_coverage'] <= torch.as_tensor(padding_patch_coverage(spec)) + 1e-6).all()
    assert ((f['inputs']['depth_coverage'] > 0) == (f['inputs']['depth_patches'] >= 0)).all()


def test_flip_twice_restores_sample_and_input_untouched():
    s = make_sample()
    before = s['inputs']['images'].clone()
    g = hflip_sample(hflip_sample(s))
    assert torch.equal(s['inputs']['images'], before)
    assert torch.equal(g['inputs']['images'], s['inputs']['images'])
    assert torch.equal(g['targets']['masks'], s['targets']['masks'])
    for key in ('intrinsics', 'initial_boxes'):
        assert torch.allclose(g['inputs'][key], s['inputs'][key], atol=1e-5)
    assert torch.allclose(g['targets']['boxes3d_cam'][..., :6], s['targets']['boxes3d_cam'][..., :6], atol=1e-6)
    R0 = quat_to_matrix(s['targets']['boxes3d_cam'][0, 0, 6:].double().numpy())
    R2 = quat_to_matrix(g['targets']['boxes3d_cam'][0, 0, 6:].double().numpy())
    assert np.allclose(R0, R2, atol=1e-6)


def test_mirrored_rotation_is_proper():
    f = hflip_sample(make_sample())
    R = quat_to_matrix(f['targets']['boxes3d_cam'][0, 0, 6:].double().numpy())
    assert np.isclose(np.linalg.det(R), 1.0) and np.allclose(R @ R.T, np.eye(3), atol=1e-6)


def test_resume_metadata_allows_only_listed_changes(monkeypatch):
    import json
    from wilddet3d.training.callbacks import allowed_metadata_changes, metadata_changes
    saved = dict(source_sha256='a', data_config_json=json.dumps(dict(train=dict(hflip_probability=0., fps=2))))
    current = dict(source_sha256='b', data_config_json=json.dumps(dict(train=dict(hflip_probability=.5, fps=2))))
    monkeypatch.setenv('WILDTRACK_RESUME_ALLOW_CHANGES', 'source_sha256,hflip_probability')
    assert metadata_changes(saved, current, allowed_metadata_changes()) == []
    current['data_config_json'] = json.dumps(dict(train=dict(hflip_probability=.5, fps=6)))
    assert metadata_changes(saved, current, allowed_metadata_changes()) == ['data_config_json:train.fps']
    monkeypatch.delenv('WILDTRACK_RESUME_ALLOW_CHANGES')
    assert set(metadata_changes(saved, dict(saved, source_sha256='b'), allowed_metadata_changes())) == {'source_sha256'}
