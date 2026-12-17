"""Synthetic partial occlusion (UNIFIED_S2_OCCLUDE): 2D targets follow the visible part, frame 0 untouched (CPU)."""
import numpy as np
import pytest
import torch

from wilddet3d.data.occlusion import occlude_clip, parse_spec


def _clip(T=4, S=64):
    images = torch.linspace(-1, 1, T*3*S*S).reshape(T, 3, S, S)
    masks = torch.zeros(T, 1, S, S, dtype=torch.bool)
    masks[:, 0, 20:40, 10:50] = True
    box = torch.tensor([10., 20., 50., 40.]).repeat(T, 1, 1)
    inputs = {'images': images.clone(), 'depth_patches': torch.ones(T, 1, 8, 8), 'depth_coverage': torch.ones(T, 1, 8, 8),
              'depth_full': torch.ones(T, 1, S, S)}
    targets = {'boxes2d_xyxy_px': box.clone(), 'visible': torch.ones(T, 1, dtype=torch.bool),
               'visibility_known': torch.ones(T, 1, dtype=torch.bool), 'masks': masks.clone()}
    return images, inputs, targets


def test_parse_spec():
    assert parse_spec('off') is None and parse_spec(None) is None
    assert parse_spec('0.5,0.3') == (0.5, 0.3, 0.3, 0.7)
    with pytest.raises(ValueError):
        parse_spec('2,1')


@pytest.mark.parametrize('masks_stored', [True, False])
def test_occlusion_cuts_2d_targets_and_depth(masks_stored):
    images, inputs, targets = _clip()
    applied = occlude_clip(inputs, targets, np.random.default_rng(0), (1., 1., .4, .4), masks_stored)
    assert [a[0] for a in applied] == [1, 2, 3]                       # every later frame, never frame 0
    assert torch.equal(inputs['images'][0], images[0])
    for t, j, side, cover in applied:
        b = targets['boxes2d_xyxy_px'][t, 0]
        w0, h0 = 40, 20
        assert (b[2]-b[0]) * (b[3]-b[1]) < w0 * h0                    # visible box shrank
        if masks_stored:
            ys, xs = torch.nonzero(targets['masks'][t, 0], as_tuple=True)
            assert torch.equal(b, torch.tensor([xs.min(), ys.min(), xs.max()+1, ys.max()+1], dtype=b.dtype))
        assert (inputs['depth_full'][t] == 0).any() and (inputs['depth_coverage'][t] == 0).any()
        assert ((inputs['depth_patches'][t] == -1) == (inputs['depth_coverage'][t] == 0)).all()


def test_off_by_probability():
    _, inputs, targets = _clip()
    assert occlude_clip(inputs, targets, np.random.default_rng(0), (0., 1., .3, .7), True) == []
