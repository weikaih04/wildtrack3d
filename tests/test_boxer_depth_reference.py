"""Execute actual Boxer pooling functions from the pinned local checkout.

Only projection is replaced by an identity test camera to isolate rasterization
and patch pooling. We do not import/download DINO or copy Boxer into production.
"""
import ast
import os
from pathlib import Path

import pytest
import torch

from wilddet3d.depth.optional_depth import patch_depth


class IdentityPose:
    def __init__(self, data=None):
        self._data = torch.zeros(1, 12) if data is None else data
        self.t = self._data[..., -3:]
    def inverse(self):
        return self
    def __matmul__(self, other):
        return self
    def __mul__(self, points):
        return points


class PixelCamera:
    T_camera_rig = IdentityPose()
    def project(self, points):
        return points[..., :2], torch.ones(points.shape[:-1], dtype=torch.bool)


@pytest.mark.parametrize('patch_size', [14, 16])
@pytest.mark.parametrize('empty', [False, True])
def test_actual_boxer_raster_and_patch_depth(patch_size, empty):
    path = Path(os.environ.get('BOXER_REFERENCE_ROOT', str(Path(__file__).resolve().parents[2] / 'boxer')))
    source = path / 'boxernet/boxernet.py'
    if not source.exists():
        pytest.skip('set BOXER_REFERENCE_ROOT to the official Boxer checkout for reference tests')
    parsed = ast.parse(source.read_text())
    names = {'image_to_patches', 'sdp_to_patches'}
    nodes = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == 2
    namespace = dict(torch=torch, PoseTW=IdentityPose)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    h, w = patch_size*2, patch_size*3
    # Two points share one pixel: official code averages them before patch pooling.
    points = torch.tensor([[[1., 2., 2.], [1., 2., 6.], [2., 2., 10.],
                            [float(w-1), float(h-1), 3.]]])
    depth = torch.zeros(1, 1, h, w)
    if empty:
        points = points[:, :0]
    else:
        depth[0, 0, 2, 1] = 4.
        depth[0, 0, 2, 2] = 10.
        depth[0, 0, h-1, w-1] = 3.
    expected = namespace['sdp_to_patches'](points, PixelCamera(), IdentityPose(), h, w, patch_size)
    actual, _ = patch_depth(depth, None, torch.zeros(1, 1, 2, 3), (h, w))
    torch.testing.assert_close(actual, expected)
