"""Independent cuboid/projection and actual visualization-artifact checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


SPEC = importlib.util.spec_from_file_location("video_viz", Path(__file__).resolve().parents[1] / "tools/visualize_video_training.py")
viz = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(viz)


def sample(t=2):
    box = np.array([0., 0., 5., 2., 4., 3., 1., 0., 0., 0.])
    return dict(
        inputs=dict(images=np.zeros((t, 3, 64, 64), np.float32), object_ids=[7],
                    source_frame_indices=np.arange(t)*4, timestamps_s=np.arange(t, dtype=np.float64)/6,
                    intrinsics=np.tile([[40., 0., 32.], [0., 40., 32.], [0., 0., 1.]], (t, 1, 1)),
                    camera_valid=np.ones(t, bool), depth_patches=np.full((t, 1, 4, 4), 5., np.float32),
                    depth_coverage=np.ones((t, 1, 4, 4), np.float32), preprocessing={"image_size": 64}),
        targets=dict(boxes2d_xyxy_px=np.tile([16., 16., 48., 48.], (t, 1, 1)),
                     box2d_valid=np.ones((t, 1), bool), visibility_known=np.ones((t, 1), bool),
                     visible=np.ones((t, 1), bool), boxes3d_cam=np.tile(box, (t, 1, 1)),
                     valid3d_components=np.ones((t, 1, 4), bool), has_measurement=np.ones((t, 1), bool),
                     segment_id=np.zeros((t, 1), np.int64)),
        meta=dict(video_id="synthetic", schema_version="wildtrack_video_clip_v1", depth_units="camera_z_meters",
                  target_variant="smoothed_at_measurement", depth_available=[True]*t,
                  depth_dropped=[False]*t, camera_source=["exact_cache"]*t))


def test_independent_corners_use_wlh_to_local_lhw():
    box = np.array([1., 2., 10., 2., 4., 6., 1., 0., 0., 0.])
    corners = viz.camera_corners(box)
    np.testing.assert_allclose(corners.max(0)-corners.min(0), [4., 6., 2.], atol=1e-12)
    np.testing.assert_allclose(corners.mean(0), box[:3], atol=1e-12)
    assert len(viz.EDGES) == 12
    assert all(np.count_nonzero(viz.SIGNS[i] != viz.SIGNS[j]) == 1 for i, j in viz.EDGES)


def test_independent_quaternion_rotates_local_axes_and_q_sign():
    box = np.array([0., 0., 10., 2., 4., 6., 2**-.5, 0., 2**-.5, 0.])
    corners = viz.camera_corners(box)
    np.testing.assert_allclose(corners.max(0)-corners.min(0), [2., 6., 4.], atol=1e-12)
    box[6:] *= -1
    np.testing.assert_allclose(viz.camera_corners(box), corners, atol=1e-12)


def test_projection_uses_actual_asymmetric_intrinsics():
    box = np.array([1., -.5, 10., 2., 4., 6., 1., 0., 0., 0.])
    k = np.array([[500., 0, 100.], [0, 700., 200.], [0, 0, 1.]])
    corners, uv, edges = viz.project_cuboid(box, k)
    for point, pixel in zip(corners, uv):
        np.testing.assert_allclose(pixel, [500*point[0]/point[2]+100, 700*point[1]/point[2]+200], atol=1e-12)
    assert len(edges) == 12
    shifted_k = k.copy()
    shifted_k[:2, 2] += [13., 17.]
    np.testing.assert_allclose(viz.project_cuboid(box, shifted_k)[1] - uv, np.tile([13., 17.], (8, 1)), atol=1e-12)


def test_behind_camera_edges_are_skipped_instead_of_projected():
    box = np.array([0., 0., .5, 2., 4., 6., 1., 0., 0., 0.])
    k = np.array([[100., 0, 32.], [0, 100., 32.], [0, 0, 1.]])
    corners, uv, edges = viz.project_cuboid(box, k)
    assert len(edges) == 4
    assert np.isnan(uv[corners[:, 2] <= 0]).all()
    assert all(corners[i, 2] > 0 and corners[j, 2] > 0 for i, j in edges)


@pytest.mark.parametrize("field,value", [(3, 0.), (6, 0.), (2, np.nan)])
def test_malformed_geometry_fails(field, value):
    box = np.array([0., 0., 10., 2., 4., 6., 1., 0., 0., 0.])
    box[field] = value
    with pytest.raises(ValueError):
        viz.camera_corners(box)


def test_depth_fixed_meter_scale_and_missingness():
    a = np.array([[2., 5.], [20., -1.]])
    coverage = np.array([[1., 1.], [.5, 0.]])
    image, stats = viz.depth_image(a, coverage, depth_max=10.)
    b = a.copy()
    b[1, 0] = 500.
    image_b, _ = viz.depth_image(b, coverage, depth_max=10.)
    np.testing.assert_array_equal(np.asarray(image)[0], np.asarray(image_b)[0])
    np.testing.assert_array_equal(np.asarray(image)[1, 1], [50, 50, 50])
    assert stats["max_m"] == 20
    assert stats["fraction_above_display_max"] == pytest.approx(1/3)
    assert stats["mean_coverage"] == .625


def test_depth_invalid_sentinel_and_coverage_fail():
    with pytest.raises(ValueError, match="sentinel"):
        viz.depth_image(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="coverage"):
        viz.depth_image(np.ones((2, 2)), np.full((2, 2), 2.))


def test_render_actual_images_json_missing_flags_and_partial_targets(tmp_path):
    s = sample()
    s["inputs"]["depth_patches"][1] = -1
    s["inputs"]["depth_coverage"][1] = 0
    s["meta"]["depth_dropped"][1] = True
    s["targets"]["valid3d_components"][1, 0, 3] = False
    s["targets"]["has_measurement"][1] = False
    report = viz.render_clip(s, tmp_path, panel_size=64)
    assert Image.open(tmp_path/"montage.png").size == (192, 256)
    assert Image.open(tmp_path/"frame_0000.png").size == (192, 128)
    disk = json.loads((tmp_path/"report.json").read_text())
    assert disk["object_ids"] == [7]
    assert disk["frames"][1]["source_frame_index"] == 4
    assert disk["frames"][1]["depth_dropped"] is True
    assert not report["frames"][1]["depth"]["available"]
    assert report["frames"][1]["objects"][0]["interpolated"] is True
    assert report["frames"][0]["objects"][0]["drawn_3d"] is True
    assert report["frames"][1]["objects"][0]["drawn_3d"] is False
    pixels = np.asarray(Image.open(tmp_path/"frame_0000.png"))
    assert ((pixels[..., 1] > 200) & (pixels[..., 0] < 100)).any()  # actual green 2D overlay


def test_partial_valid_components_still_validate_geometry(tmp_path):
    s = sample(t=1)
    s["targets"]["valid3d_components"][..., 3] = False
    s["targets"]["boxes3d_cam"][..., 3] = -1
    with pytest.raises(ValueError, match="valid 3D size"):
        viz.render_clip(s, tmp_path, panel_size=64)


def test_explicit_units_camera_and_object_identity_rejected(tmp_path):
    s = sample(t=1)
    s["meta"]["depth_units"] = "millimeters"
    with pytest.raises(ValueError, match="units"):
        viz.render_clip(s, tmp_path)
    s["meta"]["depth_units"] = "camera_z_meters"
    with pytest.raises(ValueError, match="identity"):
        viz.render_clip(s, tmp_path, predictions=dict(object_ids=[8], frames=[{}]))
    s["inputs"]["camera_valid"][0] = False
    with pytest.raises(ValueError, match="without camera"):
        viz.render_clip(s, tmp_path)


def test_optional_predictions_render_in_correct_input_pixels(tmp_path):
    s = sample(t=1)
    predictions = dict(object_ids=[7], frames=[dict(boxes2d=[[.2, .3, .8, .9]], head_executed=True,
                                                    boxes3d=s["targets"]["boxes3d_cam"][0])])
    report = viz.render_clip(s, tmp_path, predictions=predictions, panel_size=64)
    obj = report["frames"][0]["objects"][0]
    np.testing.assert_allclose(obj["predicted_box2d_xyxy_px"], np.array([.2, .3, .8, .9])*64)
    assert obj["predicted_projection"]["edges_in_front"] == 12


def test_mp4_preserves_variable_source_time_gaps(tmp_path):
    av = pytest.importorskip("av")
    s = sample(t=3)
    s["inputs"]["timestamps_s"] = np.array([10., 10.2, 10.9])
    viz.render_clip(s, tmp_path, panel_size=64, write_video=True)
    with av.open(str(tmp_path/"clip.mp4")) as container:
        frames = list(container.decode(video=0))
    assert len(frames) == 3
    assert frames[0].width == 192 and frames[0].height == 128
    np.testing.assert_allclose([float(f.pts*f.time_base) for f in frames], [0., .2, .9], atol=2e-6, rtol=0)
