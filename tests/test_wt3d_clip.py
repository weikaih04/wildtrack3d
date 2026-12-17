"""WT3DClipDataset (WT3D-Video v1) reproduces NativeMaskVideoDataset samples on SA-V, plus format-only cases.

The SA-V part converts two real held-out videos with ``convert_sav.py`` and compares every input and
target tensor of randomly started, augmented clips (photometry, depth dropout, flip) between the two
loaders. Skipped when the SA-V data or the training dependencies (Vis4D, SAM3) are absent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from wilddet3d.paths import ws

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/data_prep/wt3d'))
DATA = Path(ws('data'))
MANIFEST = Path(ws('outputs/generalization10k_20261006/heldout_valid.jsonl'))

from wilddet3d.wt3d import masks as MK  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402


def _deps():
    try:
        import vis4d  # noqa: F401
        from training.dataset import transforms  # noqa: F401
        return True
    except ImportError:
        return False


real = pytest.mark.skipif(not (MANIFEST.is_file() and (DATA/'sa-v').is_dir() and _deps()),
                          reason='SA-V data or training dependencies (vis4d, third_party/sam3) not present')
KW = dict(clip_length=8, sampling_fps=6, random_start=True, depth_dropout=True, photometric=True,
          hflip_probability=0.5, max_objects=4, seed=7)


@pytest.fixture(scope='module')
def sav_pair(tmp_path_factory):
    C = pytest.importorskip('convert_sav')   # SA-V converter, not shipped on the release branch
    from wilddet3d.data.legacy.native_mask_sav import NativeMaskVideoDataset
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    root = tmp_path_factory.mktemp('wt3d')
    records = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()][:2]
    split = root/'wt3d_v1'/'sav'/'heldout'
    ds = C._dataset(MANIFEST)
    S.write_index(split, [C.convert(ds, i, 'heldout', split, root)[0] for i in range(2)])
    old = NativeMaskVideoDataset(records, DATA/'sa-v', DATA/'sav_3d_tracking_patch72_fp32_v1',
                                 native_depth_root=DATA/'sav_native_depth_centerpad_v2_6fps/native_depth', **KW)
    new = WT3DClipDataset([split], root, **KW)
    return records, old, new


@real
def test_sav_samples_are_identical(sav_pair):
    records, old, new = sav_pair
    position = {r['video_id']: i for i, r in enumerate(new.records)}
    compared = 0
    for i, record in enumerate(records):
        for epoch, occurrence in ((0, 0), (2, 1)):
            a, b = old[(i, epoch, occurrence)], new[(position[record['video_id']], epoch, occurrence)]
            for part in ('inputs', 'targets'):
                assert set(a[part]) == set(b[part])
                for key, x in a[part].items():
                    y = b[part][key]
                    if key in ('preprocessing', 'object_ids'):
                        assert x == y, key
                    elif key == 'boxes3d_cam':    # quaternion: float32 round trip through R_cam, sign free
                        assert torch.equal(x[..., :6], y[..., :6])
                        err = torch.minimum((x[..., 6:]-y[..., 6:]).abs().amax(-1), (x[..., 6:]+y[..., 6:]).abs().amax(-1))
                        assert err.max() < 1e-6
                    else:
                        assert torch.equal(x, y), key
            for key in ('depth_available', 'depth_dropped', 'depth_dropout_mode', 'rotation_policy'):
                assert a['meta'][key] == b['meta'][key], key
            compared += 1
    assert compared == 4


@real
def test_registry_check_refuses_held_out_videos(sav_pair):
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    _, _, new = sav_pair
    split = Path(new.records[0]['path']).parent.parent
    vid = new.records[0]['video_id']
    registry = dict(datasets={'sav': dict(exclude_source_ids=[vid])}, aliases={})
    with pytest.raises(ValueError, match='held out'):
        WT3DClipDataset([split], new.root, registry=registry, **KW)


def _synthetic_video(path, *, with_masks):
    """Two objects, 4 frames at 10 fps, a static box; object 1 absent in frame 0."""
    from wilddet3d.wt3d import boxes as B
    H, W, F, N = 120, 160, 4, 2
    a = S.empty_track_arrays(F, N)
    K = np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]], np.float32)
    for j, (x, z) in enumerate(((-0.5, 4.), (0.6, 5.))):
        a['center_cam'][:, j] = [x, 0., z]
        a['dimensions'][:, j] = [0.4, 0.6, 0.8]
        a['R_cam'][:, j] = np.eye(3)
        a['valid3D'][:, j] = True
        a['valid3D_components'][:, j] = True
        a['box3d_source'][:, j] = S.SOURCE['manual']
    proj, trunc, _ = B.box2d_from_3d(a['center_cam'], a['dimensions'], a['R_cam'], K, W, H)
    a['bbox2D_proj'], a['bbox2D_trunc'] = proj.astype(np.float32), trunc.astype(np.float32)
    a['presence'][:] = 1
    a['presence'][0, 1] = 0
    a['bbox2D_trunc'][0, 1] = -1
    entries = []
    if with_masks:
        for t in range(F):
            for j in range(N):
                if a['presence'][t, j] == 1:
                    x1, y1, x2, y2 = np.round(a['bbox2D_trunc'][t, j]).astype(int)
                    mask = np.zeros((H, W), bool)
                    mask[y1:y2, x1:x2] = True
                    a['bbox2D_tight'][t, j] = B.mask_box(mask)
                    entries.append((t, j, MK.encode(mask)))
        a['mask_rle'], a['mask_index'] = MK.pack(entries)
    frames = np.arange(F, dtype=np.int64)
    a.update(frame_index=frames, timestamp_s=frames/10., K=K)
    frame_dir = path.parent/'frames'
    frame_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    paths = []
    for t in range(F):
        p = frame_dir/f'{t}.png'
        Image.fromarray(np.full((H, W, 3), 40*t, np.uint8)).save(p)
        paths.append(str(p))
    a['frame_path'] = np.array(paths)
    meta = dict(schema=S.SCHEMA, schema_version=S.SCHEMA_VERSION, video_id='syn_0', dataset='syn', split='train',
                license='test', gt_quality='synthetic',
                source=dict(kind='frames', width=W, height=H, native_fps=10., time_base='native_fps'),
                camera=dict(model='pinhole', undistorted=True, intrinsics='static', pose='none'),
                tracks=[dict(track_id=j, category_name='box', prompt=None) for j in range(N)],
                modalities={}, provenance=dict(converter='test'))
    info, _ = S.write_video(path, meta, a)
    S.write_index(path.parent.parent, [dict(info, path=f'videos/{path.name}')])
    return path.parent.parent


@pytest.mark.parametrize('with_masks', [True, False])
def test_dataset_without_label_package(tmp_path, with_masks):
    pytest.importorskip('vis4d')
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    split = _synthetic_video(tmp_path/'syn'/'train'/'videos'/'syn_0.npz', with_masks=with_masks)
    ds = WT3DClipDataset([split], tmp_path, clip_length=3, random_start=False, rotation_policy='per_frame')
    sample = ds[0]
    tg = sample['targets']
    assert sample['inputs']['object_ids'] == [0]          # object 1 is absent at the first frame
    assert tg['visible'][:, 0].all() and tg['valid3d_components'].all()
    assert tg['has_measurement'].all() and (tg['segment_id'] == 0).all()
    assert bool(tg['mask_valid'].all()) == with_masks
    if with_masks:
        assert (tg['masks'][:, 0].flatten(1).any(1) == tg['visible'][:, 0]).all()
    # 3D box round trip: [center, W L H, quaternion]
    assert torch.allclose(tg['boxes3d_cam'][0, 0], torch.tensor([-0.5, 0., 4., 0.4, 0.8, 0.6, 1, 0, 0, 0]))


def test_training_loader_switch_builds_wt3d_batches(tmp_path):
    """build_task_loaders(wt3d_splits=...) feeds WT3DClipDataset clips through the V2 collate."""
    pytest.importorskip('vis4d')
    from wilddet3d.training.data import build_task_loaders
    split = _synthetic_video(tmp_path/'syn'/'train'/'videos'/'syn_0.npz', with_masks=True)
    loader = build_task_loaders(None, None, None, clip_length=3, num_workers=0, batch_size=1, random_start=False,
                                depth_dropout=False, photometric=False, native_mask_v2=True, drop_last=False,
                                rotation_policy='per_frame', wt3d_splits=[split], wt3d_root=tmp_path)
    batch = next(iter(loader))
    clip = batch[1]['clips'][0] if isinstance(batch, tuple) else batch['clips'][0]
    assert clip['meta']['dataset'] == 'syn' and clip['inputs']['images'].shape == (3, 3, 1008, 1008)


def test_center_behind_camera_drops_only_center_and_depth_targets(tmp_path):
    """A Z <= 0 box center (e.g. a vehicle alongside the camera) keeps size/rotation/2D supervision."""
    pytest.importorskip('vis4d')
    from wilddet3d.data.wt3d_clip import WT3DClipDataset
    split = _synthetic_video(tmp_path/'syn'/'train'/'videos'/'syn_0.npz', with_masks=True)
    path = split/'videos'/'syn_0.npz'
    video = S.read_video(path)
    arrays = dict(video.arrays)
    arrays['center_cam'] = arrays['center_cam'].copy()
    arrays['center_cam'][2, 0, 2] = -0.5
    arrays['behind_camera'] = arrays['behind_camera'].copy()
    arrays['behind_camera'][2, 0] = True
    info, _ = S.write_video(path, video.meta, arrays)
    S.write_index(split, [dict(info, path='videos/syn_0.npz')])
    tg = WT3DClipDataset([split], tmp_path, clip_length=3, random_start=False, rotation_policy='per_frame')[0]['targets']
    assert tg['valid3d_components'][2, 0].tolist() == [False, False, True, True]
    assert tg['valid3d_components'][:2, 0].all() and tg['visible'][2, 0]
