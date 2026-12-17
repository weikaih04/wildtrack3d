"""Unified S1 video frames: the WT3D reader gives the same samples as the pre-WT3D SA-V reader."""
import json
from pathlib import Path

import numpy as np
import pytest
from wilddet3d.paths import ws

WORKSPACE = Path(ws())
WT3D = WORKSPACE / 'data/wt3d'
LEGACY = dict(manifest=WORKSPACE / 'outputs/full47k_20261006/train_valid.jsonl', rgb_root=WORKSPACE / 'data/sa-v',
              cache_root=WORKSPACE / 'data/sav_3d_tracking_patch72_fp32_v1',
              native_depth_root=WORKSPACE / 'data/sav_native_depth_centerpad_v2_6fps/native_depth')
VIDEOS = ('sav_000001', 'sav_002191', 'sav_010240', 'sav_035332')


def _extent(boxes):
    from wilddet3d.wt3d.boxes import from_vis4d
    _, dims, R = from_vis4d(np.asarray(boxes, np.float64).reshape(-1, 10))
    M = R * dims[:, None, ::-1]                                          # local (x, y, z) extents = (L, H, W)
    return M @ M.transpose(0, 2, 1)


def _subset(path, key, keep, out):
    rows = [json.loads(line) for line in open(path)]
    rows = [r for r in rows if r[key] in keep]
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return rows


@pytest.mark.skipif(not (WT3D / 'wt3d_v1/sav/train/index.jsonl').is_file() or not LEGACY['manifest'].is_file(),
                    reason='needs the SA-V WT3D split and the legacy manifest')
def test_wt3d_frames_equal_legacy_sav_frames(tmp_path, monkeypatch):
    from wilddet3d.unified.sav_frames import SavFramesAsImages
    from wilddet3d.unified.wt3d_frames import WT3DFramesAsImages
    split = tmp_path / 'sav'
    (split / 'videos').mkdir(parents=True)
    rows = _subset(WT3D / 'wt3d_v1/sav/train/index.jsonl', 'video_id', VIDEOS, split / 'index.jsonl')
    for r in rows:     # index paths resolve against the split directory
        (split / r['path']).symlink_to(WT3D / 'wt3d_v1/sav/train' / r['path'])
    _subset(LEGACY['manifest'], 'video_id', VIDEOS, tmp_path / 'legacy.jsonl')
    legacy = SavFramesAsImages(**dict(LEGACY, manifest=tmp_path / 'legacy.jsonl'), hflip_probability=0.5)
    new = WT3DFramesAsImages([split], WT3D, WT3D / 'heldout_registry.json', hflip_probability=0.5)
    order = {r['video_id']: i for i, r in enumerate(legacy.video.records)}
    from wilddet3d.wt3d.schema import read_video
    dropped = 0
    assert len(new) == len(legacy) == len(VIDEOS)
    for epoch in (3, 11):
        monkeypatch.setattr(np.random, 'randint', lambda *a, **k: epoch)
        for i, record in enumerate(new.video.records):
            a, b = legacy[order[record['video_id']]], new[i]
            assert a['sample_names'] == b['sample_names']
            assert (len(b['boxes2d_names']) > 0) == (len(b['boxes3d']) > 0)
            for key in ('images', 'intrinsics', 'depth_maps'):
                assert np.array_equal(a[key], b[key]), (record['video_id'], epoch, key)
            # The WT3D files carry the pseudo-label jump repair (2026-10-26): a box whose size or rotation lost
            # supervision is no longer a valid 3D box, so the WT3D reader returns a subset of the legacy objects.
            # Match every WT3D object to its legacy object by class name and exact 2D box.
            name_a = [a['boxes2d_names'][c] for c in a['boxes2d_classes']]
            name_b = [b['boxes2d_names'][c] for c in b['boxes2d_classes']]
            rows = []
            for j, name in enumerate(name_b):
                hits = [k for k, other in enumerate(name_a) if other == name and np.array_equal(a['boxes2d'][k], b['boxes2d'][j])]
                assert len(hits) == 1, (record['video_id'], epoch, name)
                rows.append(hits[0])
            video = read_video(split / 'videos' / f"{record['video_id']}.npz")
            row = video.row(int(b['sample_names'].rsplit('_', 1)[1]))
            lost = (video.arrays['box3d_source'][row] != 0) & ~video.arrays['valid3D'][row]   # a stored box, not usable
            assert len(name_a) - len(name_b) == int(lost.sum()), (record['video_id'], epoch, name_a, name_b)
            dropped += len(name_a) - len(name_b)
            assert [name_a[k] for k in rows] == name_b
            assert np.array_equal(np.asarray(a['masks2d'])[rows], b['masks2d']), (record['video_id'], epoch)
            # SA-V was relabelled to the GeoCalib gravity (2026-10-11): same box, possibly another axis as local
            # y. Compare centre + extent ellipsoid R diag(d^2) R^T (invariant to the axis permutation/signs).
            box_a = np.asarray(a['boxes3d'])[rows]
            assert np.allclose(box_a[:, :3], b['boxes3d'][:, :3], rtol=0, atol=1e-6), (record['video_id'], epoch)
            assert np.allclose(_extent(box_a), _extent(b['boxes3d']), rtol=0, atol=1e-5), (record['video_id'], epoch)
            assert a['padding'] == b['padding'] and a['original_hw'] == b['original_hw']
    assert new.prompt_stats(0)[0] > 0


def test_registry_excludes_nuscenes_images(tmp_path):
    from wilddet3d.data.datasets.coco3d import apply_sample_overrides
    registry = tmp_path / 'heldout_registry.json'
    registry.write_text(json.dumps({'schema': 'wt3d_heldout_registry', 'datasets': {'nuscenes': {'exclude_image_names': ['b.jpg']}}}))
    samples = [{'img': {'file_path': f'data/nuscenes/samples/CAM_FRONT/{n}'}} for n in ('a.jpg', 'b.jpg')]
    kept = apply_sample_overrides(samples, 'nuScenes_train', exclude_image_basenames=str(registry))
    assert [kept[i]['img']['file_path'][-5:] for i in range(len(kept))] == ['a.jpg']
