"""Held-out registry (wilddet3d/wt3d/heldout.py)."""
import json
from pathlib import Path

import pytest

from wilddet3d.wt3d import heldout as H
from wilddet3d.paths import ws

WT3D_ROOT = Path(ws('data/wt3d'))


@pytest.mark.parametrize('dataset,video_id,expect', [
    ('sav', 'sav_000066', 'sav_000066'),
    ('ca1m', 'ca1m_42446540', '42446540'),
    ('ca1m', 'ca1m_42446540_part1', '42446540'),
    ('arkitscenes', 'arkitscenes_41069021', '41069021'),
    ('argoverse2', 'av2_02678d04-cc9f-3148-9f95-1ba66347dff9_ring_front_center', '02678d04-cc9f-3148-9f95-1ba66347dff9'),
    ('nuscenes', 'nusc_scene-0061_CAM_BACK_LEFT', 'scene-0061'),
    ('objectron', 'objectron_cereal_box_batch-3_12', 'cereal_box_batch-3_12'),
    ('objectron', 'objectron_bike_batch-0_0', 'bike_batch-0_0'),
    ('hot3d', 'hot3d_001853', '001853'),
    ('dynopets', 'dynopets_others_19', 'others_19'),
    ('kitti_tracking', 'kitti_0003', '0003'),
    ('kubric_movi', 'kubric_movi_movi_e-test-000123', 'movi_e-test-000123'),
    ('waymo', 'waymo_10203656353524179475_7625_000_7645_000_FRONT_LEFT', '10203656353524179475_7625_000_7645_000'),
    ('hoi4d', 'hoi4d_ZY20210800001-H1-C1-N15-S99-s04-T1', 'ZY20210800001-H1-C1-N15-S99-s04-T1'),
    ('hoi4d', 'hoi4d_ZY20210800001-H1-C1-N15-S99-s04-T1_part2', 'ZY20210800001-H1-C1-N15-S99-s04-T1'),
    ('adt', 'adt_Apartment_release_multiskeleton_party_seq126_71292', 'Apartment_release_multiskeleton_party_seq126_71292'),
    ('adt', 'adt_Lite_release_recognition_Mug_2_seq032_61283', 'Lite_release_recognition_Mug_2_seq032_61283'),
    ('adt', 'adt_Apartment_release_golden_skeleton_seq100_10s_sample_M1292',
     'Apartment_release_golden_skeleton_seq100_10s_sample_M1292'),
    ('embodiedscan', 'embodiedscan_scene0692_01', 'scene0692_01'),
    ('embodiedscan', 'embodiedscan_b3d355dd-7f5b-2091-86d0-b81f777eb9c1', 'b3d355dd-7f5b-2091-86d0-b81f777eb9c1'),
    ('sailvos3d', 'sailvos3d_family_4_mcs_3_concat', 'family_4_mcs_3_concat'),
    ('sailvos3d', 'sailvos3d_bs_2a_mcs_8_p3', 'bs_2a_mcs_8_p3'),
    ('sailvos3d', 'sailvos3d_bs_2a_mcs_8__clip0', 'bs_2a_mcs_8'),
])
def test_source_id_rules(dataset, video_id, expect):
    assert H.source_id(dataset, video_id) == expect


def test_source_id_rejects_unknown_dataset_and_bad_ids():
    with pytest.raises(KeyError):
        H.source_id('nope', 'x_1')
    with pytest.raises(ValueError):
        H.source_id('nuscenes', 'nusc_scene-61_CAM_FRONT')
    with pytest.raises(ValueError):
        H.source_id('ca1m', 'xca1m_1')


def _bench(tmp_path, official=None):
    for dataset, split, vids in [('nuscenes', 'mini', ['nusc_scene-0061_CAM_FRONT', 'nusc_scene-0061_CAM_BACK']),
                                 ('ca1m', 'val', ['ca1m_11', 'ca1m_12'])]:
        d = tmp_path / 'wt3d_v1' / dataset / split
        d.mkdir(parents=True)
        (d / 'index.jsonl').write_text(''.join(json.dumps(dict(video_id=v)) + '\n' for v in vids))
    if official is not None:
        r = tmp_path / 'raw' / 'ca1m' / '_receipts'
        r.mkdir(parents=True)
        (r / 'selection.json').write_text(json.dumps(dict(official_heldout_ids=official)))
    return tmp_path


def test_build_registry_merges_cameras_and_official_split(tmp_path):
    reg = H.build_registry(_bench(tmp_path, official=['11', 'ca1m_13', '14']))
    assert reg['datasets']['nuscenes']['exclude_source_ids'] == ['scene-0061']
    assert reg['datasets']['nuscenes']['splits']['mini']['videos'] == 2
    ca = reg['datasets']['ca1m']
    assert ca['benchmark_source_ids'] == ['11', '12'] and ca['official_heldout_ids'] == ['11', '13', '14']
    assert ca['exclude_source_ids'] == ['11', '12', '13', '14']


def test_registry_round_trip_and_filter(tmp_path):
    reg = H.build_registry(_bench(tmp_path))
    H.write_registry(reg, tmp_path / H.REGISTRY_NAME)
    reg2 = H.load_registry(tmp_path / H.REGISTRY_NAME)
    assert reg2 == json.loads(json.dumps(reg))
    rows = [dict(scene='scene-0061'), dict(scene='scene-0103'), dict(scene='scene-0061')]
    kept, dropped = H.filter_rows(rows, 'nuscenes', lambda r: r['scene'], reg2)
    assert [r['scene'] for r in kept] == ['scene-0103'] and len(dropped) == 2
    kept, dropped = H.filter_rows(rows, 'waymo', lambda r: r['scene'], reg2)  # no benchmark -> keep all
    assert len(kept) == 3 and not dropped
    (tmp_path / 'bad.json').write_text('{}')
    with pytest.raises(ValueError):
        H.load_registry(tmp_path / 'bad.json')


def test_unknown_dataset_in_bench_is_an_error(tmp_path):
    d = tmp_path / 'wt3d_v1' / 'mystery' / 'test'
    d.mkdir(parents=True)
    (d / 'index.jsonl').write_text(json.dumps(dict(video_id='m_1')) + '\n')
    with pytest.raises(KeyError):
        H.build_registry(tmp_path)


@pytest.mark.skipif(not (WT3D_ROOT / 'wt3d_v1').exists(), reason='benchmarks not present')
def test_real_benchmarks_all_have_rules_and_sav_train_manifest_is_clean():
    reg = H.build_registry(WT3D_ROOT)
    sav = reg['datasets']['sav']     # every SA-V benchmark split is excluded: the 500 held-out videos + official val / test
    assert sav['splits']['heldout']['videos'] == 500
    assert len(sav['exclude_source_ids']) == len({v for split in sav['splits'].values() for v in split['video_ids']})
    m = Path(ws('outputs/full47k_20261006/train_valid.jsonl'))
    if m.exists():
        rows = [json.loads(line) for line in open(m)]
        _, dropped = H.filter_rows(rows, 'sav', lambda r: H.source_id('sav', r['video_id']), reg)
        assert not dropped


def test_official_list_without_converted_benchmark_is_registered(tmp_path):
    r = tmp_path / 'raw' / 'hoi4d' / '_receipts'
    r.mkdir(parents=True)
    (r / 'selection.json').write_text(json.dumps(dict(official_heldout_ids=['ZY20210800001-H1-C1-N15-S99-s04-T1'])))
    (tmp_path / 'raw' / 'other' / '_receipts').mkdir(parents=True)
    (tmp_path / 'raw' / 'other' / '_receipts' / 'selection.json').write_text('{}')
    (tmp_path / 'wt3d_v1').mkdir()
    reg = H.build_registry(tmp_path)
    assert list(reg['datasets']) == ['hoi4d']
    assert reg['datasets']['hoi4d']['exclude_source_ids'] == ['ZY20210800001-H1-C1-N15-S99-s04-T1']
    assert reg['datasets']['hoi4d']['splits'] == {}


def test_ca1m_and_arkitscenes_share_ids(tmp_path):
    for dataset, split, vids in [('ca1m', 'val', ['ca1m_43896260']), ('arkitscenes', 'val', ['arkitscenes_41069021'])]:
        d = tmp_path / 'wt3d_v1' / dataset / split
        d.mkdir(parents=True)
        (d / 'index.jsonl').write_text(''.join(json.dumps(dict(video_id=v)) + '\n' for v in vids))
    reg = json.loads(json.dumps(H.build_registry(tmp_path)))  # survives a JSON round trip
    assert H.excluded_ids(reg, 'arkitscenes') == {'41069021', '43896260'}
    assert H.excluded_ids(reg, 'ca1m') == {'41069021', '43896260'}
    kept, dropped = H.filter_rows([dict(v='43896260'), dict(v='1')], 'arkitscenes', lambda r: r['v'], reg)
    assert [r['v'] for r in kept] == ['1'] and len(dropped) == 1


def _nuscenes_tables(root, scenes):
    """Minimal v1.0 tables: scene -> sample -> sample_data (one sample, a jpg sample and a jpg sweep + a lidar file)."""
    t = root / 'raw' / 'nuscenes' / 'v1.0-mini'
    t.mkdir(parents=True)
    scene, sample, data = [], [], []
    for k, name in enumerate(scenes):
        scene.append(dict(token=f's{k}', name=name))
        sample.append(dict(token=f'x{k}', scene_token=f's{k}'))
        data += [dict(sample_token=f'x{k}', filename=f'samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__{k}00.jpg'),
                 dict(sample_token=f'x{k}', filename=f'sweeps/CAM_BACK/n008-2018-08-01-15-16-36-0400__CAM_BACK__{k}01.jpg'),
                 dict(sample_token=f'x{k}', filename=f'samples/LIDAR_TOP/n008__LIDAR_TOP__{k}.pcd.bin')]
    for name, rows in (('scene', scene), ('sample', sample), ('sample_data', data)):
        (t / f'{name}.json').write_text(json.dumps(rows))


def test_image_level_heldout_nuscenes_arkit_ca1m_objectron(tmp_path):
    for dataset, split, vids in [('nuscenes', 'mini', ['nusc_scene-0061_CAM_FRONT']),
                                 ('ca1m', 'val', ['ca1m_43896260']),
                                 ('objectron', 'test', ['objectron_cereal_box_batch-3_12'])]:
        d = tmp_path / 'wt3d_v1' / dataset / split
        d.mkdir(parents=True)
        (d / 'index.jsonl').write_text(''.join(json.dumps(dict(video_id=v)) + '\n' for v in vids))
    _nuscenes_tables(tmp_path, ['scene-0061', 'scene-0103'])  # 0103 is in the mini tables but not held out
    reg = json.loads(json.dumps(H.build_registry(tmp_path)))
    assert reg['datasets']['nuscenes']['exclude_image_names'] == [
        'n008-2018-08-01-15-16-36-0400__CAM_BACK__001.jpg', 'n008-2018-08-01-15-16-36-0400__CAM_FRONT__000.jpg']
    nus = 'nuScenes/samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__000.jpg'
    cases = {
        nus: ('nuscenes', 'n008-2018-08-01-15-16-36-0400__CAM_FRONT__000.jpg'),
        '/abs/data/nuscenes/sweeps/CAM_BACK/n008-2018-08-01-15-16-36-0400__CAM_BACK__001.jpg':
            ('nuscenes', 'n008-2018-08-01-15-16-36-0400__CAM_BACK__001.jpg'),
        'n008-2018-08-01-15-16-36-0400__CAM_FRONT__000.jpg': ('nuscenes', 'n008-2018-08-01-15-16-36-0400__CAM_FRONT__000.jpg'),
        'nuScenes/samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__100.jpg': None,  # scene-0103
        'ARKitScenes/Training/43896260/1.0_00000001.jpg': ('arkitscenes', '43896260'),  # CA-1M id via alias
        'ARKitScenes/Validation/41069021/1.0_00000001.jpg': None,
        'objectron/train/cereal_box_batch_3_12_0000005.jpg': ('objectron', 'cereal_box_batch-3_12'),
        'objectron/train/cereal_box_batch_3_120_0000005.jpg': None,
        'KITTI_object/training/image_2/000001.png': None,
    }
    for path, expect in cases.items():
        assert H.image_heldout(path, reg) == expect, path
    kept, dropped = H.filter_images([dict(file_path=p) for p in cases], reg, key=lambda r: r['file_path'])
    assert len(dropped) == sum(v is not None for v in cases.values()) and len(kept) + len(dropped) == len(cases)


def test_check_images_cli_exit_code(tmp_path):
    import importlib.util
    script = Path(__file__).resolve().parents[2] / 'scripts/data_prep/wt3d/build_heldout_registry.py'
    if not script.exists():
        pytest.skip('registry builder is not shipped on the release branch')
    spec = importlib.util.spec_from_file_location('bhr', script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    d = tmp_path / 'wt3d_v1' / 'nuscenes' / 'mini'
    d.mkdir(parents=True)
    (d / 'index.jsonl').write_text(json.dumps(dict(video_id='nusc_scene-0061_CAM_FRONT')) + '\n')
    _nuscenes_tables(tmp_path, ['scene-0061', 'scene-0103'])
    clean, dirty = tmp_path / 'clean.json', tmp_path / 'dirty.txt'
    clean.write_text(json.dumps(dict(images=[dict(file_path='nuScenes/samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__100.jpg')])))
    dirty.write_text('nuScenes/samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__000.jpg\n')
    assert cli.main(['--root', str(tmp_path), '--check-images', str(clean)]) == 0
    assert cli.main(['--root', str(tmp_path), '--check-images', str(dirty)]) == 1


@pytest.mark.skipif(not (WT3D_ROOT / 'raw' / 'nuscenes' / 'v1.0-mini').exists(), reason='benchmarks not present')
def test_real_registry_matches_training_side_nuscenes_list_and_omni3d_train_is_clean():
    reg = H.build_registry(WT3D_ROOT)
    names = set(reg['datasets']['nuscenes']['exclude_image_names'])
    train_list = Path(ws('outputs/unified_s1/nuscenes_mini_benchmark_images.txt'))
    if train_list.exists():  # the training side's hand-built list (sync §8.6 #2) must equal the registry's
        assert names == {line.strip() for line in open(train_list) if line.strip()}
    ann = Path(ws('data/wilddet3d_full/omni3d/annotations'))
    expect_train_hits = {'nuScenes_train': 201, 'nuScenes_val': 41, 'ARKitScenes_train': 0, 'ARKitScenes_val': 0,
                         'Objectron_train': 0, 'Objectron_val': 0}
    for name, n in expect_train_hits.items():
        if (ann / f'{name}.json').exists():
            images = json.load(open(ann / f'{name}.json'))['images']
            _, dropped = H.filter_images(images, reg, key=lambda im: im['file_path'])
            assert len(dropped) == n, name


def test_split_roles_keep_training_splits_out_of_the_registry(tmp_path):
    import json
    wt3d_root = _bench(tmp_path)
    train = wt3d_root/'wt3d_v1'/'ca1m'/'train'
    train.mkdir(parents=True)
    (train/'index.jsonl').write_text(json.dumps(dict(video_id='ca1m_99')) + '\n')
    with_train = H.build_registry(wt3d_root)                  # no role table: every split counts (legacy)
    assert '99' in with_train['datasets']['ca1m']['exclude_source_ids']
    roles = {d.name: {s.name: 'benchmark' for s in d.iterdir() if (s/'index.jsonl').exists()}
             for d in (wt3d_root/'wt3d_v1').iterdir() if d.is_dir()}
    roles['ca1m']['train'] = 'train'
    (wt3d_root/'wt3d_v1'/'splits.json').write_text(json.dumps(roles))
    reg = H.build_registry(wt3d_root)
    assert '99' not in reg['datasets']['ca1m']['exclude_source_ids'] and 'train' not in reg['datasets']['ca1m']['splits']
    del roles['ca1m']['train']                             # an unlisted split is an error, not a silent default
    (wt3d_root/'wt3d_v1'/'splits.json').write_text(json.dumps(roles))
    with pytest.raises(ValueError, match='no role'):
        H.build_registry(wt3d_root)
