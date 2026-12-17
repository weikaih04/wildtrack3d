"""Held-out registry: which source videos the WT3D benchmarks use, so training never sees them.

Every benchmark video maps to the *source-native* id it came from (SA-V video, CA-1M capture, nuScenes
scene, Waymo segment, ...). Several benchmarks draw from pools that training may also use (SA-V heldout
comes from SA-V train, nuScenes mini mixes train and val scenes, HOT3D clips are from its train split),
so a training manifest must drop every row whose source id is registered for that dataset. When a
benchmark's selection receipt lists the complete official held-out split (``official_heldout_ids``),
those ids are registered too, not only the converted subset.

    reg = build_registry(WT3D_ROOT)                  # scan wt3d_v1/*/*/index.jsonl + raw/*/_receipts/selection.json
    write_registry(reg, WT3D_ROOT / REGISTRY_NAME)
    kept, dropped = filter_rows(rows, 'ca1m', key=lambda r: r['video_id'], registry=reg)

Image-level training data (Omni3D-style ``file_path`` lists used by WildDet3D image training) is checked with
``image_heldout(file_path, reg)``: ARKitScenes and Objectron paths carry the source id; nuScenes paths carry only
the camera file name, so the registry also stores ``exclude_image_names`` (every camera file of a held-out scene,
read from the benchmark's raw nuScenes tables).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REGISTRY_NAME = 'heldout_registry.json'

# WT3D video_id -> source-native id. Every dataset under wt3d_v1 must have a rule.
SOURCE_ID_RULES = {
    'sav': r'(sav_\d+)',
    'ca1m': r'ca1m_(\d+)',
    'arkitscenes': r'arkitscenes_(\d+)',
    'argoverse2': r'av2_([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})',
    'nuscenes': r'nusc_(scene-\d{4})',
    'objectron': r'objectron_([a-z_]+?_batch-\d+_\d+)',
    'hot3d': r'hot3d_(\d+)',
    'dynopets': r'dynopets_(.+)',
    'kitti_tracking': r'kitti_(\d{4})',
    'kubric_movi': r'kubric_movi_(movi_[ef]-(?:train|validation|test)-\d{6})',
    'waymo': r'waymo_(\d+_\d+_\d+_\d+_\d+)',  # segment_context_name; suffix = camera
    'hoi4d': r'hoi4d_(ZY\d{11}-H\d+-C\d+-N\d+-S\d+-s\d+-T\d+)',  # sequence path with '/' -> '-'
    # selected by scripts/data_prep/wt3d/select_heldout_adt_es_sailvos.py (registered before conversion)
    'adt': r'adt_((?:Apartment|Lite)_release_[A-Za-z0-9_]+?_seq\d+_(?:10s_sample_)?[A-Z0-9]+)',  # sequence name
    'embodiedscan': r'embodiedscan_(scene\d{4}_\d{2}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})',
    'sailvos3d': r'sailvos3d_([a-z0-9_]+?)(?=__|$)',  # video name (has '_' inside): a clip suffix must start with '__'
    # ROPE scene / SOPE <patch>_<train|test>_<SCENE_NAME>_<SCENE_ID> (convert_omni6dpose.py; '+' -> 'p')
    'omni6dpose': r'omni6dpose_(rope_\d{6}|sope_\d+_(?:train|test)_[A-Za-z0-9.-]+_\d{4})',
    # pose-annotated video stores (scripts/data_prep/wt3d/convert_<ds>.py): source id = sequence, suffix = camera
    'form_hoi': r'form_hoi_(.+?)(?=_(?:front|back|left|right)$)',
    'oakink2': r'oakink2_(.+?)(?=_(?:allocentric_[a-z]+|egocentric)$)',
    'taco': r'taco_(.+?__\d{8}_\d{3})',
    'dexycb': r'dexycb_(\d{8}-subject-\d\d__\d{8}_\d{6})',
    'hocap': r'hocap_(subject_\d+-\d{8}_\d{6})',
    'ho3d': r'ho3d_((?:train|evaluation)__[A-Za-z]+\d+)',
    'ycbv': r'ycbv_(\d{4})',
    'wild6d': r'wild6d_([a-z]+-\d{4}-.+)',
    'droid': r'droid_(shard\d+_ep\d+)',
    'kubric5d': r'kubric5d_(scn\d{5})',   # self-rendered Kubric-5D scene; suffix _v<k> = camera (convert_kubric5d.py)
    'foundationpose': r'foundationpose_(.+_scene_\d+)',   # two-view render scene (convert_foundationpose_pairs.py)
    'sim_sav': r'sim_sav_(sav_pilot\d+_sav_\d{6}_v\d{3})',  # simulated scene id (Blender re-creation of an SA-V video; same rule as feat/sim-sav-benchmark)
    'simactor': r'v\d{3}__([A-Za-z]+\d+)__p\d+',  # sim actor renders (Blender people/animals); source id = environment, so a test env never trains
}

# Datasets whose source ids share one namespace: CA-1M captures are ARKitScenes video ids (3 CA-1M val
# captures and 6 more from the same visits sit in the ARKitScenes training fold), so a held-out id of
# either one must be excluded from training on both.
ALIASES = {'ca1m': ('arkitscenes',), 'arkitscenes': ('ca1m',)}


def source_id(dataset: str, video_id: str, rules: dict | None = None) -> str:
    """Source-native id of a WT3D video (raises for unknown datasets or non-matching ids)."""
    rules = SOURCE_ID_RULES if rules is None else rules
    if dataset not in rules:
        raise KeyError(f'no source-id rule for dataset {dataset!r}; add one to SOURCE_ID_RULES')
    m = re.fullmatch(rules[dataset] + r'(?:_.*)?', video_id)
    if not m:
        raise ValueError(f'{dataset}: video_id {video_id!r} does not match {rules[dataset]!r}')
    return m.group(1)


def _normalise_official(dataset: str, ids, rules) -> list[str]:
    """Official ids from a receipt, as source ids (accepts either source ids or WT3D video ids)."""
    out = []
    for i in ids:
        i = str(i)
        try:
            out.append(source_id(dataset, i, rules))
        except ValueError:
            out.append(i)
    return out


SPLIT_ROLES_NAME = 'splits.json'   # <root>/wt3d_v1/splits.json: {dataset: {split: role}}
# benchmark: held-out evaluation split of a dataset that also trains; zeroshot: a whole dataset kept out of every
# training run (zero-shot comparisons, e.g. the YCB-object sets for the 6D benchmarks) -- both are registered, so
# a training split that contains one of their source ids fails to build; train; unused: neither (not registered).
ROLES = ('benchmark', 'zeroshot', 'train', 'unused')
REGISTERED_ROLES = ('benchmark', 'zeroshot')


def split_roles(root):
    """{(dataset, split): role}; None when the root has no role table (then every split is a benchmark)."""
    path = Path(root) / 'wt3d_v1' / SPLIT_ROLES_NAME
    if not path.is_file():
        return None
    table = json.loads(path.read_text())
    roles = {(d, s): r for d, splits in table.items() for s, r in splits.items()}
    bad = {k: r for k, r in roles.items() if r not in ROLES}
    if bad:
        raise ValueError(f'{path}: unknown roles {bad}; use one of {ROLES}')
    return roles


def benchmark_indexes(root):
    """index.jsonl of every registered (benchmark / zeroshot) split under ``root`` (all splits without a role table).

    With a role table every split directory must be listed, so a training split can never be
    registered as held out (or a benchmark silently skipped) by omission.
    """
    root = Path(root)
    roles = split_roles(root)
    out = []
    for index in sorted((root / 'wt3d_v1').glob('*/*/index.jsonl')):
        key = (index.parent.parent.name, index.parent.name)
        if roles is not None and key not in roles:
            raise ValueError(f'{"/".join(key)} has no role in {root / "wt3d_v1" / SPLIT_ROLES_NAME}')
        if roles is None or roles[key] in REGISTERED_ROLES:
            out.append(index)
    return out


def build_registry(data_root, rules: dict | None = None) -> dict:
    """Scan the converted benchmarks (and their selection receipts) -> registry dict."""
    rules = SOURCE_ID_RULES if rules is None else rules
    data_root = Path(data_root)
    datasets: dict = {}
    for index in benchmark_indexes(data_root):
        dataset, split = index.parent.parent.name, index.parent.name
        vids = [json.loads(line)['video_id'] for line in open(index) if line.strip()]
        d = datasets.setdefault(dataset, dict(splits={}, source_ids=set(), official_heldout_ids=set()))
        d['splits'][split] = dict(videos=len(vids), video_ids=sorted(vids))
        d['source_ids'].update(source_id(dataset, v, rules) for v in vids)
    # official held-out lists also count for datasets that have no converted benchmark (yet)
    for sel in sorted((data_root / 'raw').glob('*/_receipts/selection.json')):
        if json.load(open(sel)).get('official_heldout_ids'):
            datasets.setdefault(sel.parent.parent.name, dict(splits={}, source_ids=set(), official_heldout_ids=set()))
    for dataset, d in datasets.items():
        sel = data_root / 'raw' / dataset / '_receipts' / 'selection.json'
        if sel.exists():
            official = json.load(open(sel)).get('official_heldout_ids') or []
            d['official_heldout_ids'].update(_normalise_official(dataset, official, rules))
    out = {}
    for dataset, d in sorted(datasets.items()):
        ids = d['source_ids'] | d['official_heldout_ids']
        out[dataset] = dict(splits=d['splits'], benchmark_source_ids=sorted(d['source_ids']),
                            official_heldout_ids=sorted(d['official_heldout_ids']), exclude_source_ids=sorted(ids))
        if dataset == 'nuscenes':
            out[dataset]['exclude_image_names'] = _nuscenes_scene_images(data_root, ids)
    return dict(schema='wt3d_heldout_registry', version=1, id_rules=rules, aliases=ALIASES, datasets=out)


def _nuscenes_scene_images(data_root: Path, scenes: set) -> list[str]:
    """Base names of every camera file (samples and sweeps) of the given scenes, from raw/nuscenes/v1.0-*."""
    names = set()
    for table in sorted((data_root / 'raw' / 'nuscenes').glob('v1.0-*/sample_data.json')):
        root = table.parent
        scene_name = {s['token']: s['name'] for s in json.load(open(root / 'scene.json'))}
        sample_scene = {s['token']: scene_name[s['scene_token']] for s in json.load(open(root / 'sample.json'))}
        for sd in json.load(open(table)):
            if sd['filename'].endswith('.jpg') and sample_scene[sd['sample_token']] in scenes:
                names.add(Path(sd['filename']).name)
    return sorted(names)


NUSCENES_CAMERA_FILE = r'n\d{3}-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}[+-]\d{4}__CAM_[A-Z_]+__\d+\.jpg'

# Omni3D-style image paths -> (registry dataset, source id). nuScenes has no scene in its path: matched by name.
IMAGE_PATH_RULES = [
    (r'(?:^|/)ARKitScenes/(?:Training|Validation)/(\d+)/', 'arkitscenes', lambda m: m.group(1)),
    (r'(?:^|/)objectron/\w+/([a-z_]+?)_batch_(\d+)_(\d+)_\d+\.\w+$', 'objectron',
     lambda m: f'{m.group(1)}_batch-{m.group(2)}_{m.group(3)}'),
]


def _image_index(registry: dict) -> dict:
    index = {dataset: excluded_ids(registry, dataset) for _, dataset, _ in IMAGE_PATH_RULES}
    index['nuscenes'] = set(registry['datasets'].get('nuscenes', {}).get('exclude_image_names', []))
    return index


def image_heldout(file_path: str, registry: dict, _index: dict | None = None):
    """(dataset, source id or file name) if this training image comes from a held-out source, else None."""
    index = _image_index(registry) if _index is None else _index
    for pattern, dataset, make in IMAGE_PATH_RULES:
        m = re.search(pattern, file_path)
        if m:
            sid = make(m)
            return (dataset, sid) if sid in index[dataset] else None
    name = Path(file_path).name
    if re.search(r'(?:^|/)nuscenes/(?:samples|sweeps)/', file_path, re.I) or re.fullmatch(NUSCENES_CAMERA_FILE, name):
        return ('nuscenes', name) if name in index['nuscenes'] else None
    return None


def filter_images(records, registry: dict, key=lambda p: p):
    """Split image records into (kept, dropped) with ``image_heldout`` on ``key(record)``."""
    index = _image_index(registry)
    kept, dropped = [], []
    for r in records:
        (dropped if image_heldout(str(key(r)), registry, index) else kept).append(r)
    return kept, dropped


def write_registry(registry: dict, path) -> None:
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(registry, indent=1, sort_keys=True))
    tmp.replace(path)


def load_registry(path) -> dict:
    reg = json.load(open(path))
    if reg.get('schema') != 'wt3d_heldout_registry':
        raise ValueError(f'{path} is not a WT3D held-out registry')
    return reg


def excluded_ids(registry: dict, dataset: str) -> set[str]:
    """Source ids that training on ``dataset`` must not use, including aliased datasets (empty if none)."""
    out = set()
    for d in (dataset, *registry.get('aliases', ALIASES).get(dataset, ())):
        out |= set(registry['datasets'].get(d, {}).get('exclude_source_ids', []))
    return out


def filter_rows(rows, dataset: str, key, registry: dict):
    """Split training rows into (kept, dropped); ``key(row)`` returns the row's source-native id."""
    bad = excluded_ids(registry, dataset)
    kept, dropped = [], []
    for r in rows:
        (dropped if str(key(r)) in bad else kept).append(r)
    return kept, dropped
