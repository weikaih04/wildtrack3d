"""Held-out benchmark splits for ADT, EmbodiedScan (ScanNet + 3RScan) and SAIL-VOS 3D.

Writes ``<wt3d_root>/raw/<dataset>/_receipts/selection.json`` for each dataset. ``build_heldout_registry.py`` reads the
``official_heldout_ids`` of these receipts, so training excludes them before any benchmark is converted.

    python scripts/data_prep/wt3d/select_heldout_adt_es_sailvos.py \
        --adt <ADT_VIDEO> --embodiedscan <EMBODIEDSCAN_INFOS_DIR> --rscan-meta <3RScan.json> \
        --sailvos <SAILVOS3D_ROOT>

Rules (all deterministic: ties are broken by sha1 of a fixed string, never by listing order):

ADT (236 sequences, two spaces). A *session* is one recording event: (scenario, seq number); multi-user sessions
were recorded by two glasses at once (device suffixes M1292 / 71292) and the 10 s sample is cut from a full
sequence, so a session is held out whole. Apartment: one session per scenario (13 scenarios with more than two
sessions; golden_skeleton is skipped). LiteOffice recognition sequences each centre on one object: two objects
(among those with >= 3 sequences) are held out with all their sequences. The two spaces and most objects are
shared with training — this is a seen-environment benchmark, not an unseen-scene one.

EmbodiedScan (official v1 infos). Test has no box GT, so the benchmark draws from val. ScanNet val rooms
(``sceneXXXX``) never appear in train; 50 rooms, one scan each. EmbodiedScan's 3RScan val is carved from the
3RScan *train* split and 178 of its 185 rooms have rescans in EmbodiedScan train (rooms from the official
``3RScan.json``), so the 3RScan benchmark takes 50 rooms with the fewest train rescans (the 7 val-only rooms,
then rooms with one train rescan), one val scan each, and the train rescans of those rooms are held out too.
All val and test scans of ScanNet and 3RScan are held out. Matterport3D is not used (not a video).

SAIL-VOS 3D: the official val split (41 videos; 30 have RGB). Missions (cut-scene families) are shared with train;
the official split is kept as is.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import pickle
import re
from pathlib import Path

WT3D_ROOT = str(Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d'))
ADT_SEQ = re.compile(r'((?:Apartment|Lite)_release_[A-Za-z0-9_]+?)_seq(\d+)_((?:10s_sample_)?[A-Z0-9]+)')
ADT_APARTMENT_PER_SCENARIO = 1
ADT_MIN_SESSIONS = 3          # scenarios with fewer sessions (golden_skeleton) are not sampled
ADT_LITE_OBJECTS = 2
ADT_LITE_MIN_SEQS = 3
ES_ROOMS = {'scannet': 50, '3rscan': 50}


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


# ---------------------------------------------------------------- ADT
def adt_session(seq: str) -> tuple[str, int]:
    m = ADT_SEQ.fullmatch(seq)
    if not m:
        raise ValueError(f'unexpected ADT sequence name {seq!r}')
    return m.group(1), int(m.group(2))


def select_adt(seqs) -> dict:
    sessions = collections.defaultdict(list)
    for s in sorted(seqs):
        sessions[adt_session(s)].append(s)
    by_scenario = collections.defaultdict(list)
    for key in sessions:
        by_scenario[key[0]].append(key)
    picked, rows = [], []
    for scen, keys in sorted(by_scenario.items()):
        if scen.startswith('Lite_'):
            continue
        if len(keys) < ADT_MIN_SESSIONS:
            continue
        for key in sorted(keys, key=lambda k: _h(f'adt|{k[0]}|{k[1]}'))[:ADT_APARTMENT_PER_SCENARIO]:
            picked.append(key)
            rows.append(dict(space='Apartment', scenario=scen, seq_number=key[1], sequences=sessions[key]))
    lite = {scen: keys for scen, keys in by_scenario.items()
            if scen.startswith('Lite_') and sum(len(sessions[k]) for k in keys) >= ADT_LITE_MIN_SEQS}
    for scen in sorted(lite, key=lambda s: _h(f'adt-lite|{s}'))[:ADT_LITE_OBJECTS]:
        for key in sorted(lite[scen]):
            picked.append(key)
            rows.append(dict(space='LiteOffice', scenario=scen, seq_number=key[1], sequences=sessions[key]))
    held = sorted(s for k in picked for s in sessions[k])
    return dict(sessions=rows, sequences=held, n_sequences_total=len(seqs), n_sessions_total=len(sessions))


# ---------------------------------------------------------------- EmbodiedScan
def rscan_rooms(meta) -> dict:
    """3RScan scan id -> reference (room) scan id, from the official 3RScan.json."""
    room = {}
    for ref in meta:
        room[ref['reference']] = ref['reference']
        for s in ref['scans']:
            room[s['reference']] = ref['reference']
    return room


def _es_split(infos_dir: Path, split: str) -> list[dict]:
    with open(infos_dir / f'embodiedscan_infos_{split}.pkl', 'rb') as f:
        data = pickle.load(f)['data_list']
    out = []
    for x in data:
        src, scan = x['sample_idx'].split('/', 1)
        out.append(dict(source=src, scan=scan, images=len(x['images']), instances=len(x.get('instances', []))))
    return out


def select_embodiedscan(splits: dict, room_of_3rscan: dict) -> dict:
    """``splits``: {'train'|'val'|'test': [dict(source, scan, images, instances)]}."""
    def room(src, scan):
        return scan[:9] if src == 'scannet' else room_of_3rscan[scan]

    train_rooms = collections.defaultdict(list)
    for x in splits['train']:
        if x['source'] in ES_ROOMS:
            train_rooms[(x['source'], room(x['source'], x['scan']))].append(x['scan'])
    wt3d_root, extra_train = {}, {}
    for src, n in ES_ROOMS.items():
        val_rooms = collections.defaultdict(list)
        for x in splits['val']:
            if x['source'] == src and x['instances'] > 0:
                val_rooms[room(src, x['scan'])].append(x['scan'])
        order = sorted(val_rooms, key=lambda r: (len(train_rooms.get((src, r), [])), _h(f'es|{src}|{r}')))
        chosen = order[:n]
        wt3d_root[src] = [dict(room=r, scan=min(val_rooms[r], key=lambda s: _h(f'es-scan|{s}')),
                           train_rescans=sorted(train_rooms.get((src, r), []))) for r in chosen]
        extra_train[src] = sorted(s for b in wt3d_root[src] for s in b['train_rescans'])
    held = set()
    for sp in ('val', 'test'):
        held |= {x['scan'] for x in splits[sp] if x['source'] in ES_ROOMS}
    for src in ES_ROOMS:
        held |= set(extra_train[src])
    return dict(benchmark=wt3d_root, train_rescans_held_out=extra_train, heldout=sorted(held),
                counts={sp: dict(collections.Counter(x['source'] for x in v)) for sp, v in splits.items()})


# ---------------------------------------------------------------- SAIL-VOS 3D
def select_sailvos(val: list[str], has_rgb) -> dict:
    val = sorted(set(val))
    usable = [v for v in val if has_rgb(v)]
    return dict(benchmark=usable, no_rgb=[v for v in val if v not in usable], heldout=val)


def _write(wt3d_root: Path, dataset: str, receipt: dict) -> Path:
    out = wt3d_root / 'raw' / dataset / '_receipts' / 'selection.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, indent=1))
    tmp.replace(out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--adt', required=True, help='ADT video root (<seq>/annotations.json)')
    ap.add_argument('--embodiedscan', required=True, help='dir with embodiedscan_infos_{train,val,test}.pkl')
    ap.add_argument('--rscan-meta', required=True, help='official 3RScan.json')
    ap.add_argument('--sailvos', required=True, help='SAIL-VOS 3D root (split/, sailvos3d/)')
    ap.add_argument('--root', '--bench', default=WT3D_ROOT)
    a = ap.parse_args(argv)
    wt3d_root, created = Path(a.root), _now()
    summary = {}

    adt_root = Path(a.adt)
    seqs = sorted(p.parent.name for p in adt_root.glob('*/annotations.json'))
    adt = select_adt(seqs)
    _write(wt3d_root, 'adt', dict(
        dataset='adt', split='heldout', split_kind='custom_heldout_from_release', created_utc=created,
        note='ADT has no official split. Held out by recording session (multi-device sessions together); '
             'spaces/objects are shared with training -> seen-environment benchmark.',
        rule=dict(apartment=f'{ADT_APARTMENT_PER_SCENARIO} session per scenario with >= {ADT_MIN_SESSIONS} '
                            'sessions, lowest sha1("adt|<scenario>|<seq>")',
                  lite=f'{ADT_LITE_OBJECTS} recognition objects with >= {ADT_LITE_MIN_SEQS} sequences, lowest '
                       'sha1("adt-lite|<scenario>"), all their sessions'),
        input=dict(root=str(adt_root), sequences=len(seqs)),
        sessions=adt['sessions'], official_heldout_ids=adt['sequences'],
        video_id_rule=dict(format='adt_<sequence name>', source_id='sequence name'),
        license='Aria Digital Twin dataset license (projectaria.com/datasets/adt)'))
    summary['adt'] = dict(sequences=len(adt['sequences']), sessions=len(adt['sessions']), of=len(seqs))

    es_dir, meta_path = Path(a.embodiedscan), Path(a.rscan_meta)
    splits = {sp: _es_split(es_dir, sp) for sp in ('train', 'val', 'test')}
    es = select_embodiedscan(splits, rscan_rooms(json.load(open(meta_path))))
    _write(wt3d_root, 'embodiedscan', dict(
        dataset='embodiedscan', split='val', split_kind='subset_of_official_val', created_utc=created,
        note='Benchmark = 50 ScanNet + 50 3RScan rooms of EmbodiedScan val, one scan per room. EmbodiedScan '
             '3RScan val shares rooms (rescans) with its train; the train rescans of benchmark rooms are held out. '
             'All ScanNet/3RScan val+test scans are held out. Matterport3D not used.',
        rule=dict(scannet='val rooms sorted by (#EmbodiedScan-train scans of the room (all 0), sha1("es|scannet|<room>")), 50; '
                          'scan = lowest sha1("es-scan|<scan>")',
                  rscan='val rooms sorted by (#EmbodiedScan-train rescans of the room, sha1("es|3rscan|<room>")), 50; '
                        'room = 3RScan.json reference scan'),
        inputs={p.name: _sha256(p) for p in [*(es_dir / f'embodiedscan_infos_{sp}.pkl' for sp in
                                              ('train', 'val', 'test')), meta_path]},
        counts=es['counts'], benchmark=es['benchmark'], train_rescans_held_out=es['train_rescans_held_out'],
        official_heldout_ids=es['heldout'],
        video_id_rule=dict(format='embodiedscan_<scan id> (ScanNet sceneXXXX_YY or 3RScan uuid)',
                           source_id='scan id (sample_idx without the "scannet/" or "3rscan/" prefix)'),
        license='EmbodiedScan annotations CC BY-NC-SA 4.0; ScanNet Terms of Use; 3RScan Terms of Use'))
    summary['embodiedscan'] = dict(benchmark={k: len(v) for k, v in es['benchmark'].items()},
                                   train_rescans_held_out={k: len(v) for k, v in es['train_rescans_held_out'].items()},
                                   heldout=len(es['heldout']))

    sv = Path(a.sailvos)
    val = (sv / 'split' / 'split_val.txt').read_text().split()
    def has_rgb(v):
        d = sv / 'sailvos3d' / v / 'images'
        return d.is_dir() and any(d.iterdir())
    s = select_sailvos(val, has_rgb)
    _write(wt3d_root, 'sailvos3d', dict(
        dataset='sailvos3d', split='val', split_kind='official_val', created_utc=created,
        note='Official SAIL-VOS 3D val; 11 val videos have no RGB in the release (held out, not benchmarked). '
             'Missions are shared with train (official split kept).',
        inputs={'split_val.txt': _sha256(sv / 'split' / 'split_val.txt'),
                'split_train.txt': _sha256(sv / 'split' / 'split_train.txt')},
        benchmark=s['benchmark'], no_rgb=s['no_rgb'], official_heldout_ids=s['heldout'],
        video_id_rule=dict(format="sailvos3d_<video name>, optional clip suffix only after '__'", source_id='video name'),
        license='SAIL-VOS 3D terms (research use, distributed on request by the authors)'))
    summary['sailvos3d'] = dict(benchmark=len(s['benchmark']), heldout=len(s['heldout']))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
