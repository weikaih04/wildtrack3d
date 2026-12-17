#!/usr/bin/env python3
"""HOT3D-Clips (official Hugging Face repo ``bop-benchmark/hot3d``): access check, deterministic
clip selection, pinned download and sha256 receipts.

The repo is public and not gated (checked with
the HF API at run time; the script aborts if that ever changes).

Selection rule (also written to ``_receipts/selection.json``):
  * pool = ``clip_splits.json["train"]["Aria"]`` (only train clips ship ``objects.json`` GT;
    test GT is hidden), grouped by ``clip_definitions.json[clip]["sequence_id"]``;
  * participant = sequence_id prefix (``P0001``); participants sorted, sequences sorted;
  * round robin: round r takes the r-th sequence of every participant (participant order),
    until ``--num-clips`` sequences are taken;
  * per sequence the median clip ``clips[(n - 1) // 2]`` of its clip ids sorted ascending.

Usage (see the acquisition doc):
  python download_hot3d.py --out $WT3D_ROOT/raw/hot3d
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

REPO = 'bop-benchmark/hot3d'
REVISION = '30fe9674782f32e1e5edba98476b6ff4300132c5'   # pinned repo sha (last modified 2025-09-29)
LICENSE = ('HOT3D Dataset License Agreement (Meta, 2024-05-29; hot3d_dataset_license_agreement.pdf): '
           'sequences + object annotations CC BY-SA; hand annotations CC BY-NC-SA; '
           '3D object models CC BY-SA with a no-sale clause')
META_FILES = ['README.md', '.gitattributes', 'clip_splits.json', 'clip_definitions.json',
              'hot3d_dataset_license_agreement.pdf', 'hot3d_base.zip', 'hot3d_models.zip']
MODEL_DIRS = ['object_models/', 'object_models_eval/']
DEFAULT_NUM_CLIPS = 20
MIN_FREE_BYTES = 700e9
BUDGET_BYTES = 60e9


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path, chunk=1 << 22):
    """Git blob id (what HF reports for non-LFS files)."""
    h = hashlib.sha1()
    h.update(b'blob %d\0' % os.path.getsize(path))
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def check_access(api):
    info = api.dataset_info(REPO, revision=REVISION, files_metadata=True)
    if info.gated or info.private or info.disabled:
        raise SystemExit(f'{REPO} is gated/private/disabled (gated={info.gated}, private={info.private}); '
                         'do not request access on the user\'s behalf. See RAW_FORMAT_NOTES.md for steps.')
    files = {s.rfilename: {'size': s.size, 'lfs_sha256': s.lfs.sha256 if s.lfs else None,
                           'blob_id': s.blob_id} for s in info.siblings}
    return info, files


def select_clips(clip_splits, clip_definitions, num_clips, all_clips=False):
    pool = sorted(int(c) for c in clip_splits['train']['Aria'])
    by_sequence = collections.defaultdict(list)
    for clip in pool:
        entry = clip_definitions[str(clip)]
        if entry['device'] != 'Aria':
            raise ValueError(f'clip {clip} is {entry["device"]}, expected Aria')
        by_sequence[entry['sequence_id']].append(clip)
    by_participant = collections.defaultdict(list)
    for sequence in sorted(by_sequence):
        by_participant[sequence.split('_')[0]].append(sequence)
    participants = sorted(by_participant)
    chosen = []
    for rnd in range(max(len(v) for v in by_participant.values())):
        for participant in participants:
            sequences = by_participant[participant]
            if rnd < len(sequences) and len(chosen) < num_clips:
                chosen.append((participant, sequences[rnd], rnd))
        if len(chosen) >= num_clips:
            break
    if all_clips:   # benchmark v2: the whole official pool, every clip of every sequence
        chosen = [(s.split('_')[0], s, None, c) for s in sorted(by_sequence) for c in sorted(by_sequence[s])]
    else:
        chosen = [(p, s, r, sorted(by_sequence[s])[(len(by_sequence[s])-1)//2]) for p, s, r in chosen]
    selected = []
    for participant, sequence, rnd, clip in chosen:
        clips = sorted(by_sequence[sequence])
        stamps = clip_definitions[str(clip)]['per_frame_timestamps_ns']
        selected.append({
            'clip_id': clip, 'tar': f'train_aria/clip-{clip:06d}.tar', 'sequence_id': sequence,
            'participant': participant, 'device': 'Aria', 'round': rnd,
            'sequence_num_clips': len(clips), 'sequence_clip_ids': clips,
            'num_frames': len(stamps),
            'rgb_first_timestamp_ns': stamps[0]['214-1'], 'rgb_last_timestamp_ns': stamps[-1]['214-1']})
    summary = {'pool_clips': len(pool), 'pool_sequences': len(by_sequence),
               'pool_participants': participants,
               'pool_clips_per_participant': {p: sum(len(by_sequence[s]) for s in by_participant[p])
                                              for p in participants},
               'pool_sequences_per_participant': {p: len(by_participant[p]) for p in participants}}
    return selected, summary


def receipt_path(out, rel):
    return os.path.join(out, '_receipts', rel + '.json')


def fetch(rel, out, remote):
    """Download one repo file into ``out`` (repo layout), verify it, write its receipt."""
    path = os.path.join(out, rel)
    receipt = receipt_path(out, rel)
    if os.path.exists(receipt) and os.path.exists(path):
        with open(receipt) as f:
            old = json.load(f)
        if old.get('bytes') == os.path.getsize(path):
            return old, 'cached'
    local = hf_hub_download(REPO, rel, repo_type='dataset', revision=REVISION, local_dir=out)
    if os.path.realpath(local) != os.path.realpath(path):
        raise RuntimeError(f'{rel} landed at {local}')
    size = os.path.getsize(path)
    digest = sha256_file(path)
    if remote['size'] is not None and size != remote['size']:
        raise RuntimeError(f'{rel}: {size} bytes, repo says {remote["size"]}')
    if remote['lfs_sha256']:
        verified = digest == remote['lfs_sha256']
        check = 'lfs_sha256'
    else:
        verified = git_blob_sha1(path) == remote['blob_id']
        check = 'git_blob_sha1'
    if not verified:
        raise RuntimeError(f'{rel}: {check} mismatch')
    rec = {'url': hf_hub_url(REPO, rel, repo_type='dataset', revision=REVISION), 'bytes': size,
           'sha256': digest, 'license': LICENSE, 'retrieved_utc': utc_now(), 'repo': REPO,
           'revision': REVISION, 'verified_against': check}
    os.makedirs(os.path.dirname(receipt), exist_ok=True)
    with open(receipt, 'w') as f:
        json.dump(rec, f, indent=1)
    return rec, 'downloaded'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='WT3D_ROOT/raw/hot3d')
    ap.add_argument('--num-clips', type=int, default=DEFAULT_NUM_CLIPS)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--select-only', action='store_true')
    ap.add_argument('--all', action='store_true', help='every clip of the pool (benchmark v2 full split)')
    ap.add_argument('--budget-gb', type=float, default=BUDGET_BYTES/1e9)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)

    free = shutil.disk_usage(out).free
    print(f'free on {out}: {free/1e9:.0f} GB', flush=True)
    if free < MIN_FREE_BYTES:
        raise SystemExit(f'less than 700 GB free on {out}: stop and report (acquisition rule 2)')

    api = HfApi()
    info, remote = check_access(api)
    print(f'{REPO}@{REVISION}: gated={info.gated} private={info.private} files={len(remote)}', flush=True)

    for rel in ['clip_splits.json', 'clip_definitions.json']:
        fetch(rel, out, remote[rel])
    with open(os.path.join(out, 'clip_splits.json')) as f:
        clip_splits = json.load(f)
    with open(os.path.join(out, 'clip_definitions.json')) as f:
        clip_definitions = json.load(f)
    selected, summary = select_clips(clip_splits, clip_definitions, args.num_clips, args.all)
    for item in selected:
        item['bytes'] = remote[item['tar']]['size']
        item['lfs_sha256'] = remote[item['tar']]['lfs_sha256']

    files = list(META_FILES)
    files += sorted(r for r in remote if any(r.startswith(d) for d in MODEL_DIRS))
    files += [item['tar'] for item in selected]
    total = sum(remote[r]['size'] for r in files)
    if total > args.budget_gb*1e9:
        raise SystemExit(f'selection is {total/1e9:.1f} GB > budget {args.budget_gb:.0f} GB')

    selection = {
        'dataset': 'hot3d', 'repo': REPO, 'revision': REVISION, 'created_utc': utc_now(),
        'split': 'train (HOT3D-Clips train; only split with public object GT -> zero-shot use)',
        'rule': ('all clips of clip_splits.json["train"]["Aria"], sorted by sequence_id then clip id' if args.all else
                 'pool = clip_splits.json["train"]["Aria"] grouped by clip_definitions sequence_id; '
                 'participants (sequence_id prefix) sorted, their sequences sorted; round r takes the '
                 'r-th sequence of each participant in order until num_clips sequences; per sequence '
                 'the median clip clips[(n-1)//2] of its sorted clip ids'),
        'num_clips': len(selected),
        'inputs': {r: sha256_file(os.path.join(out, r)) for r in ['clip_splits.json', 'clip_definitions.json']},
        'pool': summary, 'total_download_bytes': total, 'clips': selected}
    os.makedirs(os.path.join(out, '_receipts'), exist_ok=True)
    with open(os.path.join(out, '_receipts', 'selection.json'), 'w') as f:
        json.dump(selection, f, indent=1)
    print(f'selected {len(selected)} clips from {len({s["participant"] for s in selected})} participants; '
          f'{len(files)} files, {total/1e9:.2f} GB', flush=True)
    if args.select_only:
        return

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, rel, out, remote[rel]): rel for rel in files}
        for n, fut in enumerate(as_completed(futures), 1):
            rel = futures[fut]
            try:
                rec, status = fut.result()
                print(f'[{n}/{len(files)}] {status} {rel} {rec["bytes"]} {rec["sha256"][:12]}', flush=True)
            except Exception as exc:  # noqa: BLE001 -- report every failure, then exit nonzero
                failures.append(rel)
                print(f'[{n}/{len(files)}] FAILED {rel}: {type(exc).__name__}: {exc}', flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} failures: {failures}')
    print('done', utc_now(), flush=True)


if __name__ == '__main__':
    sys.exit(main())
