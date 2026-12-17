#!/usr/bin/env python
"""Download a deterministic DynOPETs evaluation subset from the official release.

Official source (project page https://stay332.github.io/DynOPETs/download/, linked from the
official repo https://github.com/Launch-on-Titania/DynOPETs README):
  COPE119 v1.0 (41.42 GB): Google Drive folder 1v2gDBpawSnMnq5O3b12ePfEp1MyJ4TwK
  UOPE56  v1.0 (18.24 GB): Google Drive folder 1wYSwy-MKwDPFuEDXHD0GnnfS7Bg6Ft85
Both are public "anyone with the link" folders: no sign-in, form or click-through.

Selection (deterministic, see ``select``):
  * COPE119: the official test list ``COPE119/COPE119_testset_list.txt`` of the official repo
    at commit 3887e06 (35 sequences).
  * UOPE56: all 56 sequences (the subset has no train split; it is evaluation-only).
  * Ground truth ``<seq>.h5`` (90-190 KB each): all 175 sequences.

Sequences are shipped in range archives (e.g. ``bottle_00-09.tar.gz``). Each archive that holds a
selected sequence is downloaded, hashed, its selected sequence directories are extracted into the
official layout ``<subset>/<category>/<seq>/`` (regular files and directories only, member paths
validated), and the archive is deleted. Its sha256 stays in ``_receipts``.

Google Drive quota: when Drive answers a download with its "Quota exceeded" page the file is
re-queued and retried later (``--quota-wait-min``) until ``--max-hours``. Downloads are plain GET
requests; HTTP Range requests are deliberately not used, so the quota is respected rather than
worked around.

Usage (run on a CPU node, see docs/TRACK3D_DATA_ACQUISITION.md section 2):
  python download_dynopets.py manifest   --root WT3D_ROOT/raw/dynopets
  python download_dynopets.py select     --root WT3D_ROOT/raw/dynopets --test-list <repo>/COPE119/COPE119_testset_list.txt
  python download_dynopets.py fetch-gt   --root WT3D_ROOT/raw/dynopets
  python download_dynopets.py fetch-data --root WT3D_ROOT/raw/dynopets --workers 2
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import posixpath
from os import walk as os_walk
import re
import shutil
import sys
import tarfile
import threading
import time
from pathlib import Path

import requests

FOLDERS = {
    'COPE119': '1v2gDBpawSnMnq5O3b12ePfEp1MyJ4TwK',
    'UOPE56': '1wYSwy-MKwDPFuEDXHD0GnnfS7Bg6Ft85',
}
LISTING_URL = 'https://drive.google.com/embeddedfolderview?id={}'
DOWNLOAD_URL = 'https://drive.usercontent.google.com/download?id={}&export=download&confirm=t'
LICENSE = ('CC BY-NC-SA 4.0 per the official README "License" section; the repo LICENSE file '
           'holds the CC BY 4.0 legal code (conflicting statements, treat as CC BY-NC-SA 4.0); '
           'the download page states no license')
SEQ_RE = re.compile(r'^(bottle|bowl|camera|can|laptop|mug|others)_(\d{2})$')
RANGE_RE = re.compile(r'^(bottle|bowl|camera|can|laptop|mug|others)_(\d{2})-(\d{2})\.tar\.gz$')
CHUNK = 8 << 20


def now_utc():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def log(*args):
    print(f'[{now_utc()}]', *args, flush=True)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def list_folder(session, folder_id):
    """Entries (id, title, is_folder) of a public Drive folder via its embedded view."""
    for attempt in range(5):
        r = session.get(LISTING_URL.format(folder_id), timeout=60)
        if r.ok:
            break
        time.sleep(5*(attempt+1))
    r.raise_for_status()
    text = r.text
    entries = []
    for m in re.finditer(r'<div class="flip-entry" id="entry-([^"]+)".*?<div class="flip-entry-title">'
                         r'(.*?)</div>', text, flags=re.S):
        fid, title = m.group(1), html.unescape(m.group(2)).strip()
        entries.append((fid, title, f'/drive/folders/{fid}' in text))
    if not entries:
        raise RuntimeError(f'no entries parsed for folder {folder_id}')
    return entries


class QuotaExceeded(RuntimeError):
    """Drive's "Quota exceeded" page: too many recent downloads of the file (up to 24 h)."""


def fetch(session, fid, dest: Path, attempts=5):
    """Plain GET of a public Drive file into ``dest``; returns metadata with bytes and sha256."""
    part = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(attempts):
        h = hashlib.sha256()
        try:
            with session.get(DOWNLOAD_URL.format(fid), stream=True, timeout=120) as r:
                ctype = r.headers.get('content-type', '')
                if 'text/html' in ctype:
                    page = r.text
                    if 'Quota exceeded' in page:
                        raise QuotaExceeded(fid)
                    raise RuntimeError(f'Drive returned HTML for {fid}: {page[:300]!r}')
                r.raise_for_status()
                expected = int(r.headers['content-length'])
                cd = r.headers.get('content-disposition', '')
                served = re.findall(r'filename="([^"]+)"', cd)
                with open(part, 'wb') as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        h.update(chunk)
            size = part.stat().st_size
            if size != expected:
                raise requests.RequestException(f'short read {size} != {expected}')
            part.replace(dest)
            return {'bytes': size, 'sha256': h.hexdigest(), 'served_name': served[0] if served else None,
                    'last_modified': r.headers.get('last-modified')}
        except requests.RequestException as e:
            log(f'retry {attempt} {dest.name}: {e}')
            part.unlink(missing_ok=True)
            time.sleep(15*(attempt+1))
    raise RuntimeError(f'{dest.name}: download failed after {attempts} attempts')


def cmd_manifest(args):
    root = Path(args.root)
    session = requests.Session()
    files = []
    for subset, folder in FOLDERS.items():
        for fid, title, is_folder in list_folder(session, folder):
            if is_folder:
                for sub_id, sub_title, sub_is_folder in list_folder(session, fid):
                    if sub_is_folder:
                        raise RuntimeError(f'unexpected nested folder {sub_title}')
                    files.append({'subset': subset, 'folder': title, 'folder_id': fid,
                                  'name': sub_title, 'id': sub_id, 'url': DOWNLOAD_URL.format(sub_id)})
            else:
                files.append({'subset': subset, 'folder': subset, 'folder_id': folder,
                              'name': title, 'id': fid, 'url': DOWNLOAD_URL.format(fid)})
    files.sort(key=lambda f: (f['subset'], f['folder'], f['name']))
    write_json(root/'_receipts'/'remote_manifest.json', {
        'retrieved_utc': now_utc(), 'source_page': 'https://stay332.github.io/DynOPETs/download/',
        'stated_sizes': {'COPE119': '41.42GB (v1.0, 2025-06-23)', 'UOPE56': '18.24GB (v1.0, 2025-06-23)'},
        'folders': FOLDERS, 'license': LICENSE,
        'note': 'sizes and sha256 of downloaded files are in the per-file receipts',
        'files': files})
    log('manifest:', len(files), 'files')


def archive_sequences(name):
    m = RANGE_RE.match(name)
    if not m:
        raise ValueError(f'unexpected archive name {name}')
    cat, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
    return [f'{cat}_{i:02d}' for i in range(lo, hi+1)]


def cmd_select(args):
    root = Path(args.root)
    manifest = json.loads((root/'_receipts'/'remote_manifest.json').read_text())
    test_list = Path(args.test_list)
    test = sorted(posixpath.basename(l.strip()) for l in test_list.read_text().splitlines() if l.strip())
    gt = {f['name'][:-3]: f for f in manifest['files'] if f['name'].endswith('.h5')}
    archives = [f for f in manifest['files'] if f['name'].endswith('.tar.gz')]
    uope = sorted(s for s in gt if s.startswith('others_'))
    selected = {'COPE119': test, 'UOPE56': uope}
    for seqs in selected.values():
        missing = [s for s in seqs if s not in gt]
        if missing:
            raise RuntimeError(f'no ground-truth file for {missing}')
    needed = []
    for a in archives:
        seqs = archive_sequences(a['name'])
        chosen = sorted(set(seqs) & set(selected[a['subset']]))
        if chosen:
            needed.append({'name': a['name'], 'id': a['id'], 'subset': a['subset'],
                           'sequences_in_archive': seqs, 'extract': chosen})
    covered = sorted(s for a in needed for s in a['extract'])
    expected = sorted(s for v in selected.values() for s in v)
    if covered != expected:
        raise RuntimeError(f'archives do not cover the selection: {set(expected) ^ set(covered)}')
    sel = {
        'dataset': 'dynopets', 'created_utc': now_utc(),
        'rule': ('COPE119: every sequence of the official test list COPE119/COPE119_testset_list.txt '
                 '(official repo github.com/Launch-on-Titania/DynOPETs, commit '
                 '3887e06ec3f1dcd7eb8845aecde3492fb678813c), sorted by name; UOPE56: all 56 sequences, '
                 'sorted by name (no official split; evaluation-only subset). Ground truth h5: all 175.'),
        'test_list_path': str(test_list),
        'test_list_sha256': hashlib.sha256(test_list.read_bytes()).hexdigest(),
        'zero_shot_note': ('WildTrack3D is not trained on DynOPETs. The official COPE119 lists overlap: '
                           '27 of the 35 test sequences are also in the official train list.'),
        'sequences': selected,
        'num_sequences': {k: len(v) for k, v in selected.items()},
        'archives': needed,
        'ground_truth_files': len(gt),
    }
    write_json(root/'_receipts'/'selection.json', sel)
    log('selection:', sel['num_sequences'], 'archives', len(needed))


def cmd_fetch_gt(args):
    root = Path(args.root)
    manifest = json.loads((root/'_receipts'/'remote_manifest.json').read_text())
    session = requests.Session()
    blocked = []
    for f in [f for f in manifest['files'] if f['name'].endswith('.h5')]:
        dest = root/f['subset']/'groundtruth'/f['name']
        receipt = root/'_receipts'/f"{f['subset']}__groundtruth__{f['name']}.json"
        if receipt.exists() and dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            meta = fetch(session, f['id'], dest)
        except QuotaExceeded:
            blocked.append(f['name'])
            continue
        if meta['served_name'] != f['name']:
            raise RuntimeError(f"served name {meta['served_name']} != {f['name']}")
        write_json(receipt, {'url': f['url'], 'bytes': meta['bytes'], 'sha256': meta['sha256'],
                             'license': LICENSE, 'retrieved_utc': now_utc(), 'drive_id': f['id'],
                             'last_modified': meta['last_modified'],
                             'stored_as': str(dest.relative_to(root))})
    log('ground truth done; quota-blocked:', blocked)
    if blocked:
        sys.exit(2)


def _member_parts(member: tarfile.TarInfo):
    """Validated path components of a tar member, or None for absolute/parent-escaping paths."""
    name = member.name
    if name.startswith('/') or '\\' in name:
        return None
    norm = posixpath.normpath(name)
    parts = [p for p in norm.split('/') if p not in ('', '.')]
    if not parts or any(p == '..' for p in parts):
        return None
    return parts


def extract_selected(archive: Path, subset: str, wanted, root: Path):
    """Extract regular files of the wanted sequences into <subset>/<category>/<seq>/."""
    stats = {s: {'files': 0, 'bytes': 0, 'per_dir': {}} for s in wanted}
    skipped = {'other_sequences_files': 0, 'non_regular': [], 'unsafe': [], 'outside_sequence': []}
    layout = set()
    staging = root/'_staging'/archive.name
    shutil.rmtree(staging, ignore_errors=True)
    with tarfile.open(archive, 'r:gz') as tar:
        for m in tar:
            parts = _member_parts(m)
            if parts is None:
                skipped['unsafe'].append(m.name)
                continue
            idx = next((i for i, p in enumerate(parts) if SEQ_RE.match(p)), None)
            if idx is None:
                if not m.isdir():
                    skipped['outside_sequence'].append('/'.join(parts))
                continue
            layout.add('/'.join(parts[:idx]) + '/<seq>/')
            seq, rel = parts[idx], parts[idx+1:]
            if m.isdir():
                continue
            if seq not in stats:
                skipped['other_sequences_files'] += 1
                continue
            if not m.isreg() or not rel:
                skipped['non_regular'].append('/'.join(parts))
                continue
            out = staging.joinpath(seq, *rel)
            out.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(out, 'wb') as f:
                shutil.copyfileobj(src, f, CHUNK)
            st = stats[seq]
            st['files'] += 1
            st['bytes'] += m.size
            top = rel[0] if len(rel) > 1 else '.'
            st['per_dir'][top] = st['per_dir'].get(top, 0) + 1
    for seq in wanted:
        if stats[seq]['files'] == 0:
            raise RuntimeError(f'{archive.name}: sequence {seq} not found')
    for seq in wanted:
        final = root/subset/SEQ_RE.match(seq).group(1)/seq
        if final.exists():
            shutil.rmtree(final)
        final.parent.mkdir(parents=True, exist_ok=True)
        (staging/seq).replace(final)
    shutil.rmtree(staging, ignore_errors=True)
    return stats, skipped, sorted(layout)


def disk_used(root: Path):
    """Bytes under the dataset root (extracted data, ground truth, in-flight archives)."""
    total = 0
    for dirpath, _, names in os_walk(root):
        for n in names:
            try:
                total += (Path(dirpath)/n).lstat().st_size
            except FileNotFoundError:
                pass
    return total


def cmd_fetch_data(args):
    root = Path(args.root)
    sel = json.loads((root/'_receipts'/'selection.json').read_text())
    urls = {f['id']: f['url'] for f in json.loads((root/'_receipts'/'remote_manifest.json').read_text())['files']}
    tmp_dir = root/'_archives'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pending = [a for a in sel['archives'] if not args.only or a['name'] in args.only]
    pending = [a for a in pending if not (root/'_receipts'/f"{a['subset']}__{a['name']}.json").exists()]
    not_before = {a['name']: 0. for a in pending}
    deadline = time.time() + args.max_hours*3600
    lock = threading.Lock()
    failures = {}

    def take():
        while True:
            with lock:
                if not pending:
                    return None
                ready = [a for a in pending if not_before[a['name']] <= time.time()]
                if ready:
                    pending.remove(ready[0])
                    return ready[0]
                wait = min(not_before[a['name']] for a in pending) - time.time()
            if time.time() > deadline:
                return None
            time.sleep(max(1., min(wait, 60.)))

    def process(a):
        session = requests.Session()
        receipt = root/'_receipts'/f"{a['subset']}__{a['name']}.json"
        free = shutil.disk_usage(root).free
        if free < args.min_free_gb*1e9:
            raise RuntimeError(f'free space {free/1e9:.0f} GB below {args.min_free_gb} GB; stopping')
        used = disk_used(root)
        if used + args.workers*args.archive_reserve_gb*1e9 > args.budget_gb*1e9:
            raise RuntimeError(f'budget: {used/1e9:.1f} GB used + reserve would exceed {args.budget_gb} GB')
        dest = tmp_dir/a['name']
        t0 = time.time()
        if dest.exists():  # archive placed by hand (e.g. downloaded by the user in a browser)
            h = hashlib.sha256()
            with open(dest, 'rb') as f:
                for chunk in iter(lambda: f.read(CHUNK), b''):
                    h.update(chunk)
            meta = {'bytes': dest.stat().st_size, 'sha256': h.hexdigest(), 'served_name': a['name'],
                    'last_modified': None, 'obtained': 'local file in _archives/ (not downloaded by this script)'}
            log('using local archive', a['name'])
        else:
            log('download', a['name'])
            meta = fetch(session, a['id'], dest)
        if meta['served_name'] != a['name']:
            raise RuntimeError(f"served name {meta['served_name']} != {a['name']}")
        log('downloaded', a['name'], f"{meta['bytes']/1e9:.2f} GB",
            f"{meta['bytes']/1e6/max(time.time()-t0, 1e-6):.1f} MB/s", 'sha256', meta['sha256'])
        stats, skipped, layout = extract_selected(dest, a['subset'], a['extract'], root)
        log('extracted', a['name'], {k: v['files'] for k, v in stats.items()})
        write_json(receipt, {
            'url': urls[a['id']], 'bytes': meta['bytes'], 'sha256': meta['sha256'], 'license': LICENSE,
            'retrieved_utc': now_utc(), 'drive_id': a['id'], 'last_modified': meta['last_modified'],
            'obtained': meta.get('obtained', 'plain GET by download_dynopets.py'),
            'archive_layout': layout, 'sequences_in_archive': a['sequences_in_archive'],
            'extracted': stats, 'skipped_members': skipped,
            'archive_deleted_after_extraction': not args.keep_archives})
        if not args.keep_archives:
            dest.unlink()

    def worker():
        while True:
            a = take()
            if a is None:
                return
            try:
                process(a)
            except QuotaExceeded:
                if time.time() + args.quota_wait_min*60 > deadline:
                    failures[a['name']] = 'quota_exceeded (deadline reached)'
                    log('QUOTA EXCEEDED, giving up (deadline)', a['name'])
                    continue
                log(f"QUOTA EXCEEDED {a['name']}; retry in {args.quota_wait_min} min")
                with lock:
                    not_before[a['name']] = time.time() + args.quota_wait_min*60
                    pending.append(a)
            except Exception as e:  # noqa: BLE001
                failures[a['name']] = repr(e)
                log('FAILED', a['name'], repr(e))

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for a in pending:
        failures.setdefault(a['name'], 'not attempted before deadline')
    if failures:
        log('unfinished:', failures)
        sys.exit(1)
    log('data done')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('manifest', 'select', 'fetch-gt', 'fetch-data'):
        s = sub.add_parser(name)
        s.add_argument('--root', required=True)
        if name == 'select':
            s.add_argument('--test-list', required=True)
        if name == 'fetch-data':
            s.add_argument('--workers', type=int, default=2)
            s.add_argument('--only', nargs='*', default=None, help='archive names to fetch')
            s.add_argument('--keep-archives', action='store_true')
            s.add_argument('--min-free-gb', type=float, default=700.)
            s.add_argument('--quota-wait-min', type=float, default=45.)
            s.add_argument('--max-hours', type=float, default=36.)
            s.add_argument('--budget-gb', type=float, default=40.)
            s.add_argument('--archive-reserve-gb', type=float, default=4.)
    args = p.parse_args()
    {'manifest': cmd_manifest, 'select': cmd_select, 'fetch-gt': cmd_fetch_gt,
     'fetch-data': cmd_fetch_data}[args.cmd](args)


if __name__ == '__main__':
    main()
