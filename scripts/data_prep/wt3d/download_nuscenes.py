#!/usr/bin/env python3
"""Phase-1 acquisition of nuScenes v1.0-mini for the WT3D prompted-3D-tracking suite.

Official public link (the one used by the nuscenes-devkit tutorial notebook):
    https://www.nuscenes.org/data/v1.0-mini.tgz

Steps (stdlib only; Python in isolated mode):
    1. disk guard: stop when the file system of ``raw/nuscenes`` has < 700 GB free;
    2. HEAD + resumable curl download into ``raw/nuscenes/_downloads/`` (own directory);
    3. size check against Content-Length, sha256;
    4. safe extraction with ``tarfile`` filter='data' (no absolute paths, no '..', no links
       leaving the tree, no device files) into ``raw/nuscenes/`` (official layout, untouched);
    5. per-file manifest (path, bytes, sha256) of everything extracted, checked against the
       archive member list;
    6. receipts ``_receipts/v1.0-mini.tgz.json`` (url, bytes, sha256, license, retrieved_utc, ...);
    7. HEAD-only probe of v1.0-trainval links (never downloads trainval: the official page
       requires login + terms acceptance, which we do not do on the user's behalf).

``--delete-archive`` (separate invocation, after the devkit check passed) deletes the .tgz and
records that in the receipt; the sha256 stays in the receipt.

    python -I scripts/data_prep/wt3d/download_nuscenes.py [--root WT3D_ROOT]
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WT3D_ROOT = Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d')
MINI_URL = 'https://www.nuscenes.org/data/v1.0-mini.tgz'
LICENSE = ('nuScenes Terms of Use (https://www.nuscenes.org/terms-of-use): dataset licensed under '
           'CC BY-NC-SA 4.0 (non-commercial; commercial use needs a separate Motional license). '
           'nuscenes-devkit code: Apache-2.0.')
MIN_FREE_BYTES = 700 * 1024**3
# HEAD-only probes. The first two follow the public-link pattern of the devkit tutorial; the
# official download page is where the user must log in and accept the terms.
TRAINVAL_PROBES = [
    'https://www.nuscenes.org/data/v1.0-trainval_meta.tgz',
    'https://www.nuscenes.org/data/v1.0-trainval01_blobs.tgz',
    'https://www.nuscenes.org/nuscenes#download',
    'https://www.nuscenes.org/terms-of-use',
]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def log(*args) -> None:
    print(f'[{utc_now()}]', *args, flush=True)


def head(url: str) -> dict:
    """HTTP HEAD (follows redirects); returns status line + lower-cased final headers."""
    proc = subprocess.run(['curl', '-sS', '-I', '-L', '--max-time', '60', url],
                          capture_output=True, text=True)
    blocks = [b for b in proc.stdout.replace('\r', '').split('\n\n') if b.strip()]
    last = blocks[-1].splitlines() if blocks else []
    headers = {}
    for line in last[1:]:
        if ':' in line:
            k, v = line.split(':', 1)
            headers[k.strip().lower()] = v.strip()
    return {'url': url, 'curl_returncode': proc.returncode, 'status_line': last[0] if last else None,
            'n_redirect_hops': max(len(blocks) - 1, 0), 'headers': headers,
            'stderr': proc.stderr.strip()[-500:], 'probed_utc': utc_now()}


def interpret(probe: dict) -> str:
    h = probe['headers']
    status = (probe['status_line'] or '').split()[1:2]
    if status != ['200']:
        return f'not reachable (HTTP {status})'
    if h.get('content-type', '').startswith('text/html'):
        if probe['url'].endswith('.tgz'):
            return ('no archive at this path: HTTP 200 text/html of %s bytes is the website single-page-app '
                    'shell served for every unknown path (same etag as the pages); archive links are only '
                    'shown on the download page after login' % h.get('content-length'))
        return ('web page = single-page-app shell (%s bytes, content rendered client-side)'
                % h.get('content-length'))
    return 'archive reachable without login (%s bytes, %s)' % (h.get('content-length'), h.get('content-type'))


def probe_trainval(receipts: Path) -> None:
    probes = [head(u) for u in TRAINVAL_PROBES]
    for p in probes:
        p['interpretation'] = interpret(p)
        log('probe', p['url'], p['status_line'], p['interpretation'])
    write_json(receipts / 'trainval_probe.json', {
        'purpose': 'HEAD-only reachability probe; nothing from v1.0-trainval is downloaded '
                   '(official download requires login + accepting the nuScenes terms of use).',
        'official_instructions': 'nuscenes-devkit README.md:96-101 (commit b40adc46): "To download nuScenes you '
                                 'need to go to the Download page, create an account and agree to the nuScenes '
                                 'Terms of Use. After logging in you will see multiple archives."',
        'probes': probes})


def sha256_file(path: Path, chunk: int = 16 * 1024**2) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def disk_guard(path) -> int:
    free = shutil.disk_usage(path).free
    log(f'{path} free: {free / 1024**3:.1f} GiB')
    if free < MIN_FREE_BYTES:
        sys.exit(f'STOP: {path} has < 700 GB free ({free} bytes)')
    return free


def download(raw: Path) -> dict:
    dl_dir = raw / '_downloads'
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive = dl_dir / 'v1.0-mini.tgz'
    h = head(MINI_URL)
    log('HEAD', h['status_line'], h['headers'].get('content-length'))
    if not (h['status_line'] or '').split()[1:2] == ['200']:
        sys.exit(f'HEAD failed: {h}')
    expected = int(h['headers']['content-length'])
    retrieved = utc_now()
    if not (archive.exists() and archive.stat().st_size == expected):
        cmd = ['curl', '-fL', '--retry', '8', '--retry-delay', '10', '--retry-all-errors',
               '-C', '-', '-sS', '-o', str(archive), MINI_URL]
        log('download:', ' '.join(cmd))
        subprocess.run(cmd, check=True)
    size = archive.stat().st_size
    if size != expected:
        sys.exit(f'size mismatch: {size} != {expected}')
    log('sha256 ...')
    digest = sha256_file(archive)
    log('sha256', digest)
    return {'archive': archive, 'head': h, 'bytes': size, 'sha256': digest, 'retrieved_utc': retrieved}


def safe_extract(archive: Path, raw: Path, receipts: Path) -> dict:
    """Extract with the 'data' filter; record the member list; verify sizes and sha256."""
    members = []
    with tarfile.open(archive, 'r:gz') as tar:
        for m in tar:  # streaming; rejects are raised by the filter below
            members.append(m)
            tar.extract(m, path=raw, filter='data')
    files = [m for m in members if m.isfile()]
    other = [m.name for m in members if not (m.isfile() or m.isdir())]
    if other:
        sys.exit(f'archive contains non-regular members (refusing): {other[:10]}')
    log(f'extracted {len(files)} files, {sum(m.size for m in files) / 1e9:.3f} GB')
    manifest = receipts / 'v1.0-mini.files.tsv.gz'
    total = 0
    with gzip.open(manifest, 'wt') as out:
        out.write('path\tbytes\tsha256\n')
        for m in sorted(files, key=lambda m: m.name):
            p = raw / m.name
            st = p.stat()
            if st.st_size != m.size:
                sys.exit(f'extracted size mismatch: {m.name} {st.st_size} != {m.size}')
            out.write(f'{m.name}\t{m.size}\t{sha256_file(p)}\n')
            total += m.size
    top = sorted({m.name.split('/')[0] for m in members})
    return {'n_files': len(files), 'n_dirs': sum(m.isdir() for m in members),
            'extracted_bytes': total, 'top_level': top, 'manifest': manifest.name}


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + '\n')
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', '--bench', type=Path, default=WT3D_ROOT)
    ap.add_argument('--delete-archive', action='store_true',
                    help='only delete the verified .tgz and update the receipt')
    ap.add_argument('--probe-only', action='store_true', help='only rerun the HEAD probe of trainval links')
    args = ap.parse_args()
    raw = args.root / 'raw' / 'nuscenes'
    receipts = raw / '_receipts'
    receipts.mkdir(parents=True, exist_ok=True)
    receipt_path = receipts / 'v1.0-mini.tgz.json'
    if args.probe_only:
        probe_trainval(receipts)
        return

    if args.delete_archive:
        rec = json.loads(receipt_path.read_text())
        archive = raw / '_downloads' / 'v1.0-mini.tgz'
        if archive.exists():
            if archive.stat().st_size != rec['bytes'] or sha256_file(archive) != rec['sha256']:
                sys.exit('archive does not match its receipt; not deleting')
            archive.unlink()
            try:
                archive.parent.rmdir()
            except OSError:
                pass
        rec['archive_deleted_utc'] = utc_now()
        rec['archive_kept'] = False
        write_json(receipt_path, rec)
        log('archive deleted; receipt updated')
        return

    free = disk_guard(raw)
    got = download(raw)
    ext = safe_extract(got['archive'], raw, receipts)
    rec = {
        'url': MINI_URL,
        'bytes': got['bytes'],
        'sha256': got['sha256'],
        'license': LICENSE,
        'retrieved_utc': got['retrieved_utc'],
        'http': {k: got['head']['headers'].get(k) for k in
                 ('content-type', 'content-length', 'etag', 'last-modified', 'x-amz-version-id', 'server')},
        'source_note': 'Public direct link used by the official nuscenes-devkit tutorial '
                       '(python-sdk/tutorials/nuscenes_tutorial.ipynb: wget https://www.nuscenes.org/data/v1.0-mini.tgz).',
        'extracted_to': str(raw),
        'extraction': ext,
        'archive_kept': True,
        'fsx_data_free_bytes_before': free,
        'tool': 'scripts/data_prep/wt3d/download_nuscenes.py',
    }
    write_json(receipt_path, rec)
    log('receipt written', receipt_path)

    probe_trainval(receipts)
    log('done')


if __name__ == '__main__':
    main()
