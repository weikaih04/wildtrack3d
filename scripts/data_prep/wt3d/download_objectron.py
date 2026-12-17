"""Download the deterministic Objectron evaluation subset (``<name> = objectron``).

Phase 1 of docs/TRACK3D_DATA_ACQUISITION.md.  Official sources only:

* data: the public Objectron GCS bucket ``https://storage.googleapis.com/objectron``
  (anonymous HTTPS, no account), layout documented in ``index/README`` of the repo;
* schema / reference code: github.com/google-research-datasets/Objectron pinned to
  commit ``46daaa0aca5b2e704bbc8deb99b0863bc9bf19a7``.

License: Computational Use of Data Agreement v1.0 (C-UDA-1.0), ``LICENSE`` of the repo.

Raw layout under ``--out`` mirrors the bucket (unmodified files)::

    v1/index/<class>_annotations_test
    videos/<class>/batch-<i>/<j>/video.MOV
    annotations/<class>/batch-<i>/<j>.pbdata
    videos/<class>/batch-<i>/<j>/geometry.pbdata       (only --geometry-per-class)
    _official_code/Objectron/<repo path>               (schema, license, reference code)
    _receipts/<relpath>.json   url, bytes, sha256, md5 (checked against GCS x-goog-hash),
                               license, retrieved_utc
    _receipts/selection.json   selection rule + chosen ids + planned bytes

Selection rule (written to selection.json): for each of the 9 classes, read the official
test index ``v1/index/<class>_annotations_test``, drop empty lines, ``ids = sorted(lines)``
(Python string order), ``N = len(ids)``, take ``ids[(i * N) // K]`` for ``i = 0..K-1``
(evenly spaced, starting at the first id; K = 15).  Geometry (AR metadata) is optional
and taken for the first ``--geometry-per-class`` selected ids of each class (same order).

Sub-commands (idempotent; run in order):
  plan      fetch index files + repo files, select, HEAD every planned URL -> selection.json
  download  fetch every planned file (resumable; size + md5 + sha256 checked) + receipts
  verify    re-hash every planned file and compare with its receipt

Only the Python standard library is used.  Run with ``python -I``.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GCS = 'https://storage.googleapis.com/objectron'
REPO_SHA = '46daaa0aca5b2e704bbc8deb99b0863bc9bf19a7'
REPO_RAW = f'https://raw.githubusercontent.com/google-research-datasets/Objectron/{REPO_SHA}'
REPO_FILES = (
    'LICENSE', 'README.md', 'index/README',
    'objectron/schema/a_r_capture_metadata.proto', 'objectron/schema/annotation_data.proto',
    'objectron/schema/object.proto', 'objectron/schema/features.py',
    'objectron/dataset/box.py', 'objectron/dataset/graphics.py', 'objectron/dataset/iou.py',
    'objectron/dataset/eval.py', 'objectron/dataset/parser.py',
    'notebooks/Parse Annotations.ipynb', 'notebooks/objectron-geometry-tutorial.ipynb',
    'notebooks/objectron-3dprojection-hub-tutorial.ipynb', 'notebooks/Download Data.ipynb',
)
LICENSE = ('Computational Use of Data Agreement v1.0 (C-UDA-1.0); LICENSE of '
           f'github.com/google-research-datasets/Objectron@{REPO_SHA[:7]}')
CLASSES = ('bike', 'book', 'bottle', 'camera', 'cereal_box', 'chair', 'cup', 'laptop', 'shoe')
DEFAULT_OUT = str(Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d')/'raw'/'objectron')
BUDGET_BYTES = 15 * 10**9   # TRACK3D_DATA_ACQUISITION.md section 4
MIN_FREE_BYTES = 700 * 10**9  # rule 2: stop when the file system of --out has less than 700 GB free
K_PER_CLASS = 15
CHUNK = 1 << 20


def utc_now():
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def receipt_path(out, rel):
    return os.path.join(out, '_receipts', rel + '.json')


def _request(url, method='GET'):
    req = urllib.request.Request(url, method=method,
                                 headers={'User-Agent': 'wildtrack3d-track3d-acquisition'})
    return urllib.request.urlopen(req, timeout=120)


def gcs_md5(headers):
    """Hex md5 from a GCS ``x-goog-hash`` header (None for composite objects)."""
    for value in headers.get_all('x-goog-hash') or []:
        for part in value.split(','):
            key, _, b64 = part.strip().partition('=')
            if key == 'md5':
                return base64.b64decode(b64).hex()
    return None


def head(url, retries=5):
    for attempt in range(retries):
        try:
            with _request(url, 'HEAD') as resp:
                return {'url': url, 'bytes': int(resp.headers['Content-Length']),
                        'md5': gcs_md5(resp.headers),
                        'last_modified': resp.headers.get('Last-Modified')}
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return {'url': url, 'bytes': None, 'error': 'HTTP 404'}
            if attempt == retries-1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries-1:
                raise
        time.sleep(2**attempt)


def hash_file(path):
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with open(path, 'rb') as f:
        while True:
            block = f.read(CHUNK)
            if not block:
                break
            sha.update(block)
            md5.update(block)
            size += len(block)
    return sha.hexdigest(), md5.hexdigest(), size


def fetch(url, out, rel, expected_md5=None, retries=5):
    """Download ``url`` to ``out/rel`` (atomic rename), verify, write its receipt."""
    path = os.path.join(out, rel)
    receipt = receipt_path(out, rel)
    if os.path.exists(path) and os.path.exists(receipt):
        with open(receipt) as f:
            rec = json.load(f)
        if rec.get('url') == url and rec.get('bytes') == os.path.getsize(path):
            return rec, 'skipped'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.part'
    last_err = None
    for attempt in range(retries):
        try:
            with _request(url) as resp, open(tmp, 'wb') as f:
                declared = int(resp.headers['Content-Length'])
                header_md5 = gcs_md5(resp.headers)
                shutil.copyfileobj(resp, f, CHUNK)
            sha, md5, size = hash_file(tmp)
            if size != declared:
                raise IOError(f'size {size} != Content-Length {declared}')
            for ref in (header_md5, expected_md5):
                if ref is not None and ref != md5:
                    raise IOError(f'md5 {md5} != expected {ref}')
            os.replace(tmp, path)
            rec = {'url': url, 'path': rel, 'bytes': size, 'sha256': sha, 'md5': md5,
                   'md5_source': 'gcs x-goog-hash' if header_md5 else None,
                   'license': LICENSE, 'retrieved_utc': utc_now()}
            os.makedirs(os.path.dirname(receipt), exist_ok=True)
            with open(receipt + '.tmp', 'w') as f:
                json.dump(rec, f, indent=1)
            os.replace(receipt + '.tmp', receipt)
            return rec, 'downloaded'
        except Exception as err:  # noqa: BLE001 - retried, then re-raised
            last_err = err
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(2**attempt)
    raise RuntimeError(f'failed {url}: {last_err}')


def check_disk(out):
    free = shutil.disk_usage(out).free
    if free < MIN_FREE_BYTES:
        sys.exit(f'STOP: only {free/1e9:.0f} GB free on {out} (< 700 GB rule)')
    return free


def select(ids, k):
    ids = sorted(i for i in ids if i.strip())
    n = len(ids)
    picks = [(i*n)//k for i in range(k)] if n >= k else list(range(n))
    return n, [(p, ids[p]) for p in picks]


def planned_files(selection, geometry_per_class):
    files = []
    for cls in CLASSES:
        for rank, (_, vid) in enumerate(selection[cls]['picks']):
            files.append((f'{GCS}/videos/{vid}/video.MOV', f'videos/{vid}/video.MOV'))
            files.append((f'{GCS}/annotations/{vid}.pbdata', f'annotations/{vid}.pbdata'))
            if rank < geometry_per_class:
                files.append((f'{GCS}/videos/{vid}/geometry.pbdata',
                              f'videos/{vid}/geometry.pbdata'))
    return files


def cmd_plan(args):
    os.makedirs(args.out, exist_ok=True)
    check_disk(args.out)
    for rel in REPO_FILES:
        fetch(f'{REPO_RAW}/{urllib.parse.quote(rel)}', args.out,
              f'_official_code/Objectron/{rel}')
    selection = {}
    for cls in CLASSES:
        rel = f'v1/index/{cls}_annotations_test'
        fetch(f'{GCS}/{rel}', args.out, rel)
        with open(os.path.join(args.out, rel)) as f:
            lines = [line.strip() for line in f]
        n, picks = select(lines, args.k)
        selection[cls] = {'num_test_videos': n, 'picks': [[p, vid] for p, vid in picks]}
    files = planned_files(selection, args.geometry_per_class)
    with cf.ThreadPoolExecutor(args.workers) as pool:
        heads = list(pool.map(lambda f: head(f[0]), files))
    missing = [h['url'] for h in heads if h.get('bytes') is None]
    total = sum(h['bytes'] for h in heads if h.get('bytes'))
    doc = {
        'dataset': 'objectron', 'split': 'test', 'license': LICENSE,
        'source': GCS, 'repo_commit': REPO_SHA, 'created_utc': utc_now(),
        'rule': ('per class: ids = sorted(non-empty lines of v1/index/<class>_annotations_test) '
                 '(Python string order); N = len(ids); take ids[(i*N)//K] for i in 0..K-1'),
        'k_per_class': args.k, 'geometry_per_class': args.geometry_per_class,
        'geometry_rule': 'geometry.pbdata for the first geometry_per_class picks of each class',
        'classes': selection,
        'planned_files': [{'rel': rel, **h} for (_, rel), h in zip(files, heads)],
        'planned_bytes': total, 'budget_bytes': BUDGET_BYTES, 'missing_urls': missing,
    }
    os.makedirs(os.path.join(args.out, '_receipts'), exist_ok=True)
    with open(os.path.join(args.out, '_receipts', 'selection.json'), 'w') as f:
        json.dump(doc, f, indent=1)
    by_kind = {}
    for (_, rel), h in zip(files, heads):
        kind = rel.rsplit('/', 1)[-1] if rel.startswith('videos/') else 'annotation.pbdata'
        by_kind[kind] = by_kind.get(kind, 0) + (h.get('bytes') or 0)
    print(json.dumps({'planned_files': len(files), 'planned_bytes': total, 'by_kind': by_kind,
                      'budget_bytes': BUDGET_BYTES, 'missing': missing}, indent=1))
    if total > BUDGET_BYTES:
        sys.exit(f'OVER BUDGET: planned {total/1e9:.2f} GB > {BUDGET_BYTES/1e9:.0f} GB')


def load_plan(out):
    with open(os.path.join(out, '_receipts', 'selection.json')) as f:
        return json.load(f)


def cmd_download(args):
    plan = load_plan(args.out)
    if plan['planned_bytes'] > BUDGET_BYTES:
        sys.exit('plan is over budget; refusing to download')
    check_disk(args.out)
    todo = [(f['url'], f['rel'], f.get('md5')) for f in plan['planned_files']
            if f.get('bytes') is not None]
    done = 0
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, url, args.out, rel, md5): rel for url, rel, md5 in todo}
        for fut in cf.as_completed(futures):
            rec, status = fut.result()
            done += 1
            print(f'{utc_now()} [{done}/{len(todo)}] {status} {rec["bytes"]:>11} {rec["path"]}',
                  flush=True)
    print('download complete', flush=True)


def cmd_verify(args):
    plan = load_plan(args.out)
    bad, total = [], 0
    for f in plan['planned_files']:
        if f.get('bytes') is None:
            continue
        path = os.path.join(args.out, f['rel'])
        with open(receipt_path(args.out, f['rel'])) as fh:
            rec = json.load(fh)
        sha, md5, size = hash_file(path)
        total += size
        if (sha, size) != (rec['sha256'], rec['bytes']) or (f.get('md5') and f['md5'] != md5):
            bad.append(f['rel'])
    print(json.dumps({'verified_files': len(plan['planned_files']) - len(bad),
                      'bad': bad, 'bytes': total}, indent=1))
    if bad:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('plan', 'download', 'verify'))
    parser.add_argument('--out', default=DEFAULT_OUT)
    parser.add_argument('--k', type=int, default=K_PER_CLASS)
    parser.add_argument('--geometry-per-class', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--budget-gb', type=float, default=15.0)
    args = parser.parse_args()
    globals()['BUDGET_BYTES'] = int(args.budget_gb*1e9)
    if not 1 <= args.workers <= 16:
        sys.exit('workers must be in [1, 16] (rule 3)')
    {'plan': cmd_plan, 'download': cmd_download, 'verify': cmd_verify}[args.command](args)


if __name__ == '__main__':
    main()
