#!/usr/bin/env python
"""Complete the HOI4D training copy for WT3D: extract 2Dseg + 3Dseg/output.log of every pool sequence.

The extracted training copy (``--raw-root``, official layout) has ``HOI4D_annotations/<seq>/{objpose,action}``
only. convert_hoi4d.py and check_hoi4d_raw.py also need the 2D masks and the camera trajectory, which are in
the official ``HOI4D_annotations.zip``. For every sequence of the WT3D pool (val = WT3D_ROOT selection.json,
train = download_hoi4d.train_partition) this script

  * extracts ``HOI4D_annotations/<seq>/2Dseg/**`` and ``3Dseg/output.log`` into ``<raw-root>`` (zipfile checks
    the CRC-32 of every member on read; files are written atomically; an existing file of the same size whose
    CRC matches the zip is kept, so the script is idempotent and resumable);
  * verifies that the already extracted ``objpose/*`` and ``action/*`` files have the zip's CRC-32 and that no
    zip member of those directories is missing (they are never rewritten: a mismatch is an error);
  * verifies the val sequences against the benchmark raw copy: every file of
    ``WT3D_ROOT/raw/hoi4d/_receipts/sequences/<id>.json`` (RGB, depth, objpose, action, 2Dseg, 3Dseg) has the same
    sha256 under ``<raw-root>``, the extracted member set equals the benchmark copy's, and camera_params /
    CAD files listed in copy_summary.json are identical;
  * writes the receipt ``<raw-root>/_receipts/extract_annotations.json`` (per sequence: member counts, bytes,
    sha256 over the sorted ``name size crc32`` lines of its members; totals; val verification).

Usage: python -I scripts/data_prep/hoi4d/extract_hoi4d_annotations.py [--raw-root R] [--zip Z] [--root ROOT]
       [--workers 16] [--only SEQ ...] [--skip-val-verify]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW_ROOT = Path(os.environ.get('WT3D_RAW_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'raw')   # raw downloads
DEFAULT_RAW_ROOT = RAW_ROOT/'hoi4d'/'extracted'
DEFAULT_ZIP = RAW_ROOT/'hoi4d'/'raw'/'annotations'/'HOI4D_annotations.zip'
DEFAULT_ROOT = Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d')
RECEIPT = Path('_receipts')/'extract_annotations.json'
EXTRACT = ('2Dseg',)            # whole directories extracted
EXTRACT_FILES = ('3Dseg/output.log',)
VERIFY = ('objpose', 'action')  # present in the training copy: CRC-verified, never rewritten


def _download_module():
    path = Path(__file__).resolve().parents[1]/'wt3d'/'download_hoi4d.py'
    spec = importlib.util.spec_from_file_location('download_hoi4d', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pool_sequences(wt3d_root):
    """(val sequences from selection.json, train partition) -- the sequences WT3D converts."""
    DL = _download_module()
    sel = json.loads((Path(wt3d_root)/'raw'/'hoi4d'/'_receipts'/'selection.json').read_text())
    release, train_all = DL.official_lists(wt3d_root)
    _, val, _ = DL.build_split(release, train_all)
    if val != sel['sequences']:
        raise RuntimeError('selection.json differs from download_hoi4d.build_split on the official lists')
    return list(sel['sequences']), DL.train_partition(release, train_all)


def zip_index(archive):
    """{sequence: [ZipInfo]} of the files under HOI4D_annotations/<seq>/ (one central-directory parse)."""
    by_seq = {}
    for info in archive.infolist():
        parts = info.filename.split('/')
        if len(parts) > 8 and not info.is_dir():
            by_seq.setdefault('/'.join(parts[1:8]), []).append(info)
    return by_seq


def member_kind(info, seq):
    rel = info.filename[len(f'HOI4D_annotations/{seq}/'):]
    if rel.split('/')[0] in EXTRACT or rel in EXTRACT_FILES:
        return 'extract', rel
    if rel.split('/')[0] in VERIFY:
        return 'verify', rel
    return None, rel


def crc32_file(path):
    crc = 0
    with open(path, 'rb') as stream:
        while block := stream.read(1 << 20):
            crc = zlib.crc32(block, crc)
    return crc & 0xffffffff


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        while block := stream.read(chunk):
            h.update(block)
    return h.hexdigest()


def process_sequence(seq, raw_root, archive, members):
    """Extract / verify one sequence's members; returns its receipt entry (errors listed, not raised)."""
    ann = Path(raw_root)/'HOI4D_annotations'/seq
    rec = dict(sequence=seq, extracted=0, kept=0, verified=0, bytes=0, errors=[], subdirs={})
    lines = []
    for info in sorted(members, key=lambda i: i.filename):
        kind, rel = member_kind(info, seq)
        if kind is None:
            continue
        dst = ann/rel
        lines.append(f'{rel} {info.file_size} {info.CRC:08x}')
        top = rel.split('/')[0] if kind == 'verify' else '/'.join(rel.split('/')[:2])
        rec['subdirs'][top] = rec['subdirs'].get(top, 0) + 1
        rec['bytes'] += info.file_size
        same = dst.exists() and dst.stat().st_size == info.file_size and crc32_file(dst) == info.CRC
        if kind == 'verify':
            if same:
                rec['verified'] += 1
            else:
                rec['errors'].append(f'{rel}: missing or differs from the zip member (not rewritten)')
            continue
        if same:
            rec['kept'] += 1
            continue
        data = archive.read(info)  # raises BadZipFile on a CRC mismatch
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.tmp')
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        rec['extracted'] += 1
    rec['members_sha256'] = hashlib.sha256('\n'.join(lines).encode()).hexdigest()
    rec['mask_files'] = sum(v for k, v in rec['subdirs'].items() if k.startswith('2Dseg/'))
    rec['output_log'] = '3Dseg/output.log' in rec['subdirs']
    return rec


def verify_val(seq, raw_root, bench_raw):
    """Every file of the benchmark receipt has the same sha256 under raw_root; same 2Dseg member set."""
    receipt = json.loads((bench_raw/'_receipts'/'sequences'/f'{seq.replace("/", "-")}.json').read_text())
    bad, n, nbytes = [], 0, 0
    for f in receipt['files']:
        path = Path(raw_root)/f['path']
        if not path.exists() or path.stat().st_size != f['bytes'] or sha256_file(path) != f['sha256']:
            bad.append(f['path'])
        n += 1
        nbytes += f['bytes']
    ours = {str(p.relative_to(raw_root)) for p in (Path(raw_root)/'HOI4D_annotations'/seq/'2Dseg').rglob('*') if p.is_file()}
    theirs = {f['path'] for f in receipt['files'] if '/2Dseg/' in f['path']}
    return dict(sequence=seq, files=n, bytes=nbytes, mismatched=bad,
                mask_set_equal=ours == theirs, mask_files=len(ours))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-root', type=Path, default=DEFAULT_RAW_ROOT)
    ap.add_argument('--zip', type=Path, default=DEFAULT_ZIP)
    ap.add_argument('--root', '--bench', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--only', nargs='*', help='HOI4D sequence paths (partial run: receipt not written)')
    ap.add_argument('--skip-val-verify', action='store_true')
    args = ap.parse_args(argv)
    workers = max(1, min(args.workers, 24))
    started = time.time()
    val, train = pool_sequences(args.root)
    seqs = sorted(set(val) | set(train))
    if args.only:
        seqs = [s for s in seqs if s in set(args.only)]
    print(f'pool: val {len(val)}, train {len(train)}, processing {len(seqs)}', flush=True)
    archive = zipfile.ZipFile(args.zip)
    members = zip_index(archive)
    print(f'zip index: {len(members)} sequences ({time.time()-started:.0f} s)', flush=True)
    results = []
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(process_sequence, s, args.raw_root, archive, members.get(s, [])) for s in seqs]
        for k, fut in enumerate(futures):
            r = fut.result()
            results.append(r)
            if k % 50 == 0 or r['errors']:
                print(k, r['sequence'], {k2: r[k2] for k2 in ('extracted', 'kept', 'verified', 'mask_files')},
                      r['errors'][:2], flush=True)
    errors = {r['sequence']: r['errors'] for r in results if r['errors']}
    vals = []
    if not args.skip_val_verify:
        bench_raw = args.root/'raw'/'hoi4d'
        val_seqs = [s for s in seqs if s in set(val)]
        with ThreadPoolExecutor(workers) as pool:
            vals = list(pool.map(lambda s: verify_val(s, args.raw_root, bench_raw), val_seqs))
        summary = json.loads((bench_raw/'_receipts'/'copy_summary.json').read_text())
        shared = [dict(path=c['path'], sha256=c['sha256']) for c in summary['cad']] + summary['camera_params']
        shared_bad = [c['path'] for c in shared if sha256_file(args.raw_root/c['path']) != c['sha256']]
    val_bad = [v for v in vals if v['mismatched'] or not v['mask_set_equal']]
    receipt = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), script='scripts/data_prep/hoi4d/extract_hoi4d_annotations.py',
        raw_root=str(args.raw_root), zip=str(args.zip), zip_bytes=args.zip.stat().st_size,
        pool=dict(val=len(val), train=len(train), sequences=len(seqs),
                  rule='val = WT3D_ROOT raw/hoi4d/_receipts/selection.json; train = download_hoi4d.train_partition'),
        members=dict(extract=list(EXTRACT) + list(EXTRACT_FILES), verify_only=list(VERIFY)),
        totals=dict(extracted=sum(r['extracted'] for r in results), kept=sum(r['kept'] for r in results),
                    verified=sum(r['verified'] for r in results), bytes=sum(r['bytes'] for r in results),
                    mask_files=sum(r['mask_files'] for r in results)),
        sequences_without_masks=sorted(r['sequence'] for r in results if not r['mask_files']),
        sequences_without_output_log=sorted(r['sequence'] for r in results if not r['output_log']),
        errors=errors,
        val_verification=None if args.skip_val_verify else dict(
            sequences=len(vals), files=sum(v['files'] for v in vals), bytes=sum(v['bytes'] for v in vals),
            identical=len(vals) - len(val_bad), differing=val_bad, cad_and_camera_params=len(shared),
            cad_and_camera_params_differing=shared_bad,
            note='every file of WT3D_ROOT/raw/hoi4d/_receipts/sequences/<id>.json has the same sha256 under raw_root '
                 '(RGB, depth, objpose, action, 2Dseg, 3Dseg/output.log) and the 2Dseg member sets are equal'),
        seconds=round(time.time() - started, 1),
        per_sequence={r['sequence']: {k: r[k] for k in ('extracted', 'kept', 'verified', 'bytes', 'mask_files',
                                                       'output_log', 'subdirs', 'members_sha256')} for r in results})
    print(json.dumps({k: v for k, v in receipt.items() if k != 'per_sequence'}, indent=1), flush=True)
    if not args.only:
        out = args.raw_root/RECEIPT
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f'.{out.name}.tmp')
        tmp.write_text(json.dumps(receipt, indent=1) + '\n')
        os.replace(tmp, out)
        print('receipt', out, flush=True)
    if errors or val_bad or (not args.skip_val_verify and shared_bad):
        raise SystemExit(f'{len(errors)} sequences with errors, {len(val_bad)} val sequences differ from the benchmark copy')
    return 0


if __name__ == '__main__':
    sys.exit(main())
