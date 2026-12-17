#!/usr/bin/env python
"""HOI4D -> WT3D_ROOT/raw/hoi4d: custom instance-held-out val split from the official release + raw copy.

HOI4D (CVPR 2022, hoi4d.github.io, CC BY-NC 4.0) publishes no val split, and the GT of its official
test list (HOI4D-Instructions ``testset.txt``, 897 unique ids) is withheld. We build
our own val split from the public release:

  * candidate categories: rigid categories (CAD release ``rigid/``) used by the HOI4D paper for
    category-level pose tracking -- C1 ToyCar, C2 Mug, C5 Bottle, C7 Bowl -- plus C12 Kettle
    (annotation quality comparable). Knife (C13: 1-2 cm thin boxes, CAD/mask IoU 0.3-0.6 in
    _checks) and Chair (C20: size budget) and all articulated categories are not used.
  * per category, the object instances N present in the release (release.txt ∪ prepare_4Dseg
    train_all.txt) are sorted numerically and every ``EVERY``-th (index % EVERY == 0) is held out;
  * ALL release sequences of a held-out (category, N) pair are val, none stay in training.

Train partition (``train_partition``): every pool sequence of the five
val categories whose instance is not held out, plus every sequence of the single-object rigid
categories C13 Knife and C20 Chair (no val instance). convert_hoi4d.py --split train additionally
removes everything in the held-out registry.

Raw copy (official layout, original bytes): RGB ``HOI4D_release/<seq>/align_rgb/image.mp4`` and depth
``HOI4D_depth_video/<seq>/align_depth/depth_video.avi`` from the extracted official archives;
``HOI4D_annotations/<seq>/{objpose,action,2Dseg,3Dseg/output.log}`` read (CRC-checked) from the
official ``HOI4D_annotations.zip``; the held-out instances' CAD meshes and ``camera_params``.
Receipts: ``_receipts/sequences/<id>.json`` (sha256 of every file + source), ``archives.json``.

Usage: python download_hoi4d.py [--root ROOT] [--src EXTRACTED] [--zip HOI4D_annotations.zip]
       [--split-only] [--workers 8]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d')
RAW_ROOT = Path(os.environ.get('WT3D_RAW_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'raw')   # raw downloads
DEFAULT_SRC = RAW_ROOT/'hoi4d'/'extracted'
DEFAULT_ZIP = RAW_ROOT/'hoi4d'/'raw'/'annotations'/'HOI4D_annotations.zip'
CATEGORIES = {'C1': 'ToyCar', 'C2': 'Mug', 'C5': 'Bottle', 'C7': 'Bowl', 'C12': 'Kettle'}
TRAIN_EXTRA_CATEGORIES = {'C13': 'Knife', 'C20': 'Chair'}  # rigid, single object, no val instance
EVERY = 7
MIN_FREE_GB = 700
SOURCE_ID_REGEX = r'hoi4d_(ZY\d{11}-H\d+-C\d+-N\d+-S\d+-s\d+-T\d+)'
LICENSE = 'CC BY-NC 4.0 (hoi4d.github.io footer -> creativecommons.org/licenses/by-nc/4.0/)'


def source_id(seq):
    """'ZY20210800001/H1/C1/N19/S100/s01/T1' -> 'ZY20210800001-H1-C1-N19-S100-s01-T1' (reverse: '-' -> '/')."""
    return seq.replace('/', '-')


def parse(seq):
    zy, h, c, n, s, s2, t = seq.split('/')
    return dict(camera=zy, person=h, category=c, instance=int(n[1:]), scene=s, layout=s2, task=t)


def read_list(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def build_split(release, train_all, categories=CATEGORIES, every=EVERY):
    """(held-out {category: [N...]}, val sequences, per-category counts) for the instance rule."""
    pool = sorted(set(release) | set(train_all))
    heldout, counts, val = {}, {}, []
    for cat in categories:
        seqs = [s for s in pool if s.split('/')[2] == cat]
        instances = sorted({parse(s)['instance'] for s in seqs})
        held = [n for i, n in enumerate(instances) if i % every == 0]
        heldout[cat] = held
        vs = sorted(s for s in seqs if parse(s)['instance'] in held)
        val += vs
        counts[cat] = dict(name=categories[cat], instances_total=len(instances), instances_heldout=len(held),
                           sequences_total=len(seqs), sequences_val=len(vs))
    remainder = [s for s in pool if s not in set(val)]
    leak = [s for s in remainder if s.split('/')[2] in heldout and parse(s)['instance'] in heldout[s.split('/')[2]]]
    if leak:
        raise RuntimeError(f'held-out instances left in the training remainder: {leak[:5]}')
    return heldout, sorted(val), counts


def official_lists(wt3d_root):
    """(release.txt, prepare_4Dseg train_all.txt) sequence lists kept in WT3D_ROOT/raw/hoi4d/_receipts/official_sources."""
    off = Path(wt3d_root)/'raw'/'hoi4d'/'_receipts'/'official_sources'
    return read_list(off/'release.txt'), read_list(off/'prepare_4Dseg_train_all.txt')


def train_partition(release, train_all, categories=CATEGORIES, extra=TRAIN_EXTRA_CATEGORIES, every=EVERY):
    """Training sequences: the pool minus val in the val categories, plus every sequence of ``extra``."""
    _, val, _ = build_split(release, train_all, categories, every)
    held = set(val)
    cats = set(categories) | set(extra)
    train = [s for s in sorted(set(release) | set(train_all)) if s.split('/')[2] in cats and s not in held]
    leak = held & set(train)
    if leak:
        raise RuntimeError(f'val sequences in the train partition: {sorted(leak)[:3]}')
    return train


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        while block := stream.read(chunk):
            h.update(block)
    return h.hexdigest()


def copy_file(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
        tmp = dst.with_name(f'.{dst.name}.tmp')
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    return dict(path=str(dst), bytes=dst.stat().st_size, sha256=sha256(dst), source=str(src))


def zip_index(archive):
    """{sequence: [ZipInfo of its files]} from one central-directory parse of HOI4D_annotations.zip."""
    by_seq = {}
    for info in archive.infolist():
        parts = info.filename.split('/')
        if len(parts) > 8 and not info.is_dir():
            by_seq.setdefault('/'.join(parts[1:8]), []).append(info)
    return by_seq


def copy_sequence(seq, src, zpath, raw, archive, members):
    """Copy one sequence (RGB, depth from the extracted tree; annotations from the zip, CRC-checked)."""
    files = []
    files.append(copy_file(src/'HOI4D_release'/seq/'align_rgb'/'image.mp4', raw/'HOI4D_release'/seq/'align_rgb'/'image.mp4'))
    files.append(copy_file(src/'HOI4D_depth_video'/seq/'align_depth'/'depth_video.avi',
                           raw/'HOI4D_depth_video'/seq/'align_depth'/'depth_video.avi'))
    prefix = f'HOI4D_annotations/{seq}/'
    wanted = [i for i in members if i.filename[len(prefix):].split('/')[0] in ('objpose', 'action', '2Dseg')
              or i.filename.endswith('3Dseg/output.log')]
    for info in wanted:
        dst = raw/info.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and dst.stat().st_size == info.file_size):
            data = archive.read(info)  # raises on a CRC mismatch; ZipFile reads are thread-safe
            tmp = dst.with_name(f'.{dst.name}.tmp')
            tmp.write_bytes(data)
            os.replace(tmp, dst)
        files.append(dict(path=str(dst), bytes=dst.stat().st_size, sha256=sha256(dst),
                          source=f'{zpath.name}:{info.filename}', zip_crc32=f'{info.CRC:08x}'))
    rel = [dict(f, path=str(Path(f['path']).relative_to(raw))) for f in files]
    n_obj = sum('/objpose/' in f['path'] for f in rel)
    n_mask = sum('/2Dseg/' in f['path'] for f in rel)
    return dict(sequence=seq, source_id=source_id(seq), files=rel, objpose_files=n_obj, mask_files=n_mask,
                bytes=sum(f['bytes'] for f in rel))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', '--bench', type=Path, default=DEFAULT_ROOT)
    ap.add_argument('--src', type=Path, default=DEFAULT_SRC)
    ap.add_argument('--zip', type=Path, default=DEFAULT_ZIP)
    ap.add_argument('--split-only', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args(argv)
    raw = args.root/'raw'/'hoi4d'
    rec = raw/'_receipts'
    off = rec/'official_sources'
    release, train_all = read_list(off/'release.txt'), read_list(off/'prepare_4Dseg_train_all.txt')
    official_test = sorted(set(read_list(off/'testset.txt')))
    heldout, val, counts = build_split(release, train_all)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    official = json.loads((rec/'official_split.json').read_text())
    selection = dict(
        dataset='hoi4d', split='val', split_kind='custom_val_from_release', created_utc=now,
        note=('HOI4D has no official val split and the GT of its official test list is withheld (see '
              'official_split.json). This val split is OURS, built from the public release by holding out whole '
              'object instances; it is not an official HOI4D split.'),
        rule=dict(pool='release.txt ∪ prepare_4Dseg/datalists/train_all.txt (HOI4D-Instructions @15478666)',
                  categories=CATEGORIES,
                  instance_selection=f'per category: sorted unique instance numbers N; held out where index % {EVERY} == 0',
                  sequences='every pool sequence whose (category, N) is held out goes to val; none remain in training',
                  excluded_categories=dict(C13='Knife: 1-2 cm thin boxes; CAD-silhouette/mask IoU 0.3-0.6 in probes',
                                           C20='Chair: size budget (would exceed ~150 sequences)',
                                           articulated='C3 C4 C6 C8 C9 C11 C14 C17 C18: skipped by default')),
        counts=counts, total_val_sequences=len(val),
        heldout_instances=[dict(category=c, category_name=CATEGORIES[c], instance=n, instance_dir=f'N{n:02d}')
                           for c in CATEGORIES for n in heldout[c]],
        sequences=val, val_source_ids=[source_id(s) for s in val],
        official_heldout_ids=sorted(set(source_id(s) for s in official_test) | set(source_id(s) for s in val)),
        official_heldout_composition=dict(official_testset_unique=len(official_test), val=len(val),
                                          overlap=len(set(official_test) & set(val))),
        official_test_source=official['sources']['testset.txt'],
        video_id_rule=dict(format='hoi4d_<HOI4D sequence path with "/" -> "-">', source_id_regex=SOURCE_ID_REGEX),
        license=LICENSE)
    rec.mkdir(parents=True, exist_ok=True)
    (rec/'selection.json').write_text(json.dumps(selection, indent=1) + '\n')
    (rec/'val_heldout_instances.json').write_text(json.dumps(
        [[c, n] for c in CATEGORIES for n in heldout[c]]) + '\n')
    print(json.dumps(counts, indent=1), 'val sequences', len(val), flush=True)
    if args.split_only:
        return 0
    free = shutil.disk_usage(args.root).free/1e9
    need = sum((args.src/'HOI4D_release'/s/'align_rgb'/'image.mp4').stat().st_size
               + (args.src/'HOI4D_depth_video'/s/'align_depth'/'depth_video.avi').stat().st_size for s in val)/1e9 + 2
    print(f'free {free:.0f} GB, need ~{need:.1f} GB', flush=True)
    if free - need < MIN_FREE_GB:
        raise SystemExit(f'disk guard: {free:.0f} GB free, copy needs {need:.1f} GB (< {MIN_FREE_GB} GB would remain)')
    for cam in sorted({s.split('/')[0] for s in val}):
        copy_file(args.src/'camera_params'/cam/'intrin.npy', raw/'camera_params'/cam/'intrin.npy')
    cad = []
    for c in CATEGORIES:
        for n in heldout[c]:
            rel = Path('HOI4D_CAD_Model_for_release')/'rigid'/CATEGORIES[c]/f'{n:03d}.obj'
            if (args.src/rel).exists():
                info = copy_file(args.src/rel, raw/rel)
                cad.append(dict(info, path=str(rel)))
    (rec/'sequences').mkdir(exist_ok=True)
    archive = zipfile.ZipFile(args.zip)
    members = zip_index(archive)

    def one(seq):
        out = rec/'sequences'/f'{source_id(seq)}.json'
        if out.exists():
            return json.loads(out.read_text())
        receipt = copy_sequence(seq, args.src, args.zip, raw, archive, members.get(seq, []))
        receipt.update(license=LICENSE, retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        out.write_text(json.dumps(receipt, indent=1) + '\n')
        return receipt

    done = []
    with ThreadPoolExecutor(args.workers) as pool:
        for k, receipt in enumerate(pool.map(one, val)):
            done.append(receipt)
            if k % 10 == 0:
                print(k, receipt['sequence'], receipt['objpose_files'], receipt['mask_files'], flush=True)
    intr = [dict(path=f'camera_params/{c}/intrin.npy', sha256=sha256(raw/'camera_params'/c/'intrin.npy'))
            for c in sorted({s.split('/')[0] for s in val})]
    summary = dict(sequences=len(done), bytes=sum(r['bytes'] for r in done) + sum(c['bytes'] for c in cad),
                   objpose_files=sum(r['objpose_files'] for r in done), mask_files=sum(r['mask_files'] for r in done),
                   sequences_without_masks=[r['sequence'] for r in done if not r['mask_files']],
                   cad=cad, camera_params=intr)
    (rec/'copy_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'cad'}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
