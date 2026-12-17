"""Apply ``posevideo_common.rotation_continuity`` in place to converted pose-video splits (no reconversion).

Box-symmetry unwrap (corners unchanged) + the SA-V continuity check on ``rotation_valid``; files are
re-validated and re-written, index.jsonl rows (sha256, bytes) updated, ``conversion_report.json`` gets the
totals. Files that already carry ``provenance.rotation_continuity`` are skipped.

    python apply_rotation_continuity.py --root <WT3D_ROOT> --split form_hoi/train [--workers 16]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posevideo_common as C  # noqa: E402
from wilddet3d.wt3d import protocol as PR  # noqa: E402
from wilddet3d.wt3d import schema as S  # noqa: E402


def one(args):
    root, split_dir, row = args
    path = Path(split_dir)/row['path']
    v = S.read_video(path)
    if 'rotation_continuity' in v.meta['provenance']:
        return row, None
    arrays = dict(v.arrays)
    cont = C.rotation_continuity(arrays)
    meta = v.meta
    meta['provenance']['rotation_continuity'] = dict(rule=C.CONTINUITY, **cont)
    meta, arrays, _ = PR.apply_prompt_rule(meta, arrays)    # prompts need valid3D only; recomputed for safety
    info, _ = S.write_video(path, meta, arrays, check_files=False, root=root)
    return dict(row, sha256=info['sha256'], bytes=info['bytes']), cont


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=C.DEFAULT_ROOT)
    ap.add_argument('--split', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    split_dir = a.root/'wt3d_v1'/a.split
    rows = [json.loads(line) for line in (split_dir/'index.jsonl').read_text().splitlines() if line.strip()]
    out, tot = [], dict(rotation_unwrapped_frames=0, rotation_invalid_frames=0, videos_changed=0)
    with Pool(a.workers) as pool:
        for k, (row, cont) in enumerate(pool.imap(one, [(a.root, split_dir, r) for r in rows], chunksize=8)):
            out.append(row)
            if cont:
                tot['videos_changed'] += 1
                for key in ('rotation_unwrapped_frames', 'rotation_invalid_frames'):
                    tot[key] += cont[key]
            if (k + 1) % 2000 == 0:
                print(k + 1, tot, flush=True)
    S.write_index(split_dir, out)
    rep_path = split_dir/'conversion_report.json'
    rep = json.loads(rep_path.read_text())
    rep['rotation_continuity'] = dict(rule=C.CONTINUITY, applied_by='apply_rotation_continuity.py', **tot)
    rep_path.write_text(json.dumps(rep, indent=1) + '\n')
    print(a.split, tot, flush=True)


if __name__ == '__main__':
    main()
