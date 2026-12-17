"""Write WT3D_ROOT/heldout_registry.json: the source ids every training manifest must exclude.

    python scripts/data_prep/wt3d/build_heldout_registry.py [--check-manifest sav=<train.jsonl>]

``--check-manifest dataset=path`` reports how many rows of a JSONL training manifest (``video_id`` field,
mapped with the registry's id rule) are registered as held out; ``--check-images path`` does the same for image
training data (an Omni3D-style JSON with ``images[].file_path``, or a text file with one path per line), matched
with ``image_heldout`` (ARKitScenes/CA-1M and Objectron by source id, nuScenes by camera file name). Exit code 1
if anything is held out.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from wilddet3d.wt3d import heldout as H  # noqa: E402
from wilddet3d.wt3d.schema import data_root  # noqa: E402

WT3D_ROOT = str(data_root())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', '--bench', default=WT3D_ROOT)
    ap.add_argument('--check-manifest', action='append', default=[], metavar='DATASET=PATH')
    ap.add_argument('--check-images', action='append', default=[], metavar='PATH')
    a = ap.parse_args(argv)
    reg = H.build_registry(a.root)
    H.write_registry(reg, Path(a.root) / H.REGISTRY_NAME)
    summary = {d: dict(benchmark=len(v['benchmark_source_ids']), official=len(v['official_heldout_ids']),
                       exclude=len(v['exclude_source_ids']), **({'exclude_images': len(v['exclude_image_names'])}
                                                                 if 'exclude_image_names' in v else {}))
               for d, v in reg['datasets'].items()}
    leaks = {}
    for spec in a.check_manifest:
        dataset, path = spec.split('=', 1)
        rows = [json.loads(line) for line in open(path) if line.strip()]
        _, dropped = H.filter_rows(rows, dataset, lambda r: H.source_id(dataset, r['video_id']), reg)
        leaks[spec] = dict(rows=len(rows), heldout_rows=len(dropped))
    for path in a.check_images:
        if path.endswith('.json'):
            paths = [im['file_path'] for im in json.load(open(path))['images']]
        else:
            paths = [line.strip() for line in open(path) if line.strip()]
        index = H._image_index(reg)
        hits = [h for h in (H.image_heldout(p, reg, index) for p in paths) if h]
        by = {}
        for dataset, _ in hits:
            by[dataset] = by.get(dataset, 0) + 1
        leaks[path] = dict(rows=len(paths), heldout_rows=len(hits), by_dataset=by)
    print(json.dumps(dict(registry=str(Path(a.root) / H.REGISTRY_NAME), datasets=summary, manifests=leaks), indent=1))
    return 1 if any(v['heldout_rows'] for v in leaks.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
