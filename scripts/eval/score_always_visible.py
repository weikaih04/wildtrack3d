"""Score prediction directories on the always-visible track subset of the in-loop S2 eval videos:
tracks that, from their prompt frame to the end of the video, are never ABSENT, have <= 5% UNKNOWN
frames and >= 5 frames on their evaluation grid. Same scorer as the in-loop evaluation.

    python scripts/eval/score_always_visible.py OUT.json NAME=PRED_DIR[,SPLIT=DIR...] ...
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

MAX_UNKNOWN, MIN_GRID = 0.05, 5


def always_visible(video):
    from wilddet3d.wt3d.protocol import video_frame_stride
    from wilddet3d.wt3d.schema import ABSENT, UNKNOWN
    a = video.arrays; st = video_frame_stride(video)
    rows = {int(f): i for i, f in enumerate(a['frame_index'])}
    keep = []
    for j, t in enumerate(video.meta['tracks']):
        p = rows[int(t['prompt']['frame_index'])]
        pres = a['presence'][p:, j]
        if (pres == ABSENT).any() or (pres == UNKNOWN).mean() > MAX_UNKNOWN or len(range(p + st, video.num_frames, st)) < MIN_GRID:
            continue
        keep.append(j)
    return keep


def main():
    import wilddet3d.wt3d.schema as S
    from configs.training.unified_s2 import QUICK_EVAL
    from wilddet3d.unified.video_eval_callback import UnifiedVideoEvalCallback, quick_subset
    original = S.prompted_view

    def view(video):
        v = original(video)
        if v is None:
            return None
        keep = always_visible(v)
        if not keep:
            return None
        meta, arrays = S.select_tracks(v.meta, v.arrays, keep)
        return S.Video(meta=meta, arrays=arrays, path=v.path)

    S.prompted_view = view
    root = str(S.data_root())
    specs = [s for s in QUICK_EVAL if s[0] in ('sav/heldout', 'hoi4d/val', 'objectron/test', 'kubric_movi/movi_e_test',
                                               'nuscenes/mini', 'arkitscenes/val', 'ca1m/val', 'waymo/val')]
    videos = quick_subset(root, specs)
    cb = UnifiedVideoEvalCallback(root=root, splits=specs)
    out = {}
    for item in sys.argv[2:]:
        name, dirs = item.split('=', 1)
        parts = dirs.split(',')
        per_split = {p.split('=')[0]: p.split('=')[1] for p in parts[1:]} if len(parts) > 1 else {}
        default = parts[0]
        merged = Path(sys.argv[1]).parent / f'_merged_{name}'
        merged.mkdir(parents=True, exist_ok=True)
        for split_dir, vid, _ in videos:      # one directory per model: symlink each video's file
            split = split_dir.split('wt3d_v1/')[1]
            src = Path(per_split.get(split, default)) / f'{vid}.npz'
            dst = merged / f'{vid}.npz'
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())
        vids = [(s, v, p) for s, v, p in videos if (merged / f'{v}.npz').exists()]
        rep = cb.score(vids, str(merged), [], 0.)
        out[name] = rep['datasets']
        print('scored', name, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
