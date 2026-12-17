"""Verify every downloaded CA-1M capture tar is readable and write <root>/index.jsonl
(split, video_id, tar, frames, bytes, ok). Prints a one-line summary; `bad` must be 0.
usage: python index_ca1m_tars.py <ca1m_root with train/ val/> [procs]
"""
import json, os, sys, tarfile
from concurrent.futures import ProcessPoolExecutor


def one(args):
    root, path = args
    try:
        with tarfile.open(path) as t:
            names = t.getnames()
        return dict(split=path.split('/')[-2], video_id=os.path.basename(path)[:-4].split('-')[-1], tar=os.path.relpath(path, root),
                    frames=sum(n.endswith('.wide/image.png') for n in names), bytes=os.path.getsize(path), ok=True)
    except Exception as e:
        return dict(tar=os.path.relpath(path, root), ok=False, err=str(e)[:200])


if __name__ == '__main__':
    root = sys.argv[1]
    tars = sorted(os.path.join(root, s, f) for s in ('train', 'val') for f in os.listdir(os.path.join(root, s)) if f.endswith('.tar'))
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 32) as ex:
        rows = list(ex.map(one, [(root, t) for t in tars], chunksize=4))
    with open(os.path.join(root, 'index.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    ok = [r for r in rows if r['ok']]
    print(json.dumps(dict(tars=len(rows), ok=len(ok), bad=len(rows) - len(ok), frames=sum(r['frames'] for r in ok), bytes=sum(r['bytes'] for r in ok))))
