"""Parallel, resumable download of SAIL-VOS 3D from the authors' download scripts.

SAIL-VOS 3D (https://sailvos.web.illinois.edu) is distributed on request: the authors send two shell scripts
(`download_sailvos3d.sh`, `download_sailvos3d_depth.sh`) whose `wget -O <name> <url>` lines point at Box. Those
links are personal — keep the scripts private (e.g. ~/.secrets) and never commit them. This tool parses the
scripts, gets each file's size with a 1-byte range request, and downloads in parallel with size checks.
Terms: non-commercial research only, no redistribution, and you must own Grand Theft Auto V.

Sizes (2026-10): depth 290 GB, images 130 GB, meshes 106 GB, voxels 10 GB (skipped by default), annotations 3 GB.
usage: python download_sailvos3d.py --scripts download_sailvos3d.sh download_sailvos3d_depth.sh --out DIR [--parallel 16] [--skip voxel]
then:  bash extract_sailvos3d.sh DIR <out_root>
"""
import argparse, json, os, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor


def parse(scripts):
    pairs = []
    for s in scripts:
        for line in open(s):
            m = re.search(r'wget .*?-O (\S+)\s+(?:-L\s+)?(https?://\S+)', line)
            if m:
                pairs.append((m.group(1), m.group(2)))
    return pairs


def size(url):
    r = subprocess.run(['curl', '-sL', '-r', '0-0', '-D', '-', '-o', '/dev/null', url], capture_output=True, text=True).stdout
    m = re.findall(r'content-range: bytes 0-0/(\d+)', r, re.I)
    return int(m[-1]) if m else None


def fetch(out, name, url, nbytes):
    dst = os.path.join(out, name)
    for _ in range(30):
        if nbytes and os.path.exists(dst) and os.path.getsize(dst) == nbytes:
            return name, True
        if nbytes and os.path.exists(dst) and os.path.getsize(dst) > nbytes:
            os.remove(dst)
        subprocess.run(['curl', '-sSfL', '--retry', '5', '--retry-delay', '10', '-C', '-', '-o', dst, url], stderr=subprocess.DEVNULL)
        if not nbytes and os.path.exists(dst):
            return name, True
        time.sleep(5)
    return name, False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scripts', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--parallel', type=int, default=16); ap.add_argument('--skip', nargs='*', default=['voxel'])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    pairs = [(n, u) for n, u in parse(a.scripts) if not any(k in n for k in a.skip)]
    with ThreadPoolExecutor(16) as ex:
        sizes = dict(zip([n for n, _ in pairs], ex.map(size, [u for _, u in pairs])))
    print(f'{len(pairs)} files, {sum(v or 0 for v in sizes.values()) / 1e9:.1f} GB', flush=True)
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(lambda p: fetch(a.out, p[0], p[1], sizes[p[0]]), sorted(pairs, key=lambda p: -(sizes[p[0]] or 0))))
    print(json.dumps(dict(files=len(res), ok=sum(ok for _, ok in res), failed=[n for n, ok in res if not ok])))


if __name__ == '__main__':
    main()
