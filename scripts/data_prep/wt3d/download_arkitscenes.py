"""Download a deterministic ARKitScenes 3DOD Validation subset (phase 1 of TRACK3D_DATA_ACQUISITION.md).

``<name> = arkitscenes``.  Official sources only:

* code / split lists: github.com/apple/ARKitScenes (now redirects to
  github.com/apple-aiml-research/ARKitScenes), cloned unmodified to
  ``<raw_root>/_official_repo/ARKitScenes``;
* data: Apple CDN ``https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1``,
  fetched by the repository's own ``download_data.py`` (run unmodified with ``python -I``).

Assets (see RAW_FORMAT_NOTES.md for why):

* ``3dod``  ``threedod/Validation/<vid>.zip`` -> ``3dod/Validation/<vid>/`` : lowres_wide (256x192 RGB,
  10 Hz), lowres_depth (uint16 mm, registered to lowres_wide), lowres_wide_intrinsics, lowres_wide.traj
  (10 Hz poses), ``<vid>_3dod_annotation.json`` (OBBs), ``<vid>_3dod_mesh.ply``;
* ``raw``   ``raw/Validation/<vid>/vga_wide.zip`` + ``vga_wide_intrinsics.zip`` -> ``raw/Validation/<vid>/``
  (640x480 RGB of the same wide camera at 30 FPS with per-frame intrinsics), plus ``lowres_depth.zip`` and
  ``confidence.zip`` (60 FPS LiDAR depth/confidence, so every vga frame has depth taken at its own timestamp;
  the 3dod depth exists only at the 10 Hz pose timestamps). Second pass:
  ``download --raw-assets lowres_depth confidence``.

Sub-commands (run in order; each is idempotent):

  metadata  official metadata.csv of 3dod and raw + repo/licence receipts
  select    deterministic subset -> _receipts/selection.json (also HEADs every asset for its size)
  download  official download_data.py --keep_zip per video, then sha256 + CRC32/size check of every
            extracted member against the zip directory, receipt, delete the zip
  verify    re-check every extracted member (size + CRC32) against the stored member manifests

Selection rule (also written into selection.json): Validation rows of the official 3dod metadata.csv,
minus download_data.py's ``missing_3dod_assets_video_ids`` (none in Validation), sorted numerically by
video_id; take ``idx_i = round(i * (N - 1) / (K - 1))`` for i = 0..K-1 (evenly spaced, first and last
included), K = 30.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path

CDN = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
REPO_URL = "https://github.com/apple-aiml-research/ARKitScenes"  # github.com/apple/ARKitScenes redirects here
WORKSPACE = Path(os.environ.get("WT3D_WORKSPACE") or Path(__file__).resolve().parents[3])
DEFAULT_RAW_ROOT = str(Path(os.environ.get("WT3D_ROOT") or WORKSPACE / "data" / "wt3d") / "raw" / "arkitscenes")
PYTHON = sys.executable  # runs the official download_data.py
BUDGET_BYTES = 60 * 10**9  # TRACK3D_DATA_ACQUISITION.md section 4
MIN_FREE_BYTES = 700 * 10**9  # rule 2
FOLD = "Validation"
RAW_ASSETS = ("vga_wide", "vga_wide_intrinsics")  # first pass; lowres_depth + confidence via --raw-assets
LICENSE = (
    "ARKitScenes terms = LICENSE file of github.com/apple-aiml-research/ARKitScenes (README since "
    "2024-09-09: 'Please refer to the LICENSE file'): Apple personal, non-commercial, non-exclusive "
    "licence, plus (2024-09) commercial terms for licensees with < 700M monthly active users before "
    "Aug 2024. README 2021-12..2024-09 stated CC BY-NC-SA 4.0. No registration or click-through."
)
# Copied from download_data.py (lines 17-20): videos without annotation/mesh/traj.
MISSING_3DOD = {
    "47334522", "47334523", "42897421", "45261582", "47333152", "47333155", "48458535", "48018733",
    "47429677", "48458541", "42897848", "47895482", "47333960", "47430089", "42899148", "42897612",
    "42899153", "42446164", "48018149", "47332198", "47334515", "45663223", "45663226", "45663227",
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_of_mtime(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def crc32_file(path: Path, chunk: int = 1 << 24) -> int:
    c = 0
    with open(path, "rb") as f:
        while b := f.read(chunk):
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def repo_dir(raw_root: Path) -> Path:
    return raw_root / "_official_repo" / "ARKitScenes"


def repo_commit(raw_root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo_dir(raw_root)), "rev-parse", "HEAD"], text=True).strip()


def receipt_name(rel: str) -> str:
    return rel.replace("/", "__") + ".json"


def head_bytes(url: str, timeout: float = 60.0) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def curl(url: str, dst: Path) -> None:
    part = dst.with_name(dst.name + ".part")
    subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-delay", "10", "--retry-all-errors",
                    "--connect-timeout", "60", "-o", str(part), url], check=True)
    os.replace(part, dst)


# ----------------------------------------------------------------------------------------------- metadata
def cmd_metadata(args) -> None:
    raw_root = Path(args.raw_root)
    commit = repo_commit(raw_root)
    # Same URLs as download_data.get_metadata (line 141).
    for rel, url in (("3dod/metadata.csv", f"{CDN}/threedod/metadata.csv"), ("raw/metadata.csv", f"{CDN}/raw/metadata.csv")):
        dst = raw_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        curl(url, dst)
        rec = {"url": url, "bytes": dst.stat().st_size, "sha256": sha256_file(dst), "license": LICENSE,
               "retrieved_utc": utc_now(), "local_path": str(dst)}
        write_json(raw_root / "_receipts" / receipt_name(rel), rec)
        print(f"ok {rel} {rec['bytes']} B sha256={rec['sha256'][:16]}")
    repo = repo_dir(raw_root)
    files = {}
    for rel in ("LICENSE", "README.md", "DATA.md", "download_data.py", "threedod/3dod_train_val_splits.csv",
                "raw/raw_train_val_splits.csv", "threedod/benchmark_scripts/utils/box_utils.py",
                "threedod/benchmark_scripts/utils/tenFpsDataLoader.py", "threedod/benchmark_scripts/rectify_im.py"):
        p = repo / rel
        files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    write_json(raw_root / "_receipts" / "official_repo.json", {
        "url": "https://github.com/apple/ARKitScenes (HTTP 301 -> " + REPO_URL + ")",
        "commit": commit, "local_path": str(repo), "retrieved_utc": utc_of_mtime(repo / ".git" / "HEAD"),
        "license": LICENSE, "files": files,
        "license_history": {
            "README 2021-12-08..2024-09-09": "The ARKitScenes dataset is licensed under the Creative Commons "
                                             "Attribution-NonCommercial-ShareAlike 4.0 International Public License.",
            "README since 784bb3e (2024-09-09)": "Please refer to the LICENSE file for detailed information on using the dataset.",
            "LICENSE commits": ["404bb9f 2021-12-07 create (non-commercial)", "d3acbb7 2024-09-09 commercial terms",
                                "7283761 2024-09-21 updated commercial terms"],
        },
    })
    print(f"ok official_repo.json commit={commit}")


# ------------------------------------------------------------------------------------------------- select
def evenly_spaced(n: int, k: int) -> list[int]:
    return [0] if k == 1 else [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def asset_urls(vid: str) -> dict[str, str]:
    # Same URL construction as download_data.download_data (lines 176-183).
    out = {f"3dod/{FOLD}/{vid}.zip": f"{CDN}/threedod/{FOLD}/{vid}.zip"}
    for a in RAW_ASSETS:
        out[f"raw/{FOLD}/{vid}/{a}.zip"] = f"{CDN}/raw/{FOLD}/{vid}/{a}.zip"
    return out


def cmd_select(args) -> None:
    raw_root = Path(args.raw_root)
    meta_path = raw_root / "3dod" / "metadata.csv"
    rows = list(csv.DictReader(open(meta_path)))
    raw_meta = {r["video_id"]: r for r in csv.DictReader(open(raw_root / "raw" / "metadata.csv"))}
    split_csv = {r["video_id"]: r["fold"] for r in csv.DictReader(open(repo_dir(raw_root) / "threedod" / "3dod_train_val_splits.csv"))}
    val = [r for r in rows if r["fold"] == FOLD]
    excluded = sorted(r["video_id"] for r in val if r["video_id"] in MISSING_3DOD)
    val = sorted((r for r in val if r["video_id"] not in MISSING_3DOD), key=lambda r: int(r["video_id"]))
    n, k = len(val), args.k
    idx = evenly_spaced(n, k)
    chosen = [val[i] for i in idx]
    omni = {}
    if args.omni3d_test and Path(args.omni3d_test).exists():
        for im in json.load(open(args.omni3d_test))["images"]:
            parts = im["file_path"].split("/")
            omni.setdefault(parts[2], []).append(im["src_90_rotate"])
    videos, total = [], 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        sizes = list(ex.map(lambda r: {rel: head_bytes(u) for rel, u in asset_urls(r["video_id"]).items()}, chosen))
    for i, r, sz in zip(idx, chosen, sizes):
        vid = r["video_id"]
        rm = raw_meta[vid]
        assert split_csv[vid] == FOLD and rm["fold"] == FOLD and rm["is_in_threedod"] == "True"
        total += sum(sz.values())
        videos.append({"video_id": vid, "sorted_index": i, "visit_id": r["visit_id"], "sky_direction": r["sky_direction"],
                       "is_in_upsampling": rm["is_in_upsampling"] == "True",
                       "has_laser_scanner_point_clouds": rm["has_laser_scanner_point_clouds"] == "True",
                       "omni3d_test_frames": len(omni.get(vid, [])),
                       "omni3d_src_90_rotate": sorted(set(omni.get(vid, []))),
                       "asset_bytes": sz})
    if total > args.budget_bytes:
        raise SystemExit(f"selection needs {total / 1e9:.1f} GB > budget {args.budget_bytes / 1e9:.0f} GB")
    sel = {
        "dataset": "arkitscenes", "subset": "3dod", "fold": FOLD,
        "rule": ("Validation rows of the official 3dod metadata.csv minus download_data.py "
                 "missing_3dod_assets_video_ids, sorted numerically by video_id; indices round(i*(N-1)/(K-1)), "
                 "i=0..K-1 (evenly spaced, first and last included)"),
        "source_csv": {"path": "3dod/metadata.csv", "url": f"{CDN}/threedod/metadata.csv", "sha256": sha256_file(meta_path)},
        "cross_checked_with": "threedod/3dod_train_val_splits.csv and raw/metadata.csv (fold agrees for all selected)",
        "official_repo_commit": repo_commit(raw_root),
        "num_validation_videos": n, "excluded_missing_assets": excluded, "k": k, "indices": idx,
        "video_ids": [v["video_id"] for v in videos],
        "assets": ["3dod/<fold>/<vid>.zip", "raw/<fold>/<vid>/vga_wide.zip", "raw/<fold>/<vid>/vga_wide_intrinsics.zip"],
        "total_bytes": total, "budget_bytes": args.budget_bytes,
        "omni3d_overlap_note": ("omni3d_test_frames = number of frames of the video in Omni3D ARKitScenes_test.json "
                                "(Omni3D test = official ARKitScenes Validation; WildDet3D trains on ARKitScenes_train/val "
                                "= official Training only)"),
        "videos": videos, "created_utc": utc_now(),
    }
    write_json(raw_root / "_receipts" / "selection.json", sel)
    print(f"selected {k}/{n} videos, {total / 1e9:.2f} GB: {sel['video_ids']}")


# ----------------------------------------------------------------------------------------------- download
def official(raw_root: Path, dataset: str, vid: str, assets=()) -> None:
    cmd = [PYTHON, "-I", str(repo_dir(raw_root) / "download_data.py"), dataset, "--split", FOLD, "--video_id", vid,
           "--download_dir", str(raw_root), "--keep_zip"]
    if assets:
        cmd += ["--raw_dataset_assets", *assets]
    log = raw_root / "_receipts" / "logs" / f"{dataset}_{vid}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"[{utc_now()}] {' '.join(cmd)}\n")
        f.flush()
        # cwd outside the downloaded repository; the script only shells out to curl and unzip.
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, cwd=str(raw_root / "_receipts" / "logs"))


def finalize_zip(raw_root: Path, rel: str, url: str, extract_dir: Path, commit: str, keep_zip: bool) -> str:
    """sha256 the zip, check every member was extracted with the right size and CRC32, write receipt."""
    zpath = raw_root / rel
    rpath = raw_root / "_receipts" / receipt_name(rel)
    if rpath.exists() and json.load(open(rpath)).get("verified"):
        if zpath.exists() and not keep_zip:
            zpath.unlink()
        return f"skip {rel} (verified receipt present)"
    if not zpath.exists():
        raise RuntimeError(f"{rel}: zip missing and no verified receipt; delete the extracted files and re-download")
    expected = head_bytes(url)
    got = zpath.stat().st_size
    if got != expected:
        raise RuntimeError(f"{rel}: {got} bytes on disk, CDN Content-Length {expected}")
    digest = sha256_file(zpath)
    members, n_bytes = [], 0
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            out = extract_dir / info.filename
            if not out.is_file() or out.stat().st_size != info.file_size:
                raise RuntimeError(f"{rel}: member {info.filename} missing or wrong size after unzip")
            if crc32_file(out) != info.CRC:
                raise RuntimeError(f"{rel}: member {info.filename} CRC32 mismatch")
            members.append([info.filename, info.file_size, f"{info.CRC:08x}"])
            n_bytes += info.file_size
    manifest = raw_root / "_receipts" / "manifests" / (rel.replace("/", "__") + ".members.json.gz")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(manifest, "wt") as f:
        json.dump({"zip": rel, "extracted_to": str(extract_dir), "members": members}, f)
    rec = {"url": url, "bytes": got, "sha256": digest, "license": LICENSE, "retrieved_utc": utc_of_mtime(zpath),
           "local_path": str(zpath), "extracted_to": str(extract_dir), "n_members": len(members),
           "uncompressed_bytes": n_bytes, "members_manifest": str(manifest.relative_to(raw_root)),
           "verified": "every member present after unzip with zip-directory size and CRC32",
           "zip_deleted_after_verify": not keep_zip,
           "fetched_by": f"download_data.py --keep_zip @ apple-aiml-research/ARKitScenes {commit}"}
    write_json(rpath, rec)
    if not keep_zip:
        zpath.unlink()
    return f"ok {rel} {got / 1e9:.2f} GB sha256={digest[:16]} members={len(members)}"


def download_video(raw_root: Path, vid: str, commit: str, keep_zip: bool, raw_assets=RAW_ASSETS) -> list[str]:
    msgs = []
    rel = f"3dod/{FOLD}/{vid}.zip"
    if not (raw_root / "_receipts" / receipt_name(rel)).exists():
        official(raw_root, "3dod", vid)
    msgs.append(finalize_zip(raw_root, rel, f"{CDN}/threedod/{FOLD}/{vid}.zip", raw_root / "3dod" / FOLD, commit, keep_zip))
    todo = [a for a in raw_assets if not (raw_root / "_receipts" / receipt_name(f"raw/{FOLD}/{vid}/{a}.zip")).exists()]
    if todo:
        official(raw_root, "raw", vid, todo)
    for a in raw_assets:
        rel = f"raw/{FOLD}/{vid}/{a}.zip"
        msgs.append(finalize_zip(raw_root, rel, f"{CDN}/raw/{FOLD}/{vid}/{a}.zip", raw_root / "raw" / FOLD / vid, commit, keep_zip))
    return msgs


def cmd_download(args) -> None:
    raw_root = Path(args.raw_root)
    sel = json.load(open(raw_root / "_receipts" / "selection.json"))
    vids = sel["video_ids"] if not args.only else [v for v in sel["video_ids"] if v in set(args.only)]
    raw_assets = tuple(args.raw_assets)
    free = shutil.disk_usage(raw_root).free
    need = sum(sum(v["asset_bytes"].values()) for v in sel["videos"] if v["video_id"] in set(vids))
    extra = [a for a in raw_assets if a not in RAW_ASSETS]
    if extra:
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            need = sum(ex.map(head_bytes, [f"{CDN}/raw/{FOLD}/{v}/{a}.zip" for v in vids for a in extra]))
        on_disk = sum(f.stat().st_size for f in raw_root.rglob("*") if f.is_file())
        print(f"[{utc_now()}] extra raw assets {extra}: {need / 1e9:.2f} GB; raw root now {on_disk / 1e9:.2f} GB", flush=True)
        budget = sel.get("budget_bytes", BUDGET_BYTES)
        if on_disk + need > budget:
            raise SystemExit(f"extra assets would exceed the {budget / 1e9:.0f} GB budget")
    print(f"[{utc_now()}] free {free / 1e12:.2f} TB, need <= {need / 1e9:.1f} GB for {len(vids)} videos", flush=True)
    if free - 2 * need < MIN_FREE_BYTES:
        raise SystemExit("free space would drop below 700 GB; stop (rule 2)")
    commit = sel["official_repo_commit"]
    failures = 0
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(download_video, raw_root, v, commit, args.keep_zip, raw_assets): v for v in vids}
        for fut in cf.as_completed(futs):
            try:
                for m in fut.result():
                    print(f"[{utc_now()}] {futs[fut]} {m}", flush=True)
            except Exception as e:  # report and continue with the others
                failures += 1
                print(f"[{utc_now()}] FAIL {futs[fut]}: {e!r}", flush=True)
    if failures:
        raise SystemExit(f"{failures} videos failed")
    print(f"[{utc_now()}] all {len(vids)} videos done; free now {shutil.disk_usage(raw_root).free / 1e12:.2f} TB", flush=True)


def cmd_verify(args) -> None:
    raw_root = Path(args.raw_root)
    bad = n = 0
    for man in sorted((raw_root / "_receipts" / "manifests").glob("*.members.json.gz")):
        m = json.load(gzip.open(man, "rt"))
        base = Path(m["extracted_to"])
        for name, size, crc in m["members"]:
            p = base / name
            n += 1
            if not p.is_file() or p.stat().st_size != size or f"{crc32_file(p):08x}" != crc:
                bad += 1
                print(f"MISMATCH {p}")
    print(f"checked {n} files, {bad} mismatches")
    if bad:
        raise SystemExit(1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("metadata", "select", "download", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
        if name == "select":
            sp.add_argument("--k", type=int, default=30)
            sp.add_argument("--budget-bytes", type=int, default=BUDGET_BYTES)
            sp.add_argument("--omni3d-test", default=str(WORKSPACE / "data" / "wilddet3d_full" / "omni3d" / "annotations" / "ARKitScenes_test.json"))
        if name == "download":
            sp.add_argument("--jobs", type=int, default=4)
            sp.add_argument("--only", nargs="*")
            sp.add_argument("--keep-zip", action="store_true")
            sp.add_argument("--raw-assets", nargs="+", default=list(RAW_ASSETS),
                            choices=["vga_wide", "vga_wide_intrinsics", "lowres_depth", "confidence"])
    args = p.parse_args(argv)
    {"metadata": cmd_metadata, "select": cmd_select, "download": cmd_download, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
