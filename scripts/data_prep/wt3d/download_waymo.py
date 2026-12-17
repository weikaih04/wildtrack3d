#!/usr/bin/env python
"""Stage the Waymo Open Dataset v2 validation split into ``WT3D_ROOT/raw/waymo`` (phase 1, no network access).

Waymo requires a registered account and forbids redistribution; the user downloaded the official v2
parquet components with their own account (``gs://waymo_open_dataset_v_2_0_0``). This script only COPIES
the user's files (original bytes) into the benchmark layout and writes receipts:

  raw/waymo/validation/<component>/<segment>.parquet     official v2 layout
      camera_image                 slimmed by slim_waymo_v2_camera.py (cameras 1-3, even frames, original
                                   JPEG bytes; rows are filtered, so the parquet file is a re-write)
      camera_calibration, camera_box, camera_to_lidar_box_association, lidar_box, projected_lidar_box,
      vehicle_pose                 byte-identical copies of the official files
  raw/waymo/lidar_depth_camz_v2/validation/<segment>.tar  LiDAR camera-Z depth (waymo_lidar_depth.py)
  raw/waymo/_receipts/validation_<segment>.json           bytes + sha256 of every staged file + its source
  raw/waymo/_receipts/selection.json                      selection rule, segments, official_heldout_ids

Selection: all 202 validation segments x cameras FRONT, FRONT_LEFT, FRONT_RIGHT (fits the 60 GB budget).

Run:  python scripts/data_prep/wt3d/download_waymo.py --workers 8
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WT3D_ROOT = Path(os.environ.get('WT3D_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'wt3d')
RAW_ROOT = Path(os.environ.get('WT3D_RAW_ROOT') or Path(os.environ.get('WT3D_WORKSPACE') or Path(__file__).resolve().parents[3])/'data'/'raw')   # raw downloads and slim stores
SLIM = RAW_ROOT / "waymo_v2_video" / "slim"                        # slim_waymo_v2_camera.py output
LIDAR_RAW = RAW_ROOT / "waymo_lidar_raw"                           # official LiDAR components (vehicle_pose ...)
DEPTH = RAW_ROOT / "waymo_v2_video" / "lidar_depth_camz_v2"        # waymo_lidar_depth.py output
SPLIT = "validation"
SLIM_COMPONENTS = ("camera_image", "camera_calibration", "camera_box", "camera_to_lidar_box_association",
                   "lidar_box", "projected_lidar_box")
LIDAR_COMPONENTS = ("vehicle_pose",)
CAMERAS = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT")
LICENSE = ("Waymo Open Dataset License Agreement for Non-Commercial Use (https://waymo.com/open/terms); "
           "no redistribution; downloaded with the user's own registered account")
MIN_FREE_GB = 700


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stage_segment(args):
    segment, wt3d_root = args
    raw = Path(wt3d_root) / "raw" / "waymo"
    sources = [(SLIM / SPLIT / c / f"{segment}.parquet", raw / SPLIT / c / f"{segment}.parquet", c) for c in SLIM_COMPONENTS]
    sources += [(LIDAR_RAW / SPLIT / c / f"{segment}.parquet", raw / SPLIT / c / f"{segment}.parquet", c)
                for c in LIDAR_COMPONENTS]
    sources.append((DEPTH / SPLIT / f"{segment}.tar", raw / "lidar_depth_camz_v2" / SPLIT / f"{segment}.tar",
                    "lidar_depth_camz_v2"))
    files = []
    for src, dst, comp in sources:
        src_sha = sha256(src)
        if not (dst.is_file() and dst.stat().st_size == src.stat().st_size and sha256(dst) == src_sha):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
        dst_sha = sha256(dst)
        if dst_sha != src_sha:
            raise RuntimeError(f"copy mismatch {dst}")
        entry = dict(path=str(dst.relative_to(wt3d_root)), component=comp, bytes=dst.stat().st_size, sha256=dst_sha,
                     source=str(src))
        ok = Path(str(src) + ".ok")
        if comp == "camera_image" and ok.is_file():
            entry["slim_record"] = json.loads(ok.read_text())  # rows / frames in and out, bytes of the official file
        files.append(entry)
    receipt = dict(segment=segment, split=SPLIT, license=LICENSE,
                   url=f"gs://waymo_open_dataset_v_2_0_0/{SPLIT}/<component>/{segment}.parquet (downloaded by the user)",
                   retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                   files=files)
    path = raw / "_receipts" / f"{SPLIT}_{segment}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=1))
    return segment, sum(f["bytes"] for f in files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", "--bench", type=Path, default=WT3D_ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    free_gb = shutil.disk_usage(a.root).free / 1e9
    if free_gb < MIN_FREE_GB + 35:
        raise SystemExit(f"only {free_gb:.0f} GB free under {a.root}; the guard is {MIN_FREE_GB} GB")
    segments = sorted(p.name[:-8] for p in (SLIM / SPLIT / "camera_image").glob("*.parquet"))
    for comp in SLIM_COMPONENTS[1:]:
        assert sorted(p.name[:-8] for p in (SLIM / SPLIT / comp).glob("*.parquet")) == segments, comp
    assert sorted(p.name[:-4] for p in (DEPTH / SPLIT).glob("*.tar")) == segments, "depth tars"
    assert sorted(p.name[:-8] for p in (LIDAR_RAW / SPLIT / "vehicle_pose").glob("*.parquet")) == segments
    selected = segments[: a.limit] if a.limit else segments
    raw = a.root / "raw" / "waymo"
    total = 0
    with ProcessPoolExecutor(min(a.workers, 8)) as pool:
        for k, (seg, nbytes) in enumerate(pool.map(stage_segment, [(s, str(a.root)) for s in selected])):
            total += nbytes
            print(f"{k + 1}/{len(selected)} {seg} {nbytes / 1e6:.0f} MB", flush=True)
            if shutil.disk_usage(a.root).free / 1e9 < MIN_FREE_GB:
                raise SystemExit(f"disk guard: < 700 GB free under {a.root}, stopping")
    selection = dict(
        dataset="waymo", split=SPLIT, version="Waymo Open Dataset v2.0.0 (perception, parquet)",
        rule=("all validation segments (sorted segment names) x cameras FRONT, FRONT_LEFT, FRONT_RIGHT; frames = the "
              "even frames of each segment (5 Hz) kept by slim_waymo_v2_camera.py; no subsetting (fits the 60 GB budget)"),
        N=len(segments), K=len(selected), cameras=list(CAMERAS), segments=selected,
        official_heldout_ids=segments,
        official_heldout_ids_note=("key.segment_context_name of every Waymo v2 validation segment (the whole split is "
                                   "held out from Waymo training; WildDet3D trains on Waymo 'training' only)"),
        bytes=total, license=LICENSE,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    (raw / "_receipts" / "selection.json").write_text(json.dumps(selection, indent=1))
    print(json.dumps({k: v for k, v in selection.items() if k not in ("segments", "official_heldout_ids")}, indent=1))


if __name__ == "__main__":
    main()
