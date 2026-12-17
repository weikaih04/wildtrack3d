#!/usr/bin/env python
"""Download a deterministic Argoverse 2 Sensor validation subset (phase 1, ``<name> = argoverse2``).

See docs/TRACK3D_DATA_ACQUISITION.md. Official source only: the public AV2 bucket
``s3://argoverse/datasets/av2/sensor/`` read with ``aws s3 ... --no-sign-request`` (the
official user guide says no AWS account is needed). Data license: CC BY-NC-SA 4.0
(https://www.argoverse.org/about.html, "Terms of Use"); av2-api code: MIT.

Per selected log only these files are fetched, in the official layout
``<raw_root>/sensor/val/<log_id>/...``:

  annotations.feather
  city_SE3_egovehicle.feather
  calibration/intrinsics.feather
  calibration/egovehicle_SE3_sensor.feather
  sensors/cameras/ring_front_center/<timestamp_ns>.jpg
  sensors/lidar/<timestamp_ns>.feather

Sub-commands (run in order; each is idempotent):

  list      list all val log ids on S3 and fetch the license page -> _receipts/val_listing.json,
            _receipts/license.json
  select    deterministic subset                                  -> _receipts/selection.json
  download  per-log S3 listing, ``aws s3 sync`` with include filters, then size + MD5 (= S3 ETag,
            all objects are single-part) + SHA256 checks          -> _receipts/val_<log_id>.json,
            _receipts/download_summary.json
  verify    re-hash every file and compare with its receipt

Selection rule (also written into selection.json): sort the val log ids (string order), then take
``idx_i = i * N // K`` for i = 0..K-1 (evenly spaced, starts at the first id), K = 15.

Only the Python standard library and the aws CLI are used.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

AWS = os.environ.get("AWS_CLI", "/usr/local/bin/aws")
BUCKET = "argoverse"
SPLIT = "val"
S3_PREFIX = f"datasets/av2/sensor/{SPLIT}/"
LICENSE = ("CC BY-NC-SA 4.0 (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 "
           "International) for data and documentation, per the Argoverse Terms of Use "
           "(https://www.argoverse.org/about.html, last updated 2021-08-02); av2-api code is MIT")
LICENSE_URL = "https://www.argoverse.org/about.html"
DEFAULT_RAW_ROOT = str(Path(os.environ.get("WT3D_ROOT") or Path(os.environ.get("WT3D_WORKSPACE") or Path(__file__).resolve().parents[3]) / "data" / "wt3d") / "raw" / "argoverse2")
BUDGET_BYTES = 40 * 10**9  # TRACK3D_DATA_ACQUISITION.md section 4
MIN_FREE_BYTES = 700 * 10**9  # TRACK3D_DATA_ACQUISITION.md section 2.2
EXPECTED_NUM_VAL_LOGS = 150  # av2-api src/av2/datasets/sensor/splits.py VAL (v0.3.6)
K_DEFAULT = 15
LOG_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
KEEP_RE = re.compile(
    r"^(annotations\.feather|city_SE3_egovehicle\.feather|"
    r"calibration/intrinsics\.feather|calibration/egovehicle_SE3_sensor\.feather|"
    r"sensors/cameras/ring_front_center/\d+\.jpg|sensors/lidar/\d+\.feather)$")
SYNC_FILTERS = ["--exclude", "*",
                "--include", "annotations.feather",
                "--include", "city_SE3_egovehicle.feather",
                "--include", "calibration/intrinsics.feather",
                "--include", "calibration/egovehicle_SE3_sensor.feather",
                "--include", "sensors/cameras/ring_front_center/*.jpg",
                "--include", "sensors/lidar/*.feather"]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*args) -> None:
    print(f"[{utc_now()}]", *args, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def hash_file(path: Path, chunk: int = 1 << 22) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            sha.update(b)
            md5.update(b)
    return sha.hexdigest(), md5.hexdigest()


def aws(*args: str, capture: bool = True) -> str:
    cmd = [AWS, *args, "--no-sign-request"]
    res = subprocess.run(cmd, capture_output=capture, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({res.returncode}): {res.stderr[-2000:]}")
    return res.stdout


def free_bytes(path: Path) -> int:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def check_disk(root: Path) -> None:
    free = free_bytes(root)
    log(f"free space on {root}: {free / 1e9:.1f} GB")
    if free < MIN_FREE_BYTES:
        sys.exit(f"STOP: only {free / 1e9:.1f} GB free (< 700 GB rule); not downloading")


def cmd_list(args) -> None:
    root = Path(args.root)
    out = aws("s3", "ls", f"s3://{BUCKET}/{S3_PREFIX}")
    ids = sorted(m.group(1) for m in re.finditer(r"PRE ([^/\s]+)/", out))
    bad = [x for x in ids if not LOG_ID_RE.match(x)]
    if bad:
        raise RuntimeError(f"unexpected prefixes under {S3_PREFIX}: {bad[:5]}")
    if len(ids) != EXPECTED_NUM_VAL_LOGS:
        raise RuntimeError(f"expected {EXPECTED_NUM_VAL_LOGS} val logs, found {len(ids)}")
    joined = "\n".join(ids) + "\n"
    write_json(root / "_receipts" / "val_listing.json", {
        "source": f"s3://{BUCKET}/{S3_PREFIX}", "access": "aws s3 ls --no-sign-request",
        "retrieved_utc": utc_now(), "num_logs": len(ids),
        "sha256_of_sorted_ids_newline_joined": hashlib.sha256(joined.encode()).hexdigest(),
        "note": ("identical to the 150-id VAL tuple of av2-api src/av2/datasets/sensor/splits.py "
                 "(v0.3.6, commit b7321d1) and to 3D-MOOD scripts/argoverse/split.py VAL"),
        "log_ids": ids})
    log(f"listed {len(ids)} val logs")
    # License page receipt (the page itself is the official statement of terms).
    with urllib.request.urlopen(LICENSE_URL, timeout=60) as r:
        page = r.read()
    text = html.unescape(re.sub(r"<[^>]+>", " ", page.decode("utf-8", "replace")))
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"License - Data and Documentation[.\s]*(.*?CC BY-NC-SA 4\.0[^.]*\.)", text)
    m2 = re.search(r"These Terms of Use were last updated ([A-Za-z]+ \d+, \d{4})", text)
    write_json(root / "_receipts" / "license.json", {
        "url": LICENSE_URL, "bytes": len(page), "sha256": hashlib.sha256(page).hexdigest(),
        "retrieved_utc": utc_now(), "license": LICENSE,
        "terms_last_updated": m2.group(1) if m2 else None,
        "quoted_data_license": m.group(1).strip() if m else None,
        "note": ("No account, form or click-through is required (public S3, --no-sign-request); the "
                 "Terms of Use apply on use: non-commercial only, attribution, share-alike.")})
    log("license receipt written:", (m.group(1).strip() if m else "PATTERN NOT FOUND"))


def cmd_select(args) -> None:
    root = Path(args.root)
    listing = json.loads((root / "_receipts" / "val_listing.json").read_text())
    ids = listing["log_ids"]
    n, k = len(ids), args.k
    idx = [i * n // k for i in range(k)]
    write_json(root / "_receipts" / "selection.json", {
        "dataset": "argoverse2", "split": SPLIT, "gt": "public val annotations (10 Hz cuboids)",
        "rule": "sorted(val log ids, string order); take idx_i = i * N // K for i = 0..K-1",
        "N": n, "K": k, "indices": idx, "log_ids": [ids[i] for i in idx],
        "listing_sha256": listing["sha256_of_sorted_ids_newline_joined"],
        "camera": "ring_front_center",
        "files_per_log": ["annotations.feather", "city_SE3_egovehicle.feather",
                          "calibration/intrinsics.feather",
                          "calibration/egovehicle_SE3_sensor.feather",
                          "sensors/cameras/ring_front_center/*.jpg", "sensors/lidar/*.feather"],
        "created_utc": utc_now()})
    log(f"selected {k} of {n}: indices {idx}")


def list_log_objects(log_id: str) -> list[dict]:
    out = aws("s3api", "list-objects-v2", "--bucket", BUCKET,
              "--prefix", f"{S3_PREFIX}{log_id}/", "--output", "json")
    objs = json.loads(out).get("Contents", [])
    keep = []
    for o in objs:
        rel = o["Key"][len(S3_PREFIX) + len(log_id) + 1:]
        if KEEP_RE.match(rel):
            keep.append({"rel": rel, "key": o["Key"], "bytes": int(o["Size"]),
                         "etag": o["ETag"].strip('"'), "last_modified": o["LastModified"]})
    return sorted(keep, key=lambda x: x["rel"])


def download_log(root: Path, log_id: str, retries: int = 3) -> dict:
    dst = root / "sensor" / SPLIT / log_id
    dst.mkdir(parents=True, exist_ok=True)
    objs = list_log_objects(log_id)
    names = {o["rel"] for o in objs}
    for req in ("annotations.feather", "city_SE3_egovehicle.feather",
                "calibration/intrinsics.feather", "calibration/egovehicle_SE3_sensor.feather"):
        if req not in names:
            raise RuntimeError(f"{log_id}: {req} missing on S3")
    log(f"{log_id}: {len(objs)} objects, {sum(o['bytes'] for o in objs) / 1e9:.3f} GB")
    aws("s3", "sync", f"s3://{BUCKET}/{S3_PREFIX}{log_id}/", str(dst), *SYNC_FILTERS,
        "--only-show-errors")
    files = []
    for o in objs:
        path = dst / o["rel"]
        for attempt in range(retries + 1):
            ok = path.is_file() and path.stat().st_size == o["bytes"]
            if ok:
                sha, md5 = hash_file(path)
                ok = "-" in o["etag"] or md5 == o["etag"]
            if ok:
                break
            if attempt == retries:
                raise RuntimeError(f"{log_id}/{o['rel']}: size/MD5 mismatch after {retries} retries")
            log(f"{log_id}/{o['rel']}: re-downloading (attempt {attempt + 1})")
            aws("s3", "cp", f"s3://{BUCKET}/{o['key']}", str(path), "--only-show-errors")
        files.append({"path": str(path.relative_to(root)), "url": f"s3://{BUCKET}/{o['key']}",
                      "bytes": o["bytes"], "sha256": sha, "md5": md5, "s3_etag": o["etag"],
                      "s3_last_modified": o["last_modified"]})
    extra = sorted(str(p.relative_to(dst)) for p in dst.rglob("*")
                   if p.is_file() and str(p.relative_to(dst)) not in names)
    if extra:
        raise RuntimeError(f"{log_id}: unexpected local files {extra[:5]}")
    n_img = sum(f["path"].endswith(".jpg") for f in files)
    n_lidar = sum("/sensors/lidar/" in f["path"] for f in files)
    receipt = {"dataset": "argoverse2", "split": SPLIT, "log_id": log_id,
               "source": f"s3://{BUCKET}/{S3_PREFIX}{log_id}/",
               "access": "aws s3 sync --no-sign-request (public bucket, no account)",
               "license": LICENSE, "retrieved_utc": utc_now(), "num_files": len(files),
               "num_ring_front_center_jpg": n_img, "num_lidar_sweeps": n_lidar,
               "bytes": sum(f["bytes"] for f in files),
               "checks": "local size == S3 Size and local MD5 == S3 ETag for every file",
               "files": files}
    write_json(root / "_receipts" / f"val_{log_id}.json", receipt)
    log(f"{log_id}: done, {n_img} images, {n_lidar} sweeps, {receipt['bytes'] / 1e9:.3f} GB")
    return {k: receipt[k] for k in ("log_id", "num_files", "num_ring_front_center_jpg",
                                    "num_lidar_sweeps", "bytes", "retrieved_utc")}


def cmd_download(args) -> None:
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if shutil.which(AWS) is None and not Path(AWS).exists():
        sys.exit(f"aws CLI not found at {AWS}")
    check_disk(root)
    sel = json.loads((root / "_receipts" / "selection.json").read_text())
    planned = 0
    for log_id in sel["log_ids"]:
        planned += sum(o["bytes"] for o in list_log_objects(log_id))
    log(f"planned download: {planned / 1e9:.2f} GB for {len(sel['log_ids'])} logs "
        f"(budget {BUDGET_BYTES / 1e9:.0f} GB)")
    if planned > BUDGET_BYTES:
        sys.exit("STOP: selection exceeds the 40 GB budget")
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda lid: download_log(root, lid), sel["log_ids"]))
    write_json(root / "_receipts" / "download_summary.json", {
        "dataset": "argoverse2", "split": SPLIT, "license": LICENSE, "finished_utc": utc_now(),
        "num_logs": len(results), "bytes": sum(r["bytes"] for r in results),
        "num_files": sum(r["num_files"] for r in results),
        "num_ring_front_center_jpg": sum(r["num_ring_front_center_jpg"] for r in results),
        "num_lidar_sweeps": sum(r["num_lidar_sweeps"] for r in results), "logs": results})
    check_disk(root)
    log("download complete")


def cmd_verify(args) -> None:
    root = Path(args.root)
    sel = json.loads((root / "_receipts" / "selection.json").read_text())
    bad = 0
    for log_id in sel["log_ids"]:
        rec = json.loads((root / "_receipts" / f"val_{log_id}.json").read_text())
        for f in rec["files"]:
            p = root / f["path"]
            if not p.is_file() or p.stat().st_size != f["bytes"] or hash_file(p)[0] != f["sha256"]:
                bad += 1
                log("MISMATCH", f["path"])
        log(f"{log_id}: {rec['num_files']} files checked")
    log("verify:", "OK" if bad == 0 else f"{bad} mismatches")
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=["list", "select", "download", "verify"])
    ap.add_argument("--root", default=DEFAULT_RAW_ROOT)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--workers", type=int, default=4, help="parallel logs (each aws sync uses threads)")
    args = ap.parse_args()
    {"list": cmd_list, "select": cmd_select, "download": cmd_download, "verify": cmd_verify}[
        args.command](args)


if __name__ == "__main__":
    main()
