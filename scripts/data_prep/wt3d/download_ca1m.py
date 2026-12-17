"""Download a deterministic CA-1M (Cubify Anything) validation subset.

Phase 1 of docs/TRACK3D_DATA_ACQUISITION.md for ``<name> = ca1m``.

Official source only: the per-capture WebDataset tars listed in ``data/val.txt``
of the official repository (github.com/apple/ml-cubifyanything, now served from
github.com/apple-aiml-research/ml-cubifyanything), hosted on Apple's CDN
``https://ml-site.cdn-apple.com/datasets/ca1m/val/ca1m-val-<video_id>.tar``.
Data license: CC BY-NC-ND 4.0 (``data/LICENSE_DATA`` in that repository).

Every capture is ONE tar that contains all modalities (RGB, ARKit depth, laser
GT depth, K, poses, per-frame boxes, world boxes); the tars are kept unmodified
(official layout) under ``<raw_root>/val/``.

Sub-commands (run in order; each is idempotent):

  list      HEAD every URL of data/val.txt  -> _receipts/val_listing.json
  select    deterministic subset            -> _receipts/selection.json
            (``--all``: the complete val split, the current benchmark setting)
  download  fetch the selected tars (resumable, size + sha256 checked)
            -> val/ca1m-val-<id>.tar and _receipts/ca1m-val-<id>.tar.json
  verify    re-hash every downloaded tar and compare with its receipt

Selection rules (written into selection.json):

* ``select --all`` (current): every capture of data/val.txt
  (N = 107), sorted numerically; must fit ``--budget-bytes``.
* ``select --k K`` (the original phase-1 subset): sort all val video ids
  numerically, take ``idx_i = round(i * (N - 1) / (K - 1))`` for i = 0..K-1
  (evenly spaced, first and last included).  K = 15 by default; if the selected
  tars exceed the byte budget, K is reduced one at a time (never below 8).

A new selection keeps a compact record of each superseded one (rule, K,
indices, video ids; no per-capture urls / bytes) under ``previous_selections``
and archives the superseded file verbatim as
``_receipts/selection_<created_utc>.json``.

Only the Python standard library is used (plus ``curl`` for the transfer).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

LICENSE = (
    "CC BY-NC-ND 4.0 (Attribution-NonCommercial-NoDerivatives 4.0 International); "
    "data/LICENSE_DATA in github.com/apple-aiml-research/ml-cubifyanything"
)
URL_RE = re.compile(
    r"^https://ml-site\.cdn-apple\.com/datasets/ca1m/val/ca1m-val-(\d+)\.tar$"
)
DEFAULT_RAW_ROOT = str(
    Path(os.environ.get("WT3D_ROOT") or Path(os.environ.get("WT3D_WORKSPACE")
                                             or Path(__file__).resolve().parents[3])/"data"/"wt3d")/"raw"/"ca1m"
)
BUDGET_BYTES = 80 * 10**9  # TRACK3D_DATA_ACQUISITION.md section 4
MIN_K = 8
# Stop when the filesystem that receives the data would drop below 700 GB free. The rule is applied to
# whichever filesystem the (symlink-resolved) download directory lives on (WT3D_ROOT/raw/ca1m may be a
# symlink to another filesystem).
FREE_FLOOR_BYTES = 700 * 10**9


def receiving_fs(path: Path) -> tuple[Path, int]:
    """(resolved directory, free bytes) of the filesystem that actually receives writes to ``path``.

    ``path`` is resolved through symlinks first (``WT3D_ROOT/raw/ca1m`` may point to another
    filesystem); a missing directory is measured at its nearest existing ancestor.
    """
    target = Path(os.path.realpath(path))
    probe = target
    while not probe.exists():
        probe = probe.parent
    return target, shutil.disk_usage(probe).free


def check_free(path: Path, need_bytes: int, what: str) -> None:
    """Raise if writing ``need_bytes`` under ``path`` would leave < FREE_FLOOR_BYTES on its filesystem."""
    target, free = receiving_fs(path)
    if free - need_bytes < FREE_FLOOR_BYTES:
        raise RuntimeError(
            f"{what}: {target} has {free / 1e9:.0f} GB free; writing {need_bytes / 1e9:.1f} GB would "
            f"drop it below the {FREE_FLOOR_BYTES / 1e9:.0f} GB floor (rule 2); stop"
        )


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def official_repo(raw_root: Path) -> Path:
    return raw_root / "_official_code" / "ml-cubifyanything"


def repo_commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def read_val_urls(raw_root: Path) -> list[str]:
    urls = []
    with open(official_repo(raw_root) / "data" / "val.txt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if not URL_RE.match(line):
                raise ValueError(f"unexpected URL in val.txt: {line!r}")
            urls.append(line)
    if len(set(urls)) != len(urls):
        raise ValueError("duplicate URLs in val.txt")
    return urls


def head(url: str, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        hdr = {k.lower(): v for k, v in r.headers.items()}
        return {
            "url": url,
            "status": r.status,
            "bytes": int(hdr["content-length"]),
            "etag": hdr.get("etag"),
            "last_modified": hdr.get("last-modified"),
            "content_type": hdr.get("content-type"),
        }


def cmd_list(args) -> None:
    raw_root = Path(args.raw_root)
    urls = read_val_urls(raw_root)
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(head, urls))
    rows.sort(key=lambda r: int(URL_RE.match(r["url"]).group(1)))
    for r in rows:
        r["video_id"] = URL_RE.match(r["url"]).group(1)
    out = {
        "source_list": "data/val.txt",
        "official_repo": "https://github.com/apple-aiml-research/ml-cubifyanything",
        "official_repo_commit": repo_commit(official_repo(raw_root)),
        "retrieved_utc": utc_now(),
        "num_captures": len(rows),
        "total_bytes": sum(r["bytes"] for r in rows),
        "captures": rows,
    }
    write_json(raw_root / "_receipts" / "val_listing.json", out)
    sizes = sorted(r["bytes"] for r in rows)
    print(
        f"{len(rows)} val captures, total {out['total_bytes'] / 1e9:.1f} GB, "
        f"min {sizes[0] / 1e9:.2f} median {sizes[len(sizes) // 2] / 1e9:.2f} "
        f"max {sizes[-1] / 1e9:.2f} GB"
    )


def evenly_spaced(n: int, k: int) -> list[int]:
    if k == 1:
        return [0]
    return [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def select_rows(rows: list[dict], k: int | None, budget_bytes: int) -> dict:
    """Deterministic selection from the listing rows. ``k=None`` = all captures."""
    rows = sorted(rows, key=lambda r: int(r["video_id"]))
    n = len(rows)
    if k is None:
        idx = list(range(n))
        total = sum(r["bytes"] for r in rows)
        if total > budget_bytes:
            raise SystemExit(f"all {n} captures need {total / 1e9:.1f} GB > budget")
        rule = (
            f"all captures of data/val.txt (N={n}), video ids sorted numerically; "
            f"must fit {budget_bytes / 1e9:.0f} GB"
        )
    else:
        k0 = k
        while True:
            idx = evenly_spaced(n, k)
            total = sum(rows[i]["bytes"] for i in idx)
            if total <= budget_bytes or k <= MIN_K:
                break
            k -= 1
        if total > budget_bytes:
            raise SystemExit(f"even K={k} selection needs {total / 1e9:.1f} GB > budget")
        rule = (
            "sort all video ids of data/val.txt numerically; take indices "
            "round(i*(N-1)/(K-1)), i=0..K-1 (evenly spaced, first and last "
            f"included); K starts at {k0} and is reduced by one while the "
            f"selected tars exceed {budget_bytes / 1e9:.0f} GB (K >= {MIN_K})"
        )
    chosen = [rows[i] for i in idx]
    return {
        "dataset": "ca1m",
        "split": "val",
        "mode": "all" if k is None else "evenly_spaced",
        "rule": rule,
        "num_val_captures": n,
        "k": len(chosen),
        "indices": idx,
        "video_ids": [r["video_id"] for r in chosen],
        "urls": [r["url"] for r in chosen],
        "bytes": [r["bytes"] for r in chosen],
        "total_bytes": total,
        "all_sorted_video_ids": [r["video_id"] for r in rows],
        # complete official val capture list, read by wilddet3d.wt3d.heldout so that training
        # excludes the whole CA-1M val split (whatever subset the benchmark selects)
        "official_heldout_ids": [r["video_id"] for r in rows],
    }


def history_entry(old: dict, superseded_utc: str, archived_as: str) -> dict:
    """Compact record of a superseded selection (no per-capture urls / bytes)."""
    keep = ("mode", "rule", "official_repo_commit", "num_val_captures", "k", "indices",
            "video_ids", "total_bytes", "created_utc")
    entry = {key: old[key] for key in keep if key in old}
    entry.setdefault("mode", "evenly_spaced")
    entry.update(superseded_utc=superseded_utc, archived_as=archived_as)
    return entry


def same_selection(old: dict, new: dict) -> bool:
    """Same captures chosen the same way. The byte budget (part of ``rule``) is deliberately
    ignored: a budget change that selects the same captures is not a new selection."""
    return (old.get("mode", "evenly_spaced") == new["mode"]
            and old.get("video_ids") == new["video_ids"])


def cmd_select(args) -> None:
    raw_root = Path(args.raw_root)
    receipts = raw_root / "_receipts"
    listing = json.load(open(receipts / "val_listing.json"))
    sel = select_rows(listing["captures"], None if args.all else args.k, args.budget_bytes)
    now = utc_now()
    sel = {**sel, "official_repo_commit": listing["official_repo_commit"], "created_utc": now}
    path = receipts / "selection.json"
    history = []
    if path.exists():
        old = json.load(open(path))
        if same_selection(old, sel):  # keep the old record (its rule text names the old budget)
            missing = {key: v for key, v in sel.items() if key not in old}
            if missing:  # same selection, new bookkeeping keys: add them, keep the rest as is
                write_json(path, {**old, **missing, "updated_utc": now})
            print(f"selection unchanged (K={sel['k']}); keep {path}"
                  + (f", added {sorted(missing)}" if missing else ""))
            return
        history = list(old.get("previous_selections", []))
        stamp = old.get("created_utc", now).replace(":", "").replace("-", "")
        archive = receipts / f"selection_{stamp}.json"
        if not archive.exists():
            write_json(archive, old)
        history.append(history_entry(old, now, archive.name))
    sel["previous_selections"] = history
    write_json(path, sel)
    print(f"selected K={sel['k']} captures, {sel['total_bytes'] / 1e9:.2f} GB "
          f"({len(history)} previous selection(s) recorded)")


def download_one(url: str, expected_bytes: int, raw_root: Path, commit: str) -> str:
    vid = URL_RE.match(url).group(1)
    name = f"ca1m-val-{vid}.tar"
    dst = raw_root / "val" / name
    receipt_path = raw_root / "_receipts" / f"{name}.json"
    if dst.exists() and receipt_path.exists():
        rec = json.load(open(receipt_path))
        if rec.get("bytes") == dst.stat().st_size == expected_bytes:
            return f"skip {name} (receipt present)"
    part = dst.with_suffix(".tar.part")
    if not dst.exists():
        check_free(dst.parent, expected_bytes, name)  # other jobs share the filesystem: re-check per file
        cmd = [
            "curl", "-fSL", "--retry", "8", "--retry-delay", "10",
            "--retry-all-errors", "--connect-timeout", "60",
            "-C", "-", "-o", str(part), "-s", "-S", url,
        ]
        subprocess.run(cmd, check=True)
        got = part.stat().st_size
        if got != expected_bytes:
            raise RuntimeError(f"{name}: got {got} bytes, expected {expected_bytes}")
        os.replace(part, dst)
    got = dst.stat().st_size
    if got != expected_bytes:
        raise RuntimeError(f"{name}: on-disk {got} bytes, expected {expected_bytes}")
    digest = sha256_file(dst)
    rec = {
        "url": url,
        "bytes": got,
        "sha256": digest,
        "license": LICENSE,
        "retrieved_utc": utc_now(),
        "local_path": str(dst),
        "source_list": f"data/val.txt @ apple-aiml-research/ml-cubifyanything {commit}",
    }
    write_json(receipt_path, rec)
    return f"ok {name} {got / 1e9:.2f} GB sha256={digest[:16]}"


def cmd_download(args) -> None:
    raw_root = Path(args.raw_root)
    sel = json.load(open(raw_root / "_receipts" / "selection.json"))
    (raw_root / "val").mkdir(parents=True, exist_ok=True)
    target, free = receiving_fs(raw_root / "val")
    need = sum(b for u, b in zip(sel["urls"], sel["bytes"])
               if not (raw_root / "val" / f"ca1m-val-{URL_RE.match(u).group(1)}.tar").exists())
    print(f"[{utc_now()}] {target}: free {free / 1e12:.2f} TB, still to download {need / 1e9:.1f} GB "
          f"(selection {sum(sel['bytes']) / 1e9:.1f} GB)")
    try:
        check_free(raw_root / "val", need, "download")
    except RuntimeError as error:
        raise SystemExit(str(error))
    with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {
            ex.submit(download_one, u, b, raw_root, sel["official_repo_commit"]): u
            for u, b in zip(sel["urls"], sel["bytes"])
        }
        failures = 0
        for fut in cf.as_completed(futs):
            try:
                print(f"[{utc_now()}] {fut.result()}", flush=True)
            except Exception as e:  # report and continue with the others
                failures += 1
                print(f"[{utc_now()}] FAIL {futs[fut]}: {e!r}", flush=True)
    if failures:
        raise SystemExit(f"{failures} downloads failed")
    print(f"[{utc_now()}] all {len(sel['urls'])} downloads done")


def cmd_verify(args) -> None:
    raw_root = Path(args.raw_root)
    sel = json.load(open(raw_root / "_receipts" / "selection.json"))
    bad = 0
    for vid in sel["video_ids"]:
        name = f"ca1m-val-{vid}.tar"
        rec = json.load(open(raw_root / "_receipts" / f"{name}.json"))
        digest = sha256_file(raw_root / "val" / name)
        ok = digest == rec["sha256"]
        bad += not ok
        print(f"{name} {'OK' if ok else 'MISMATCH'} {digest[:16]}")
    if bad:
        raise SystemExit(f"{bad} sha256 mismatches")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "select", "download", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
        if name == "select":
            sp.add_argument("--all", action="store_true", help="select every val capture")
            sp.add_argument("--k", type=int, default=15)
            sp.add_argument("--budget-bytes", type=int, default=BUDGET_BYTES)
        if name == "download":
            sp.add_argument("--jobs", type=int, default=3)
    args = p.parse_args(argv)
    {"list": cmd_list, "select": cmd_select, "download": cmd_download, "verify": cmd_verify}[
        args.cmd
    ](args)


if __name__ == "__main__":
    sys.exit(main())
