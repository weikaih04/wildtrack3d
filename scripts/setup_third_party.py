#!/usr/bin/env python3
"""Initialize pinned dependencies and apply the recorded patch series."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(path, *args, env=None):
    return subprocess.check_output(
        ["git", "-C", str(path), *args], env=env
    )


def prepare(name, spec, check_only):
    import os

    path = ROOT / spec["path"]
    base = spec["commit"]
    # Do not let submodule update silently replace a developer's checkout.
    if not (path / ".git").exists():
        if check_only:
            raise RuntimeError(f"{name}: submodule is not initialized")
        git(ROOT, "submodule", "update", "--init", "--recursive", "--", spec["path"])
    head = git(path, "rev-parse", "HEAD").decode().strip()
    if head != base:
        raise RuntimeError(f"{name}: expected pinned commit {base}, found {head}")
    patches = [ROOT / p for p in spec["patches"]]
    # Build the expected tree in a temporary index, without changing the checkout.
    with tempfile.TemporaryDirectory(prefix="wildtrack3d-patches-") as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(tmp) / "index"))
        git(path, "read-tree", base, env=env)
        for patch in patches:
            git(path, "apply", "--cached", str(patch), env=env)
        expected = git(path, "write-tree", env=env).decode().strip()
    staged = git(path, "diff", "--cached", "--name-only")
    if staged:
        raise RuntimeError(f"{name}: staged changes present; leave them untouched")
    # This comparison includes both modifications and tracked-file deletions.
    if not git(path, "diff", expected, "--"):
        print(f"{name}: pinned base + patches verified")
        return
    if check_only:
        raise RuntimeError(f"{name}: checkout does not match the recorded patches")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError(f"{name}: local changes present; refusing to overwrite them")
    for patch in patches:
        git(path, "apply", "--check", str(patch))
        git(path, "apply", str(patch))
    if git(path, "diff", expected, "--"):
        raise RuntimeError(f"{name}: verification failed after applying patches")
    print(f"{name}: applied {len(patches)} patch(es), verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify only; do not initialize or patch")
    args = parser.parse_args()
    specs = json.loads((ROOT / "third_party/dependencies.json").read_text())
    for name, spec in specs.items():
        # Ensure the manifest and the parent repository's pinned gitlink agree.
        entry = git(ROOT, "ls-files", "--stage", "--", spec["path"]).decode().split()
        if len(entry) < 2 or entry[0] != "160000" or entry[1] != spec["commit"]:
            raise RuntimeError(f"{name}: manifest disagrees with the parent gitlink")
        prepare(name, spec, args.check)


if __name__ == "__main__":
    main()
