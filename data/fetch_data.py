"""Download the source projects listed in data/sources.csv into data/raw/.

Each project is shallow-cloned at its pinned release tag. If sources.csv also
lists a commit hash, the download is checked against it so the dataset is
exactly reproducible.

Usage (from the repository root):
    python data/fetch_data.py            # download anything missing
    python data/fetch_data.py --force    # delete and re-download everything
"""

import argparse
import csv
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SOURCES_CSV = DATA_DIR / "sources.csv"
RAW_DIR = DATA_DIR / "raw"


def read_sources(path=SOURCES_CSV):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def git(*args, cwd=None):
    result = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def clone(source, dest):
    # core.autocrlf=false keeps the original LF line endings on Windows, so the
    # letter n-gram models never see stray "\r" characters.
    git(
        "-c", "core.autocrlf=false",
        "-c", "advice.detachedHead=false",
        "clone", "--quiet", "--depth", "1",
        "--branch", source["tag"],
        source["url"], str(dest),
    )


def remove_tree(path):
    # Git marks some pack files read-only on Windows; clear that and retry.
    def make_writable_and_retry(func, p, *_):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=make_writable_and_retry)
    else:
        shutil.rmtree(path, onerror=make_writable_and_retry)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download every project")
    args = parser.parse_args()

    RAW_DIR.mkdir(exist_ok=True)
    ok = True
    for source in read_sources():
        dest = RAW_DIR / source["name"]
        if dest.exists() and args.force:
            remove_tree(dest)
        if dest.exists():
            status = "already downloaded"
        else:
            clone(source, dest)
            status = "downloaded"

        commit = git("rev-parse", "HEAD", cwd=dest)
        expected = source.get("commit", "").strip()
        if expected and commit != expected:
            ok = False
            status += f"  MISMATCH: expected commit {expected}"
        print(f"{source['name']:<16} {source['tag']:<10} {commit[:12]}  {status}")

    if not ok:
        sys.exit("Some downloads do not match the pinned commits in sources.csv.")


if __name__ == "__main__":
    main()
