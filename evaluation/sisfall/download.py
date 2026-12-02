#!/usr/bin/env python3
"""
Download the SisFall dataset into data/external/SisFall/ and verify it.

SisFall: Sucerquia, Lopez and Vargas-Bonilla, "SisFall: A Fall and Movement
Dataset", Sensors 17(1):198, 2017. doi:10.3390/s17010198
Licence (stated on the official project page): Creative Commons Attribution
4.0 International (CC BY 4.0).

Sources, tried in order:
  1. The official zip from the SISTEMIC group at Universidad de Antioquia.
     As of December 2026 the host refuses connections and the Internet
     Archive shows the zip returning 404 since 2022, so this usually fails.
  2. A GitHub mirror, pinned to a commit, fetched with a sparse git clone.
  3. A second, independent GitHub mirror, also pinned.
The two mirrors were compared file by file before being chosen: all 4,505
recordings and Readme.txt have identical git blob hashes in both. Those
hashes are in manifest.txt; every file is checked against it after download,
whichever source was used, and the script fails if any file is missing or
differs.

Usage (from anywhere):
  python evaluation/sisfall/download.py
Needs git on PATH for the mirror route. About 750 MB on disk.
"""

import hashlib
import io
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "data" / "external" / "SisFall"
MANIFEST = Path(__file__).resolve().parent / "manifest.txt"

OFFICIAL_ZIP = "http://sistemic.udea.edu.co/wp-content/uploads/2016/03/SisFall_dataset.zip"
MIRRORS = [
    # (repo URL, pinned commit, folder inside the repo that holds SA01..SE15)
    ("https://github.com/incogiscool/fall-detection-model.git",
     "3ff1aa866d8a8cd450754de1be64d1394ee92941", "data/SisFall_dataset"),
    ("https://github.com/Sibonile7/Elderly-Fall-Detection-using-AI-SisFall-Dataset-.git",
     "6efc33db104fda60e3a09a18ca1560fab66992cb", "data/raw/SisFall"),
]


def read_manifest():
    entries = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        sha, size, rel = line.split(" ", 2)
        entries.append((sha, int(size), rel))
    return entries


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    h = hashlib.sha1(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


def verify(root: Path, entries) -> list:
    """Return a list of problems; empty means every manifest file matches."""
    problems = []
    for sha, size, rel in entries:
        p = root / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif p.stat().st_size != size or git_blob_sha1(p) != sha:
            problems.append(f"differs: {rel}")
    return problems


def install(src_root: Path, entries):
    """Copy only the manifest files from src_root into DEST."""
    if DEST.exists():
        shutil.rmtree(DEST)
    for _, _, rel in entries:
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_root / rel, out)


def try_official(entries, tmp: Path) -> bool:
    print(f"Trying official source: {OFFICIAL_ZIP}")
    try:
        with urllib.request.urlopen(OFFICIAL_ZIP, timeout=30) as r:
            blob = r.read()
        zipfile.ZipFile(io.BytesIO(blob)).extractall(tmp / "official")
    except Exception as e:  # network error, 404 page, not a zip
        print(f"  failed: {e}")
        return False
    # The zip's top folder name has varied; find the folder holding Readme.txt.
    hits = list((tmp / "official").rglob("Readme.txt"))
    if not hits:
        print("  failed: no Readme.txt inside the zip")
        return False
    src = hits[0].parent
    problems = verify(src, entries)
    if problems:
        print(f"  official zip does not match the manifest ({len(problems)} files), e.g. {problems[:3]}")
        print("  The manifest came from the mirrors; check by hand before trusting either.")
        return False
    install(src, entries)
    return True


def try_mirror(url, commit, subdir, entries, tmp: Path) -> bool:
    print(f"Trying mirror: {url} @ {commit[:12]}")
    work = tmp / "mirror"
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=work, check=True)
        work.mkdir(parents=True)
        run("init", "-q")
        run("remote", "add", "origin", url)
        run("config", "core.sparseCheckout", "true")
        (work / ".git" / "info" / "sparse-checkout").write_text(subdir + "/\n")
        run("fetch", "-q", "--depth", "1", "origin", commit)
        run("checkout", "-q", "FETCH_HEAD")
    except Exception as e:
        print(f"  failed: {e}")
        return False
    src = work / subdir
    problems = verify(src, entries)
    if problems:
        print(f"  mirror does not match the manifest ({len(problems)} files), e.g. {problems[:3]}")
        return False
    install(src, entries)
    return True


def main():
    entries = read_manifest()
    if DEST.exists() and not verify(DEST, entries):
        print(f"Already present and verified: {DEST} ({len(entries)} files)")
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        tmp = Path(t)
        ok = try_official(entries, tmp)
        for url, commit, subdir in MIRRORS:
            if ok:
                break
            ok = try_mirror(url, commit, subdir, entries, tmp)
    if not ok:
        sys.exit("Could not obtain a verified copy of SisFall from any source.")
    problems = verify(DEST, entries)
    if problems:
        sys.exit(f"Verification failed after install: {problems[:5]}")
    print(f"Installed and verified {len(entries)} files in {DEST}")


if __name__ == "__main__":
    main()
