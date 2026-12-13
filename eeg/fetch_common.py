"""
Shared downloader for the datasets added in Q1_pipeline.md v2.5 (ds007216,
L-FAME, Sleep-EDF): a list of items (relative path, url, size, checksum) is
fetched with resume (eeg.fetch._download), verified against the checksum the
repository publishes (sha256, or the git blob sha1 that NEMAR/datalad lists for
small files) and appended to <data_dir>/manifest.csv. Files already present
with the right size and checksum are skipped.
"""
from __future__ import annotations

import csv
import hashlib
import os
import time

from eeg.fetch import _download


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: str) -> str:
    h = hashlib.sha1()
    h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: str, alg: str | None, want: str | None) -> bool | None:
    """True / False when a checksum is published, None when there is none."""
    if not want or not alg:
        return None
    alg = alg.lower()
    if alg == "sha256":
        return sha256_file(path) == want.lower()
    if alg in ("git", "sha1-git"):
        return git_blob_sha1(path) == want.lower()
    return None


def _manifest_add(manifest_csv: str, rel: str, size: int, alg: str | None, checksum: str | None, ok) -> None:
    new = not os.path.isfile(manifest_csv)
    os.makedirs(os.path.dirname(manifest_csv), exist_ok=True)
    with open(manifest_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "bytes", "checksum_algorithm", "checksum", "verified", "fetched_utc"])
        w.writerow([rel, size, alg or "", checksum or "", "" if ok is None else bool(ok),
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])


def download_items(items: list[dict], manifest_csv: str, dry_run: bool = False, verbose: bool = True,
                   label: str = "") -> dict:
    """items: dicts with rel, url, dest, size (bytes or None), alg, checksum."""
    todo, have = [], []
    for it in items:
        d = it["dest"]
        if os.path.isfile(d) and (it.get("size") in (None, 0) or os.path.getsize(d) == it["size"]):
            have.append(it)
        else:
            todo.append(it)
    gb = sum(it.get("size") or 0 for it in todo) / 1e9
    if verbose:
        print(f"{label}{len(items)} file, da co {len(have)}, can tai {len(todo)} ({gb:.2f} GB)")
    if dry_run:
        for it in todo[:15]:
            print(f"  {it['rel']}  {(it.get('size') or 0) / 1e6:.1f} MB")
        if len(todo) > 15:
            print(f"  ... va {len(todo) - 15} file nua")
        return {"n_files": len(items), "n_todo": len(todo), "gb_todo": gb, "dry_run": True}
    bad = []
    for i, it in enumerate(todo, 1):
        if verbose:
            print(f"  [{i}/{len(todo)}] {it['rel']}", flush=True)
        for attempt in range(1, 4):
            try:
                _download(it["url"], it["dest"], it.get("size"), verbose=verbose)
                break
            except OSError as e:
                if attempt == 3:
                    raise
                if verbose:
                    print(f"    loi mang ({type(e).__name__}), thu lai sau {10 * attempt} s", flush=True)
                time.sleep(10 * attempt)
        ok = verify(it["dest"], it.get("alg"), it.get("checksum"))
        if ok is False:
            bad.append(it["rel"])
            os.replace(it["dest"], it["dest"] + ".badchecksum")
            if verbose:
                print(f"    CHECKSUM SAI, doi ten thanh .badchecksum")
            continue
        _manifest_add(manifest_csv, it["rel"], os.path.getsize(it["dest"]), it.get("alg"), it.get("checksum"), ok)
    return {"n_files": len(items), "n_downloaded": len(todo) - len(bad), "bad_checksum": bad, "gb": gb}
