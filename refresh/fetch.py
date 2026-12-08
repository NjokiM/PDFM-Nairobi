#!/usr/bin/env python3
"""
refresh/fetch.py -- pull refreshed upstream data into the cache.

refresh/probe.py answers "did upstream change?". This answers "then give me
the new one". Without it the quarterly refresh can only REPORT a change and
stop, which is not a refresh: the operator would have to hand-download, unzip
and guess which member of the archive actually changed. That guess is exactly
how a stale boundary layer ends up driving a published number.

Rules this file obeys:
  * Only paths under analysis/cache/ are ever written. Derived outputs
    (analysis/out, webapp/data) are rebuilt by the analysis stages, so the
    fetcher must never touch them -- a half-written cache file must never be
    able to become a published result.
  * A download is verified against the size HDX advertises BEFORE it replaces
    anything, and the replacement itself is atomic (temp file + rename), so an
    interrupted run cannot leave a truncated archive in the cache.
  * An unchanged resource is a no-op: the same bytes mean the same cache, and
    the fetcher says so rather than churning mtimes for nothing.

Usage:
    python refresh/fetch.py                    # everything the registry can fetch
    python refresh/fetch.py --source hdx-cod-ab
    python refresh/fetch.py --dry-run          # show what would be pulled
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refresh.registry import BY_ID, SOURCES        # noqa: E402

UA = "pdfm-nairobi-refresh/1.0 (thesis data integrity check)"
CACHE_DIR = "analysis/cache"
DOWNLOAD_TIMEOUT = 180
RETRIES = 3
BACKOFF_BASE = 2


# ------------------------------------------------------------------ utils ---

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_target(root: Path, relpath: str) -> Path:
    """
    Resolve a destination and REFUSE anything outside the cache.

    This is the guard that keeps a fetch from overwriting a published
    artifact: the fetcher writes only the cache, the analysis stages write the
    outputs.
    """
    cache_root = (root / CACHE_DIR).resolve()
    target = (root / relpath).resolve()
    if target != cache_root and cache_root not in target.parents:
        raise ValueError(f"refusing to write outside {CACHE_DIR}/: {relpath}")
    return target


def _package(dataset: str) -> dict:
    url = f"https://data.humdata.org/api/3/action/package_show?id={dataset}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["result"]


def _resolve_resource(dataset: str, name: str) -> tuple[dict, str]:
    """
    Find one resource by name and return (resource, package_release_stamp).

    The release stamp is the NEWEST publish date across ALL of the package's
    resources, not just the one we want. That is deliberately the same rule
    reconcile.check_cache_freshness() uses, so a fetch always leaves the cache
    at least as fresh as the gate would require.
    """
    pkg = _package(dataset)
    res = next((r for r in pkg.get("resources", []) if r.get("name") == name), None)
    if res is None:
        available = [r.get("name") for r in pkg.get("resources", [])]
        raise LookupError(
            f"{dataset}: no resource named {name!r}. Available: {available}")
    stamps = [r.get("created") or r.get("last_modified") or ""
              for r in pkg.get("resources", [])]
    stamps = [s for s in stamps if s]
    return res, (max(stamps) if stamps else "")


def _download(url: str, dest: Path, expected_size: int | None = None) -> int:
    """
    Stream `url` to `dest` atomically. Returns the byte count written.

    Downloads to a temp file in the same directory and renames it into place,
    so an interrupted or truncated download can never replace a good cache
    file. The advertised size is checked before the rename.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = ""
    for attempt in range(1, RETRIES + 1):
        tmp = None
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as r:
                fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent),
                                                prefix=".dl-", suffix=".part")
                tmp = Path(tmp_name)
                written = 0
                with open(fd, "wb") as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
            if expected_size and written != expected_size:
                raise IOError(
                    f"size mismatch: got {written:,} bytes, "
                    f"HDX advertises {expected_size:,}")
            tmp.replace(dest)
            # mkstemp creates 0600; the cache is read by other processes.
            dest.chmod(0o644)
            return written
        except (urllib.error.URLError, OSError, IOError) as e:
            last = f"{type(e).__name__}: {e}"
            if tmp is not None and tmp.exists():
                tmp.unlink()
            if attempt < RETRIES:
                time.sleep(min(BACKOFF_BASE * attempt, 10))
    raise IOError(f"download failed after {RETRIES} attempt(s): {last}")


# ------------------------------------------------------------------ fetch ---

def fetch_entry(entry, root: Path = ROOT, dry: bool = False) -> dict:
    """
    Refresh one registry entry's cached upstream data.

    Returns a result dict: {source_id, status, detail, bytes, sha256, files}.
    Never raises for a source that simply has no fetch spec.
    """
    spec = entry.fetch
    if not spec:
        return {"source_id": entry.id, "status": "skipped",
                "detail": "no fetch spec", "bytes": 0, "files": []}
    if spec.get("kind") != "hdx":
        return {"source_id": entry.id, "status": "skipped",
                "detail": f"unsupported fetch kind {spec.get('kind')!r}",
                "bytes": 0, "files": []}

    try:
        res, release = _resolve_resource(spec["dataset"], spec["resource"])
    except (LookupError, urllib.error.URLError, OSError, ValueError) as e:
        return {"source_id": entry.id, "status": "error",
                "detail": f"{type(e).__name__}: {e}", "bytes": 0, "files": []}

    url = res.get("url") or ""
    if not url:
        return {"source_id": entry.id, "status": "error",
                "detail": "resource has no url", "bytes": 0, "files": []}
    size = int(res.get("size") or 0) or None

    archive = _cache_target(root, spec["archive"])

    # Fast path: same size AND the cached copy is not older than the upstream
    # release -> nothing to do. No download, no mtime churn.
    if (not dry and archive.exists() and size and archive.stat().st_size == size):
        if release:
            try:
                rel = datetime.fromisoformat(release.replace("Z", "+00:00"))
                if rel.tzinfo is None:
                    rel = rel.replace(tzinfo=timezone.utc)
                mtime = datetime.fromtimestamp(archive.stat().st_mtime,
                                              tz=timezone.utc)
                if mtime.date() >= rel.date():
                    return {"source_id": entry.id, "status": "unchanged",
                            "detail": f"{spec['resource']} already current",
                            "bytes": archive.stat().st_size,
                            "sha256": _sha256(archive),
                            "files": [spec["archive"]]}
            except ValueError:
                pass

    if dry:
        return {"source_id": entry.id, "status": "would-fetch",
                "detail": f"{spec['resource']} <- {url}",
                "bytes": size or 0, "files": [spec["archive"]]}

    try:
        written = _download(url, archive, size)
    except (urllib.error.URLError, OSError, IOError) as e:
        return {"source_id": entry.id, "status": "error",
                "detail": f"{type(e).__name__}: {e}", "bytes": 0, "files": []}

    written_files: list[str] = []
    try:
        written_files = _unpack(archive, spec, root)
    except (zipfile.BadZipFile, KeyError, OSError, ValueError) as e:
        return {"source_id": entry.id, "status": "error",
                "detail": f"unpack failed: {type(e).__name__}: {e}",
                "bytes": written, "files": [spec["archive"]]}

    return {"source_id": entry.id, "status": "ok",
            "detail": f"{spec['resource']} ({written:,} bytes, "
                      f"{len(written_files)} file(s) extracted)",
            "bytes": written, "sha256": _sha256(archive),
            "files": [spec["archive"]] + written_files}


def _unpack(archive: Path, spec: dict, root: Path) -> list[str]:
    """Extract the archive according to the spec. Returns the paths written."""
    written: list[str] = []
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        if spec.get("members"):
            for member, dest_rel in spec["members"].items():
                if member not in names:
                    raise KeyError(f"{member} not in {archive.name}")
                dest = _cache_target(root, dest_rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                written.append(dest_rel)
        elif spec.get("extract_to"):
            out_dir = _cache_target(root, spec["extract_to"])
            out_dir.mkdir(parents=True, exist_ok=True)
            for member in zf.namelist():
                if member.endswith("/"):
                    continue
                dest = (out_dir / Path(member).name).resolve()
                if out_dir not in dest.parents:
                    raise ValueError(f"refusing zip-slip member: {member}")
                with zf.open(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                written.append(str(dest.relative_to(root)))
        else:
            raise ValueError("fetch spec has neither 'members' nor 'extract_to'")
    return written


# ------------------------------------------------------------------- main ---

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", metavar="ID",
                    help="restrict to one or more registry source ids")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be downloaded, change nothing")
    ap.add_argument("--json", action="store_true",
                    help="print the result payload as JSON")
    args = ap.parse_args(argv)

    sources = list(SOURCES)
    if args.source:
        unknown = [s for s in args.source if s not in BY_ID]
        if unknown:
            print(f"unknown source id(s): {unknown}. known: {sorted(BY_ID)}",
                  file=sys.stderr)
            return 2
        sources = [BY_ID[s] for s in args.source]

    results = []
    for e in sources:
        if not e.fetch:
            continue
        print(f"[fetch] {e.id} ...", flush=True)
        r = fetch_entry(e, ROOT, dry=args.dry_run)
        results.append(r)
        print(f"  -> {r['status']}: {r['detail']}", flush=True)

    if args.json:
        print(json.dumps(results, indent=2))

    failed = [r for r in results if r["status"] == "error"]
    if failed:
        print(f"[fetch] {len(failed)} source(s) failed", file=sys.stderr)
        return 1
    if not results:
        print("[fetch] nothing to fetch (no registry entry declares a fetch spec)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
