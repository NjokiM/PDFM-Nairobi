#!/usr/bin/env python3
"""
refresh/probe.py -- cheap remote fingerprints.

A probe answers one question per source: "has the upstream release identity
changed since we last looked?" It never downloads bulk data. Every probe
returns a dict with:

    status      ok | error
    fingerprint a stable dict of the identity signal(s) we can compare
    detail      human-readable summary for the report
    novel       list of concrete new things (a new year, a new resource)

The probe is deliberately conservative: reachability problems come back as
status=error rather than as a false "no change". A network blip must never be
silent.
"""
from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.request
from datetime import datetime, timezone

UA = "pdfm-nairobi-refresh/1.0 (thesis data integrity check)"
TIMEOUT = 30


def _get(url: str, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
    """Issue a request, returning (status, headers, body). Never raises."""
    req = urllib.request.Request(url, method=method)
    req.add_header("User-Agent", UA)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:          # a 4xx is a real answer
        return e.code, dict(e.headers or {}), b""
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as e:
        return 0, {}, str(e).encode()


def _err(detail: str) -> dict:
    return {"status": "error", "fingerprint": {}, "detail": detail, "novel": []}


# --------------------------------------------------------------- probes ---

def probe_head(url: str) -> dict:
    code, hdr, _ = _get(url, "HEAD")
    if code == 0:
        return _err(f"unreachable: {hdr.decode()[:120]}")
    if code >= 400:
        return _err(f"HTTP {code} for {url}")
    fp = {
        "etag": hdr.get("ETag", "").strip('"'),
        "last_modified": hdr.get("Last-Modified", ""),
        "content_length": hdr.get("Content-Length", ""),
    }
    return {"status": "ok", "fingerprint": fp,
            "detail": f"HTTP {code} len={fp['content_length'] or '?'}",
            "novel": []}


def probe_status(url: str) -> dict:
    code, _, _ = _get(url, "GET")
    if code == 0:
        return _err("unreachable")
    # A 5xx means the service is up but broken -- we cannot confirm anything,
    # so it is an error, not an OK. A 4xx on a landing page is usually a bot
    # wall and does not by itself indicate a data change.
    if code >= 500:
        return _err(f"server error HTTP {code}")
    return {"status": "ok",
            "fingerprint": {"reachable": True},
            "detail": f"HTTP {code}",
            "novel": []}


def probe_hdx(slug: str) -> dict:
    url = f"https://data.humdata.org/api/3/action/package_show?id={slug}"
    code, _, body = _get(url)
    if code != 200:
        return _err(f"HDX API HTTP {code} for {slug}")
    try:
        res = json.loads(body)["result"]
    except (ValueError, KeyError) as e:
        return _err(f"bad HDX payload for {slug}: {e}")
    resources = {
        f"{r.get('name')}|{r.get('format')}": {
            "created": r.get("created", ""),
            "last_modified": r.get("last_modified", ""),
            "size": r.get("size", ""),
        }
        for r in res.get("resources", [])
    }
    return {
        "status": "ok",
        "fingerprint": {
            "metadata_modified": res.get("metadata_modified", ""),
            "licence_id": res.get("license_id", ""),
            "resources": resources,
        },
        "detail": (f"modified {res.get('metadata_modified','?')[:10]}, "
                   f"{len(resources)} resources, lic={res.get('license_id')}"),
        "novel": [],
    }


def probe_dhs(country: str = "KE") -> dict:
    """Page counts on both endpoints. A new wave changes these."""
    out = {}
    for label, path in (
        ("indicators", f"indicators?countryIds={country}&perPage=1"),
        ("data", f"data?countryIds={country}&perPage=1"),
    ):
        code, _, body = _get(f"https://api.dhsprogram.com/rest/dhs/{path}")
        if code != 200:
            return _err(f"DHS API HTTP {code} on {label}")
        try:
            out[label] = json.loads(body).get("TotalPages")
        except ValueError:
            return _err(f"bad DHS payload on {label}")
    return {"status": "ok",
            "fingerprint": {"total_pages": out},
            "detail": (f"indicator pages={out['indicators']}, "
                       f"data pages={out['data']}"),
            "novel": []}


def _ls(url: str) -> list[str]:
    """Parse an Apache/nginx autoindex into bare filenames."""
    code, _, body = _get(url)
    if code != 200:
        return []
    text = body.decode("utf-8", "replace")
    return [m for m in re.findall(r'href="([^"?/][^"]*)"', text)
            if not m.startswith("?")]


def probe_dirls(spec: dict) -> dict:
    url, pattern = spec["url"], spec.get("pattern", "")
    names = _ls(url)
    if not names:
        return _err(f"directory listing empty/unreachable: {url}")
    hits = sorted(n for n in names if re.search(pattern, n)) if pattern else names
    if not hits:
        return _err(f"no files matching {pattern!r} at {url}")

    fp = {"files": hits, "file_count": len(hits)}
    novel: list[str] = []

    # A year-dir sweep: report years that exist upstream beyond what we cache.
    base = spec.get("year_dir_base")
    if base:
        expected = spec.get("_expected_year")
        span = int(spec.get("max_year_probe", 2))
        present: list[int] = []
        if expected:
            for y in range(expected - 1, expected + span + 1):
                if _ls(f"{base}/{y}/KEN/"):
                    present.append(y)
        fp["year_dirs_present"] = present
        if expected:
            novel = [f"WorldPop {y} Kenya available (not cached)"
                     for y in present if y > expected]

    detail = f"{len(hits)} file(s); e.g. {hits[0]}"
    if novel:
        detail += f"; NEW: {', '.join(novel)}"
    return {"status": "ok", "fingerprint": fp, "detail": detail, "novel": novel}


def probe_localfile(path: str) -> dict:
    import hashlib
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return _err(f"missing local file: {path}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    size = p.stat().st_size
    return {"status": "ok",
            "fingerprint": {"sha256": h.hexdigest(), "size": size},
            "detail": f"{size:,} bytes, sha256 {h.hexdigest()[:12]}",
            "novel": []}


_PROBES = {
    "head": lambda s: probe_head(s["url"]),
    "status": lambda s: probe_status(s["url"]),
    "hdx": lambda s: probe_hdx(s["dataset"]),
    "dhs": lambda s: probe_dhs(s.get("country", "KE")),
    "dirls": probe_dirls,
    "localfile": lambda s: probe_localfile(s["path"]),
}


def probe(entry) -> dict:
    """Run the probe for one registry Entry. Always returns a dict."""
    spec = dict(entry.probe)
    spec.setdefault("_expected_year", entry.newest_expected_year)
    fn = _PROBES.get(spec.get("kind", ""))
    if fn is None:
        return _err(f"unknown probe kind {spec.get('kind')!r}")
    result = fn(spec)
    result["source_id"] = entry.id
    result["probed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return result