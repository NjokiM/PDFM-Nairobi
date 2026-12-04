#!/usr/bin/env python3
"""
overpass_fetch.py -- resilient Overpass client for Nairobi queries.

The working mirror is https://maps.mail.ru/osm/tools/overpass/api/interpreter
(overpass-api.de and kumi both fail from this host). The mirror is flaky:
it intermittently returns 504 / "Dispatcher_Client::request_read_and_idx::timeout",
so every query is retried with backoff and a bounded bbox to keep it cheap.

Usage:
    .venv/bin/python analysis/overpass_fetch.py "<overpass query>" [outfile.json]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request

ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
UA = "Mozilla/5.0 (research; kenya-mental-health-thesis; contact: local-user)"


def fetch(query: str, tries: int = 6, timeout: int = 90) -> str:
    last = ""
    for i in range(tries):
        ep = ENDPOINTS[i % len(ENDPOINTS)]
        try:
            data = urllib.parse.urlencode({"data": query}).encode()
            req = urllib.request.Request(ep, data=data, headers={
                "User-Agent": UA, "Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode("utf-8", "replace")
            if "runtime error" in body or "Gateway Time-out" in body:
                last = f"server busy: {body[:120]}"
                print(f"  attempt {i+1}/{tries} {ep.split('/')[2]}: busy", flush=True)
            else:
                return body
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            print(f"  attempt {i+1}/{tries} {ep.split('/')[2]}: {last}", flush=True)
        time.sleep(min(4 * (i + 1), 20))
    raise SystemExit(f"all attempts failed: {last}")


if __name__ == "__main__":
    q = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    body = fetch(q)
    if out:
        open(out, "w").write(body)
        print(f"wrote {out} ({len(body)} bytes)")
    else:
        print(body)
