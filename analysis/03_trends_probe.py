#!/usr/bin/env python3
"""Discover valid Google Trends geo codes for Kenya (country + counties).

Strategy
  1. explore(geo='KE') -> the GEO_MAP widget carries the region list + codes.
  2. Fallback sweep of candidate code formats, paced to dodge the 429.
Results are cached to analysis/out/trends_geo_probe.json so we never re-probe.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "trends_geo_probe.json"

UA = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}
BASE = "https://trends.google.com/trends/api"
SLEEP = 6.0


def new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(UA)
    s.get("https://trends.google.com/trends/", timeout=20)
    return s


def _json(text: str) -> dict:
    return json.loads(text[text.find("{"):])


def explore(s: requests.Session, geo: str, keyword: str = "depression",
            time_range: str = "2021-01-01 2023-01-01"):
    req = {"comparisonItem": [{"keyword": keyword, "geo": geo, "time": time_range}],
           "category": 0, "property": ""}
    r = s.get(f"{BASE}/explore", params={"hl": "en-US", "tz": "0", "req": json.dumps(req)},
              timeout=30)
    if r.status_code != 200:
        return None, f"HTTP{r.status_code}"
    try:
        return _json(r.text), "ok"
    except Exception as e:  # noqa: BLE001
        return None, f"BADJSON {type(e).__name__}"


def widget(s: requests.Session, wid: dict):
    r = s.get(f"{BASE}/widgetdata/multiline",
              params={"hl": "en-US", "tz": "0",
                      "req": json.dumps(wid["request"]), "token": wid["token"]},
              timeout=30)
    if r.status_code != 200:
        return None, f"HTTP{r.status_code}"
    try:
        return _json(r.text), "ok"
    except Exception as e:  # noqa: BLE001
        return None, f"BADJSON {type(e).__name__}"


def main() -> int:
    if CACHE.exists():
        print(f"[cache] {CACHE} already exists -> {json.loads(CACHE.read_text())}")
        return 0

    s = new_session()
    results: dict = {"country_probe": {}, "candidates": {}, "region_list": []}

    # ---- 1. country-level explore, harvest the region list from the geo widget
    time.sleep(3)
    j, st = explore(s, "KE")
    results["country_probe"]["status"] = st
    if j:
        for w in j.get("widgets", []):
            if w.get("id") in ("GEO_MAP", "TIMESERIES"):
                time.sleep(SLEEP)
                wj, wst = widget(s, w)
                results["country_probe"][w["id"]] = {"status": wst}
                if wj:
                    d = wj.get("default", {})
                    if "geo" in d:
                        results["country_probe"][w["id"]]["geo_meta"] = d["geo"]
                    if w["id"] == "GEO_MAP":
                        results["country_probe"][w["id"]]["n_regions"] = len(d.get("data", []) or [])
                        results["region_list"] = [
                            {"name": r.get("name"), "code": r.get("code"),
                             "geoType": r.get("geoType")}
                            for r in (d.get("data") or [])
                        ]

    # ---- 2. candidate sweep for county-level codes
    cands = ["KE.30", "KE-30", "KE.47", "KE.1", "KE.32", "KE.20",
             "NAIROBI", "Nairobi", "KE-KE", "KE", ""]
    for geo in cands:
        time.sleep(SLEEP)
        _, st = explore(s, geo) if geo else (None, "skip-empty")
        results["candidates"][geo or "<empty>"] = st
        print(f"[geo] {geo!r:12s} -> {st}", flush=True)
        if st == "ok":
            break

    CACHE.write_text(json.dumps(results, indent=2))
    print(f"\n[out] wrote {CACHE}")
    print(json.dumps(results.get("country_probe", {}), indent=2)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
