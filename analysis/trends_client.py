#!/usr/bin/env python3
"""
trends_client.py -- resilient Google Trends client for Kenya.

Why this exists
  pytrends breaks on this host (geo codes rejected, 429s, urllib3 v2 API drift)
  and Google Trends aggressively rate-limits anonymous traffic. So we talk to the
  JSON endpoints directly, pace ourselves hard, retry on 429 with exponential
  backoff, and cache every response to disk so a re-run never re-hits the API.

Endpoints used (verified working from this host)
  POST/GET https://trends.google.com/trends/                 -> session + NID cookie
  GET  .../trends/api/explore                                -> widget tokens
  GET  .../trends/api/widgetdata/multiline                   -> time series
  GET  .../trends/api/widgetdata/comparedgeo                 -> region code list

Cache layout: analysis/out/trends_cache/<sha1>.json
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "analysis" / "out" / "trends_cache"
CACHE.mkdir(parents=True, exist_ok=True)

BASE = "https://trends.google.com/trends"
API = f"{BASE}/api"
UA = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "application/json,text/plain,*/*",
}

MIN_GAP = 9.0      # seconds between API calls (anonymous quota is brutal)
MAX_WAIT = 180.0


class TrendsClient:
    def __init__(self, min_gap: float = MIN_GAP, verbose: bool = True):
        self.s = requests.Session()
        self.s.headers.update(UA)
        self.min_gap = min_gap
        self.verbose = verbose
        self._last = 0.0
        self._cookies_ready = False

    # -------------------------------------------------------------- internals
    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _wait(self):
        gap = time.time() - self._last
        if gap < self.min_gap:
            time.sleep(self.min_gap - gap + random.uniform(0, 1.5))
        self._last = time.time()

    def _ensure_cookies(self):
        if not self._cookies_ready:
            self.s.get(BASE, timeout=25)
            self._cookies_ready = True
            time.sleep(2)

    @staticmethod
    def _key(kind: str, payload: str) -> Path:
        h = hashlib.sha1(f"{kind}|{payload}".encode()).hexdigest()[:20]
        return CACHE / f"{kind}_{h}.json"

    def _get(self, kind: str, url: str, params: dict) -> dict | None:
        """GET with disk cache + 429 backoff. Returns parsed JSON or None."""
        ck = self._key(kind, json.dumps(params, sort_keys=True))
        if ck.exists():
            return json.loads(ck.read_text())

        self._ensure_cookies()
        wait = 12.0
        for attempt in range(1, 8):
            self._wait()
            try:
                r = self.s.get(url, params=params, timeout=40)
            except requests.RequestException as e:
                self._log(f"  [{kind}] attempt {attempt} net error {type(e).__name__}")
                time.sleep(wait)
                wait = min(wait * 1.7, MAX_WAIT)
                continue
            if r.status_code == 200:
                txt = r.text
                if txt.startswith(")]}'"):
                    txt = txt[txt.find("{"):]
                try:
                    j = json.loads(txt)
                except json.JSONDecodeError:
                    self._log(f"  [{kind}] attempt {attempt} bad json")
                    time.sleep(wait)
                    wait = min(wait * 1.7, MAX_WAIT)
                    continue
                ck.write_text(json.dumps(j))
                self._log(f"  [{kind}] ok (cached)")
                return j
            if r.status_code == 429:
                self._log(f"  [{kind}] 429 -> sleep {wait:.0f}s (attempt {attempt})")
                time.sleep(wait)
                wait = min(wait * 1.8, MAX_WAIT)
                continue
            self._log(f"  [{kind}] HTTP{r.status_code} (attempt {attempt})")
            time.sleep(wait)
            wait = min(wait * 1.7, MAX_WAIT)
        self._log(f"  [{kind}] GAVE UP")
        return None

    # ---------------------------------------------------------------- public
    def explore(self, keywords: list[str], geo: str = "", time_range: str = "",
                resolution: str = "CITY") -> dict | None:
        req = {"comparisonItem": [{"keyword": k, "geo": geo, "time": time_range}
                                  for k in keywords],
               "category": 0, "property": ""}
        params = {"hl": "en-US", "tz": "0", "req": json.dumps(req)}
        j = self._get("explore", f"{API}/explore", params)
        if j:
            j["_req"] = req
        return j

    def widget(self, wid: dict, kind: str = "multiline") -> dict | None:
        params = {"hl": "en-US", "tz": "0",
                  "req": json.dumps(wid["request"]), "token": wid["token"]}
        return self._get(f"widget_{kind}", f"{API}/widgetdata/{kind}", params)

    def region_codes(self, geo: str = "KE", keyword: str = "depression") -> dict | None:
        """Resolve the sub-region code list for a country (e.g. KE -> counties)."""
        j = self.explore([keyword], geo=geo,
                         time_range="2021-01-01 2023-01-01")
        if not j:
            return None
        for w in j.get("widgets", []):
            if w.get("id") == "GEO_MAP":
                return self.widget(w, "comparedgeo")
        return None

    def timeseries(self, keywords: list[str], geo: str = "",
                   time_range: str = "") -> list[dict]:
        """Return [{keyword, date, value}] rows for the TIMESERIES widget."""
        j = self.explore(keywords, geo=geo, time_range=time_range)
        if not j:
            return []
        out: list[dict] = []
        for w in j.get("widgets", []):
            if w.get("id") != "TIMESERIES":
                continue
            d = self.widget(w, "multiline")
            if not d:
                continue
            for item in d.get("default", {}).get("timelineData", []):
                out.append({"keyword": item.get("keyword"),
                            "date": item.get("time"),
                            "value": item.get("value")})
        return out


if __name__ == "__main__":
    c = TrendsClient()
    print("[1] region codes for KE ...")
    rc = c.region_codes("KE")
    if rc:
        gd = rc.get("default", {}).get("geoMapData", {})
        print(f"    {len(gd)} regions resolved")
        for k, v in list(gd.items())[:60]:
            print(f"    {k:35s} -> {v}")
        (ROOT / "analysis" / "out" / "trends_ke_regions.json").write_text(
            json.dumps(gd, indent=2))
    else:
        print("    FAILED")
