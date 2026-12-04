#!/usr/bin/env python3
"""Resolve Google Trends geo CODES for Kenya (counties + Nairobi sub-geos).

Two probes:
  A) explore(geo='KE-30') etc. -- the UI-equivalent county codes, fresh session.
  B) GEO_MAP widget with includeLowSearchVolumeGeos=True -> full code list.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trends_client import API, BASE, UA, TrendsClient  # noqa: E402

import requests  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def probe_codes(client: TrendsClient) -> dict:
    """B: full geo-code list via the GEO_MAP widget."""
    res: dict = {}
    j = client.explore(["depression"], geo="KE",
                       time_range="2021-01-01 2023-01-01")
    if not j:
        return {"status": "explore_failed"}
    for w in j.get("widgets", []):
        if w.get("id") != "GEO_MAP":
            continue
        w = json.loads(json.dumps(w))
        w["request"]["includeLowSearchVolumeGeos"] = True
        d = client.widget(w, "comparedgeo")
        if not d:
            res["comparedgeo"] = "failed"
            continue
        gd = d.get("default", {}).get("geoMapData", [])
        res["n_geos"] = len(gd)
        res["sample_keys"] = list(gd[0].keys()) if gd else []
        res["geos"] = [{k: g.get(k) for k in
                        ("geoName", "geoCode", "coordinates", "hasData", "value")}
                       for g in gd]
    return res


def probe_direct(client: TrendsClient, geos: list[str]) -> dict:
    """A: does explore accept a specific sub-region code?"""
    out = {}
    for g in geos:
        j = client.explore(["depression"], geo=g,
                           time_range="2021-01-01 2023-01-01")
        out[g] = "ok" if j else "fail"
        print(f"  [direct] {g!r:12s} -> {out[g]}", flush=True)
    return out


def main() -> int:
    c = TrendsClient(min_gap=10.0)
    print("[A] direct sub-region codes ...", flush=True)
    direct = probe_direct(c, ["KE-30", "KE-47", "KE-01"])
    print("[B] full code list ...", flush=True)
    codes = probe_codes(c)

    payload = {"direct": direct, "codes": codes}
    (OUT / "trends_geo_codes.json").write_text(json.dumps(payload, indent=2))
    print(f"\n[out] wrote {OUT / 'trends_geo_codes.json'}")
    print("direct:", json.dumps(direct))
    print("n_geos:", codes.get("n_geos"), "keys:", codes.get("sample_keys"))
    geos = codes.get("geos", [])
    if geos:
        withcode = [g for g in geos if g.get("geoCode")]
        print(f"geos with geoCode: {len(withcode)}/{len(geos)}")
        for g in geos[:5]:
            print("  ", g)
        nai = [g for g in geos if "nairobi" in str(g.get("geoName", "")).lower()]
        print("Nairobi entries:", json.dumps(nai, indent=1)[:800])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
