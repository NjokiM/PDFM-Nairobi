#!/usr/bin/env python3
"""Independent verifier for stage 22 (Nairobi administrative boundaries).

Deliberately does NOT import analysis/22_admin_boundaries.py. It re-reads the raw
source layers and the emitted artefacts and recomputes everything from scratch,
so a bug in the stage's own helpers cannot hide here.

Run: .venv/bin/python analysis/tests/verify_admin_boundaries.py
Exit 0 = all checks pass.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "analysis" / "cache" / "admin"
OUT = ROOT / "analysis" / "out"
WEB = ROOT / "webapp" / "data"

WGS84 = "EPSG:4326"
UTM37S = "EPSG:32737"
AREA_MIN, AREA_MAX = 650.0, 720.0
NAIROBI = "nairobi"

fails: list[str] = []
checks = 0


def check(cond: bool, label: str) -> None:
    global checks
    checks += 1
    if not cond:
        fails.append(label)


def main() -> int:
    # ---------- 1. source layers, straight from disk -----------------------
    a1 = gpd.read_file(CACHE / "ken_admin1.geojson")
    a2 = gpd.read_file(CACHE / "ken_admin2.geojson")
    wards = gpd.read_file(CACHE / "wards" / "Kenya wards.shp")
    if wards.crs is None:
        wards = wards.set_crs(WGS84, allow_override=True)

    nai1 = a1[a1["adm1_name"].astype(str).str.strip().str.lower() == NAIROBI]
    nai2 = a2[a2["adm1_name"].astype(str).str.strip().str.lower() == NAIROBI]
    nai3 = wards[wards["FIRST_PROV"].astype(str).str.strip().str.lower() == NAIROBI]

    check(len(nai1) == 1, f"source adm1: expected 1 Nairobi polygon, got {len(nai1)}")
    check(len(nai2) == 17, f"source adm2: expected 17 Nairobi sub-counties, got {len(nai2)}")
    check(len(nai3) > 0, "source wards: no Nairobi wards in the FAO layer")

    # ---------- 2. emitted GeoJSON ----------------------------------------
    gj = OUT / "nairobi_admin.geojson"
    check(gj.exists(), "missing analysis/out/nairobi_admin.geojson")
    if not gj.exists():
        return report()

    g = gpd.read_file(gj)
    check(str(g.crs).upper() == WGS84, f"output CRS is {g.crs}, expected EPSG:4326")

    lv = g["level"].value_counts().to_dict()
    check(lv.get(1, 0) == 1, f"output level 1 count {lv.get(1)} != 1")
    check(lv.get(2, 0) == 17, f"output level 2 count {lv.get(2)} != 17")
    check(lv.get(3, 0) == len(nai3), f"output level 3 count {lv.get(3)} != {len(nai3)}")

    check(bool(g.geometry.is_valid.all()), "output contains invalid geometries")
    check(bool(g.geometry.notna().all() and (~g.geometry.is_empty).all()),
          "output contains null/empty geometries")
    check(bool(g["name"].astype(str).str.len().gt(0).all()), "output has empty names")
    check(bool((g["area_km2"] > 0).all()), "output has non-positive areas")

    county = g[g.level == 1]
    county_geom = county.geometry.iloc[0]
    # Only level 1 — summing all features would triple-count (county + its
    # sub-counties + its wards all cover the same ground).
    area = float(county.to_crs(UTM37S).geometry.area.sum() / 1e6)
    check(AREA_MIN <= area <= AREA_MAX,
          f"county area {area:.1f} km2 outside {AREA_MIN}-{AREA_MAX}")

    # ---------- 3. internal consistency ------------------------------------
    # sub-counties must tile the county: their summed area should match it
    sub_area = float(g[g.level == 2].to_crs(UTM37S).geometry.area.sum() / 1e6)
    county_area = float(county.to_crs(UTM37S).geometry.area.sum() / 1e6)
    rel = abs(sub_area - county_area) / county_area
    check(rel < 0.05,
          f"sub-county areas sum to {sub_area:.1f} vs county {county_area:.1f} "
          f"({rel:.1%} gap) — they should tile the county")

    cent = g[g.level == 2].geometry.representative_point()
    inside = int(cent.within(county_geom).sum())
    check(inside == len(cent), f"{len(cent) - inside} sub-county centroids outside county")

    # every sub-county and ward must lie inside the county (stage 22 clips them).
    # Measure in metres, not degrees — a geographic-CRS area is meaningless.
    proj = g[g.level >= 2].to_crs(UTM37S)
    cproj = county.to_crs(UTM37S).geometry.iloc[0]
    spill_m2 = float(proj.geometry.difference(cproj).area.sum())
    check(spill_m2 < 100.0,
          f"{spill_m2:.1f} m^2 of sub-county/ward area lies outside the county")

    # names must be unique within each level
    for lvl in (2, 3):
        names = g[g.level == lvl]["name"]
        check(names.is_unique, f"duplicate names at level {lvl}: "
              f"{names[names.duplicated()].tolist()[:5]}")

    # ---------- 4. DHS clusters ------------------------------------------
    panel = pd.read_parquet(OUT / "panel_clusters.parquet")
    nai = panel[panel["ADM1NAME"].astype(str).str.strip().str.lower() == NAIROBI]
    pts = gpd.GeoDataFrame(
        nai[["DHSCLUST"]].copy(),
        geometry=gpd.points_from_xy(nai["longitude"], nai["latitude"]),
        crs=WGS84,
    )
    n_in = int(pts.within(county_geom).sum())
    check(n_in == len(pts),
          f"{len(pts) - n_in} of {len(pts)} Nairobi DHS clusters fall outside the county polygon")

    # ---------- 5. webapp bundle -----------------------------------------
    wp = WEB / "nairobi_admin.json"
    check(wp.exists(), "missing webapp/data/nairobi_admin.json")
    if wp.exists():
        doc = json.loads(wp.read_text())
        feats = doc.get("features", [])
        check(len(feats) == len(g), f"webapp features {len(feats)} != geojson {len(g)}")
        wlv = {}
        bad_ring = bad_bbox = 0
        for f in feats:
            wlv[f["level"]] = wlv.get(f["level"], 0) + 1
            for ring in f["rings"]:
                if len(ring) < 4 or ring[0] != ring[-1]:
                    bad_ring += 1
                for x, y in ring:
                    if not (36.6 <= x <= 37.2 and -1.5 <= y <= -1.1):
                        bad_bbox += 1
        check(wlv.get(1) == 1 and wlv.get(2) == 17,
              f"webapp level counts wrong: {wlv}")
        check(bad_ring == 0, f"{bad_ring} webapp rings are unclosed or too short")
        check(bad_bbox == 0, f"{bad_bbox} webapp vertices outside the Nairobi bbox")

    # ---------- 6. report ------------------------------------------------
    rp = OUT / "nairobi_admin_report.json"
    check(rp.exists(), "missing analysis/out/nairobi_admin_report.json")
    if rp.exists():
        rep = json.loads(rp.read_text())
        check(rep.get("checks") == "PASS", f"report checks={rep.get('checks')}")
        check(abs(rep["county_area_km2"] - county_area) < 0.5,
              f"report area {rep['county_area_km2']} != recomputed {county_area:.2f}")
        check(rep["dhs_clusters_inside_county"] == rep["dhs_clusters_in_panel"],
              "report says some DHS clusters fall outside the county")

    return report()


def report() -> int:
    print(f"\n{checks} checks, {len(fails)} failed")
    for f in fails:
        print(f"  FAIL  {f}")
    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
