#!/usr/bin/env python3
"""Stage 22 — Nairobi administrative boundaries (county / sub-county / ward).

Sources (both public, cached under analysis/cache/admin/):

  adm1 + adm2  OCHA/HDX COD-AB Kenya v01  (source: IEBC; 47 counties, 290
               sub-counties/constituencies). Authoritative, CC BY-IGO.
               https://data.humdata.org/dataset/cod-ab-ken
  adm3 (wards) FAO Kenya / IEBC wards digitised from PDF maps, 2016, 1,425
               polygons nationally. Supplementary only — 2016 vintage and a
               PDF digitisation, so it is NOT treated as authoritative.
               https://data.humdata.org/dataset/kenya-admin-level-3-wards

Why this stage exists: stages 13/16/20/21 emit point and grid-cell surfaces with
no administrative frame, so every map came out as floating squares on empty axes.
The boundary layer is the frame the thesis actually needs — the super-resolution
output is only meaningful once a reader can see which sub-county a hot cell sits
in, and the site-optimisation stage needs polygons to score candidate locations
against.

Outputs
  analysis/out/nairobi_admin.geojson        WGS84, one feature per unit,
                                            props: level, name, pcode,
                                            parent, area_km2
  analysis/out/nairobi_admin_report.json    counts, areas, integrity checks
  webapp/data/nairobi_admin.json            simplified, rounded for the canvas

Checks that must pass (see verify_admin_boundaries.py):
  * exactly 1 county polygon, 17 sub-counties
  * county area within 650-720 km^2 of the published 696.1 km^2
  * every sub-county centroid falls inside the county polygon
  * all 58 Nairobi DHS clusters fall inside the county polygon
  * ward layer contributes >0 polygons inside the county
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "analysis" / "cache" / "admin"
OUT = ROOT / "analysis" / "out"
WEB = ROOT / "webapp" / "data"

WGS84 = "EPSG:4326"
UTM37S = "EPSG:32737"          # metres; area computation for Nairobi
PUBLISHED_COUNTY_AREA_KM2 = 696.1
COUNTY = "Nairobi"


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load_layers() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    a1 = gpd.read_file(CACHE / "ken_admin1.geojson")
    a2 = gpd.read_file(CACHE / "ken_admin2.geojson")

    wpath = CACHE / "wards" / "Kenya wards.shp"
    wards = gpd.read_file(wpath)
    # The FAO shapefile ships without a .prj. Bounds are lon/lat degrees, so
    # declare WGS84 rather than guessing from the data.
    if wards.crs is None:
        wards = wards.set_crs(WGS84, allow_override=True)

    for name, g in (("adm1", a1), ("adm2", a2), ("wards", wards)):
        if g.crs is None:
            g = g.set_crs(WGS84, allow_override=True)
        if g.crs.to_string().upper() != WGS84:
            g = g.to_crs(WGS84)
        log(f"  {name}: {len(g)} features, crs={g.crs.to_string()}")

    return a1, a2, wards


def fix_geoms(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Repair invalid rings and drop empties — hand-digitised layers are full of them."""
    bad = ~gdf.geometry.is_valid
    if bad.any():
        log(f"  repairing {int(bad.sum())} invalid geometries")
        gdf.loc[bad, "geometry"] = gdf.loc[bad, "geometry"].apply(make_valid)
    return gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def clip_wards(wards: gpd.GeoDataFrame,
               county_poly) -> tuple[gpd.GeoDataFrame, list[dict]]:
    """Clip wards to the county polygon and report wards the source got wrong.

    The FAO/IEBC 2016 ward layer is a PDF digitisation and at least one Nairobi
    polygon is badly wrong: 'Makongeni' is ~1 km^2 in reality but arrives as a
    57 km^2 polygon reaching -1.05 deg S, deep into Kiambu/Machakos. Clipping is
    the only defensible fix — leaving the spill in would put a 50 km^2 phantom
    ward on every map and inflate any per-ward aggregation. Wards that lose more
    than 2% of their area to the clip are reported so the defect stays visible.
    """
    w = wards.copy()
    w["area_raw_km2"] = w.to_crs(UTM37S).geometry.area / 1e6
    w["geometry"] = w.geometry.intersection(county_poly)
    w = w[~w.geometry.is_empty & w.geometry.notna()].copy()
    w["area_clipped_km2"] = w.to_crs(UTM37S).geometry.area / 1e6

    flagged = []
    for row in w.itertuples():
        raw, clipped = float(row.area_raw_km2), float(row.area_clipped_km2)
        if raw <= 0:
            continue
        lost = 1.0 - clipped / raw
        if lost > 0.02:
            flagged.append({
                "ward": row.IEBC_WARDS,
                "parent": row.FIRST_DIST,
                "area_raw_km2": round(raw, 2),
                "area_clipped_km2": round(clipped, 2),
                "pct_outside_county": round(100 * lost, 1),
            })
    w = w.drop(columns=["area_raw_km2", "area_clipped_km2"])
    return w, sorted(flagged, key=lambda d: -d["pct_outside_county"])


def build(county: gpd.GeoDataFrame, sub: gpd.GeoDataFrame,
          wards: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    c = county.copy()
    c["level"], c["name"] = 1, c["adm1_name"]
    c["pcode"], c["parent"] = c["adm1_pcode"], None

    s = sub.copy()
    s["level"], s["name"] = 2, s["adm2_name"]
    s["pcode"], s["parent"] = s["adm2_pcode"], s["adm1_name"]

    w = wards.copy()
    w["level"], w["name"] = 3, w["IEBC_WARDS"]
    w["pcode"] = w.get("PCODE")
    # FIRST_DIST is the district/constituency the ward was digitised under; it is
    # the only parent link the 2016 layer carries.
    w["parent"] = w["FIRST_DIST"]

    cols = ["level", "name", "pcode", "parent", "geometry"]
    out = pd.concat([c[cols], s[cols], w[cols]], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=WGS84)

    # Area in km^2 via an equal-area-ish projected CRS (UTM 37S covers Nairobi).
    out["area_km2"] = out.to_crs(UTM37S).geometry.area / 1e6
    out["area_km2"] = out["area_km2"].round(3)

    out = out.sort_values(["level", "name"]).reset_index(drop=True)
    out["name"] = out["name"].astype(str)
    return out


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def checks(gdf: gpd.GeoDataFrame) -> dict:
    county = gdf[gdf.level == 1]
    subs = gdf[gdf.level == 2]
    wards = gdf[gdf.level == 3]

    county_poly = county.geometry.union_all() if hasattr(county.geometry, "union_all") \
        else county.geometry.unary_union
    area = float(county["area_km2"].sum())

    # sub-county centroids inside the county
    cent = subs.geometry.representative_point()
    sub_inside = int(cent.within(county_poly).sum())

    # wards: share of the ward layer that lands inside the county
    w_inside = int(wards.geometry.representative_point().within(county_poly).sum())

    # DHS clusters inside the county
    panel = pd.read_parquet(OUT / "panel_clusters.parquet")
    nai = panel[panel["ADM1NAME"].astype(str).str.strip().str.lower()
                == COUNTY.lower()]
    pts = gpd.GeoDataFrame(
        nai[["DHSCLUST"]].copy(),
        geometry=gpd.points_from_xy(nai["longitude"], nai["latitude"]),
        crs=WGS84,
    )
    cl_inside = int(pts.within(county_poly).sum())

    rep = {
        "county_features": int(len(county)),
        "subcounty_features": int(len(subs)),
        "ward_features": int(len(wards)),
        "county_area_km2": round(area, 2),
        "published_county_area_km2": PUBLISHED_COUNTY_AREA_KM2,
        "county_area_delta_pct": round(100 * (area - PUBLISHED_COUNTY_AREA_KM2)
                                       / PUBLISHED_COUNTY_AREA_KM2, 2),
        "subcounty_centroids_inside_county": sub_inside,
        "wards_inside_county": w_inside,
        "dhs_clusters_in_panel": int(len(nai)),
        "dhs_clusters_inside_county": cl_inside,
        "subcounty_names": sorted(subs["name"].tolist()),
        "sources": {
            "adm1_adm2": "OCHA/HDX COD-AB Kenya v01 (IEBC), CC BY-IGO",
            "adm3_wards": "FAO Kenya / IEBC wards 2016 (PDF digitisation), CC BY",
        },
        "caveats": [
            "Ward layer is a 2016 PDF digitisation and carries 84 of Nairobi's "
            "85 wards; treat it as supplementary, not authoritative.",
            "COD-AB adm2 units are constituencies, which coincide with the 17 "
            "Nairobi sub-counties in name and extent.",
            "Boundaries are for analysis/display; they are not a legal cadastre.",
        ],
    }

    failures = []
    if len(county) != 1:
        failures.append(f"expected 1 county polygon, got {len(county)}")
    if len(subs) != 17:
        failures.append(f"expected 17 sub-counties, got {len(subs)}")
    if not (650 <= area <= 720):
        failures.append(f"county area {area:.1f} km2 outside 650-720")
    if sub_inside != len(subs):
        failures.append(f"{len(subs) - sub_inside} sub-county centroids outside county")
    if len(nai) and cl_inside != len(nai):
        failures.append(f"{len(nai) - cl_inside} DHS clusters outside county polygon")
    if w_inside == 0:
        failures.append("no wards fall inside the county polygon")

    rep["checks"] = "PASS" if not failures else "FAIL"
    rep["failures"] = failures
    return rep


# --------------------------------------------------------------------------- #
# web export
# --------------------------------------------------------------------------- #
def to_web(gdf: gpd.GeoDataFrame, tol: float = 0.00012) -> dict:
    """Simplify + round for the canvas renderer. Keeps levels 1 and 2 intact,
    thins level 3 (wards are drawn only when zoomed)."""
    g = gdf.copy()
    l1l2 = g.level <= 2
    g.loc[l1l2, "geometry"] = g.loc[l1l2, "geometry"].simplify(tol, preserve_topology=True)
    g.loc[~l1l2, "geometry"] = g.loc[~l1l2, "geometry"].simplify(tol * 2.5,
                                                                preserve_topology=True)

    feats = []
    for row in g.itertuples():
        geom = row.geometry
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        rings = []
        for poly in polys:
            rings.append([[round(x, 5), round(y, 5)] for x, y in poly.exterior.coords])
        feats.append({
            "level": int(row.level),
            "name": row.name,
            "parent": row.parent if isinstance(row.parent, str) else None,
            "area_km2": float(row.area_km2),
            "rings": rings,
        })
    return {"features": feats}


# --------------------------------------------------------------------------- #
def main() -> int:
    log("Stage 22 — Nairobi administrative boundaries")
    a1, a2, wards = load_layers()

    nai1 = fix_geoms(a1[a1["adm1_name"].str.strip().str.lower() == COUNTY.lower()])
    nai2 = fix_geoms(a2[a2["adm1_name"].str.strip().str.lower() == COUNTY.lower()])
    nai3 = fix_geoms(wards[wards["FIRST_PROV"].astype(str).str.strip().str.lower()
                            == COUNTY.lower()])
    log(f"  Nairobi: {len(nai1)} county, {len(nai2)} sub-county, {len(nai3)} ward")

    county_poly = nai1.geometry.union_all() if hasattr(nai1.geometry, "union_all") \
        else nai1.geometry.unary_union
    nai3, ward_flags = clip_wards(nai3, county_poly)
    log(f"  wards clipped to county: {len(nai3)} kept, "
        f"{len(ward_flags)} flagged for source spill")

    gdf = build(nai1, nai2, nai3)
    OUT.mkdir(parents=True, exist_ok=True)

    gj = OUT / "nairobi_admin.geojson"
    gdf.to_file(gj, driver="GeoJSON")
    log(f"  wrote {gj.relative_to(ROOT)}  ({gj.stat().st_size / 1024:.0f} KB)")

    rep = checks(gdf)
    rep["ward_source_spill"] = ward_flags
    if ward_flags:
        rep["caveats"].append(
            f"{len(ward_flags)} ward polygon(s) were clipped to the county "
            "boundary because the source layer digitised them outside it "
            "(see ward_source_spill); the worst is a phantom ~57 km2 "
            "'Makongeni' reaching -1.05 deg S.")
    (OUT / "nairobi_admin_report.json").write_text(json.dumps(rep, indent=2))
    log(f"  checks: {rep['checks']}")
    for f in rep["failures"]:
        log(f"    FAIL: {f}")
    log(f"  county area {rep['county_area_km2']} km2 "
        f"(published {PUBLISHED_COUNTY_AREA_KM2}, "
        f"delta {rep['county_area_delta_pct']:+.2f}%)")
    log(f"  DHS clusters inside county: "
        f"{rep['dhs_clusters_inside_county']}/{rep['dhs_clusters_in_panel']}")

    WEB.mkdir(parents=True, exist_ok=True)
    web = to_web(gdf)
    wp = WEB / "nairobi_admin.json"
    wp.write_text(json.dumps(web, separators=(",", ":")))
    log(f"  wrote {wp.relative_to(ROOT)}  ({wp.stat().st_size / 1024:.0f} KB, "
        f"{len(web['features'])} features)")

    return 0 if rep["checks"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
