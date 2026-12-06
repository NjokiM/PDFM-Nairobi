#!/usr/bin/env python3
"""Stage 22 — export the planning-platform data bundle (webapp/data/platform/*.json).

The map bundle from stage 21 answers "what did the model produce". This bundle
answers "what should a planner do": city totals by year, per-cell facility
access, per-cell treated/untreated arithmetic, and sub-county / ward roll-ups.

Inputs (analysis/out/, data/raw/, results/):
  nairobi_superres_2030.csv        196 S2 L12 cells: prevalence, pop/women 2020, n_1km
  nairobi_mh_burden_2021_2030.csv  per-cell per-year population, burden, treated (2 surfaces)
  nairobi_mh_forecast_summary.json city totals by year (stage 16) + data caveats
  facility_report.json             counts, tier split, accessibility method + caveats
  nairobi_health_facilities.csv    classified facility layer (lat/lon, tier, is_mh_*)
  nairobi_admin.json               county / 17 sub-counties / 84 wards as rings
  results/nairobi_forecast_metrics.csv + _meta.json   backtest accuracy

Outputs (webapp/data/platform/):
  summary.json      city totals 2021-2030 per surface, snapshots, facility + access
                    summary, model accuracy, caveats. Totals are stage 16's, verbatim.
  cells.json        per-cell: pop/women/men by year, burden + treated by surface and
                    year, straight-line km to nearest specialist and nearest broad
                    MH facility, sub-county + ward assignment.
  admin.json        county + 17 sub-counties + 84 wards: cells, population, women,
                    pop-weighted prevalence, burden 2021/2025/2030, treated and
                    untreated 2030, access distance stats, facilities inside.
  facilities_all.json  the 5 specialist + 52 broad-MH points, for the access lens.

Rules: allow_nan=False everywhere; an unmeasured field is null, never 0. Access
distances are great-circle (haversine) km, straight-line — not routed travel.
Cells are assigned to areas by cell CENTROID, so a ward smaller than a ~4 km cell
may receive no cells; it is reported with null values, not zeros.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import s2sphere
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.prepared import prep

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
RES = ROOT / "results"
RAW = ROOT / "data" / "raw"
WEB = ROOT / "webapp" / "data" / "platform"
WEB.mkdir(parents=True, exist_ok=True)

PRIORITY_KM = 3.0      # "more than 3 km straight-line from a specialist facility"
PRIORITY_QUARTILE = 0.75


def j(path: Path):
    with open(path) as f:
        return json.load(f)


def dump(name: str, obj) -> None:
    with open(WEB / name, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)
    print(f"  {name}: {len(json.dumps(obj)) // 1024} KB")


def num(v, nd: int | None = None):
    """NaN/None -> None (never 0); else float, optionally rounded."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    v = float(v)
    return v if nd is None else round(v, nd)


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised great-circle distance in km (broadcasting)."""
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def median(vals):
    v = [x for x in vals if x is not None and not pd.isna(x)]
    return round(float(np.median(v)), 3) if v else None


def mean(vals):
    v = [x for x in vals if x is not None and not pd.isna(x)]
    return round(float(np.mean(v)), 3) if v else None


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
sup = pd.read_csv(OUT / "nairobi_superres_2030.csv")
bur = pd.read_csv(OUT / "nairobi_mh_burden_2021_2030.csv")
summ16 = j(OUT / "nairobi_mh_forecast_summary.json")
frep = j(OUT / "facility_report.json")
fac = pd.read_csv(RAW / "nairobi_health_facilities.csv")
admin = j(ROOT / "webapp" / "data" / "nairobi_admin.json")["features"]

YEAR0, YEAR1 = 2021, 2030
YEARS = list(range(YEAR0, YEAR1 + 1))
SURFACES = ("ipv_linked", "diagnosis")

# ---------------------------------------------------------------------------
# facilities: specialist (T1+T2) and broad (T1+T2+T3)
# ---------------------------------------------------------------------------
spec = fac[fac["is_mh_defensible"].astype(bool)]
broad = fac[fac["is_mh_broad"].astype(bool)]


def fac_point(r):
    return {
        "name": str(r.name),
        "lat": round(float(r.lat), 6),
        "lon": round(float(r.lon), 6),
        "tier": str(r.tier),
        "amenity": None if pd.isna(r.amenity) else str(r.amenity),
        "healthcare": None if pd.isna(r.healthcare) else str(r.healthcare),
        "speciality": None if pd.isna(r.speciality) else str(r.speciality),
    }


spec_pts = [fac_point(r) for r in spec.itertuples()]
broad_pts = [fac_point(r) for r in broad.itertuples()]
assert len(spec_pts) == frep["mh_defensible_count"], (len(spec_pts), frep["mh_defensible_count"])
assert len(broad_pts) == frep["mh_broad_count"], (len(broad_pts), frep["mh_broad_count"])

# ---------------------------------------------------------------------------
# per-cell: population, burden, treated, access distance
# ---------------------------------------------------------------------------
bur = bur.copy()
# burden_men is null for ipv_linked (KDHS measures no male IPV) -> the male half
# is genuinely unmeasured; treat as 0 only for the total, exactly as stage 21.
for col in ("burden_women", "burden_men", "treated_women", "treated_men"):
    bur[col] = bur[col].fillna(0.0)

cell_ids = sup["s2_l12"].astype(str).tolist()
sup = sup.set_index(sup["s2_l12"].astype(str))

lat = sup.loc[cell_ids, "lat"].to_numpy(float)
lon = sup.loc[cell_ids, "lon"].to_numpy(float)

d_spec = np.min(haversine_km(lat[:, None], lon[:, None],
                             np.array([f["lat"] for f in spec_pts])[None, :],
                             np.array([f["lon"] for f in spec_pts])[None, :]), axis=1)
d_broad = np.min(haversine_km(lat[:, None], lon[:, None],
                              np.array([f["lat"] for f in broad_pts])[None, :],
                              np.array([f["lon"] for f in broad_pts])[None, :]), axis=1)
i_spec = np.argmin(haversine_km(lat[:, None], lon[:, None],
                                np.array([f["lat"] for f in spec_pts])[None, :],
                                np.array([f["lon"] for f in spec_pts])[None, :]), axis=1)
i_broad = np.argmin(haversine_km(lat[:, None], lon[:, None],
                                 np.array([f["lat"] for f in broad_pts])[None, :],
                                 np.array([f["lon"] for f in broad_pts])[None, :]), axis=1)

# admin geometries
def geom_of(f):
    polys = []
    for ring in f["rings"]:
        if not ring or len(ring) < 4:
            continue
        p = Polygon(ring)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return None
    return MultiPolygon(polys) if len(polys) > 1 else polys[0]


geo = [(f, geom_of(f)) for f in admin]
geo = [(f, g, prep(g)) for f, g in geo if g is not None]
county = [(f, g, pg) for f, g, pg in geo if f["level"] == 1]
subs = [(f, g, pg) for f, g, pg in geo if f["level"] == 2]
wards = [(f, g, pg) for f, g, pg in geo if f["level"] == 3]

county_geom = county[0][1]


def cell_polygon(cid: str) -> Polygon:
    """The true S2 L12 footprint of a cell, as a shapely polygon in lon/lat."""
    cell = s2sphere.Cell(s2sphere.CellId.from_token(cid))
    ring = []
    for i in range(4):
        ll = s2sphere.LatLng.from_point(cell.get_vertex(i))
        ring.append((ll.lng().degrees, ll.lat().degrees))
    p = Polygon(ring)
    return p if p.is_valid else p.buffer(0)


def area_weights(level_feats, label: str):
    """cell index -> {area name: share of the cell's footprint inside that area}.

    Areal weighting, not centroid assignment: an S2 L12 cell is ~4 km2, several
    times the area of a Nairobi ward, so a centroid would hand one cell's entire
    population (up to ~390 k people) to whichever 1 km2 ward happens to hold that
    single point, and would leave wards holding no centroid at zero.
    """
    W = {f["name"]: {} for f, _g, _pg in level_feats}
    outside = 0
    for i, cid in enumerate(cell_ids):
        sq = cell_polygon(cid)
        clip = sq.intersection(county_geom)
        if clip.is_empty or clip.area <= 0:
            clip = sq
            outside += 1
        a = clip.area
        for f, g, _pg in level_feats:
            inter = clip.intersection(g).area
            if inter > 0:
                W[f["name"]][i] = inter / a
    covered = sum(sum(w.values()) for w in W.values()) / len(cell_ids)
    # Renormalise each cell's shares to sum to 1, so area totals close on the
    # county total. The ward layer carries 84 of Nairobi's 85 wards, so before
    # normalisation ~0.4% of the city's footprint belongs to no ward; that share
    # is spread over the wards that do cover it, and the raw figure is reported.
    tot = {}
    for ws in W.values():
        for i, w in ws.items():
            tot[i] = tot.get(i, 0.0) + w
    for ws in W.values():
        for i in list(ws):
            ws[i] = ws[i] / tot[i] if tot[i] > 0 else 0.0
    print(f"  {label}: {len(W)} areas, mean raw coverage {covered:.4f} "
          f"(renormalised to 1)"
          f"{f', {outside} cell(s) outside the county boundary' if outside else ''}")
    return W, covered


W_sub, cov_sub = area_weights(subs, "sub-county")
W_ward, cov_ward = area_weights(wards, "ward")


def dominant(W):
    """Each cell's largest-overlap area, for the per-cell label."""
    out = [None] * len(cell_ids)
    best = [0.0] * len(cell_ids)
    for name, ws in W.items():
        for i, w in ws.items():
            if w > best[i]:
                best[i] = w
                out[i] = name
    return out


cell_sub = dominant(W_sub)
cell_ward = dominant(W_ward)
assert all(v is not None for v in cell_sub), "a cell fell outside every sub-county"

# ward -> sub-county: representative point of the ward polygon
ward_parent = {}
for f, g, _pg in wards:
    rp = g.representative_point()
    hit = [s[0]["name"] for s in subs if s[2].contains(rp)]
    ward_parent[f["name"]] = hit[0] if len(hit) == 1 else None

# ---------------------------------------------------------------------------
# cells.json
# ---------------------------------------------------------------------------
bt = bur.pivot_table(index=["s2_l12", "year"], columns="surface",
                     values=["population", "burden_women", "burden_men",
                             "treated_women", "treated_men"], aggfunc="first")


def cell_series(cid: str, col: str, surf: str, year: int):
    try:
        v = bt.loc[(cid, year), (col, surf)]
    except KeyError:
        return None
    return num(v, 1)


cells_out = {}
for k, cid in enumerate(cell_ids):
    row = sup.loc[cid]
    # Per-year series are ARRAYS aligned to `years` (2021..2030): 196 cells x 10
    # years of dict keys would triple the file for no gain.
    pop = [cell_series(cid, "population", "ipv_linked", y) for y in YEARS]
    # Women 15-49 per cell: stage 13 carries a per-cell women share for 2020; it
    # is applied to the per-year population. Male 15-49 has no per-cell estimate
    # (only the census share at city level, reported in summary.json), so it is
    # absent here rather than approximated.
    w_share = float(row["women_15_49_2020"] / row["pop_2020"]) if row["pop_2020"] else None
    women = [None if (p is None or w_share is None) else round(p * w_share, 1) for p in pop]
    burden_s, treated_s = {}, {}
    for s in SURFACES:
        burden_s[s] = []
        treated_s[s] = []
        for y in YEARS:
            bw = cell_series(cid, "burden_women", s, y)
            bm = cell_series(cid, "burden_men", s, y)
            burden_s[s].append(None if bw is None else round((bw or 0) + (bm or 0), 1))
            tw = cell_series(cid, "treated_women", s, y)
            tm = cell_series(cid, "treated_men", s, y)
            treated_s[s].append(None if tw is None else round((tw or 0) + (tm or 0), 1))
    cells_out[cid] = {
        "id": cid,
        "lat": round(float(row["lat"]), 6),
        "lon": round(float(row["lon"]), 6),
        "prev": round(float(row["prevalence"]), 4),
        "n1km": int(row["n_1km_cells"]),
        "near_km": round(float(row["nearest_cluster_km"]), 2),
        "pop2020": float(row["pop_2020"]),
        "pop": pop,
        "women": women,
        "burden": burden_s,
        "treated": treated_s,
        "d_spec_km": round(float(d_spec[k]), 3),
        "d_spec_name": spec_pts[int(i_spec[k])]["name"],
        "d_broad_km": round(float(d_broad[k]), 3),
        "d_broad_name": broad_pts[int(i_broad[k])]["name"],
        "sub_county": cell_sub[k],
        "ward": cell_ward[k],
    }

# ---------------------------------------------------------------------------
# summary.json — totals verbatim from stage 16, plus platform-level roll-ups
# ---------------------------------------------------------------------------
by_year = summ16["by_year"]
totals = {s: [] for s in SURFACES}
for r in by_year:
    s = r["surface"]
    b = num(r["burden_total"], 1)
    t = num(r["treated_total"], 1)
    totals[s].append({
        "year": int(r["year"]),
        "population": num(r["population"], 1),
        "women_15_49": num(r["population_women_15_49"], 1),
        "men_15_49": num(r["population_men_15_49"], 1),
        "burden_women": num(r["burden_women"], 1),
        "burden_men": num(r["burden_men"], 1),
        "burden_men_if_rate_equal": num(r["burden_men_if_rate_equal"], 1),
        "burden": b,
        "treated_women": num(r["treated_women"], 1),
        "treated_men": num(r["treated_men"], 1),
        "treated": t,
        "untreated": None if (b is None or t is None) else round(b - t, 1),
        "coverage_pct": None if (b is None or t is None or b == 0) else round(100 * t / b, 2),
    })
    totals[s].sort(key=lambda d: d["year"])

snap = {str(y): {s: next(d for d in totals[s] if d["year"] == y) for s in SURFACES}
        for y in (YEAR0, YEAR1)}


def pct_change(a, b):
    if a in (None, 0) or b is None:
        return None
    return round(100 * (b - a) / a, 2)


change = {
    "population_pct": pct_change(snap["2021"]["ipv_linked"]["population"],
                                 snap["2030"]["ipv_linked"]["population"]),
    "ipv_burden_pct": pct_change(snap["2021"]["ipv_linked"]["burden"],
                                 snap["2030"]["ipv_linked"]["burden"]),
    "dx_burden_pct": pct_change(snap["2021"]["diagnosis"]["burden"],
                                snap["2030"]["diagnosis"]["burden"]),
    "ipv_untreated_pct": pct_change(snap["2021"]["ipv_linked"]["untreated"],
                                    snap["2030"]["ipv_linked"]["untreated"]),
    "dx_untreated_pct": pct_change(snap["2021"]["diagnosis"]["untreated"],
                                   snap["2030"]["diagnosis"]["untreated"]),
}

# cell-derived totals, so the map lens can be reconciled against an exported sum
cell_totals = {s: [] for s in SURFACES}
recon = {s: {"max_abs_diff_burden": 0.0, "max_abs_diff_treated": 0.0} for s in SURFACES}
for s in SURFACES:
    for y in YEARS:
        i = y - YEAR0
        bsum = math.fsum(cells_out[c]["burden"][s][i] or 0.0 for c in cell_ids)
        tsum = math.fsum(cells_out[c]["treated"][s][i] or 0.0 for c in cell_ids)
        cell_totals[s].append({"year": y, "burden": round(bsum, 1), "treated": round(tsum, 1),
                               "untreated": round(bsum - tsum, 1)})
        ref = next(d for d in totals[s] if d["year"] == y)
        recon[s]["max_abs_diff_burden"] = max(recon[s]["max_abs_diff_burden"],
                                              abs(bsum - (ref["burden"] or 0.0)))
        recon[s]["max_abs_diff_treated"] = max(recon[s]["max_abs_diff_treated"],
                                               abs(tsum - (ref["treated"] or 0.0)))

pop_2020_sum = math.fsum(cells_out[c]["pop2020"] for c in cell_ids)
recon["population_2020_cells"] = round(pop_2020_sum, 3)
recon["population_2020_cells_rounded"] = round(pop_2020_sum)

# access summary
d_spec_list = [cells_out[c]["d_spec_km"] for c in cell_ids]
d_broad_list = [cells_out[c]["d_broad_km"] for c in cell_ids]
pop2030 = np.array([cells_out[c]["pop"][YEAR1 - YEAR0] or 0.0 for c in cell_ids])
spec_arr = np.array(d_spec_list)
access = {
    "cells": len(cell_ids),
    "median_d_spec_km": median(d_spec_list),
    "mean_d_spec_km": mean(d_spec_list),
    "max_d_spec_km": round(float(np.max(spec_arr)), 3),
    "pop_weighted_median_d_spec_km": None,
    "median_d_broad_km": median(d_broad_list),
    "mean_d_broad_km": mean(d_broad_list),
    "share_cells_gt_3km_specialist": round(float(np.mean(spec_arr > PRIORITY_KM)), 4),
    "share_pop_2030_gt_3km_specialist": round(
        float(pop2030[spec_arr > PRIORITY_KM].sum() / pop2030.sum()), 4) if pop2030.sum() else None,
    "specialist_per_100k_2030": round(100000 * len(spec_pts) / pop2030.sum(), 3) if pop2030.sum() else None,
    "people_per_specialist_2021": round(
        next(d["population"] for d in totals["ipv_linked"] if d["year"] == YEAR0) / len(spec_pts))
    if len(spec_pts) else None,
    "people_per_specialist_2030": round(pop2030.sum() / len(spec_pts)) if len(spec_pts) else None,
    "method": "great-circle (haversine) km from each cell centroid to the nearest facility; straight-line, not routed",
}
order = np.argsort(spec_arr)
cum = np.cumsum(pop2030[order])
if cum[-1] > 0:
    k = int(np.searchsorted(cum, cum[-1] / 2))
    access["pop_weighted_median_d_spec_km"] = round(float(spec_arr[order][k]), 3)

# priority rule
untreated_2030 = np.array([(cells_out[c]["burden"]["ipv_linked"][-1] or 0.0)
                           - (cells_out[c]["treated"]["ipv_linked"][-1] or 0.0)
                           for c in cell_ids])
q75 = float(np.quantile(untreated_2030, PRIORITY_QUARTILE))
priority_ids = [cid for k, cid in enumerate(cell_ids)
                if untreated_2030[k] >= q75 and spec_arr[k] > PRIORITY_KM]
priority = {
    "rule": (f"cells in the top quartile of untreated IPV-linked burden in {YEAR1} "
             f"(>= {round(q75, 1)} people) AND more than {PRIORITY_KM:.0f} km straight-line "
             f"from the nearest specialist mental-health facility"),
    "threshold_untreated_2030": round(q75, 1),
    "threshold_km": PRIORITY_KM,
    "n_cells": len(priority_ids),
    "untreated_2030_in_priority_cells": round(float(sum(
        untreated_2030[cell_ids.index(c)] for c in priority_ids)), 1),
    "share_of_city_untreated_2030": round(float(sum(
        untreated_2030[cell_ids.index(c)] for c in priority_ids) / untreated_2030.sum()), 4)
    if untreated_2030.sum() else None,
    "cells": priority_ids,
}

# model accuracy
met = pd.read_csv(RES / "nairobi_forecast_metrics.csv")
met_meta = j(RES / "nairobi_forecast_metrics_meta.json")
bt_summary = []
for (b, m), g in met.groupby(["backtest", "model"]):
    bt_summary.append({
        "backtest": b, "model": m, "horizons": int(g["horizon"].nunique()),
        "mean_wmape": round(float(g["wMAPE"].mean()), 4),
        "mean_mape": round(float(g["MAPE"].mean()), 4),
        "mean_r2": round(float(g["R2"].mean()), 4),
    })
best = min(bt_summary, key=lambda r: r["mean_wmape"]) if bt_summary else None

accuracy = {
    "scope": met_meta.get("scope"),
    "note": ("Backtest of the POPULATION forecast, not of mental-health burden: no observed "
             "Kenya mental-health time series exists to validate against."),
    "by_backtest_model": sorted(bt_summary, key=lambda r: (r["backtest"], r["mean_wmape"])),
    "best": best,
}

summary = {
    "generated_by": "analysis/22_platform_data.py",
    "city": "Nairobi",
    "years": YEARS,
    "surfaces": list(SURFACES),
    "surface_labels": {
        "ipv_linked": "IPV-linked (mental-health-linked proxy, women only)",
        "diagnosis": "Diagnosed depression/anxiety (KDHS 14.6C rates)",
    },
    "by_year": by_year,
    "totals": totals,
    "snapshot": snap,
    "change_2021_2030": change,
    "cell_totals": cell_totals,
    "reconciliation": recon,
    "facilities": {
        "total_in_bbox": frep["nairobi_facilities_total"],
        "specialist": frep["mh_defensible_count"],
        "broad": frep["mh_broad_count"],
        "tier_counts": frep["tier_counts"],
        "specialist_list": [{"name": f["name"], "tier": f["tier"],
                             "lat": round(f["lat"], 6), "lon": round(f["lon"], 6)}
                            for f in spec_pts],
        "accessibility_method": frep["accessibility_method"],
        "caveats": frep["caveats"],
    },
    "access": access,
    "priority": priority,
    "accuracy": accuracy,
    "rates": summ16["county_rates"],
    "lambda": summ16["lambda"],
    "sensitivity": summ16["sensitivity"],
    "caveats": summ16["data_caveats"],
    "platform_caveats": [
        "Access distances are straight-line (great-circle) from cell centroids to facility points; "
        "real travel time is longer. Treat them as a floor, not a journey time.",
        "Sub-county and ward figures are areal-weighted: each S2 L12 cell (~4 km2) contributes to "
        "every area in proportion to how much of its true footprint falls inside that area. "
        "Values are therefore shares of a ~4 km2 cell, not counts measured at ward level.",
        "Facility counts say nothing about capacity (beds, staff, opening hours) — no capacity data exists here.",
        "Only the 5 facilities tagged T1 psychiatry / T2 psychotherapist are counted as specialist; "
        "T3 counselling points are mostly HIV counselling desks and are shown separately as 'broad'.",
    ],
}

# ---------------------------------------------------------------------------
# admin.json — county, 17 sub-counties, 84 wards
# ---------------------------------------------------------------------------
bur_idx = bur.set_index(["s2_l12", "year", "surface"])


def cell_val(cid, year, surf, col):
    try:
        return float(bur_idx.loc[(cid, year, surf), col])
    except KeyError:
        return None


def wmedian(pairs):
    """Weighted median of [(value, weight)]."""
    pairs = [(v, w) for v, w in pairs if v is not None and w > 0]
    if not pairs:
        return None
    pairs.sort()
    half = 0.5 * sum(w for _v, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= half:
            return round(float(v), 3)
    return round(float(pairs[-1][0]), 3)


def aggregate(name, level, parent, area_km2, weights, feats):
    """Area figures from areal weights: value = sum(share_cell_in_area * cell value)."""
    ws = {i: w for i, w in weights.items() if w > 0}
    if not ws:
        return {
            "name": name, "level": level, "parent": parent, "area_km2": area_km2,
            "cells": 0, "coverage": 0.0, "has_cells": False,
            "pop_2021": None, "pop_2030": None, "women_2021": None, "women_2030": None,
            "prev_women": None,
            "burden": {s: {str(y): None for y in (YEAR0, 2025, YEAR1)} for s in SURFACES},
            "treated": {s: {"2030": None} for s in SURFACES},
            "untreated": {s: {"2030": None} for s in SURFACES},
            "d_spec_km": {"median": None, "mean": None, "max": None},
            "d_broad_km": {"median": None, "mean": None},
            "facilities": {"specialist": 0, "broad": 0},
            "note": "no grid cell overlaps this area",
        }

    def wsum(fn):
        return math.fsum(w * (fn(cell_ids[i]) or 0.0) for i, w in ws.items())

    pop21 = wsum(lambda c: cells_out[c]["pop"][0])
    pop30 = wsum(lambda c: cells_out[c]["pop"][-1])
    w21 = wsum(lambda c: cells_out[c]["women"][0])
    w30 = wsum(lambda c: cells_out[c]["women"][-1])
    w20 = wsum(lambda c: float(sup.loc[c, "women_15_49_2020"]))
    prev = (wsum(lambda c: float(sup.loc[c, "prevalence"]) * float(sup.loc[c, "women_15_49_2020"]))
            / w20) if w20 else None
    burden, treated, untreated = {}, {}, {}
    for s in SURFACES:
        burden[s] = {str(y): round(wsum(lambda c, y=y, s=s: cell_val(c, y, s, "burden_women")
                                        + (cell_val(c, y, s, "burden_men") or 0.0)), 1)
                     for y in (YEAR0, 2025, YEAR1)}
        tw = wsum(lambda c, s=s: cell_val(c, YEAR1, s, "treated_women")
                  + (cell_val(c, YEAR1, s, "treated_men") or 0.0))
        treated[s] = {"2030": round(tw, 1)}
        untreated[s] = {"2030": round(burden[s][str(YEAR1)] - tw, 1)}
    ds = [(cells_out[cell_ids[i]]["d_spec_km"], w) for i, w in ws.items()]
    db = [(cells_out[cell_ids[i]]["d_broad_km"], w) for i, w in ws.items()]
    dw = sum(w for _v, w in ds)
    fspec = sum(1 for f in spec_pts if feats.contains(Point(f["lon"], f["lat"])))
    fbroad = sum(1 for f in broad_pts if feats.contains(Point(f["lon"], f["lat"])))
    return {
        "name": name, "level": level, "parent": parent, "area_km2": area_km2,
        "cells": sum(1 for w in ws.values() if w >= 0.01),
        "coverage": round(sum(ws.values()), 4),
        "has_cells": True,
        "pop_2021": round(pop21, 1), "pop_2030": round(pop30, 1),
        "women_2021": round(w21, 1), "women_2030": round(w30, 1),
        "prev_women": round(prev, 5) if prev is not None else None,
        "burden": burden, "treated": treated, "untreated": untreated,
        "d_spec_km": {"median": wmedian(ds),
                      "mean": round(sum(v * w for v, w in ds) / dw, 3) if dw else None,
                      "max": round(float(max(v for v, _w in ds)), 3) if ds else None},
        "d_broad_km": {"median": wmedian(db),
                       "mean": round(sum(v * w for v, w in db) / sum(w for _v, w in db), 3)
                       if db else None},
        "facilities": {"specialist": fspec, "broad": fbroad},
    }


sub_by_name = {f["name"]: (f, g) for f, g, _pg in subs}
ward_by_name = {f["name"]: (f, g) for f, g, _pg in wards}
county_f = county[0][0]

sub_areas = [aggregate(nm, 2, "Nairobi", f["area_km2"], W_sub[nm], g)
             for nm, (f, g) in sub_by_name.items()]
sub_areas.sort(key=lambda d: d["name"])

ward_areas = [aggregate(nm, 3, ward_parent.get(nm), f["area_km2"], W_ward[nm], g)
              for nm, (f, g) in ward_by_name.items()]
ward_areas.sort(key=lambda d: (d["parent"] or "zz", d["name"]))

county_area = aggregate("Nairobi", 1, None, county_f["area_km2"],
                        {i: 1.0 for i in range(len(cell_ids))}, county_geom)

w_sum = math.fsum(w["pop_2021"] or 0.0 for w in ward_areas)
s_sum = math.fsum(s["pop_2021"] or 0.0 for s in sub_areas)
c_pop = county_area["pop_2021"]
closure = {
    "ward_pop_2021_sum": round(w_sum, 3),
    "subcounty_pop_2021_sum": round(s_sum, 3),
    "county_pop_2021": c_pop,
    "max_abs_diff": round(max(abs(w_sum - c_pop), abs(s_sum - c_pop)), 9),
    "ward_layer_raw_coverage": round(cov_ward, 4),
    "subcounty_layer_raw_coverage": round(cov_sub, 4),
}

admin_doc = {
    "generated_by": "analysis/22_platform_data.py",
    "assignment": "areal weighting: each cell's true S2 L12 footprint (s2sphere vertices, "
                  "clipped to the county polygon) is intersected with every area; the area "
                  "receives the cell value times the share of the footprint inside it",
    "levels": {"1": "county", "2": "sub-county", "3": "ward"},
    "county": county_area,
    "subcounties": sub_areas,
    "wards": ward_areas,
    "closure": closure,
    "notes": [
        "Every ward and sub-county with any cell overlap carries values; "
        f"{sum(1 for w in ward_areas if not w['has_cells'])} of {len(ward_areas)} wards have none. "
        "'cells' counts cells with at least 1% of their footprint inside the area; "
        "'coverage' is the summed footprint share, in cell-equivalents (a 4 km2 cell = 1.0), "
        "so it measures how much grid area the polygon actually covers.",
        "Population, women and men are sums of cell forecasts; prevalence is weighted by "
        "women aged 15-49 in 2020.",
    ],
}

dump("summary.json", summary)
dump("cells.json", {"cells": cells_out})
dump("admin.json", admin_doc)
dump("facilities_all.json", {
    "specialist": spec_pts,
    "broad": broad_pts,
    "counts": {"specialist": len(spec_pts), "broad": len(broad_pts),
               "total_in_bbox": frep["nairobi_facilities_total"]},
    "note": "specialist = T1 psychiatry + T2 psychotherapist; broad = T1+T2+T3 counselling. "
            "T3 points are mostly HIV counselling desks, not mental-health services.",
})

print(f"\ncells {len(cells_out)} | sub-counties {len(sub_areas)} | wards {len(ward_areas)}"
      f" ({sum(1 for w in ward_areas if not w['has_cells'])} with no cell overlap)")
print(f"pop 2020 (cell sum) {recon['population_2020_cells']} -> rounded {recon['population_2020_cells_rounded']}")
print(f"closure max abs diff {closure['max_abs_diff']}")
print(f"priority cells {priority['n_cells']} | untreated 2030 {priority['untreated_2030_in_priority_cells']}")
print(f"access: median {access['median_d_spec_km']} km to specialist; "
      f"{access['share_pop_2030_gt_3km_specialist']:.1%} of 2030 population > 3 km")
