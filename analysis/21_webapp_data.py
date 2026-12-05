#!/usr/bin/env python3
"""Stage 21 — export the webapp data bundle (webapp/data/*.json) from pipeline outputs.

Inputs (analysis/out/, results/):
  nairobi_superres_2030.csv      430 S2 L12 cells: prevalence, pop, burden 2020/2030
  nairobi_mh_burden_2021_2030.csv per-cell per-year burden, surfaces ipv_linked/diagnosis
  ipv_geostat_grid.csv           36,964 pts national 4km geostat surface (Nairobi subset used)
  facility_accessibility.csv     per-cluster travel to nearest MH facility
  facilities_geo.json (stage 18) MH facility points  — fallback: mh_facilities.json
  mh_cluster_outcomes.csv        1691 clusters with county, IPV counts
  mh_county.csv                  KDHS 2022 depression/anxiety by county (Table 14.6C)
  nairobi_forecast_metrics.csv   backtest metrics per model
  ipv_geostat_fit.json           gpboost GLMM fit summary

Outputs: webapp/data/{cells,burden,facilities,counties,metrics,fit}.json
"""
from __future__ import annotations
import json, math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
RES = ROOT / "results"
WEB = ROOT / "webapp" / "data"
WEB.mkdir(parents=True, exist_ok=True)


def j(path: Path):
    with open(path) as f:
        return json.load(f)


def dump(name: str, obj) -> None:
    with open(WEB / name, "w") as f:
        json.dump(obj, f, separators=(",", ":"), allow_nan=False)
    print(f"  {name}: {len(json.dumps(obj)) // 1024} KB")


# ---- cells: one feature per Nairobi S2 L12 cell ------------------------------
cells = pd.read_csv(OUT / "nairobi_superres_2030.csv")
burden = pd.read_csv(OUT / "nairobi_mh_burden_2021_2030.csv")

feat = {
    str(r.s2_l12): {
        "lat": round(float(r.lat), 6),
        "lon": round(float(r.lon), 6),
        "prev": round(float(r.prevalence), 4),
        "pop2020": round(float(r.pop_2020), 1),
        "pop2030": round(float(r.pop_2030), 1),
        "burden2020": round(float(r.burden_2020), 1),
        "burden2030": round(float(r.burden_2030), 1),
        "n1km": int(r.n_1km_cells),
        "near_km": round(float(r.nearest_cluster_km), 2),
    }
    for r in cells.itertuples()
}

# per-year burden series keyed by cell -> surface -> year -> burden
b = burden.copy()
# burden_men is null for ipv_linked (KDHS has no male IPV measurement), so a
# plain sum would produce NaN. Treat the missing male half as zero: the
# headline is the women-only burden, which is what is estimable.
b["burden"] = b["burden_women"].fillna(0) + b["burden_men"].fillna(0)
b = b.pivot_table(index="s2_l12", columns=["surface", "year"], values="burden", aggfunc="first")
series = {}
for cid, row in b.iterrows():
    d = {}
    for (surf, yr), v in row.items():
        if pd.notna(v):
            d.setdefault(surf, {})[int(yr)] = round(float(v), 1)
    if d:
        series[str(cid)] = d

dump("cells.json", {"cells": feat})
dump("burden.json", {"series": series})

# ---- facilities -------------------------------------------------------------
rep = j(OUT / "facility_report.json")
facilities = [
    {k: (None if pd.isna(v) else v) for k, v in f.items() if not isinstance(v, (dict, list))}
    for f in rep.get("mh_defensible_facilities", [])
]
dump("facilities.json", facilities)
print(f"  facilities: {len(facilities)}")

# ---- counties: KDHS depression/anxiety + IPV linkage ------------------------
mh = pd.read_csv(OUT / "mh_county.csv")
link = pd.read_csv(OUT / "gbv_mh_county_linkage.csv")
lk = link.set_index("county_key")[["ipv_women", "clusters", "ipv_women_cases"]].to_dict("index")
counties = []
for r in mh.itertuples():
    key = r.county_report.lower().replace(" ", "_")
    e = lk.get(key, {})
    counties.append({
        "county": r.county_report,
        "mh_women": None if pd.isna(r.women_prev_pct) else float(r.women_prev_pct),
        "mh_men": None if pd.isna(r.men_prev_pct) else float(r.men_prev_pct),
        "mh_women_n": None if pd.isna(r.women_n_unweighted) else int(r.women_n_unweighted),
        "treat_women": None if pd.isna(r.women_treat_pct) else float(r.women_treat_pct),
        "ipv": None if not e else round(float(e.get("ipv_women") or 0), 4),
        "clusters": None if not e else int(e.get("clusters") or 0),
    })
dump("counties.json", {"counties": counties})

# ---- model metrics ----------------------------------------------------------
metrics = pd.read_csv(RES / "nairobi_forecast_metrics.csv").to_dict("records")
dump("metrics.json", {"rows": metrics, "meta": j(RES / "nairobi_forecast_metrics_meta.json")})
dump("fit.json", j(OUT / "ipv_geostat_fit.json"))

print(f"cells: {len(feat)}, burden series: {len(series)}")
