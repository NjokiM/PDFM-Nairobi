#!/usr/bin/env python3
"""
17_facilities.py -- Nairobi mental-health / health facility layer + accessibility.

THESIS PILLAR: "compute accessibility to mental-health facilities" and
"optimise locations for new fixed/mobile sites".

SOURCES (both verified from this host):
  A. HDX hotosm_ken_health_facilities (OSM-derived GeoJSON, 2779 points,
     source=Heat-OSM/KRCS2023). Carries `amenity`, `healthcare`,
     `healthcare_speciality`, `name`, and coordinates.
  B. HDX kenya-health-facilities-in-kenya (OCHA 2017 XLSX, 8932 facilities)
     -- rich ATTRIBUTES (Keph level, facility type, owner, beds, cots, ward)
     but NO coordinates.

METHOD: B gives the authoritative registry and the attributes; A gives the
coordinates. They are joined on facility NAME (+ county) to enrich A with B's
attributes. Facilities present in A but unmatched to B keep their OSM tags.

MENTAL-HEALTH CLASSIFICATION (explicit, ordered, reported per rule):
  1. healthcare_speciality in {mental, psychiatry, psychological,
     psychiatric_care, mental_health, counselling}      -> "mh_speciality"
  2. healthcare in {psychiatry, mental, mental_health, psychotherapy,
     psychiatric, psychologist, counselling, counseling} -> "mh_healthcare"
  3. amenity in {psychiatric, mental, clinic, hospital, doctors,
     social_facility, community_centre} AND name matches
     mental|psychiatr|psycholog|counsell|counsel|addiction
     |rehabilitation|substance|mental_health               -> "mh_name"
  4. name matches the MH regex regardless of tag              -> "mh_name"
  5. everything else                                         -> "general"

ACCESSIBILITY: travel time is approximated by a road-distance proxy:
  haversine distance to the facility, then a detour factor of 1.3 (the
  standard urban detour ratio), converted to minutes at a 25 km/h urban
  mean speed. THIS IS AN APPROXIMATION, not routed travel time -- no
  OSRM/routing engine is reachable from this host. Stated plainly because
  the thesis will be challenged on it.

Outputs (data/raw/ and analysis/out/):
  data/raw/nairobi_health_facilities.csv      full classified layer
  data/raw/nairobi_mental_health_facilities.csv  MH subset only
  analysis/out/facility_accessibility.csv      per DHS cluster x facility dist
  analysis/out/facility_report.json            counts, rules, caveats
  analysis/out/nairobi_facility_accessibility.png
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restricted import require  # noqa: E402

require(ROOT / "data" / "kegc8afl_clusters.csv", stage="17_facilities.py")
RAW = ROOT / "data" / "raw"

GEOJSON = RAW / "hotosm_health" / "health_facilities.geojson"
OCHA_XLSX = RAW / "kenya_health_facilities_ocha.xlsx"
S2_CSV = ROOT / "data" / "kegc8afl_clusters.csv"

NAIROBI_BBOX = (-1.35, 36.69, -1.18, 37.07)   # lat_min, lon_min, lat_max, lon_max
DETOUR = 1.3
SPEED_KMH = 25.0

MH_SPECIALITY = {"mental", "mental_health", "psychiatry", "psychiatric",
                  "psychiatric_care", "psychological", "psychologist",
                  "psychotherapist", "psychotherapy", "counselling",
                  "counseling", "addiction", "substance_abuse",
                  "rehabilitation", "mental_care"}
# NOTE: healthcare=alternative means traditional healer -- NOT a mental-health
# service, so it is deliberately excluded.
MH_HEALTHCARE = MH_SPECIALITY | {"mental_hospital"}
MH_NAME_RE = re.compile(
    r"mental|psychiatr|psycholog|counsell|counsel|addiction|"
    r"substance|mental_health|psycho", re.I)
FACILITY_AMENITIES = {"psychiatric", "clinic", "hospital", "doctors",
                      "social_facility", "community_centre", "healthcare"}


def log(m):
    print(m, flush=True)


def in_nairobi(lat, lon) -> bool:
    return (NAIROBI_BBOX[0] <= lat <= NAIROBI_BBOX[2]
            and NAIROBI_BBOX[1] <= lon <= NAIROBI_BBOX[3])


def load_osm() -> pd.DataFrame:
    gj = json.loads(GEOJSON.read_text())
    rows = []
    for f in gj["features"]:
        p = f.get("properties") or {}
        geom = f.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        lon, lat = geom["coordinates"][0], geom["coordinates"][1]
        rows.append({
            "osm_id": p.get("id"), "name": p.get("name") or p.get("name_latin"),
            "amenity": p.get("amenity"), "healthcare": p.get("healthcare"),
            "healthcare_speciality": p.get("healthcare_speciality"),
            "operator_type": p.get("operator_type"),
            "adm1_name": p.get("adm1_name"), "adm2_name": p.get("adm2_name"),
            "lat": lat, "lon": lon,
        })
    df = pd.DataFrame(rows)
    log(f"OSM layer: {len(df)} point facilities, "
        f"{df['adm1_name'].eq('Nairobi').sum()} in Nairobi county")
    return df


def load_ocha() -> pd.DataFrame:
    df = pd.read_excel(OCHA_XLSX)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Name": "name", "County": "county",
                            "Sub county": "sub_county", "Ward": "ward",
                            "Facility type": "facility_type", "Owner": "owner",
                            "Keph level": "keph_level", "Beds": "beds",
                            "Cots": "cots", "Operation status": "status",
                            "Constituency": "constituency"})
    df["county_key"] = df["county"].astype(str).str.upper().str.strip()
    df["name_key"] = df["name"].astype(str).str.upper().str.strip()
    log(f"OCHA registry: {len(df)} facilities, "
        f"{(df['county_key'] == 'NAIROBI').sum()} in Nairobi")
    return df


def _multi(series: pd.Series) -> pd.Series:
    """Split a semicolon-separated OSM multi-value into a lowercase set."""
    def one(v):
        if not isinstance(v, str):
            return frozenset()
        return frozenset(p.strip().lower() for p in v.split(";") if p.strip())
    return series.map(one)


def classify(df: pd.DataFrame) -> pd.Series:
    """Ordered rules -> category label per row.

    OSM multi-value tags (healthcare_speciality, healthcare, amenity) are
    semicolon separated, e.g.
        "general;gynaecology;orthopaedics;psychiatry;urology;physiotherapy"
    so membership must be tested per token, not by exact string equality.
    """
    spec = _multi(df["healthcare_speciality"])
    hc = _multi(df["healthcare"])
    amen = _multi(df["amenity"])
    nm = df["name"].fillna("").astype(str)

    out = pd.Series("general", index=df.index, dtype=object)
    # strict priority: speciality > healthcare > name. Each later rule may only
    # claim rows still labelled "general", otherwise a row tagged
    # healthcare=hospital + speciality=psychiatry would lose its MH label.
    out[spec.map(lambda s: bool(s & MH_SPECIALITY))] = "mh_speciality"
    out[(out == "general") & hc.map(lambda s: bool(s & MH_HEALTHCARE))] = "mh_healthcare"
    nm_hit = nm.str.contains(MH_NAME_RE, na=False)
    out[(out == "general") & nm_hit
        & amen.map(lambda s: bool(s & FACILITY_AMENITIES))] = "mh_name"
    out[(out == "general") & nm_hit] = "mh_name"
    return out


def enrich(osm: pd.DataFrame, ocha: pd.DataFrame) -> pd.DataFrame:
    o = ocha.copy()
    o["name_key"] = o["name_key"].str.replace(r"\s+", " ", regex=True)
    osm["name_key"] = (osm["name"].fillna("").astype(str).str.upper()
                       .str.replace(r"\s+", " ", regex=True).str.strip())
    # only Nairobi-county OCHA rows can join to Nairobi OSM points
    o_nai = o[o["county_key"] == "NAIROBI"]
    keep = ["name_key", "facility_type", "owner", "keph_level", "beds",
            "cots", "status", "ward", "sub_county", "constituency"]
    o_nai = o_nai[keep].drop_duplicates(subset="name_key")
    df = osm.merge(o_nai, on="name_key", how="left")
    df["has_ocha_record"] = df["facility_type"].notna()
    log(f"name join to OCHA registry: {df['has_ocha_record'].sum()} / {len(df)} "
        f"OSM points matched an OCHA record")
    return df


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def accessibility(fac: pd.DataFrame, s2: pd.DataFrame):
    """Per DHS cluster -> nearest MH facility and nearest general facility."""
    nai_clusters = s2[s2["is_nairobi"] == 1].copy()
    if nai_clusters.empty:
        raise SystemExit("no Nairobi clusters in kegc8afl_clusters.csv")
    mh = fac[fac["category"].str.startswith("mh")].reset_index(drop=True)
    gen = fac[fac["category"] == "general"].reset_index(drop=True)
    log(f"accessibility: {len(mh)} MH facilities, {len(gen)} general facilities, "
        f"{len(nai_clusters)} Nairobi clusters")

    rows = []
    for _, c in nai_clusters.iterrows():
        rec = {"cluster_id": c["cluster_id"], "s2_token": c["s2_token"],
               "latitude": c["latitude"], "longitude": c["longitude"]}
        for label, pool in (("mh", mh), ("general", gen)):
            if len(pool) == 0:
                rec[f"nearest_{label}_km"] = np.nan
                rec[f"nearest_{label}_minutes"] = np.nan
                rec[f"n_{label}_within_5km"] = 0
                continue
            d = haversine(c["latitude"], c["longitude"],
                          pool["lat"].to_numpy(float), pool["lon"].to_numpy(float))
            road = d * DETOUR
            mins = road / SPEED_KMH * 60.0
            j = int(np.argmin(d))
            rec[f"nearest_{label}_km"] = round(float(d[j]), 3)
            rec[f"nearest_{label}_minutes"] = round(float(mins[j]), 1)
            rec[f"nearest_{label}_name"] = pool.iloc[j]["name"]
            rec[f"n_{label}_within_5km"] = int((d <= 5).sum())
        rows.append(rec)
    acc = pd.DataFrame(rows)
    return acc, mh, gen


def main() -> int:
    osm = load_osm()
    ocha = load_ocha()
    fac = enrich(osm, ocha)
    fac["category"] = classify(fac)
    fac["is_mh"] = fac["category"].str.startswith("mh")

    nai = fac[fac["lat"].map(lambda v: in_nairobi(v, fac.loc[fac.index[0], "lon"]))
              ] if False else fac[[in_nairobi(a, b) for a, b in
                                   zip(fac["lat"], fac["lon"])]]
    log(f"Nairobi bbox facilities: {len(nai)} "
        f"({nai['is_mh'].sum()} mental-health)")

    nai_out = nai.copy()
    nai_out["source"] = "hotosm_ken_health_facilities"
    nai_out["source_url"] = ("https://data.humdata.org/dataset/hotosm_ken_health_facilities")
    nai_out.to_csv(RAW / "nairobi_health_facilities.csv", index=False)
    nai_out[nai_out["is_mh"]].to_csv(
        RAW / "nairobi_mental_health_facilities.csv", index=False)
    log(f"wrote {RAW/'nairobi_health_facilities.csv'} and "
        f"{RAW/'nairobi_mental_health_facilities.csv'}")

    s2 = pd.read_csv(S2_CSV)
    acc, mh, gen = accessibility(nai_out, s2)
    acc.to_csv(OUT / "facility_accessibility.csv", index=False)

    counts = nai_out["category"].value_counts().to_dict()
    rep = {
        "stage": "17_facilities",
        "sources": {
            "hotosm_ken_health_facilities": "HDX/OSM GeoJSON, 2779 pts, coords + tags",
            "kenya-health-facilities-in-kenya": "HDX/OCHA XLSX 2017, 8932 rows, attrs no coords",
        },
        "nairobi_bbox": {"lat_min": NAIROBI_BBOX[0], "lon_min": NAIROBI_BBOX[1],
                         "lat_max": NAIROBI_BBOX[2], "lon_max": NAIROBI_BBOX[3]},
        "nairobi_facilities": int(len(nai_out)),
        "nairobi_mental_health": int(nai_out["is_mh"].sum()),
        "categories": counts,
        "mh_facilities": [
            {"name": r["name"], "lat": r["lat"], "lon": r["lon"],
             "category": r["category"], "amenity": r["amenity"],
             "healthcare": r["healthcare"],
             "speciality": r["healthcare_speciality"],
             "facility_type": r.get("facility_type"),
             "owner": r.get("owner")}
            for _, r in nai_out[nai_out["is_mh"]].iterrows()],
        "accessibility_method": {
            "distance": "haversine great-circle km",
            "detour_factor": DETOUR,
            "speed_kmh": SPEED_KMH,
            "minutes_formula": "haversine_km * 1.3 / 25 * 60",
            "caveat": "NOT routed travel time -- no routing engine reachable from this host.",
        },
        "accessibility_summary": {
            "n_clusters": int(len(acc)),
            "mean_minutes_to_nearest_mh": round(float(acc["nearest_mh_minutes"].mean()), 1)
            if acc["nearest_mh_minutes"].notna().any() else None,
            "max_minutes_to_nearest_mh": round(float(acc["nearest_mh_minutes"].max()), 1)
            if acc["nearest_mh_minutes"].notna().any() else None,
            "mean_minutes_to_nearest_general": round(float(acc["nearest_general_minutes"].mean()), 1),
            "clusters_with_zero_mh_within_5km": int((acc["n_mh_within_5km"] == 0).sum()),
        },
    }
    (OUT / "facility_report.json").write_text(json.dumps(rep, indent=2, default=str))

    log("\n=== CATEGORY COUNTS (Nairobi) ===")
    log(pd.Series(counts).to_string())
    log("\n=== MH FACILITIES IN NAIROBI ===")
    if nai_out["is_mh"].any():
        log(nai_out[nai_out["is_mh"]][["name", "category", "amenity",
                                       "healthcare", "facility_type", "owner"]]
            .to_string(index=False))
    else:
        log("  NONE FOUND -- see caveats in facility_report.json")
    log("\n=== ACCESSIBILITY (minutes, detour-adjusted) ===")
    log(acc[["nearest_mh_minutes", "nearest_general_minutes",
             "n_mh_within_5km"]].describe().round(2).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
        ax[0].scatter(nai_out["lon"], nai_out["lat"], s=8, c="lightgray",
                      label="general facility")
        ax[0].scatter(nai_out.loc[nai_out["is_mh"], "lon"],
                      nai_out.loc[nai_out["is_mh"], "lat"], s=45, c="crimson",
                      marker="^", label="mental health")
        sc = ax[1].scatter(acc["longitude"], acc["latitude"],
                            c=acc["nearest_mh_minutes"], s=30, cmap="viridis_r")
        fig.colorbar(sc, ax=ax[1], label="minutes to nearest MH facility")
        ax[0].legend(fontsize=8); ax[0].set_title("Nairobi health facilities")
        ax[1].set_title("DHS cluster access to MH care")
        for a in ax:
            a.set_xlabel("lon"); a.set_ylabel("lat"); a.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(OUT / "nairobi_facility_accessibility.png", dpi=130)
        log(f"\nwrote {OUT/'nairobi_facility_accessibility.png'}")
    except Exception as e:
        log("plot skipped: %s" % e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
