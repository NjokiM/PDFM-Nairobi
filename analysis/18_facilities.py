#!/usr/bin/env python3
"""
18_facilities.py -- Nairobi mental-health facility layer + accessibility.
(SUPERSEDES analysis/17_facilities.py, which used the thin hotosm layer and
 therefore found only 2 MH facilities in Nairobi -- an undercount, because
 `kenya-healthsites` tags Kenyan psychiatric services explicitly.)

THESIS PILLAR: "compute accessibility to mental-health facilities" and
"optimise locations for new fixed/mobile sites".

SOURCES (all three verified reachable + parsed from this host):
  A. HDX `kenya-healthsites` GeoJSON  -- 2640 features, POLYGON footprints,
     with `healthcare`, `speciality`, `beds`, `operator`, `operator_type`,
     `opening_hours`, `operational_status`. Richest source; the only one that
     tags Kenyan psychiatric services explicitly.
  B. HDX `hotosm_ken_health_facilities` GeoJSON -- 1995 point facilities
     (OSM/KRCS2023). Completeness cross-check + gap fill.
  C. HDX `kenya-health-facilities-in-kenya` OCHA XLSX (2017) -- 8932 rows,
     authoritative registry (Keph level / owner / beds / ward), NO coords.
     Joined on name to enrich A and B.

CLASSIFICATION (ordered tiers; each reported separately -- no single
"MH facility" number is quoted without its tier):
  T1 psychiatry      speciality/healthcare contains psychiatry, psychotherapy,
                     psychology, mental*, neuropsychiatry, addiction
  T2 psychotherapist healthcare=psychotherapist
  T3 counselling     healthcare=counselling|councelling|counseling
                     CAVEAT: in the Kenyan OSM extract most of these are HIV
                     counselling desks (e.g. "MSF Belgium HIV Clinic"), not
                     mental-health services. Reported separately, never merged.
  T4 name match      name matches mental|psychiatr|psycholog|counsell|...
  T5 general         everything else

ACCESSIBILITY: great-circle km x 1.3 urban detour / 25 km/h -> minutes.
This is a TRAVEL-TIME PROXY, not routed travel time: no routing engine
(osrm/valhalla/ORS) is reachable from this host. Stated plainly because the
thesis will be challenged on exactly this.

Outputs:
  data/raw/nairobi_health_facilities.csv        full classified layer
  data/raw/nairobi_mental_health_facilities.csv T1+T2 only (defensible MH set)
  analysis/out/facility_accessibility.csv        per DHS cluster x tier
  analysis/out/facility_report.json              counts, tiers, caveats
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
RAW = ROOT / "data" / "raw"

HEALTHSITES = RAW / "kenya-healthsites.geojson"
HOTOSM = RAW / "hotosm_health" / "health_facilities.geojson"
OCHA_XLSX = RAW / "kenya_health_facilities_ocha.xlsx"
S2_CSV = ROOT / "data" / "kegc8afl_clusters.csv"

NAIROBI_BBOX = (-1.35, 36.69, -1.18, 37.07)
DETOUR = 1.3
SPEED_KMH = 25.0

MH_SPECIALITY_TOKENS = {"psychiatry", "psychotherapy", "psychology",
                        "mental", "mental_health", "psychologist",
                        "psychiatric", "child_psychiatry",
                        "neuropsychiatry", "addiction_psychiatry",
                        "substance_abuse", "mental_care"}
MH_HEALTHCARE_TOKENS = {"psychiatry", "psychotherapy", "psychologist",
                        "mental", "mental_health", "psychotherapist",
                        "mental_care", "mental_hospital"}
COUNSELLING_TOKENS = {"counselling", "councelling", "counseling",
                       "counsellor", "counselor"}
MH_NAME_RE = re.compile(
    r"mental|psychiatr|psycholog|counsell|counsel|addiction|"
    r"substance|rehabilitation|psycho", re.I)
TIERS = ["T1_psychiatry", "T2_psychotherapist", "T3_counselling",
         "T4_name", "T5_general"]


def log(m):
    print(m, flush=True)


def in_nairobi(lat, lon):
    return (NAIROBI_BBOX[0] <= lat <= NAIROBI_BBOX[2]
            and NAIROBI_BBOX[1] <= lon <= NAIROBI_BBOX[3])


def centroid(geom):
    g = geom.get("type")
    if g == "Point":
        return geom["coordinates"][0], geom["coordinates"][1]
    cs = geom.get("coordinates") or []
    if not cs:
        return None
    ring = cs[0]
    lons = [c[0] for c in ring if isinstance(c, (list, tuple)) and len(c) >= 2]
    lats = [c[1] for c in ring if isinstance(c, (list, tuple)) and len(c) >= 2]
    if not lons:
        return None
    return sum(lons) / len(lons), sum(lats) / len(lats)


def tokens(v):
    if not isinstance(v, str):
        return frozenset()
    return frozenset(p.strip().lower() for p in v.split(";") if p.strip())


def load_healthsites():
    gj = json.loads(HEALTHSITES.read_text())
    rows = []
    for f in gj["features"]:
        p = f.get("properties") or {}
        c = centroid(f.get("geometry") or {})
        if not c:
            continue
        lon, lat = c
        rows.append({
            "name": p.get("name"), "amenity": p.get("amenity"),
            "healthcare": p.get("healthcare"), "speciality": p.get("speciality"),
            "operator": p.get("operator"), "operator_type": p.get("operator_type"),
            "beds": p.get("beds"), "status": p.get("operational_status"),
            "opening_hours": p.get("opening_hours"), "lat": lat, "lon": lon,
            "geometry_type": (f.get("geometry") or {}).get("type"),
            "src": "kenya-healthsites",
        })
    df = pd.DataFrame(rows)
    log(f"kenya-healthsites: {len(df)} features")
    return df


def load_hotosm():
    gj = json.loads(HOTOSM.read_text())
    rows = []
    for f in gj["features"]:
        p = f.get("properties") or {}
        geom = f.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        lon, lat = geom["coordinates"][0], geom["coordinates"][1]
        rows.append({
            "name": p.get("name") or p.get("name_latin"),
            "amenity": p.get("amenity"), "healthcare": p.get("healthcare"),
            "speciality": p.get("healthcare_speciality"),
            "operator": p.get("operator_type"),
            "operator_type": p.get("operator_type"),
            "beds": None, "status": None, "opening_hours": None,
            "lat": lat, "lon": lon, "geometry_type": "Point",
            "src": "hotosm_ken_health_facilities",
        })
    df = pd.DataFrame(rows)
    log(f"hotosm: {len(df)} point features")
    return df


def load_ocha():
    df = pd.read_excel(OCHA_XLSX)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"Name": "name", "County": "county",
                            "Sub county": "sub_county", "Ward": "ward",
                            "Facility type": "facility_type", "Owner": "owner",
                            "Keph level": "keph_level", "Beds": "beds_ocha",
                            "Cots": "cots", "Operation status": "status_ocha",
                            "Constituency": "constituency"})
    df["county_key"] = df["county"].astype(str).str.upper().str.strip()
    df["name_key"] = (df["name"].astype(str).str.upper()
                      .str.replace(r"\s+", " ", regex=True).str.strip())
    log(f"OCHA registry: {len(df)} rows")
    return df


def classify(df):
    spec = df["speciality"].map(tokens)
    hc = df["healthcare"].map(tokens)
    nm = df["name"].fillna("").astype(str)
    nm_hit = nm.str.contains(MH_NAME_RE, na=False)

    tier = pd.Series("T5_general", index=df.index, dtype=object)
    t4 = nm_hit
    t3 = hc.map(lambda s: bool(s & COUNSELLING_TOKENS))
    t2 = hc.map(lambda s: bool(s & MH_HEALTHCARE_TOKENS))
    t1 = spec.map(lambda s: bool(s & MH_SPECIALITY_TOKENS)) | \
        hc.map(lambda s: bool(s & MH_SPECIALITY_TOKENS))

    tier[t4] = "T4_name"
    tier[t3 & (tier == "T5_general")] = "T3_counselling"
    tier[t2 & (tier == "T5_general")] = "T2_psychotherapist"
    tier[t1] = "T1_psychiatry"          # T1 wins outright
    return tier


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main() -> int:
    hs = load_healthsites()
    ho = load_hotosm()
    ocha = load_ocha()

    hs["name_key"] = (hs["name"].fillna("").astype(str).str.upper()
                      .str.replace(r"\s+", " ", regex=True).str.strip())
    ho["name_key"] = (ho["name"].fillna("").astype(str).str.upper()
                      .str.replace(r"\s+", " ", regex=True).str.strip())
    nai_hs = hs[[in_nairobi(a, b) for a, b in zip(hs["lat"], hs["lon"])]].copy()
    nai_ho = ho[[in_nairobi(a, b) for a, b in zip(ho["lat"], ho["lon"])]].copy()
    log(f"Nairobi bbox: healthsites {len(nai_hs)}, hotosm {len(nai_ho)}")

    keys_hs = set(nai_hs["name_key"]) - {""}
    extra = nai_ho[~nai_ho["name_key"].isin(keys_hs)].copy()
    fac = pd.concat([nai_hs, extra], ignore_index=True)
    fac = fac.drop_duplicates(subset=["name_key", "lat", "lon"])
    log(f"combined Nairobi facility layer: {len(fac)}")

    o_nai = ocha[ocha["county_key"] == "NAIROBI"].copy()
    keep = ["name_key", "facility_type", "owner", "keph_level", "beds_ocha",
            "cots", "status_ocha", "ward", "sub_county", "constituency"]
    o_nai = o_nai[keep].drop_duplicates(subset="name_key")
    fac = fac.merge(o_nai, on="name_key", how="left")
    fac["has_ocha_record"] = fac["facility_type"].notna()
    log(f"OCHA name join: {fac['has_ocha_record'].sum()} / {len(fac)} matched")

    fac["tier"] = classify(fac)
    log("\n=== TIER COUNTS (Nairobi) ===")
    log(fac["tier"].value_counts().reindex(TIERS).fillna(0).astype(int).to_string())

    t12 = fac[fac["tier"].isin(["T1_psychiatry", "T2_psychotherapist"])]
    log(f"\n=== T1+T2 (defensible mental-health service set): {len(t12)} ===")
    if len(t12):
        log(t12[["name", "tier", "amenity", "healthcare", "speciality",
                 "facility_type", "owner", "beds"]].to_string(index=False))
    t3 = fac[fac["tier"] == "T3_counselling"]
    log(f"\n=== T3 counselling (largely HIV counselling desks): {len(t3)} ===")
    if len(t3):
        log(t3[["name", "amenity", "healthcare"]].head(50).to_string(index=False))
    t4 = fac[fac["tier"] == "T4_name"]
    log(f"\n=== T4 name-matched: {len(t4)} ===")
    if len(t4):
        log(t4[["name", "amenity", "healthcare"]].to_string(index=False))

    fac["is_mh_defensible"] = fac["tier"].isin(["T1_psychiatry", "T2_psychotherapist"])
    fac["is_mh_broad"] = fac["tier"].isin(
        ["T1_psychiatry", "T2_psychotherapist", "T3_counselling"])
    fac["source_url"] = "https://data.humdata.org/dataset/kenya-healthsites"
    fac.to_csv(RAW / "nairobi_health_facilities.csv", index=False)
    fac[fac["is_mh_defensible"]].to_csv(
        RAW / "nairobi_mental_health_facilities.csv", index=False)
    log(f"\nwrote {RAW/'nairobi_health_facilities.csv'}, "
        f"{RAW/'nairobi_mental_health_facilities.csv'}")

    s2 = pd.read_csv(S2_CSV)
    nai_cl = s2[s2["is_nairobi"] == 1].copy()
    pools = {
        "mh_defensible": fac[fac["is_mh_defensible"]].reset_index(drop=True),
        "mh_broad": fac[fac["is_mh_broad"]].reset_index(drop=True),
        "general": fac[fac["tier"] == "T5_general"].reset_index(drop=True),
    }
    rows = []
    for _, c in nai_cl.iterrows():
        rec = {"cluster_id": c["cluster_id"], "s2_token": c["s2_token"],
               "latitude": c["latitude"], "longitude": c["longitude"]}
        for label, pool in pools.items():
            if len(pool) == 0:
                rec[f"nearest_{label}_km"] = np.nan
                rec[f"nearest_{label}_minutes"] = np.nan
                rec[f"nearest_{label}_name"] = None
                rec[f"n_{label}_within_5km"] = 0
                continue
            d = haversine(c["latitude"], c["longitude"],
                          pool["lat"].to_numpy(float), pool["lon"].to_numpy(float))
            j = int(np.argmin(d))
            rec[f"nearest_{label}_km"] = round(float(d[j]), 3)
            rec[f"nearest_{label}_minutes"] = round(
                float(d[j] * DETOUR / SPEED_KMH * 60), 1)
            rec[f"nearest_{label}_name"] = pool.iloc[j]["name"]
            rec[f"n_{label}_within_5km"] = int((d <= 5).sum())
        rows.append(rec)
    acc = pd.DataFrame(rows)
    acc.to_csv(OUT / "facility_accessibility.csv", index=False)

    def summ(k):
        s = acc[f"nearest_{k}_minutes"]
        return {"mean_min": round(float(s.mean()), 1) if s.notna().any() else None,
                "median_min": round(float(s.median()), 1) if s.notna().any() else None,
                "max_min": round(float(s.max()), 1) if s.notna().any() else None,
                "clusters_over_30min": int((s > 30).sum()),
                "clusters_over_60min": int((s > 60).sum()),
                "clusters_zero_within_5km": int((acc[f"n_{k}_within_5km"] == 0).sum())}

    rep = {
        "stage": "18_facilities",
        "sources": {
            "kenya-healthsites": "HDX GeoJSON 2640 polygon features (richest, tags psychiatry)",
            "hotosm_ken_health_facilities": "HDX GeoJSON 1995 points (completeness check)",
            "kenya-health-facilities-in-kenya": "HDX OCHA XLSX 8932 rows (attributes, no coords)",
        },
        "nairobi_bbox": {"lat_min": NAIROBI_BBOX[0], "lon_min": NAIROBI_BBOX[1],
                         "lat_max": NAIROBI_BBOX[2], "lon_max": NAIROBI_BBOX[3]},
        "nairobi_facilities_total": int(len(fac)),
        "tier_counts": fac["tier"].value_counts().reindex(TIERS).fillna(0).astype(int).to_dict(),
        "mh_defensible_count": int(fac["is_mh_defensible"].sum()),
        "mh_broad_count": int(fac["is_mh_broad"].sum()),
        "mh_defensible_facilities": [
            {"name": r["name"], "lat": r["lat"], "lon": r["lon"],
             "tier": r["tier"], "amenity": r["amenity"],
             "healthcare": r["healthcare"], "speciality": r["speciality"],
             "facility_type": r.get("facility_type"), "owner": r.get("owner"),
             "beds": r.get("beds")}
            for _, r in t12.iterrows()],
        "accessibility_method": {
            "distance": "haversine great-circle km",
            "detour_factor": DETOUR, "speed_kmh": SPEED_KMH,
            "minutes_formula": "haversine_km * 1.3 / 25 * 60",
            "caveat": "TRAVEL-TIME PROXY, not routed travel time.",
        },
        "accessibility_summary": {
            "n_clusters": int(len(acc)),
            "mh_defensible": summ("mh_defensible"),
            "mh_broad": summ("mh_broad"),
            "general_health": summ("general"),
        },
        "caveats": [
            "T3 counselling facilities in the Kenyan OSM extract are mostly HIV "
            "counselling desks, not mental-health services; reported separately.",
            "The OCHA registry's `Facility type` vocabulary contains NO mental-health "
            "category, so it cannot by itself identify MH facilities.",
            "Travel time is a detour-adjusted great-circle proxy, not routed.",
            "The facility layer reflects OSM/Heat-OSM coverage, which under-represents "
            "informal and unregistered providers.",
        ],
    }
    (OUT / "facility_report.json").write_text(json.dumps(rep, indent=2, default=str))

    log("\n=== ACCESSIBILITY (minutes, detour-adjusted) ===")
    for k in ("mh_defensible", "mh_broad", "general"):
        s = acc[f"nearest_{k}_minutes"]
        log(f"{k:16s} mean={s.mean():6.1f} median={s.median():6.1f} "
            f"max={s.max():6.1f} >30min={(s>30).sum():3d} "
            f"zero-within-5km={(acc[f'n_{k}_within_5km']==0).sum():3d}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from admin_plot import draw_admin, frame_admin
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
        ax[0].scatter(fac["lon"], fac["lat"], s=6, c="lightgray", label="general", zorder=3)
        t3s = fac[fac["tier"] == "T3_counselling"]
        ax[0].scatter(t3s["lon"], t3s["lat"], s=18, c="orange", label="T3 counselling", zorder=3)
        t12s = fac[fac["is_mh_defensible"]]
        ax[0].scatter(t12s["lon"], t12s["lat"], s=55, c="crimson", marker="^",
                      label="T1/T2 mental health", zorder=4)
        ax[0].legend(fontsize=8); ax[0].set_title("Nairobi facilities by tier")
        for i, (k, ttl) in enumerate((("mh_defensible", "T1/T2 MH access"),
                                      ("mh_broad", "T1+T2+T3 access"))):
            sc = ax[i + 1].scatter(acc["longitude"], acc["latitude"],
                                   c=acc[f"nearest_{k}_minutes"], s=30,
                                   cmap="viridis_r", zorder=3)
            fig.colorbar(sc, ax=ax[i + 1], label="minutes")
            ax[i + 1].set_title(ttl)
        for a in ax:
            frame_admin(a)                  # extent first, then the frame
            draw_admin(a, labels=False)
            a.set_xlabel("lon"); a.set_ylabel("lat"); a.grid(alpha=.25)
            a.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(OUT / "nairobi_facility_accessibility.png", dpi=140)
        log(f"\nwrote {OUT/'nairobi_facility_accessibility.png'}")
    except Exception as e:
        log("plot skipped: %s" % e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
