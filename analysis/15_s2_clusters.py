#!/usr/bin/env python3
"""
15_s2_clusters.py -- Attach S2 level-12 tokens to every DHS cluster.

S2 level 12 cells are ~3-4 km2 (about 1.6-2 km across). The plan uses them as the
join key between DHS clusters, the PDFM embeddings, the forecasting output and the
super-resolution grid, so every downstream table carries the same spatial index.

Also assigns each cluster to its KDHS county so the county-level depression/anxiety
table (analysis/out/kdhs_mh_county.csv) can be joined on.

Output: data/kegc8afl_clusters.csv  (the path the plan's spec check names)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import s2sphere

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
DATA = ROOT / "data"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restricted import require  # noqa: E402

require(OUT / "panel_clusters.parquet", OUT / "embeddings_clusters.parquet", stage="15_s2_clusters.py")
DATA.mkdir(parents=True, exist_ok=True)

LEVEL = 12
# KDHS 2022 county name -> the adm1name spelling used in the GPS dataset
COUNTY_ALIASES = {
    "nairobi city": "nairobi",
    "taita/taveta": "taita taveta",
    "tharaka-nithi": "tharaka nithi",
    "elgeyo/marakwet": "elgeyo marakwet",
    "trans nzoia": "trans nzoia",
    "west pokot": "west pokot",
    "homa bay": "homa bay",
    "tana river": "tana river",
    "uasin gishu": "uasin gishu",
}


def norm(s: str) -> str:
    s = str(s).lower().replace("’", "'").strip()
    for ch in ("-", "/", "."):
        s = s.replace(ch, " ")
    return " ".join(s.split())


def main() -> int:
    panel = pd.read_parquet(OUT / "panel_clusters.parquet")
    lat_col = "latitude" if "latitude" in panel.columns else "LATNUM"
    lon_col = "longitude" if "longitude" in panel.columns else "LONGNUM"

    df = panel.copy()
    lat = df[lat_col].to_numpy(float)
    lon = df[lon_col].to_numpy(float)

    tokens, levels = [], []
    for la, lo in zip(lat, lon):
        cid = s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(la, lo))
        p = cid.parent(LEVEL)
        tokens.append(p.to_token())
        levels.append(p.level())
    df["s2_token"] = tokens
    df["s2_level"] = levels
    df["s2_parent_l10"] = [
        s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(la, lo)).parent(10).to_token()
        for la, lo in zip(lat, lon)
    ]

    print(f"clusters: {len(df)}")
    print(f"s2 L{LEVEL} unique cells: {df['s2_token'].nunique()} "
          f"({len(df)/df['s2_token'].nunique():.1f} clusters per cell)")
    print(f"s2 L10 unique cells: {df['s2_parent_l10'].nunique()}")
    print("level values:", sorted(df["s2_level"].unique()))

    # ---- join to the KDHS county mental-health table
    mh_path = OUT / "kdhs_mh_county.csv"
    if mh_path.exists():
        mh = pd.read_csv(mh_path)
        mh["county_norm"] = mh["county"].map(lambda c: COUNTY_ALIASES.get(norm(c), norm(c)))
        df["county_norm"] = df["adm1name"].map(lambda c: COUNTY_ALIASES.get(norm(c), norm(c)))
        merged = df.merge(mh[["county_norm", "county", "women_pct", "men_pct",
                              "women_n", "men_n", "women_treat_pct", "men_treat_pct"]],
                          on="county_norm", how="left", suffixes=("", "_mh"))
        matched = merged["women_pct"].notna()
        print(f"\ncounty MH join: {matched.sum()}/{len(df)} clusters "
              f"({100*matched.mean():.1f}%)")
        unmatched = sorted(df.loc[~matched.values, "adm1name"].dropna().unique())
        if unmatched:
            print(f"  unmatched adm1name values: {unmatched}")
        df = merged
    else:
        print("\n!! kdhs_mh_county.csv missing; run 14_kdhs_mh_county.py first")

    # ---- embeddings join feasibility
    emb = pd.read_parquet(OUT / "embeddings_clusters.parquet")
    emb_ids = set(emb["cluster_id"])
    ok = df["cluster_id"].isin(emb_ids).sum()
    print(f"embedding join: {ok}/{len(df)} clusters have a 330-d PDFM row")

    keep = ["cluster_id", "s2_token", "s2_level", "s2_parent_l10", "adm1name",
            "latitude", "longitude", "is_nairobi"]
    if "county" in df.columns:
        keep += ["county", "women_pct", "men_pct", "women_n", "men_n",
                 "women_treat_pct", "men_treat_pct"]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()
    out.to_csv(DATA / "kegc8afl_clusters.csv", index=False)
    print(f"\nwrote {DATA/'kegc8afl_clusters.csv'} ({out.shape[0]} x {out.shape[1]})")
    print(out.head(3).to_string())

    manifest = {
        "n_clusters": int(len(df)),
        "s2_level": LEVEL,
        "s2_unique_cells": int(df["s2_token"].nunique()),
        "s2_l10_unique_cells": int(df["s2_parent_l10"].nunique()),
        "clusters_per_cell": round(float(len(df) / df["s2_token"].nunique()), 3),
        "mh_join_coverage_pct": round(float(df["women_pct"].notna().mean() * 100), 2)
        if "women_pct" in df.columns else None,
        "embedding_join_coverage_pct": round(float(ok / len(df) * 100), 2),
        "note": ("S2 level 12 is ~1.6-2 km across; several DHS clusters share a cell, "
                 "which is expected and is why cell-level aggregation uses means."),
    }
    (OUT / "s2_clusters_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\n" + json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())