#!/usr/bin/env python3
"""
01_build_panel.py -- Build the unified DHS Kenya 2022 cluster-level panel.

Inputs (all read-only, relative to the PDFM project root):
  Data/GPS dataset/KEGE8AFL/coordinates.csv   -- DHS GPS cluster points (1691 rows)
  Data/GPS dataset/KEGC8AFL/KEGC8AFL.csv      -- DHS Covariates Extract (1691 rows)
  analysis/data-code/outcome_converted.csv   -- physical-violence outcome (1691 rows)
  analysis/data-code/{Education,employment,wealth,marital,media,alcohol}.csv
  analysis/data-code/Cluster Level_age.csv
  analysis/data-code/Cluster Level_residence.csv

Output:
  analysis/out/panel_clusters.parquet        -- tidy one-row-per-cluster panel
  analysis/out/INPUT_INVENTORY.md            -- every input file, rows, columns, notes

Quirks handled here (all verified empirically, see printout):
  * cluster id is `DHSCLUST` (float, 1..1692 with 306 absent) in the DHS files but
    `Cluster ID` (int, same numbering) in the analysis CSVs -> cast both to int64.
  * coordinates.csv is NOT row-aligned with the covariates file -> join on cluster id.
  * outcome/strata X,Y are EPSG:32737 (UTM 37S), GPS coords are EPSG:4326 -> convert.
  * Cluster Level_residence.csv is a mostly-empty Excel export (1,048,683 blank
    cluster ids) -> keep only the 1691 populated rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "GPS dataset"
CODEC = ROOT / "analysis" / "data-code"
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

STRATA = ["Education", "employment", "wealth", "marital", "media", "alcohol"]

# The DHS cluster extract is not redistributable, so a fresh clone will not have
# it. Fail with one actionable line rather than a FileNotFoundError from pandas.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from restricted import require  # noqa: E402

require(
    DATA / "KEGE8AFL" / "KEGE8AFL.shp",
    CODEC / "outcome_converted.csv",
    CODEC / "Cluster Level_residence.csv",
    stage="01_build_panel.py",
)

inventory: list[dict] = []


def note(path: Path, df: pd.DataFrame, comment: str = "") -> None:
    inventory.append(
        {
            "file": str(path.relative_to(ROOT)),
            "rows": len(df),
            "cols": df.shape[1],
            "comment": comment,
        }
    )


def main() -> int:
    # ------------------------------------------------------------------ inputs
    coords = pd.read_csv(DATA / "KEGE8AFL" / "coordinates.csv")
    note(DATA / "KEGE8AFL" / "coordinates.csv", coords,
         "DHS GPS cluster points; LATNUM/LONGNUM are EPSG:4326 decimal degrees.")

    cov = pd.read_csv(DATA / "KEGC8AFL" / "KEGC8AFL.csv")
    note(DATA / "KEGC8AFL" / "KEGC8AFL.csv", cov,
         "DHS Covariates Extract: population at 5 epochs (2000-2020) + ~130 "
         "environmental/social covariates, some repeated over the 5 epochs.")

    outcome = pd.read_csv(CODEC / "outcome_converted.csv")
    note(CODEC / "outcome_converted.csv", outcome,
         "Physical-violence outcome: Ex = women interviewed, Pf = women with "
         "physical violence; X/Y are EPSG:32737 UTM 37S (from the PrevMap workflow).")

    strata = {}
    for name in STRATA:
        df = pd.read_csv(CODEC / f"{name}.csv")
        strata[name] = df
        note(CODEC / f"{name}.csv", df,
             "Cluster-level recode stratum (denominator Ex identical to the "
             "outcome file); Pf is the stratum-specific count.")

    age = pd.read_csv(CODEC / "Cluster Level_age.csv")
    note(CODEC / "Cluster Level_age.csv", age,
         "'Violence history' == outcome Ex; 'Age 15-29' is a count; Percentage is "
         "that count as a share of Violence history.")

    res = pd.read_csv(CODEC / "Cluster Level_residence.csv")
    note(CODEC / "Cluster Level_residence.csv", res,
         "Excel export with 1,048,683 blank cluster ids -> only 1,691 populated "
         "rows retained.")

    # ------------------------------------------------------- build key columns
    coords = coords.copy()
    coords["cluster_id"] = coords["DHSCLUST"].astype("int64")
    assert coords["cluster_id"].is_unique, "duplicate cluster ids in coordinates.csv"

    cov = cov.copy()
    cov["cluster_id"] = cov["DHSCLUST"].astype("int64")
    assert cov["cluster_id"].is_unique, "duplicate cluster ids in covariates file"

    outcome = outcome.copy()
    outcome["cluster_id"] = outcome["Cluster ID"].astype("int64")
    assert outcome["cluster_id"].is_unique, "duplicate cluster ids in outcome file"

    # --------------------------------------------------- coordinates + UTM check
    to_wgs84 = Transformer.from_crs("EPSG:32737", "EPSG:4326", always_xy=True)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32737", always_xy=True)

    lon_u, lat_u = to_wgs84.transform(outcome["X"].to_numpy(), outcome["Y"].to_numpy())
    outcome["longitude_utm"] = lon_u
    outcome["latitude_utm"] = lat_u

    # Round-trip: UTM -> WGS84 -> UTM must land back on the original X,Y.
    lon2, lat2 = to_wgs84.transform(*to_utm.transform(lon_u, lat_u))
    back = to_utm.transform(lon2, lat2)
    roundtrip_err = np.hypot(back[0] - outcome["X"].to_numpy(),
                              back[1] - outcome["Y"].to_numpy()).max()
    print(f"[coords] UTM37S -> EPSG:4326 -> UTM37S round-trip max error: "
          f"{roundtrip_err:.3e} metres")
    assert roundtrip_err < 1e-3, "coordinate round-trip failed"

    # Do the analysis-file coordinates land on the DHS GPS points?
    merged_probe = outcome[["cluster_id", "longitude_utm", "latitude_utm"]].merge(
        coords[["cluster_id", "LONGNUM", "LATNUM"]], on="cluster_id", how="inner")
    dlon = merged_probe["longitude_utm"] - merged_probe["LONGNUM"]
    dlat = merged_probe["latitude_utm"] - merged_probe["LATNUM"]
    deg_err = np.hypot(dlon.to_numpy(), dlat.to_numpy()).max()
    print(f"[coords] analysis coords vs DHS GPS points, max separation: "
          f"{deg_err:.3e} degrees ({deg_err * 111_320:.3f} m)")
    assert deg_err < 1e-4, "analysis coordinates do not match the DHS GPS points"

    # -------------------------------------------------------------- join panel
    panel = coords.merge(
        cov.drop(columns=[c for c in cov.columns if c in coords.columns and c != "cluster_id"]),
        on="cluster_id", how="left", validate="one_to_one")

    outcome_cols = outcome[["cluster_id", "X", "Y", "Ex", "Pf",
                             "longitude_utm", "latitude_utm"]].rename(
        columns={"X": "x_utm37s", "Y": "y_utm37s", "Ex": "women_interviewed",
                 "Pf": "violence_cases"})
    panel = panel.merge(outcome_cols, on="cluster_id", how="left", validate="one_to_one")

    for name, df in strata.items():
        panel = panel.merge(
            df[["Cluster ID", "Pf"]].rename(
                columns={"Cluster ID": "cluster_id", "Pf": f"cases_{name.lower()}"}),
            on="cluster_id", how="left", validate="one_to_one")

    age_slim = age.rename(columns={
        "Cluster ID": "cluster_id",
        "Violence history": "violence_history_total",
        "Age 15-29": "cases_age_15_29",
        "Percentage": "pct_age_15_29",
        "latitude": "latitude_age",
        "longitude": "longitude_age",
    })[["cluster_id", "violence_history_total", "cases_age_15_29", "pct_age_15_29"]]
    panel = panel.merge(age_slim, on="cluster_id", how="left", validate="one_to_one")

    res_pop = res.dropna(subset=["Cluster ID"]).copy()
    res_pop["cluster_id"] = res_pop["Cluster ID"].astype("int64")
    res_slim = res_pop.rename(columns={
        "Violence history": "violence_history_total_res",
        "Residence": "cases_residence",
        "Percentage": "pct_residence",
    })[["cluster_id", "violence_history_total_res", "cases_residence", "pct_residence"]]
    panel = panel.merge(res_slim, on="cluster_id", how="left", validate="one_to_one")

    # ------------------------------------------------------------ derived vars
    panel["violence_prevalence"] = panel["violence_cases"] / panel["women_interviewed"]
    panel["is_nairobi"] = panel["ADM1NAME"].astype(str).str.strip().eq("Nairobi")
    panel["adm1name"] = panel["ADM1NAME"].astype(str).str.strip()
    panel["urban"] = panel["URBAN_RURA"].astype(str).str.strip().eq("U")
    panel["latitude"] = panel["LATNUM"].astype(float)
    panel["longitude"] = panel["LONGNUM"].astype(float)

    pop_cols = [c for c in panel.columns if c.startswith("All_Population_Count_")]
    panel["pop_2020"] = panel["All_Population_Count_2020"].astype(float)
    panel["pop_growth_00_20"] = (
        panel["All_Population_Count_2020"] / panel["All_Population_Count_2000"] - 1.0)

    panel = panel.sort_values("cluster_id").reset_index(drop=True)

    # ------------------------------------------------------------------ checks
    print(f"[panel] rows: {len(panel)}")
    print(f"[panel] Nairobi clusters: {int(panel['is_nairobi'].sum())}")
    print(f"[panel] national violence prevalence: "
          f"{panel['violence_cases'].sum() / panel['women_interviewed'].sum():.4f}")
    assert len(panel) == 1691, "expected 1691 clusters"
    assert int(panel["is_nairobi"].sum()) == 58, "expected 58 Nairobi clusters"
    assert panel["women_interviewed"].notna().all(), "outcome join left gaps"
    assert panel["pop_2020"].notna().all(), "covariate join left gaps"

    panel.to_parquet(OUT / "panel_clusters.parquet", index=False)
    print(f"[out] wrote {OUT / 'panel_clusters.parquet'}")

    # -------------------------------------------------------------- inventory
    lines = [
        "# Input inventory",
        "",
        "Generated by `analysis/01_build_panel.py`. Every file read to build",
        "`analysis/out/panel_clusters.parquet`.",
        "",
        "| File | Rows | Cols | Notes |",
        "|---|---:|---:|---|",
    ]
    for row in inventory:
        lines.append(f"| `{row['file']}` | {row['rows']:,} | {row['cols']} | {row['comment']} |")
    lines += [
        "",
        "## Panel schema (key columns)",
        "",
        "| Column | Meaning |",
        "|---|---|",
        "| `cluster_id` | DHS cluster id (int64, 1..1692; 306 unused) |",
        "| `dhsid` / `DHSID` | DHS household/cluster identifier |",
        "| `adm1name` | County name (47 counties) |",
        "| `dhsregna` | DHS region (Lake Endemic, Highland, ... ) |",
        "| `urban` | True for urban clusters |",
        "| `latitude` / `longitude` | EPSG:4326 decimal degrees (DHS GPS) |",
        "| `x_utm37s` / `y_utm37s` | EPSG:32737 UTM 37S metres (as used by PrevMap) |",
        "| `women_interviewed` | `Ex` -- women interviewed in the cluster |",
        "| `violence_cases` | `Pf` -- women reporting physical violence |",
        "| `violence_prevalence` | `violence_cases / women_interviewed` |",
        "| `cases_education` ... `cases_alcohol` | stratum-specific counts from the "
        "cluster-level recodes |",
        "| `All_Population_Count_{2000..2020}` | DHS covariate extract population "
        "counts (5 epochs) |",
        "| ~130 further columns | aridity, temperature, rainfall, malaria, nightlights, "
        "travel times, UN population, ITN coverage, EVI, ... |",
        "",
        "## Verified joins and quirks",
        "",
        f"* Coordinate round-trip UTM 37S -> EPSG:4326 -> UTM 37S max error "
        f"{roundtrip_err:.3e} m.",
        f"* Analysis-file coordinates sit within {deg_err:.3e} deg of the DHS GPS "
        f"points for every cluster.",
        "* `coordinates.csv` and the covariates file are NOT row-aligned; the panel "
        "joins on `cluster_id` with `validate='one_to_one'`.",
        "* `Cluster Level_residence.csv` is 99.9% blank rows from an Excel export; "
        "only the 1,691 populated rows are used.",
    ]
    (OUT / "INPUT_INVENTORY.md").write_text("\n".join(lines) + "\n")
    print(f"[out] wrote {OUT / 'INPUT_INVENTORY.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
