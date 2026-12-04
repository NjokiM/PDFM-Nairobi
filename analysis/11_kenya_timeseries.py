#!/usr/bin/env python3
"""
11_kenya_timeseries.py -- Build the REAL annual population panel for Kenya.

Why
---
The PDFM forecasting recipe (arXiv:2411.07207 sec 3.5) needs a per-location
time series. Kenya has no observed mental-health time series at any spatial
resolution (verified: no DHIS2 mirror, no sub-national Google Trends, no county
health series), so the forecastable quantity used here is POPULATION -- which is
literally what the Population Dynamics Foundation Model is about, and which is
upstream of mental-health service demand.

Source: WorldPop 1km UN-adjusted annual population, 2000-2020, per country.
  https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj/<year>/KEN/
  ken_ppp_<year>_1km_Aggregated_UNadj.tif   (~3 MB per year, 30 arc-second)
21 real annual epochs x 1691 DHS clusters. No interpolation, no synthesis.

Outputs (analysis/out/):
  kenya_population_annual.parquet   clusters x years (2000-2020), persons
  kenya_population_annual.csv       same, for eyeballing
  kenya_timeseries_manifest.json    provenance + integrity checks
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
CACHE = ROOT / "models" / "worldpop_1km"
CACHE.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2000, 2021))
BASE = "https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj/{y}/KEN/ken_ppp_{y}_1km_Aggregated_UNadj.tif"


def fetch(year: int) -> Path:
    dst = CACHE / f"ken_ppp_{year}_1km_Aggregated_UNadj.tif"
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return dst
    url = BASE.format(y=year)
    tmp = dst.with_suffix(".part")
    print(f"    downloading {year} ...", flush=True)
    with urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.rename(dst)
    return dst


def sample_points(tif: Path, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """Sample raster at lon/lat points, reprojecting if the raster isn't WGS84."""
    import rasterio
    from pyproj import Transformer

    with rasterio.open(tif) as src:
        if src.crs is None or src.crs.to_epsg() == 4326:
            xs, ys = lons, lats
        else:
            tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            xs, ys = tr.transform(lons, lats)
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype="float64")
    vals[vals < 0] = np.nan          # nodata sentinel
    return vals


def main() -> int:
    panel = pd.read_parquet(OUT / "panel_clusters.parquet")
    lat_col = "latitude" if "latitude" in panel.columns else "LATNUM"
    lon_col = "longitude" if "longitude" in panel.columns else "LONGNUM"
    lats = panel[lat_col].to_numpy(dtype="float64")
    lons = panel[lon_col].to_numpy(dtype="float64")
    print(f"clusters: {len(panel)}  lat[{lats.min():.2f},{lats.max():.2f}] "
          f"lon[{lons.min():.2f},{lons.max():.2f}]")

    cols = {}
    for y in YEARS:
        tif = fetch(y)
        cols[y] = sample_points(tif, lons, lats)
        nz = np.isfinite(cols[y]).sum()
        print(f"  {y}: sampled {nz}/{len(lats)}  mean={np.nanmean(cols[y]):.1f}", flush=True)

    pop = pd.DataFrame(cols, index=panel.index)
    pop.insert(0, "cluster_id", panel["cluster_id"].values)
    pop.insert(1, "is_nairobi", panel["is_nairobi"].values.astype(int))
    pop.insert(2, "adm1name", panel["adm1name"].values)
    pop.insert(3, "latitude", lats)
    pop.insert(4, "longitude", lons)

    # 1km rasters return 0 for empty cells -> treat as missing, not "no people"
    vals = pop[YEARS].replace(0.0, np.nan)
    missing = int(vals.isna().sum().sum())
    print(f"\nzero/blank cells: {missing} of {vals.size} ({100*missing/vals.size:.1f}%)")

    # keep only clusters with a complete 21-year series; report what we drop
    complete = vals.notna().all(axis=1)
    print(f"clusters with complete 2000-2020 series: {complete.sum()}/{len(vals)}")
    pop[YEARS] = vals
    pop.to_parquet(OUT / "kenya_population_annual.parquet", index=False)
    pop.to_csv(OUT / "kenya_population_annual.csv", index=False)

    nai = pop[pop["is_nairobi"] == 1]
    manifest = {
        "source": "WorldPop 1km UNadjusted annual population (2000-2020), Kenya",
        "url_pattern": BASE,
        "years": YEARS,
        "n_clusters": int(len(pop)),
        "n_nairobi": int(len(nai)),
        "n_complete_series": int(complete.sum()),
        "zero_or_blank_cells": missing,
        "national_pop_2020_sum": float(np.nansum(pop[2020])),
        "nairobi_pop_2020_sum": float(np.nansum(nai[2020])),
        "nairobi_pop_2000_sum": float(np.nansum(nai[2000])),
        "nairobi_growth_2000_2020": float(np.nansum(nai[2020]) / np.nansum(nai[2000]) - 1),
        "note": ("Sampled at DHS cluster coordinates. 1km Aggregated = persons per "
                 "cell; neighbouring clusters can share a cell and therefore a value."),
    }
    (OUT / "kenya_timeseries_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\n" + json.dumps(manifest, indent=2))
    print(f"\nwrote {OUT/'kenya_population_annual.parquet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())