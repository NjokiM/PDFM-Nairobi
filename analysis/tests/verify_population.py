#!/usr/bin/env python3
"""
verify_population.py - independent check of 04_population_forecast.py outputs.

Does NOT import 04_population_forecast.py. Re-implements the raster sampling from
scratch with rasterio, recomputes the calibration ratio from the DHS epoch columns,
recomputes the eval metrics from the CSV, and cross-checks the county rollup. A
script that silently shifts a year, mis-samples a window, or reports metrics it did
not achieve dies here.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "out"
CACHE = ROOT / "analysis" / "cache" / "worldpop"
PANEL = OUT / "panel_clusters.parquet"

YEARS = list(range(2000, 2021))
DHS_EPOCHS = [2000, 2005, 2010, 2015, 2020]
PROD_YEARS = [2021, 2022, 2023, 2024, 2025]
EVAL_YEARS = [2018, 2019, 2020]
MIN_BYTES = 2_500_000
RASTER = "ken_ppp_{y}_1km_Aggregated_UNadj.tif"

fails: list[str] = []
checks = 0

def check(cond: bool, msg: str) -> None:
    global checks
    checks += 1
    if not cond:
        fails.append(msg)

def main() -> int:
    # ---------- 1. raster cache ----------
    missing, small = [], []
    for y in YEARS:
        f = CACHE / RASTER.format(y=y)
        if not f.exists():
            missing.append(y)
        elif f.stat().st_size < MIN_BYTES:
            small.append((y, f.stat().st_size))
    check(not missing, f"missing WorldPop rasters for {missing}")
    check(not small, f"truncated WorldPop rasters: {small}")

    panel = pd.read_parquet(PANEL)
    check(len(panel) == 1691, f"panel has {len(panel)} rows, expected 1691")

    series = pd.read_csv(OUT / "pop_series_clusters.csv")
    fc = pd.read_csv(OUT / "pop_forecast.csv")
    roll = pd.read_csv(OUT / "pop_forecast_county.csv")
    meta = json.loads((OUT / "pop_forecast_metrics.json").read_text())

    # ---------- 2. re-sample the rasters independently ----------
    # A random-but-fixed subset keeps this under a few seconds.
    rng = np.random.default_rng(7)
    idx = rng.choice(len(panel), size=80, replace=False)
    lon = panel["LONGNUM"].to_numpy(dtype=float)[idx]
    lat = panel["LATNUM"].to_numpy(dtype=float)[idx]

    if not missing and not small:
        import rasterio

        for y in (2000, 2010, 2020):
            with rasterio.open(CACHE / RASTER.format(y=y)) as src:
                arr = src.read(1).astype("float64")
                rows, cols = rasterio.transform.rowcol(src.transform, lon, lat)
            mine = []
            for rr, cc in zip(rows, cols):
                # 3x3 mean, written out longhand rather than reusing their helper
                acc, n = 0.0, 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        r, c = rr + dr, cc + dc
                        if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
                            acc += arr[r, c]
                            n += 1
                mine.append(acc / n if n else np.nan)
            mine = np.array(mine)
            theirs = series[str(y)].to_numpy(dtype=float)[idx]
            # their value is WorldPop * scale, so compare the shape not the level:
            # both are non-negative and the correlation must be essentially 1.
            ok = np.isfinite(mine) & np.isfinite(theirs) & (mine > 0) & (theirs > 0)
            check(ok.sum() > 70, f"{y}: only {ok.sum()}/80 clusters comparable")
            if ok.sum() > 70:
                r = float(np.corrcoef(mine[ok], theirs[ok])[0, 1])
                check(r > 0.9999, f"{y}: resampled series correlation {r:.6f} < 0.9999")
                ratio = theirs[ok] / mine[ok]
                check(ratio.std() / ratio.mean() < 1e-6,
                      f"{y}: per-cluster scale not constant (cv={ratio.std()/ratio.mean():.2e})")

    # ---------- 3. calibration actually lands on the DHS levels ----------
    # By construction the median over the 5 epochs of (series/DHS) is 1 after
    # scaling, except where the scale was clipped or defaulted.
    rows = series.set_index("DHSCLUST")
    dhs_ratio_med = []
    for cid in rows.index[:]:
        ratios = []
        for y in DHS_EPOCHS:
            col = f"All_Population_Count_{y}"
            if col not in panel.columns:
                continue
            d = panel.loc[panel.DHSCLUST == cid, col]
            s = rows.loc[cid, str(y)]
            if len(d) and pd.notna(d.iloc[0]) and d.iloc[0] > 0 and pd.notna(s) and s > 0:
                ratios.append(s / float(d.iloc[0]))
        if ratios:
            dhs_ratio_med.append(float(np.median(ratios)))
    dhs_ratio_med = np.array(dhs_ratio_med)
    check(dhs_ratio_med.size > 1600, f"only {dhs_ratio_med.size} clusters calibrated")
    near_one = float((np.abs(dhs_ratio_med - 1.0) < 1e-6).mean())
    check(near_one > 0.95,
          f"only {near_one:.1%} of clusters calibrate to median ratio 1.0 "
          f"(clipping/defaults should be a small minority)")

    # ---------- 4. long forecast file integrity ----------
    check(len(fc) == 1691 * (len(YEARS) + len(PROD_YEARS)),
          f"pop_forecast has {len(fc)} rows, expected {1691*(len(YEARS)+len(PROD_YEARS))}")
    check(fc.place.nunique() == 1691, f"pop_forecast has {fc.place.nunique()} places")
    check(sorted(fc.year.unique()) == YEARS + PROD_YEARS,
          "pop_forecast year coverage wrong")
    check(fc.county.nunique() == 47, f"pop_forecast has {fc.county.nunique()} counties")

    obs = fc[fc.year.isin(YEARS)]
    fut = fc[fc.year.isin(PROD_YEARS)]
    check(obs.population.notna().all(), "observed rows contain NaN population")
    check((obs.population >= 0).all(), "negative observed population")
    check(fut.population.isna().all(), "forecast rows should have NaN population")
    check(fut.timesfm_forecast.notna().all(), "forecast rows missing TimesFM values")
    check(fut.pdtimesfm_forecast.notna().all(), "forecast rows missing PDTimesFM values")
    check((fut.timesfm_forecast >= 0).all(), "negative TimesFM forecast")
    check((fut.pdtimesfm_forecast >= 0).all(), "negative PDTimesFM forecast")
    check(int(fc.is_nairobi.sum()) == 58 * (len(YEARS) + len(PROD_YEARS)),
          f"Nairobi rows = {int(fc.is_nairobi.sum())}, expected {58*26}")

    # observed block must equal the wide series file exactly
    wide_long = series.melt(id_vars=["DHSCLUST", "county"],
                            value_vars=[str(y) for y in YEARS],
                            var_name="year", value_name="pop_wide")
    wide_long["year"] = wide_long["year"].astype(int)
    merged = obs.merge(wide_long, left_on=["place", "year"],
                       right_on=["DHSCLUST", "year"], how="inner")
    check(len(merged) == len(obs), f"join lost rows: {len(merged)} of {len(obs)}")
    if len(merged):
        d = np.abs(merged.population.to_numpy() - merged.pop_wide.to_numpy())
        check(np.nanmax(d) < 1e-6, f"observed population != wide series (max diff {np.nanmax(d)})")

    # ---------- 5. metrics recomputed from the CSV ----------
    ev = fc[fc.year.isin(EVAL_YEARS)]
    check(ev.timesfm_forecast.notna().all(), "eval years missing TimesFM predictions")
    m = meta["metrics_eval"]["TimesFM"]
    yt = ev.population.to_numpy(dtype=float)
    yp = ev.timesfm_forecast.to_numpy(dtype=float)
    check(m["n"] == len(ev), f"metrics n={m['n']} but {len(ev)} eval rows")
    mae = float(np.mean(np.abs(yt - yp)))
    check(abs(mae - m["MAE"]) < 0.02 * max(1.0, abs(m["MAE"])),
          f"recomputed MAE {mae:.3f} != reported {m['MAE']}")
    r2 = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
    check(abs(r2 - m["R2"]) < 0.01, f"recomputed R2 {r2:.4f} != reported {m['R2']}")

    check("deviation" in json.dumps(meta).lower() or "limitation" in json.dumps(meta).lower(),
          "metrics json carries no limitations/deviation note")
    check(len(meta.get("limitations", [])) >= 3, "fewer than 3 limitations recorded")

    # ---------- 6. county rollup == sum of clusters ----------
    mine = (fut.groupby(["county", "year"], as_index=False)
            [["timesfm_forecast", "pdtimesfm_forecast"]].sum())
    check(len(mine) == len(roll), f"rollup rows {len(roll)} != {len(mine)}")
    j = mine.merge(roll, on=["county", "year"], suffixes=("_mine", "_theirs"))
    check(len(j) == len(roll), "county rollup join lost rows")
    if len(j):
        for c in ("timesfm_forecast", "pdtimesfm_forecast"):
            d = np.abs(j[f"{c}_mine"] - j[f"{c}_theirs"]).max()
            check(d < 1e-6, f"county rollup {c} mismatch (max diff {d})")

    # Nairobi forecast plausibility: the 2020 DHS-era total was ~706k in the panel
    nai = roll[(roll.county == "Nairobi") & (roll.year == 2021)]
    check(len(nai) == 1, "Nairobi 2021 rollup row missing")
    if len(nai) == 1:
        v = float(nai.timesfm_forecast.iloc[0])
        check(4e5 < v < 2e6, f"Nairobi 2021 forecast {v:,.0f} outside plausible band")

    # ---------- 7. no silent year shift ----------
    # population must grow over 2000-2020 for the vast majority of clusters
    # (Kenya urbanised throughout; a reversed/shifted axis shows up immediately).
    s = series.set_index("DHSCLUST")
    growth = (s["2020"] - s["2000"]) / s["2000"].replace(0, np.nan)
    check(float((growth > 0).mean()) > 0.90,
          f"only {(growth>0).mean():.1%} of clusters grow 2000->2020")

    print(f"checks run: {checks}")
    if fails:
        print(f"\nFAILED {len(fails)}:")
        for f in fails[:40]:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
