#!/usr/bin/env python3
"""
20_results_metrics.py -- Nairobi-only evaluation of the forecasting backtests.

WHAT THIS PRODUCES
------------------
results/nairobi_forecast_metrics.csv
    One row per (backtest, model, horizon) plus an "all" pooled row, restricted
    to the 58 Nairobi DHS clusters. Columns: MAE, RMSE, MAPE, wMAPE, R2,
    R2_log, n, backtest, model, horizon.

WHY IT EXISTS
-------------
Plan task #5 asks for "Forecasts generated for Nairobi clusters; evaluation
metrics computed (RMSE, MAE vs baseline); compare with baseline spatial model
(PrevMap R code)".

  * The full-Kenya metrics in analysis/out/kenya_backtest_metrics.csv are
    dominated by sparse rural clusters; the thesis cares about Nairobi.
  * Baselines reported here:
      - Naive              : last observed value carried forward.
      - Spatial-kNN        : each cluster predicted as the mean of its K=10
                             nearest clusters' historical mean (a
                             non-parametric spatial smoother).
      - ARIMA(1,1,1)       : the paper's fully-supervised baseline.
  * The spatial reference model (analysis/data-code/code.R's binomial GLMM
    with exponential covariance, written for PrevMap/R) is implemented in
    pure Python with gpboost 1.8.0: see analysis/out/ipv_geostat_fit.json
    and ipv_geostat_cv.json. No R is executed anywhere in this pipeline.

Inputs are the cached model outputs from analysis/12_kenya_forecasting.py, so
this stage is instant and does not touch torch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
CACHE = OUT / "_cache"
RESULTS = ROOT / "results"

BACKTESTS = {
    "A_2011_2015": {"years": list(range(2011, 2016)), "tag": "btA_2011_2015",
                    "corr_col0": 3},
    "B_2016_2020": {"years": list(range(2016, 2021)), "tag": "btB_2016_2020",
                    "corr_col0": 3},
}
KNN_K = 10


def log(msg: str) -> None:
    print(msg, flush=True)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size < 3:
        return {k: np.nan for k in
                ("MAE", "RMSE", "MAPE", "wMAPE", "R2", "R2_log", "n")}
    big = yt > 100
    return {
        "MAE": round(float(skm.mean_absolute_error(yt, yp)), 3),
        "RMSE": round(float(np.sqrt(skm.mean_squared_error(yt, yp))), 3),
        "MAPE": (round(float(skm.mean_absolute_percentage_error(yt[big], yp[big])), 4)
                 if big.sum() > 2 else np.nan),
        "wMAPE": round(float(np.abs(yt - yp).sum() / yt.sum()), 4),
        "R2": round(float(skm.r2_score(yt, yp)), 4),
        "R2_log": round(float(skm.r2_score(np.log1p(yt),
                                           np.log1p(np.clip(yp, 0, None)))), 4),
        "n": int(yt.size),
    }


def load_panel() -> pd.DataFrame:
    pop = pd.read_parquet(OUT / "kenya_population_annual.parquet")
    if "cluster_id" in pop.columns:
        pop = pop.set_index("cluster_id")
    pop.columns = [int(c) if str(c).isdigit() else c for c in pop.columns]
    return pop


def nairobi_ids() -> set:
    pc = pd.read_parquet(OUT / "panel_clusters.parquet")
    if "is_nairobi" not in pc.columns:
        raise SystemExit("panel_clusters.parquet has no is_nairobi column")
    return set(pc.index[pc["is_nairobi"] == 1].tolist())


def coords() -> pd.DataFrame:
    cl = pd.read_csv(ROOT / "data" / "kegc8afl_clusters.csv")
    keep = [c for c in ("cluster_id", "latitude", "longitude") if c in cl.columns]
    if len(keep) < 3:
        raise SystemExit(f"missing coordinates in kegc8afl_clusters.csv ({keep})")
    return cl[keep].set_index("cluster_id")


def spatial_knn_baseline(series: pd.DataFrame, hist_years, fcst_years,
                         xy: pd.DataFrame) -> pd.DataFrame:
    """Predict each cluster-year as the mean of its K nearest clusters'
    historical mean. Pure spatial smoothing, no temporal model, no PDFM."""
    sub_xy = xy.reindex(series.index)
    lat = sub_xy["latitude"].to_numpy(float)
    lon = sub_xy["longitude"].to_numpy(float)
    ok = np.isfinite(lat) & np.isfinite(lon)
    # local planar approximation: 1 deg lat ~ 111 km, lon scaled by cos(lat)
    x = lon * 111.32 * np.cos(np.deg2rad(np.nanmean(lat)))
    y = lat * 110.57
    pts = np.c_[x, y]
    hist_mean = series[list(hist_years)].mean(axis=1).to_numpy(float)
    n = len(series)
    pred = np.full(n, np.nan)
    for i in range(n):
        if not ok[i]:
            continue
        d = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        d[~ok] = np.inf
        d[i] = np.inf
        nb = np.argsort(d)[:KNN_K]
        vals = hist_mean[nb]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            pred[i] = vals.mean()
    return pd.DataFrame({i: pred for i in range(len(fcst_years))},
                        index=series.index)


def main() -> int:
    pop = load_panel()
    nai = nairobi_ids()
    xy = coords()

    rows = []
    for bt_name, bt in BACKTESTS.items():
        tag, col0 = bt["tag"], bt["corr_col0"]
        years = bt["years"]
        hist_end = years[0] - 1
        hist_years = [y for y in pop.columns
                      if isinstance(y, int) and y <= hist_end]
        series = pop[[y for y in pop.columns if isinstance(y, int)]]
        # clusters the forecasting stage actually modelled (complete series)
        idx = sorted(nai & set(series.index))
        idx = [i for i in idx if np.isfinite(series.loc[i, hist_years]).all()]
        sub = series.loc[idx]

        tfm_files = sorted(CACHE.glob(f"tfm_{tag}_*_s8.parquet"))
        if not tfm_files:
            raise SystemExit(f"missing TimesFM cache for {tag}")
        tfm = pd.read_parquet(tfm_files[-1])
        pdt = pd.read_parquet(CACHE / f"corr_{tag}_s3.parquet")
        ari = pd.read_parquet(CACHE / f"arima_{tag}_s5.parquet")

        models = {}
        models["TimesFM"] = tfm.reindex(idx).iloc[:, 3:3 + len(years)]
        models["PDTimesFM"] = pdt.reindex(idx).iloc[:, :len(years)]
        models["ARIMA(1,1,1)"] = ari.reindex(idx).iloc[:, :len(years)]
        last = sub[hist_years[-1]]
        models["Naive"] = pd.DataFrame(
            np.repeat(last.to_numpy(float)[:, None], len(years), axis=1),
            index=last.index, columns=list(range(len(years))))
        models["Spatial-kNN"] = spatial_knn_baseline(sub, hist_years, years, xy)

        truth = sub[years]
        log(f"[{bt_name}] Nairobi clusters evaluated: {len(idx)} "
            f"(of {len(nai)} Nairobi ids)")

        for name, fc in models.items():
            fc = fc.reindex(idx)
            for i, yr in enumerate(years):
                if i >= fc.shape[1]:
                    continue
                m = metrics(truth[yr].to_numpy(float),
                            fc.iloc[:, i].to_numpy(float))
                m.update({"backtest": bt_name, "model": name, "horizon": yr})
                rows.append(m)
            allt = np.concatenate([truth[y].to_numpy(float) for y in years])
            allp = np.concatenate([fc.iloc[:, i].to_numpy(float)
                                   for i in range(len(years))
                                   if i < fc.shape[1]])
            s = metrics(allt, allp)
            s.update({"backtest": bt_name, "model": name, "horizon": "all"})
            rows.append(s)
            log(f"    {name:14s} MAE={s['MAE']:9.2f} RMSE={s['RMSE']:9.2f} "
                f"wMAPE={s['wMAPE']:.4f} R2={s['R2']:.4f} n={s['n']}")

    df = pd.DataFrame(rows)[["backtest", "model", "horizon", "MAE", "RMSE",
                             "MAPE", "wMAPE", "R2", "R2_log", "n"]]
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "nairobi_forecast_metrics.csv", index=False)
    df.to_csv(OUT / "kenya_backtest_metrics_nairobi.csv", index=False)

    pooled = df[df["horizon"] == "all"].pivot_table(
        index="model", columns="backtest", values="wMAPE")
    log("\n=== NAIROBI POOLED wMAPE ===")
    log(pooled.round(4).to_string())

    meta = {
        "scope": "58 Nairobi DHS clusters (complete-series subset)",
        "prevmap_run": False,
        "r_used": False,
        "geostat_impl": ("pure Python (gpboost 1.8.0): binomial GLMM with "
                         "exponential covariance, replacing the PrevMap/R "
                         "reference implementation. See analysis/out/"
                         "ipv_geostat_fit.json and ipv_geostat_cv.json."),
        "n_clusters": int(pooled.notna().any(axis=1).sum()),
        "generated_by": "analysis/20_results_metrics.py",
    }
    (RESULTS / "nairobi_forecast_metrics_meta.json").write_text(
        json.dumps(meta, indent=2))
    log(f"wrote {RESULTS / 'nairobi_forecast_metrics.csv'} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
