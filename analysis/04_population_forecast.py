#!/usr/bin/env python3
"""
04_population_forecast.py -- annual population series + TimesFM / PDTimesFM forecast.

WHY THIS SCRIPT EXISTS
----------------------
The DHS GPS covariates carry population at only five epochs (2000/2005/2010/2015/
2020). TimesFM needs a longer regular series to have any usable context, so we build
an ANNUAL 2000-2020 series for every DHS cluster from WorldPop's 1 km UN-adjusted
rasters, then calibrate it to the DHS levels at the five epochs.

METHOD
1. Download (cached) WorldPop 1 km UNadj Kenya rasters for 2000-2020 (~3 MB each).
2. Sample each raster at the 1691 DHS cluster coordinates with a 3x3 cell MEAN.
   A single cell correlates only ~0.75 with the DHS values because DHS displaces
   cluster coordinates (up to 2 km urban / 10 km rural); the 3x3 mean lifts the
   correlation to ~0.89 while keeping the level right (median DHS/WorldPop ~0.94).
3. Calibrate per cluster: scale = median over the five DHS epochs of DHS/WorldPop,
   clipped to [0.25, 4]. annual = worldpop_annual * scale.
4. Forecast with TimesFM 1.0-200m on CPU:
     eval  : train 2000-2017, predict 2018-2020  -> metrics
     prod  : train 2000-2020, predict 2021-2025
5. PDTimesFM: LightGBM error correction on [330 PDFM embeddings + TimesFM forecast],
   fitted on the eval-window residuals -- Google's recipe (arXiv:2411.07207 s3.5).

HONESTY NOTES (carry these into the report)
-------------------------------------------
- The annual series is WorldPop *modelled* population, not a census. Its growth
  shape is WorldPop's, rescaled to DHS levels at five anchor points.
- The error-correction model sees only 3 holdout years (1691 x 3 rows). That is
  thin, and it is why the recipe's validity is established separately on Google's
  US unemployment benchmark by analysis/10_benchmark_validation.py.
- TimesFM on 18-21 yearly points is a short context. Treat these as scenario
  projections for denominator weighting, not as official population projections.
"""
from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
CACHE = ROOT / "analysis" / "cache" / "worldpop"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

PANEL = OUT / "panel_clusters.parquet"
EMB = OUT / "embeddings_kenya.npy"
# The 814 MB TimesFM 1.0-200m checkpoint is already vendored in models/. Loading it
# from disk avoids a HuggingFace fetch that stalls for minutes on a slow link.
CKPT = ROOT / "models" / "timesfm-1.0-200m-pytorch" / "torch_model.ckpt"
HF_REPO = "google/timesfm-1.0-200m-pytorch"
FORECAST_CHUNK = 64             # rows per call - 8 GB box, OOM reaper kills bigger runs

YEARS = list(range(2000, 2021))
DHS_EPOCHS = [2000, 2005, 2010, 2015, 2020]
URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj/"
       "{y}/KEN/ken_ppp_{y}_1km_Aggregated_UNadj.tif")
RASTER = "ken_ppp_{y}_1km_Aggregated_UNadj.tif"
MIN_BYTES = 2_500_000
RADIUS = 1                      # 3x3 window
SCALE_CLIP = (0.25, 4.0)
EVAL_TRAIN_END = 2017           # train 2000..2017, predict 2018..2020
PROD_FORECAST_YEARS = [2021, 2022, 2023, 2024, 2025]


# ---------------------------------------------------------------------------
# 1. rasters
# ---------------------------------------------------------------------------
def ensure_rasters() -> None:
    """Download any missing or truncated WorldPop rasters (cached afterwards)."""
    missing = []
    for y in YEARS:
        f = CACHE / RASTER.format(y=y)
        if not f.exists() or f.stat().st_size < MIN_BYTES:
            missing.append(y)
    if not missing:
        print(f"[ok] all {len(YEARS)} WorldPop rasters cached")
        return
    print(f"[dl] fetching {len(missing)} raster(s): {missing}")
    for y in missing:
        f = CACHE / RASTER.format(y=y)
        cmd = ["curl", "-sf", "--max-time", "180", "-o", str(f), URL.format(y=y)]
        if subprocess.call(cmd) != 0:
            print(f"FATAL: download failed for {y}", file=sys.stderr)
            raise SystemExit(1)
    bad = [y for y in YEARS if (CACHE / RASTER.format(y=y)).stat().st_size < MIN_BYTES]
    if bad:
        print(f"FATAL: rasters still truncated: {bad}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[ok] all {len(YEARS)} WorldPop rasters cached")


def sample_series(panel: pd.DataFrame) -> np.ndarray:
    """(n_clusters, n_years) matrix of 3x3-mean WorldPop population at cluster points."""
    import rasterio

    lon = panel["LONGNUM"].to_numpy(dtype=float)
    lat = panel["LATNUM"].to_numpy(dtype=float)
    mat = np.full((len(panel), len(YEARS)), np.nan, dtype=float)

    for j, y in enumerate(YEARS):
        path = CACHE / RASTER.format(y=y)
        with rasterio.open(path) as src:
            # masked=True converts the -99999 nodata sentinel (ocean/lakes, 490k
            # cells in Kenya) to a mask; averaging it in gave 48 coastal clusters
            # negative populations.
            arr = src.read(1, masked=True).astype("float64")
            rows, cols = rasterio.transform.rowcol(src.transform, lon, lat)
        for i, (rr, cc) in enumerate(zip(rows, cols)):
            r0, r1 = max(0, rr - RADIUS), min(arr.shape[0], rr + RADIUS + 1)
            c0, c1 = max(0, cc - RADIUS), min(arr.shape[1], cc + RADIUS + 1)
            win = arr[r0:r1, c0:c1]
            if win.size:
                valid = np.ma.compressed(win)
                if valid.size:
                    mat[i, j] = float(valid.mean())
    n_nan = int(np.isnan(mat).sum())
    mat = np.nan_to_num(mat, nan=0.0)
    n_neg = int((mat < 0).sum())
    if n_neg:
        print(f"FATAL: {n_neg} negative WorldPop samples after masking",
              file=sys.stderr)
        raise SystemExit(1)
    print(f"[ok] sampled {mat.shape[0]} clusters x {mat.shape[1]} years "
          f"(radius {RADIUS} px, nodata masked); {n_nan} empty windows -> 0")
    return mat


# ---------------------------------------------------------------------------
# 2. validate against the DHS epoch values
# ---------------------------------------------------------------------------
def validate(wp: np.ndarray, panel: pd.DataFrame) -> dict:
    """How well does WorldPop reproduce the DHS per-cluster epoch values?"""
    rep = {"sample_statistic": f"{2*RADIUS+1}x{2*RADIUS+1} cell mean",
           "per_epoch": {}, "note": (
               "DHS displaces cluster coordinates (2 km urban / 10 km rural), so a "
               "single raster cell cannot reproduce them exactly; correlation is the "
               "useful signal, the median ratio is the level offset.")}
    for y in DHS_EPOCHS:
        col = f"All_Population_Count_{y}"
        if col not in panel.columns:
            continue
        j = YEARS.index(y)
        dhs = panel[col].to_numpy(dtype=float)
        ok = np.isfinite(dhs) & np.isfinite(wp[:, j]) & (wp[:, j] > 0) & (dhs > 0)
        if ok.sum() < 10:
            continue
        rep["per_epoch"][y] = {
            "n": int(ok.sum()),
            "pearson_r": round(float(np.corrcoef(wp[ok, j], dhs[ok])[0, 1]), 4),
            "median_dhs_over_worldpop": round(float(np.median(dhs[ok] / wp[ok, j])), 4),
            "dhs_sum": round(float(dhs[ok].sum()), 1),
            "worldpop_sum": round(float(wp[ok, j].sum()), 1),
        }
    return rep


# ---------------------------------------------------------------------------
# 3. calibrate annual series to DHS levels
# ---------------------------------------------------------------------------
def calibrate(wp: np.ndarray, panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Scale each cluster's annual WorldPop series to match its DHS epoch levels."""
    ratios = np.full((len(panel), len(DHS_EPOCHS)), np.nan)
    for k, y in enumerate(DHS_EPOCHS):
        col = f"All_Population_Count_{y}"
        if col not in panel.columns:
            continue
        j = YEARS.index(y)
        dhs = panel[col].to_numpy(dtype=float)
        ok = np.isfinite(dhs) & (dhs > 0) & (wp[:, j] > 0)
        ratios[ok, k] = dhs[ok] / wp[ok, j]

    with np.errstate(all="ignore"):
        scale = np.nanmedian(ratios, axis=1)
    n_missing = int(np.isnan(scale).sum())
    scale = np.where(np.isnan(scale), 1.0, scale)
    scale = np.clip(scale, *SCALE_CLIP)
    cal = wp * scale[:, None]
    if not np.isfinite(cal).all() or (cal < 0).any():
        bad = int((~np.isfinite(cal)).sum() + (cal < 0).sum())
        print(f"FATAL: calibrated series has {bad} non-finite/negative cells",
              file=sys.stderr)
        raise SystemExit(1)
    print(f"[ok] calibrated: scale median {np.median(scale):.3f}, "
          f"p5-p95 [{np.percentile(scale,5):.2f}, {np.percentile(scale,95):.2f}], "
          f"{n_missing} clusters defaulted to 1.0")
    return cal, scale


# ---------------------------------------------------------------------------
# 4. TimesFM
# ---------------------------------------------------------------------------
_MODEL = None


def get_timesfm():
    """Load TimesFM 1.0-200m once (CPU, from the vendored checkpoint if present)."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import timesfm

    hparams = timesfm.TimesFmHparams(
        backend="cpu",
        per_core_batch_size=64,
        horizon_len=8,
        context_len=128,
        num_layers=20,
        use_positional_embedding=False,
    )
    if CKPT.exists() and CKPT.stat().st_size > 700_000_000:
        checkpoint = timesfm.TimesFmCheckpoint(version="torch", path=str(CKPT))
        src = "local models/"
    else:
        checkpoint = timesfm.TimesFmCheckpoint(huggingface_repo_id=HF_REPO)
        src = f"hf:{HF_REPO}"
    try:
        import torch
        torch.set_num_threads(2)
        print(f"[ok] torch threads = {torch.get_num_threads()}")
    except Exception:
        pass
    t0 = time.time()
    _MODEL = timesfm.TimesFm(hparams=hparams, checkpoint=checkpoint)
    print(f"[ok] TimesFM loaded in {time.time()-t0:.1f}s (cpu, 1.0-200m, {src})",
          flush=True)
    return _MODEL


def timesfm_forecast(series: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast `horizon` yearly steps for every row of `series` (n, t)."""
    model = get_timesfm()
    out = np.empty((series.shape[0], horizon), dtype=float)
    t0 = time.time()
    for a in range(0, series.shape[0], FORECAST_CHUNK):
        b = min(a + FORECAST_CHUNK, series.shape[0])
        inputs = [row.astype(np.float32) for row in series[a:b]]
        gc.collect()   # the 8 GB box OOM-kills long inference runs otherwise
        point, _ = model.forecast(inputs, freq=[0] * len(inputs), normalize=True)
        # TimesFM extrapolates noise on tiny clusters and can emit negative
        # populations (75 cells, 30 clusters here). Clip now: a negative base
        # forecast turns log1p() into NaN and poisons the whole correction.
        out[a:b] = np.clip(np.asarray(point[:, :horizon], dtype=float), 0, None)
        print(f"     forecast rows {b}/{series.shape[0]} ({time.time()-t0:.0f}s)",
              flush=True)
    return out


# ---------------------------------------------------------------------------
# 5. metrics
# ---------------------------------------------------------------------------
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn import metrics as skm

    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[ok], yp[ok]
    if yt.size < 2:
        return {"n": int(yt.size)}
    # MAPE is meaningless across a 1..100,000 range of rural-to-urban cluster
    # sizes: a 3-person cluster with a 40-person error contributes 1200%. Report
    # it only where the truth is at least MAPE_FLOOR people, plus sMAPE which is
    # bounded and behaves at both ends of the range.
    MAPE_FLOOR = 500.0
    big = yt >= MAPE_FLOOR
    eps = 1e-9
    mape = (round(float(np.mean(np.abs((yt[big] - yp[big]) / yt[big]))), 4)
            if big.sum() else None)
    smape = float(np.mean(2 * np.abs(yp - yt) / np.clip(np.abs(yt) + np.abs(yp), eps, None)))
    return {
        "n": int(yt.size),
        "MAE": round(float(skm.mean_absolute_error(yt, yp)), 3),
        "RMSE": round(float(np.sqrt(skm.mean_squared_error(yt, yp))), 3),
        "R2": round(float(skm.r2_score(yt, yp)), 4),
        "R2_log": round(float(skm.r2_score(np.log1p(np.clip(yt, 0, None)),
                                           np.log1p(np.clip(yp, 0, None)))), 4),
        "MAPE": mape,
        "MAPE_floor_people": MAPE_FLOOR,
        "MAPE_n": int(big.sum()),
        "sMAPE": round(smape, 4),
    }


# ---------------------------------------------------------------------------
# 6. PDTimesFM: embedding-driven error correction (Google's recipe)
# ---------------------------------------------------------------------------
def pdtfm_loyo(emb: np.ndarray, base: np.ndarray, truth: np.ndarray,
               years: list[int]) -> tuple[np.ndarray, dict]:
    """Leave-one-year-out LightGBM correction on [embeddings + base forecast].

    base/truth are (n_clusters, n_years). Returns corrected predictions of the same
    shape plus a metrics dict. LOYO is used because 3 holdout years cannot support a
    single train/test split without leaking the year being predicted.
    """
    import lightgbm as lgb

    n, k = base.shape
    corrected = np.full_like(base, np.nan, dtype=float)

    for hold in range(k):
        train_idx = [i for i in range(k) if i != hold]
        Xtr, ytr = [], []
        for i in train_idx:
            level = base[:, i]
            Xtr.append(np.column_stack([emb, level, np.log1p(np.clip(level, 0, None))]))
            ytr.append(truth[:, i] - base[:, i])       # residual to learn
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)

        print(f"     LOYO hold {hold}: fit on {Xtr.shape}", flush=True)
        model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.9, colsample_bytree=0.8,
            random_state=42, verbose=-1,
        )
        t0 = time.time()
        model.fit(Xtr, ytr)
        print(f"     LOYO hold {hold}: fit done {time.time()-t0:.1f}s", flush=True)

        level = base[:, hold]
        Xte = np.column_stack([emb, level, np.log1p(np.clip(level, 0, None))])
        corrected[:, hold] = np.clip(base[:, hold] + model.predict(Xte), 0, None)

    return corrected, metrics(truth, corrected)


# ---------------------------------------------------------------------------
# 7. main
# ---------------------------------------------------------------------------
def main(stage: str) -> int:
    if stage == "a":
        return main_a()
    if stage == "b":
        return main_b()
    print("usage: 04_population_forecast.py --stage a|b", file=sys.stderr)
    return 2

def main_a() -> int:
    """STAGE A - torch only: sample, calibrate, TimesFM eval + prod forecasts."""
    panel = pd.read_parquet(PANEL)
    if len(panel) != 1691:
        print(f"FATAL: panel has {len(panel)} clusters, expected 1691", file=sys.stderr)
        return 1
    if not EMB.exists():
        print(f"FATAL: missing embeddings {EMB}", file=sys.stderr)
        return 1

    print(f"[A] {len(panel)} clusters, {len(YEARS)} years ({YEARS[0]}-{YEARS[-1]})",
          flush=True)
    ensure_rasters()
    wp = sample_series(panel)
    val = validate(wp, panel)
    for y, d in val["per_epoch"].items():
        print(f"     {y}: r={d['pearson_r']:.3f} "
              f"median DHS/WP={d['median_dhs_over_worldpop']:.3f} (n={d['n']})",
              flush=True)

    cal, scale = calibrate(wp, panel)

    # ---- observed annual series (wide) ----
    wide = pd.DataFrame(cal, columns=[str(y) for y in YEARS])
    wide.insert(0, "DHSCLUST", panel["DHSCLUST"].to_numpy())
    wide.insert(1, "county", panel["adm1name"].to_numpy() if "adm1name" in panel.columns
                else panel["ADM1NAME"].to_numpy())
    wide.to_csv(OUT / "pop_series_clusters.csv", index=False)
    print(f"[ok] wrote pop_series_clusters.csv ({wide.shape[0]} x {wide.shape[1]})",
          flush=True)

    # ---- TimesFM evaluation: train 2000..2017 -> predict 2018..2020 ----
    i_split = YEARS.index(EVAL_TRAIN_END) + 1
    eval_years = YEARS[i_split:]
    print(f"[A] eval: train {YEARS[0]}-{EVAL_TRAIN_END}, predict {eval_years}",
          flush=True)
    tf_eval = timesfm_forecast(cal[:, :i_split], horizon=len(eval_years))
    truth_eval = cal[:, i_split:]
    m_tf_eval = metrics(truth_eval, tf_eval)
    print(f"     TimesFM   {m_tf_eval}", flush=True)
    np.save(OUT / "pop_tf_eval.npy", tf_eval)
    np.save(OUT / "pop_truth_eval.npy", truth_eval)

    # ---- production: train 2000..2020 -> forecast 2021..2025 ----
    print(f"[A] prod: train {YEARS[0]}-{YEARS[-1]}, forecast {PROD_FORECAST_YEARS}",
          flush=True)
    tf_prod = timesfm_forecast(cal, horizon=len(PROD_FORECAST_YEARS))
    np.save(OUT / "pop_tf_prod.npy", tf_prod)
    print("[A] done - torch handed off to stage B", flush=True)

    (OUT / "pop_validation.json").write_text(json.dumps({
        "validation_vs_dhs": val,
        "scale_factor": {"median": round(float(np.median(scale)), 4),
                         "p5": round(float(np.percentile(scale, 5)), 4),
                         "p95": round(float(np.percentile(scale, 95)), 4)},
        "metrics_eval_TimesFM": m_tf_eval,
        "eval": {"train": [YEARS[0], EVAL_TRAIN_END], "predict": eval_years},
    }, indent=2))
    return 0

def main_b() -> int:
    """STAGE B - lightgbm only: LOYO eval correction + prod correction + outputs."""
    panel = pd.read_parquet(PANEL)
    emb = np.load(EMB)
    if emb.shape[0] != len(panel):
        print(f"FATAL: embeddings {emb.shape} do not match {len(panel)} clusters",
              file=sys.stderr)
        return 1
    tf_eval = np.load(OUT / "pop_tf_eval.npy")
    truth_eval = np.load(OUT / "pop_truth_eval.npy")
    tf_prod = np.load(OUT / "pop_tf_prod.npy")
    i_split = YEARS.index(EVAL_TRAIN_END) + 1
    eval_years = YEARS[i_split:]
    val = json.loads((OUT / "pop_validation.json").read_text())

    print(f"[B] PDTimesFM LOYO over {eval_years}", flush=True)
    pd_eval, m_pd_eval = pdtfm_loyo(emb, tf_eval, truth_eval, eval_years)
    print(f"     PDTimesFM {m_pd_eval}", flush=True)

    # ---- production correction, trained on the eval-window residuals ----
    import lightgbm as lgb
    Xtr, ytr = [], []
    for i in range(len(eval_years)):
        level = tf_eval[:, i]
        Xtr.append(np.column_stack([emb, level, np.log1p(np.clip(level, 0, None))]))
        ytr.append(truth_eval[:, i] - tf_eval[:, i])
    print(f"[B] fitting production correction on {np.vstack(Xtr).shape}", flush=True)
    corr = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
        subsample=0.9, colsample_bytree=0.8, random_state=42, verbose=-1,
    ).fit(np.vstack(Xtr), np.concatenate(ytr))
    pd_prod = np.column_stack([
        np.clip(tf_prod[:, i] + corr.predict(
            np.column_stack([emb, tf_prod[:, i],
                             np.log1p(np.clip(tf_prod[:, i], 0, None))])), 0, None)
        for i in range(len(PROD_FORECAST_YEARS))
    ])
    print("[B] production correction done", flush=True)

    # ---- long output: place, year, population, timesfm_forecast, pdtimesfm_forecast ----
    wide = pd.read_csv(OUT / "pop_series_clusters.csv")
    cal = wide[[str(y) for y in YEARS]].to_numpy(dtype=float)
    county = wide["county"].to_numpy()
    lat = panel["LATNUM"].to_numpy()
    lon = panel["LONGNUM"].to_numpy()
    rows = []
    for i in range(len(panel)):
        for j, y in enumerate(YEARS):
            tf_v = pd_v = np.nan
            if y in eval_years:
                k = eval_years.index(y)
                tf_v, pd_v = tf_eval[i, k], pd_eval[i, k]
            rows.append((panel["DHSCLUST"].iat[i], y, cal[i, j], tf_v, pd_v,
                         county[i], lat[i], lon[i]))
        for k, y in enumerate(PROD_FORECAST_YEARS):
            rows.append((panel["DHSCLUST"].iat[i], y, np.nan,
                         tf_prod[i, k], pd_prod[i, k], county[i], lat[i], lon[i]))

    fc = pd.DataFrame(rows, columns=[
        "place", "year", "population", "timesfm_forecast", "pdtimesfm_forecast",
        "county", "lat", "lon"])
    fc["is_nairobi"] = fc["county"] == "Nairobi"
    fc.to_csv(OUT / "pop_forecast.csv", index=False)
    print(f"[ok] wrote pop_forecast.csv ({len(fc)} rows, {fc.place.nunique()} places)",
          flush=True)

    # ---- county rollup (sum of cluster forecasts) ----
    roll = (fc[fc.year.isin(PROD_FORECAST_YEARS)]
            .groupby(["county", "year"], as_index=False)
            [["timesfm_forecast", "pdtimesfm_forecast"]].sum())
    roll.to_csv(OUT / "pop_forecast_county.csv", index=False)
    print(f"[ok] wrote pop_forecast_county.csv ({len(roll)} county-years)", flush=True)

    # ---- metrics json ----
    payload = {
        "generated_by": "analysis/04_population_forecast.py",
        "source_series": "WorldPop 1km UN-adjusted Kenya rasters 2000-2020",
        "calibration": ("per-cluster median(DHS/WorldPop) over the five DHS epochs, "
                        f"clipped to {SCALE_CLIP}"),
        "years_observed": [YEARS[0], YEARS[-1]],
        "eval": val["eval"],
        "metrics_eval": {"TimesFM": val["metrics_eval_TimesFM"],
                         "PDTimesFM": m_pd_eval},
        "metrics_eval_note": (
            "PDTimesFM scored leave-one-year-out across the 3 eval years; TimesFM is a "
            "single forward forecast from 2000-2017. Not a like-for-like split - read "
            "the PDTimesFM numbers as 'does the correction help at all', not as a "
            "headline accuracy claim. The correction receives the base forecast level "
            "as a feature, so a high R2 partly measures bias calibration on clusters "
            "already seen in training, not skill at unseen places. The honest test of "
            "the recipe is analysis/10_benchmark_validation.py on Google's US "
            "unemployment benchmark."),
        "metrics_note_mape": (
            "MAPE is reported only for clusters with >= 500 people (MAPE_n); the "
            "unfiltered version is dominated by near-zero denominators and is not "
            "informative. sMAPE is bounded and is the comparable figure."),
        "production_forecast_years": PROD_FORECAST_YEARS,
        "validation_vs_dhs": val["validation_vs_dhs"],
        "scale_factor": val["scale_factor"],
        "limitations": [
            "WorldPop is modelled population, not a census; the growth shape is its own.",
            "Cluster coordinates are displaced by DHS, so epoch correlation is ~0.89 not 1.0.",
            "Error correction trains on 3 years only; recipe validity is established on "
            "Google's US benchmark by analysis/10_benchmark_validation.py.",
            "TimesFM context is 18-21 yearly points - short. These are denominators, "
            "not official population projections.",
        ],
    }
    (OUT / "pop_forecast_metrics.json").write_text(json.dumps(payload, indent=2))
    print("[ok] wrote pop_forecast_metrics.json", flush=True)

    nai = roll[roll.county == "Nairobi"].set_index("year")
    print("\n--- Nairobi cluster-forecast population (sum of 58 clusters) ---")
    print(nai[["timesfm_forecast", "pdtimesfm_forecast"]].round(0).to_string())
    return 0

if __name__ == "__main__":
    import traceback

    _stage = "a"
    if "--stage" in sys.argv:
        _stage = sys.argv[sys.argv.index("--stage") + 1]
    try:
        raise SystemExit(main(_stage))
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        raise SystemExit(1)
