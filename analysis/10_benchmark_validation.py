#!/usr/bin/env python3
"""
10_benchmark_validation.py -- Validate the PDFM + TimesFM forecasting recipe on
Google's OWN benchmark before applying it to Kenya.

Why this file exists
--------------------
The Kenya pipeline needs a forecasting stack that is *demonstrably correct*.
Rather than trusting a from-scratch implementation, we reproduce the setup of
Google's reference notebook (pdfm_timesfm_forecasting_final.ipynb, cells 12-18)
on the benchmark data shipped in this repo:

  Benchmarks/county_unemployment.csv          3081 US counties x 412 months
  Embeddings/pdfm_embeddings/v0/us/county_embeddings.csv   official PDFM 330-d

Paper (arXiv:2411.07207 sec 3.5) reported, MAPE on the 24-month holdout:
  TimesFM            0.1186
  ARIMA              0.1160
  TimesFM + PDFM     0.1132   <- the "PDTimesFM" variant we must reproduce

Setup copied from the notebook:
  history   2012-07 .. 2022-07  (120 months, 10 years)
  forecast  2022-07 .. 2024-07  (24 months)
  error correction: LightGBM on [330 PDFM features + TimesFM forecast],
  trained on the last 3 observed steps, applied to the 24 forecast steps.

Outputs (analysis/out/):
  benchmark_timesfm_forecast.csv     base TimesFM forecasts
  benchmark_pdtfm_forecast.csv       PDFM-corrected forecasts
  benchmark_metrics.csv              per-step metrics for every model
  benchmark_metrics.json             headline MAPE/MAE/R2 per model
  benchmark_metrics.png              metric trajectories
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

EMB_FEATURES = [f"feature{x}" for x in range(330)]
CKPT = ROOT / "models" / "timesfm-1.0-200m-pytorch" / "torch_model.ckpt"
HIST_START, HIST_END = "2012-07", "2022-07"
FCST_START, FCST_END = "2022-07", "2024-07"
N_HIST_STEPS_TRAIN = 3          # steps of ground truth used to fit the corrector
N_FORECAST = 24
SEED = 20221202
CACHE = OUT / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(ROOT / "Benchmarks" / "county_unemployment.csv", index_col=0)
    labels.index = labels.index.astype(str)
    emb = pd.read_csv(ROOT / "Embeddings" / "pdfm_embeddings" / "v0" / "us" / "county_embeddings.csv")
    emb["place"] = emb["place"].astype(str)
    emb = emb.set_index("place")
    return labels, emb


def build_windows(labels: pd.DataFrame):
    cols = list(labels.columns)
    hist = cols[(cols >= HIST_START) & (cols < HIST_END)]
    fcst = cols[(cols >= FCST_START) & (cols < FCST_END)]
    assert len(hist) == 120, len(hist)
    assert len(fcst) == 24, len(fcst)
    return hist, fcst


# --------------------------------------------------------------------------- #
# Models (ported from the Google reference notebook)
# --------------------------------------------------------------------------- #
def get_timesfm_forecast(model, history: pd.DataFrame, forecast_steps: int,
                         batch_size: int = 128) -> pd.DataFrame:
    """TimesFM forecasts for every row of `history` (rows = places)."""
    all_fc = []
    t0 = time.time()
    for i in range(0, history.shape[0], batch_size):
        batch = history.iloc[i: i + batch_size]
        arr = np.ascontiguousarray(batch.values.astype(np.float32))
        # timesfm 1.3.0: horizon is fixed by hparams.horizon_len; there is no
        # forecast_steps kwarg. freq=0 is the default "high frequency" code.
        out = model.forecast(inputs=arr, freq=np.full(len(arr), 0))
        fc = out[0] if isinstance(out, tuple) else out
        fc = np.asarray(fc)
        if fc.ndim == 3:                     # (B, horizon, quantiles) guard
            fc = fc[:, :, fc.shape[-1] // 2]
        all_fc.append(fc[:, :forecast_steps])
        done = min(i + batch_size, history.shape[0])
        el = time.time() - t0
        print(f"    TimesFM {done}/{history.shape[0]} places  "
              f"({el:.0f}s, eta {el / max(done, 1) * (history.shape[0] - done):.0f}s)", flush=True)
    return pd.DataFrame(np.concatenate(all_fc), index=history.index)


def fit_error_corrector(emb: pd.DataFrame, timesfm_fc: pd.DataFrame,
                        truth: pd.DataFrame, train_steps: int):
    """LightGBM on [PDFM features + TimesFM forecast] -> observed value."""
    import lightgbm as lgbm
    blocks = []
    for i in range(train_steps):
        lab = truth.iloc[:, i]
        fc = timesfm_fc.iloc[:, i]
        blk = emb[EMB_FEATURES].join(fc, how="inner").join(lab, rsuffix="_gt")
        blk.columns = EMB_FEATURES + ["forecast", "label"]
        blocks.append(blk)
    data = pd.concat(blocks)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    model = lgbm.LGBMRegressor(max_leaf_nodes=19, min_samples_leaf=5,
                               learning_rate=0.05, n_estimators=400,
                               feature_fraction=0.8, verbose=-1, random_state=SEED)
    model.fit(data[EMB_FEATURES + ["forecast"]], data["label"])
    return model, len(data)


def apply_error_corrector(model, emb: pd.DataFrame, timesfm_fc: pd.DataFrame,
                          start: int, stop: int) -> pd.DataFrame:
    cols = []
    for i in range(start, stop):
        fc = timesfm_fc.iloc[:, i]
        x = emb[EMB_FEATURES].join(fc, how="inner")
        cols.append(pd.Series(model.predict(x), index=x.index))
    return pd.DataFrame(cols).T


def arima_baseline(history: pd.DataFrame, steps: int,
                   tag: str = "bench") -> pd.DataFrame:
    """ARIMA(1,1,1) baseline -- the paper's fully-supervised comparator.

    Run in an ISOLATED child process: statsmodels/numpy and torch share Intel
    OpenMP (libiomp5) on this host, and driving one OpenMP runtime from two
    different threading models deadlocks at __kmp_hyper_barrier_gather.
    """
    import os
    import subprocess
    import sys
    from statsmodels.tsa.arima.model import ARIMA

    cache_file = CACHE / f"arima_{tag}_{len(history)}_s{steps}.parquet"
    if cache_file.exists():
        print(f"    [cache] {cache_file.name}")
        return pd.read_parquet(cache_file)

    tmp_in = CACHE / f"_arima_in_{tag}_{len(history)}_s{steps}.parquet"
    tmp_out = CACHE / f"_arima_out_{tag}_{len(history)}_s{steps}.parquet"
    history.to_parquet(tmp_in)
    worker = ROOT / "analysis" / "_arima_worker.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    proc = subprocess.run(
        [sys.executable, str(worker), str(tmp_in), str(steps), str(tmp_out)],
        env=env, cwd=str(ROOT))
    if proc.returncode != 0 or not tmp_out.exists():
        print("    (worker failed; serial in-process ARIMA)")
        rows = []
        for _, row in history.iterrows():
            y = row.values.astype(float)
            try:
                fit = ARIMA(y, order=(1, 1, 1)).fit(maxiter=60)
                f = fit.forecast(steps)
            except Exception:
                f = np.repeat(y[-1], steps)
            rows.append(np.asarray(f, dtype=float))
        out = pd.DataFrame(rows, index=history.index)
    else:
        out = pd.read_parquet(tmp_out)
    for f in (tmp_in, tmp_out):
        if f.exists():
            f.unlink()
    out.to_parquet(cache_file)
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def evaluate(y_true, y_pred) -> dict:
    from sklearn import metrics
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size == 0:
        return {"MAE": np.nan, "MAPE": np.nan, "R2": np.nan}
    return {
        "MAE": round(float(metrics.mean_absolute_error(yt, yp)), 4),
        "MAPE": round(float(metrics.mean_absolute_percentage_error(yt, yp)), 4),
        "R2": round(float(metrics.r2_score(yt, yp)), 4),
    }


# --------------------------------------------------------------------------- #
def main() -> int:
    import timesfm

    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    labels, emb = load_benchmark()
    hist_cols, fcst_cols = build_windows(labels)
    print(f"benchmark: {labels.shape[0]} places, {len(hist_cols)} hist, {len(fcst_cols)} fcst")

    history = labels[hist_cols].copy()
    # Places with any missing observation in the history window cannot be scored.
    bad = history.index[history.isna().any(axis=1)]
    history = history.drop(index=bad)
    history = history.loc[history.index.intersection(emb.index)]
    if limit:
        history = history.sort_index().iloc[:limit]
    truth = labels.loc[history.index, fcst_cols]
    print(f"usable places: {history.shape[0]} (dropped {len(bad)} with NaNs)")

    print("[1/5] loading TimesFM 1.0-200m (CPU) ...", flush=True)
    model = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(context_len=512, horizon_len=128,
                                       per_core_batch_size=128, backend="cpu"),
        checkpoint=timesfm.TimesFmCheckpoint(version="torch", path=str(CKPT)),
    )

    print("[2/5] TimesFM base forecast ...", flush=True)
    steps = N_HIST_STEPS_TRAIN + N_FORECAST
    # Match the reference notebook (cell 14): TimesFM forecasts the history
    # MINUS the last N_HIST_STEPS_TRAIN columns, so tfm_all[:, 0:3] are the
    # forecasts OF that tail and the corrector learns a real (fc -> truth) map.
    history_for_tfm = history.iloc[:, :-N_HIST_STEPS_TRAIN]
    tfm_all = get_timesfm_forecast(model, history_for_tfm, steps)
    tfm_all.to_csv(OUT / "benchmark_timesfm_forecast.csv")

    print("[3/5] fitting PDFM error corrector ...", flush=True)
    truth_tail = history.iloc[:, -N_HIST_STEPS_TRAIN:]
    corr_model, n_train = fit_error_corrector(emb, tfm_all, truth_tail, N_HIST_STEPS_TRAIN)
    print(f"    corrector trained on {n_train} rows")
    pdtfm = apply_error_corrector(corr_model, emb, tfm_all,
                                  N_HIST_STEPS_TRAIN, steps)
    pdtfm.to_csv(OUT / "benchmark_pdtfm_forecast.csv")

    print("[4/5] ARIMA baseline ...", flush=True)
    arima = arima_baseline(history, N_FORECAST)

    print("[5/5] evaluating ...", flush=True)
    rows = []
    for i, step in enumerate(fcst_cols):
        gt = truth[step].values
        # column i of the forecast window sits at offset N_HIST_STEPS_TRAIN
        # because the first N_HIST_STEPS_TRAIN columns forecast the training tail
        col = i + N_HIST_STEPS_TRAIN
        for name, pred in (("TimesFM", tfm_all.iloc[:, col].values),
                           ("PDTimesFM (PDFM-corrected)", pdtfm.iloc[:, col].values),
                           ("ARIMA(1,1,1)", arima.iloc[:, i].values),
                           ("Naive", np.repeat(history.iloc[:, -1].values, 1))):
            m = evaluate(gt, pred)
            m["model"] = name
            m["step"] = step
            rows.append(m)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT / "benchmark_metrics.csv", index=False)

    summary = (metrics_df.groupby("model")[["MAE", "MAPE", "R2"]]
               .mean().round(4).sort_values("MAPE"))
    summary.to_json(OUT / "benchmark_metrics.json", indent=2)
    print("\n=== MEAN METRICS OVER 24-MONTH HOLDOUT (2022-07 .. 2024-07) ===")
    print(summary.to_string())
    print("\npaper reference MAPE -> TimesFM 0.1186 | ARIMA 0.1160 | PDFM-corrected 0.1132")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        for k, (col, ttl) in enumerate([("MAPE", "MAPE"), ("MAE", "MAE"), ("R2", "R^2")]):
            for name, g in metrics_df.groupby("model"):
                ax[k].plot(g["step"], g[col], label=name, lw=1.6)
            ax[k].set_title(ttl)
            ax[k].tick_params(axis="x", rotation=60, labelsize=7)
            ax[k].grid(alpha=.3)
        ax[0].legend(fontsize=8)
        fig.suptitle("Google benchmark: county-level unemployment (3081 US counties)")
        fig.tight_layout()
        fig.savefig(OUT / "benchmark_metrics.png", dpi=130)
        print(f"wrote {OUT / 'benchmark_metrics.png'}")
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
