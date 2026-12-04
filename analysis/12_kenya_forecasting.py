#!/usr/bin/env python3
"""
12_kenya_forecasting.py -- TimesFM + PDFM error-correction forecasts for Kenya.

What this does
--------------
Implements the forecasting recipe of the Population Dynamics Foundation Model
paper (arXiv:2411.07207, sec. 3.5) on the Kenya panel:

    history split -> [part 1] TimesFM forecast
                     [part 2] trains an error-correction model on
                              [TimesFM forecast, PDFM embedding] -> truth
    final forecast = TimesFM + correction

Deviations, stated plainly:
  * The paper corrects with a 2-layer MLP adapter; here the corrector is
    LightGBM exactly as in Google's released reference notebook
    (pdfm_timesfm_forecasting_final.ipynb, cell 14). Same family of idea,
    reproducible, and it is the configuration Google shipped.
  * The forecast target is POPULATION (persons per 1km cell around each DHS
    cluster), because Kenya has no observed mental-health time series at any
    spatial resolution. Population is the PDFM's native quantity and an upstream
    driver of mental-health service demand.

Validation: rolling-origin backtests, never a single split.
  backtest A: train 2000-2010, forecast 2011-2015
  backtest B: train 2000-2015, forecast 2016-2020
  comparators: TimesFM (uncorrected), PDTimesFM, ARIMA(1,1,1), naive persistence

Outputs (analysis/out/):
  kenya_backtest_metrics.csv        per-backtest, per-model, per-year metrics
  kenya_backtest_summary.json       headline comparison
  kenya_forecast_2021_2030.csv      final per-cluster projection
  kenya_forecast_metrics.png        metric trajectories
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
CKPT = ROOT / "models" / "timesfm-1.0-200m-pytorch" / "torch_model.ckpt"

YEARS = list(range(2000, 2021))
FEATURES = [f"feature{x}" for x in range(330)]
SEED = 20221202
BATCH = 128
CACHE = OUT / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)

BACKTESTS = [
    # train_steps=3 matches the reference notebook's train_time_steps=3
    {"name": "A_2011_2015", "hist_end": 2010, "train_steps": 3, "fcst": list(range(2011, 2016))},
    {"name": "B_2016_2020", "hist_end": 2015, "train_steps": 3, "fcst": list(range(2016, 2021))},
]
FINAL_FCST_YEARS = list(range(2021, 2031))
FINAL_TRAIN_STEPS = 3


# --------------------------------------------------------------------------- #
def load_data():
    pop = pd.read_parquet(OUT / "kenya_population_annual.parquet").set_index("cluster_id")
    # year columns are stored as strings in the parquet; normalise to int
    pop.columns = [int(c) if str(c).isdigit() else c for c in pop.columns]
    emb = pd.read_parquet(OUT / "embeddings_clusters.parquet").set_index("cluster_id")
    series = pop[YEARS].replace(0.0, np.nan)
    keep = series.index[series.notna().all(axis=1) & series.index.isin(emb.index)]
    series = series.loc[keep]
    emb = emb.loc[keep, FEATURES]
    meta = pop.loc[keep, [c for c in ("is_nairobi", "adm1name", "latitude", "longitude") if c in pop.columns]]
    print(f"panel: {series.shape[0]} clusters x {len(YEARS)} years "
          f"({len(keep[meta['is_nairobi'] == 1]) if 'is_nairobi' in meta else '?'} Nairobi)")
    return series, emb, meta


def build_timesfm():
    import timesfm
    if not CKPT.exists():
        raise SystemExit(f"missing checkpoint: {CKPT}\n"
                         "run: python -c \"from huggingface_hub import snapshot_download; "
                         "snapshot_download('google/timesfm-1.0-200m-pytorch', "
                         f"local_dir='{CKPT.parent}')\"")
    import torch
    # Pin torch to a fixed intra-op thread count. Leaving it to autodetect on a
    # 4-core box while other frameworks are active has been a source of
    # OpenMP barrier deadlocks.
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2))))
    return timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(context_len=512, horizon_len=128,
                                       per_core_batch_size=BATCH, backend="cpu"),
        checkpoint=timesfm.TimesFmCheckpoint(version="torch", path=str(CKPT)),
    )


def timesfm_forecast(model, history: pd.DataFrame, steps: int,
                     tag: str | None = None) -> pd.DataFrame:
    """TimesFM forecast for every row of `history` (rows = clusters).

    Cached to disk by `tag`: this stage costs ~2.5 min for 1674 clusters and
    the process has twice been killed mid-run with its parent shell, so the
    work is checkpointed rather than redone from scratch.
    """
    cache_file = None
    if tag:
        key = f"{tag}_{len(history)}x{history.shape[1]}_s{steps}".replace("/", "-")
        cache_file = CACHE / f"tfm_{key}.parquet"
        if cache_file.exists():
            print(f"    [cache] {cache_file.name}", flush=True)
            return pd.read_parquet(cache_file)
    outs = []
    t0 = time.time()
    for i in range(0, len(history), BATCH):
        blk = np.ascontiguousarray(history.iloc[i:i + BATCH].to_numpy(dtype=np.float32))
        # timesfm 1.3.0: horizon comes from hparams.horizon_len, not a kwarg.
        # freq=2 = low frequency (annual/quarterly) per TimesFM's own coding.
        res = model.forecast(inputs=blk, freq=np.full(len(blk), 2))
        fc = res[0] if isinstance(res, tuple) else res
        fc = np.asarray(fc, dtype=float)
        if fc.ndim == 3:
            fc = fc[:, :, fc.shape[-1] // 2]
        outs.append(fc[:, :steps])
        done = min(i + BATCH, len(history))
        el = time.time() - t0
        print(f"    timesfm {done}/{len(history)} ({el:.0f}s, "
              f"eta {el/max(done,1)*(len(history)-done):.0f}s)", flush=True)
    arr = np.vstack(outs)
    arr[arr <= 0] = np.nan                     # a forecast of <=0 people is nonsense
    res = pd.DataFrame(arr, index=history.index)
    if cache_file is not None:
        res.to_parquet(cache_file)
    return res


def fit_corrector(emb: pd.DataFrame, tfm: pd.DataFrame, truth: pd.DataFrame,
                  n_steps: int, tag: str | None = None):
    """Fit + apply the PDFM error-corrector in an ISOLATED process.

    LightGBM's OpenMP runtime (libomp) deadlocks against torch's (libiomp5)
    inside a single process -- the OpenMP team barrier never completes and
    the process hangs at 0% CPU. A child process gets a pristine runtime.

    Returns (corrected_forecast_dataframe, n_training_rows).
    """
    import json
    import os
    import subprocess
    import sys

    cache_file = None
    if tag:
        cache_file = CACHE / f"corr_{tag}_s{n_steps}.parquet"
        if cache_file.exists():
            print(f"    [cache] {cache_file.name}", flush=True)
            return pd.read_parquet(cache_file), None

    spec = {
        "emb_path": str(CACHE / f"_emb_{tag}.parquet"),
        "tfm_path": str(CACHE / f"_tfm_{tag}.parquet"),
        "truth_path": str(CACHE / f"_truth_{tag}.parquet"),
        "train_steps": n_steps,
        "steps": int(tfm.shape[1]),
        "out_path": str(CACHE / f"_corr_out_{tag}.parquet"),
    }
    emb.to_parquet(spec["emb_path"])
    tfm.to_parquet(spec["tfm_path"])
    truth.to_parquet(spec["truth_path"])

    worker = Path(__file__).resolve().parent / "_corrector_worker.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    print("    [worker] corrector in isolated process ...", flush=True)
    # the spec must be on disk: it is the subprocess's argument
    with open(CACHE / f"_spec_{tag}.json", "w") as fh:
        json.dump(spec, fh)
    proc = subprocess.run(
        [sys.executable, str(worker), str(CACHE / f"_spec_{tag}.json")],
        env=env, cwd=str(ROOT))
    if proc.returncode != 0 or not Path(spec["out_path"]).exists():
        raise RuntimeError("corrector worker failed")
    out = pd.read_parquet(spec["out_path"])
    if cache_file is not None:
        out.to_parquet(cache_file)
    for key in ("emb_path", "tfm_path", "truth_path", "out_path"):
        f = Path(spec[key])
        if f.exists():
            f.unlink()
    return out, None


def arima_forecast(history: pd.DataFrame, steps: int,
                   tag: str | None = None) -> pd.DataFrame:
    """ARIMA(1,1,1) baseline, fitted per cluster.

    Run in an ISOLATED child process (analysis/_arima_worker.py). In-process
    joblib deadlocks torch: statsmodels/numpy and torch share Intel OpenMP
    (libiomp5) on this host, and the OpenMP runtime is not safe to drive from
    two different threading models in one process -- the run hangs at 0% CPU
    inside __kmp_hyper_barrier_gather. A child process gives each framework
    its own OpenMP runtime.

    Cached to disk so a killed run resumes cheaply.
    """
    import os
    import subprocess
    import sys

    cache_file = None
    if tag:
        cache_file = CACHE / f"arima_{tag}_s{steps}.parquet"
        if cache_file.exists():
            print(f"    [cache] {cache_file.name}", flush=True)
            return pd.read_parquet(cache_file)

    tmp_in = CACHE / f"_arima_in_{tag}_{steps}.parquet"
    tmp_out = CACHE / f"_arima_out_{tag}_{steps}.parquet"
    history.to_parquet(tmp_in)
    worker = Path(__file__).resolve().parent / "_arima_worker.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    print(f"    [worker] ARIMA in isolated process ({len(history)} clusters) ...", flush=True)
    proc = subprocess.run(
        [sys.executable, str(worker), str(tmp_in), str(steps), str(tmp_out)],
        env=env, cwd=str(ROOT))
    if proc.returncode != 0 or not tmp_out.exists():
        print("    (worker failed; falling back to in-process ARIMA)", flush=True)
        res = [_arima_one_inline(row.to_numpy(dtype=float), steps)
               for _, row in history.iterrows()]
        out = pd.DataFrame(res, index=history.index)
    else:
        out = pd.read_parquet(tmp_out)
    for f in (tmp_in, tmp_out):
        if f.exists():
            f.unlink()
    if cache_file is not None:
        out.to_parquet(cache_file)
    return out


def _arima_one_inline(y, steps):
    y = np.asarray(y, dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from statsmodels.tsa.arima.model import ARIMA
            f = ARIMA(y, order=(1, 1, 1)).fit().forecast(steps)
        f = np.asarray(f, dtype=float)
    except Exception:
        f = np.repeat(y[-1], steps)
    f[f <= 0] = np.nan
    return f


# --------------------------------------------------------------------------- #
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn import metrics as skm
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    m = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[m], yp[m]
    if yt.size < 3:
        return {k: np.nan for k in ("MAE", "RMSE", "MAPE", "wMAPE", "R2", "R2_log", "n")}
    big = yt > 100                       # MAPE is meaningless on tiny denominators
    return {
        "MAE": round(float(skm.mean_absolute_error(yt, yp)), 3),
        "RMSE": round(float(np.sqrt(skm.mean_squared_error(yt, yp))), 3),
        "MAPE": round(float(skm.mean_absolute_percentage_error(yt[big], yp[big])), 4) if big.sum() > 2 else np.nan,
        "wMAPE": round(float(np.abs(yt - yp).sum() / yt.sum()), 4),
        "R2": round(float(skm.r2_score(yt, yp)), 4),
        "R2_log": round(float(skm.r2_score(np.log1p(yt), np.log1p(np.clip(yp, 0, None)))), 4),
        "n": int(yt.size),
    }


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    series, emb, meta = load_data()
    if limit:
        idx = series.sort_index().index[:limit]
        series, emb, meta = series.loc[idx], emb.loc[idx], meta.loc[idx]

    print("[1/3] loading TimesFM 1.0-200m (torch, CPU) ...", flush=True)
    model = build_timesfm()

    rows, summaries = [], []
    for bt in BACKTESTS:
        hist_years = [y for y in YEARS if y <= bt["hist_end"]]
        hist = series[hist_years]
        truth = series[bt["fcst"]]
        steps = bt["train_steps"] + len(bt["fcst"])
        print(f"\n[backtest {bt['name']}] history {hist_years[0]}-{hist_years[-1]} "
              f"({len(hist_years)}y) -> forecast {bt['fcst'][0]}-{bt['fcst'][-1]}", flush=True)

        # Match the reference notebook exactly: TimesFM sees history WITHOUT
        # the tail, so tfm columns [0:train_steps] are forecasts OF that tail
        # and the corrector is trained on a genuine (forecast -> truth) pair.
        hist_base = hist.iloc[:, :-bt["train_steps"]]
        tfm = timesfm_forecast(model, hist_base, steps, tag=f"bt{bt['name']}")
        pdt, _ = fit_corrector(emb, tfm, hist.iloc[:, -bt["train_steps"]:],
                               bt["train_steps"], tag=f"bt{bt['name']}")
        # the worker labels columns by ABSOLUTE step; the model dict below
        # indexes positionally from the first forecast step
        pdt = pdt.reindex(columns=range(steps)).iloc[:, bt["train_steps"]:]
        ari = arima_forecast(hist, len(bt["fcst"]), tag=f"bt{bt['name']}")
        naive = pd.DataFrame({i: hist.iloc[:, -1] for i in range(len(bt["fcst"]))}).T

        models = {
            "TimesFM": tfm.iloc[:, bt["train_steps"]:steps],
            "PDTimesFM": pdt,
            "ARIMA(1,1,1)": ari,
            "Naive": naive,
        }
        for name, fc in models.items():
            for i, yr in enumerate(bt["fcst"]):
                if i >= fc.shape[1]:
                    continue
                pred = fc.iloc[:, i].reindex(truth.index).to_numpy(float)
                m = metrics(truth[yr].to_numpy(float), pred)
                m.update({"backtest": bt["name"], "model": name, "year": yr})
                rows.append(m)
            allt = np.concatenate([truth[yr].to_numpy(float) for yr in bt["fcst"]])
            allp = np.concatenate([fc.iloc[:, i].reindex(truth.index).to_numpy(float)
                                   for i, yr in enumerate(bt["fcst"]) if i < fc.shape[1]])
            s = metrics(allt, allp)
            s.update({"backtest": bt["name"], "model": name})
            summaries.append(s)
            print(f"    {name:14s} wMAPE={s['wMAPE']:.4f} R2={s['R2']:.4f} "
                  f"R2_log={s['R2_log']:.4f} MAE={s['MAE']:.1f}")
        # checkpoint after every backtest so a kill does not lose finished work
        pd.DataFrame(rows).to_csv(OUT / "kenya_backtest_metrics.csv", index=False)
        pd.DataFrame(summaries).to_json(OUT / "kenya_backtest_summary.json",
                                        orient="records", indent=2)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT / "kenya_backtest_metrics.csv", index=False)
    summ = pd.DataFrame(summaries)
    summ.to_json(OUT / "kenya_backtest_summary.json", orient="records", indent=2)

    print("\n=== BACKTEST SUMMARY (all clusters) ===")
    print(summ.pivot_table(index="model", columns="backtest",
                           values=["wMAPE", "R2_log"]).round(4).to_string())

    # ---------------------------------------------------------------- final
    print(f"\n[2/3] final forecast {FINAL_FCST_YEARS[0]}-{FINAL_FCST_YEARS[-1]} "
          f"from 2000-2020 history ...", flush=True)
    steps = FINAL_TRAIN_STEPS + len(FINAL_FCST_YEARS)
    tfm_f = timesfm_forecast(model, series.iloc[:, :-FINAL_TRAIN_STEPS], steps, tag="final")
    pdt_f, _ = fit_corrector(emb, tfm_f, series.iloc[:, -FINAL_TRAIN_STEPS:],
                             FINAL_TRAIN_STEPS, tag="final")
    pdt_f = pdt_f.reindex(columns=range(steps)).iloc[:, FINAL_TRAIN_STEPS:]

    out = []
    # pdt_f is ALREADY sliced to the forecast window (columns 0..len-1), so the
    # guard is on `i`, not on the absolute column `FINAL_TRAIN_STEPS + i` (the
    # old guard silently dropped 2028-2030).
    for i, yr in enumerate(FINAL_FCST_YEARS):
        if i >= pdt_f.shape[1]:
            continue
        col = FINAL_TRAIN_STEPS + i
        df = pd.DataFrame({
            "cluster_id": pdt_f.index,
            "year": yr,
            "pop_timesfm": tfm_f.iloc[:, col].reindex(pdt_f.index).to_numpy(float),
            "pop_pdtfm": pdt_f.iloc[:, i].to_numpy(float),
        })
        for c in ("is_nairobi", "adm1name", "latitude", "longitude"):
            if c in meta.columns:
                df[c] = meta[c].reindex(df["cluster_id"]).to_numpy()
        out.append(df)
    fcst = pd.concat(out, ignore_index=True)
    fcst.to_csv(OUT / "kenya_forecast_2021_2030.csv", index=False)

    print("\n[3/3] national/Nairobi totals (sum over sampled clusters) ...")
    tot = (fcst.groupby("year")
           .agg(pop_pdtfm=("pop_pdtfm", "sum"), pop_timesfm=("pop_timesfm", "sum"))
           .round(0))
    if "is_nairobi" in fcst.columns:
        nai = (fcst[fcst["is_nairobi"] == 1].groupby("year")
               .agg(pop_pdtfm=("pop_pdtfm", "sum")).round(0))
        tot["nairobi_pdtfm"] = nai["pop_pdtfm"]
    print(tot.to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
        for name, g in metrics_df.groupby("model"):
            for k, (bt, gg) in enumerate(g.groupby("backtest")):
                ax[k].plot(gg["year"], gg["wMAPE"], marker="o", label=name, lw=1.5)
                ax[k].set_title(f"wMAPE - backtest {bt}")
                ax[k].set_xlabel("forecast year")
                ax[k].grid(alpha=.3)
        ax[0].legend(fontsize=8)
        fig.suptitle("Kenya population forecasting: PDFM error correction vs baselines")
        fig.tight_layout()
        fig.savefig(OUT / "kenya_forecast_metrics.png", dpi=130)
        print(f"wrote {OUT/'kenya_forecast_metrics.png'}")
    except Exception as e:
        print("plot skipped:", e)

    print(f"\nwrote {OUT/'kenya_forecast_2021_2030.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())