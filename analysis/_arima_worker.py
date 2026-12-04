#!/usr/bin/env python3
"""
_arima_worker.py -- ARIMA(1,1,1) baseline, run in an ISOLATED process.

Why a separate process?
-----------------------
joblib's threading backend runs statsmodels (and therefore numpy/BLAS) inside
the same process as torch. On this macOS x86 host both link Intel OpenMP
(libiomp5), and the two frameworks share one OpenMP runtime across different
threading models. The result is a hard DEADLOCK in
`__kmp_hyper_barrier_gather` the next time torch touches its intra-op pool --
observed three times, each time killing the run silently at 0% CPU.

Running ARIMA in a child process gives each framework its own OpenMP runtime.
OMP_NUM_THREADS=1 in the child keeps statsmodels from oversubscribing the
4-core box.

Usage:
    .venv/bin/python analysis/_arima_worker.py <history.parquet> <steps> <out.parquet>

The history parquet must have the numeric series as columns and the place id
as the index.
"""
from __future__ import annotations

import os
import sys

# MUST be set before numpy/statsmodels import.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def fit_one(y: np.ndarray, steps: int) -> np.ndarray:
    try:
        from statsmodels.tsa.arima.model import ARIMA
        # NOTE: ARIMA.fit() has no `maxiter` kwarg -- passing one raises
        # TypeError, which the except below swallows into a last-value
        # fallback. That silently produced a fully degenerate ARIMA baseline
        # (every cluster = a flat repeat of its last observation) in the
        # btB_2016_2020 cache. Convergence warnings are silenced via
        # method_kwargs only.
        fit = ARIMA(y, order=(1, 1, 1)).fit(
            method_kwargs={"warn_convergence": False})
        f = np.asarray(fit.forecast(steps), dtype=float)
    except Exception:
        f = np.repeat(y[-1], steps)
    f[f <= 0] = np.nan
    return f


def main() -> int:
    hist_path, steps, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    hist = pd.read_parquet(hist_path)
    series = [row.to_numpy(dtype=float) for _, row in hist.iterrows()]

    try:
        from joblib import Parallel, delayed
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
        res = Parallel(n_jobs=workers, backend="threading")(
            delayed(fit_one)(y, steps) for y in series)
    except Exception as e:
        print(f"    (joblib unavailable: {e}; serial ARIMA)", flush=True)
        res = [fit_one(y, steps) for y in series]

    out = pd.DataFrame(res, index=hist.index)
    out.to_parquet(out_path)
    print(f"    [worker] ARIMA done: {out.shape[0]} places x {steps} steps -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
