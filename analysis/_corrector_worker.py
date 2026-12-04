#!/usr/bin/env python3
"""
_corrector_worker.py -- PDFM error-corrector (LightGBM), run in an ISOLATED process.

Why a separate process?
-----------------------
torch and LightGBM each ship their own OpenMP runtime on this macOS x86 host
(torch -> libiomp5/Intel, LightGBM -> libomp/LLVM). Driving both from one
process, in sequence, deadlocks: the second framework's OpenMP team barrier
(`kmp_flag_64::wait` / `__kmp_hyper_barrier_gather`) never completes and the
process sits at 0% CPU forever. This was reproduced three times, each time
silently killing a run hours in.

Running the corrector in a child process gives it a pristine OpenMP runtime
that torch never touched. `OMP_NUM_THREADS=1` plus LightGBM's `num_threads=1`
keeps it single-threaded, which is plenty for a 1674-row regression.

Usage:
    .venv/bin/python analysis/_corrector_worker.py <spec.json>

The spec JSON carries:
    emb_path   parquet: cluster_id index + 330 feature columns
    tfm_path   parquet: cluster_id index + step columns (TimesFM forecasts)
    truth_path parquet: cluster_id index + step columns (observed values)
    train_steps  int, how many leading tfm columns forecast the history tail
    steps      int, total tfm columns
    out_path   parquet to write the corrected forecast
"""
from __future__ import annotations

import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEED = 20221202
FEATURES = [f"feature{x}" for x in range(330)]


def main() -> int:
    spec = json.load(open(sys.argv[1]))
    emb = pd.read_parquet(spec["emb_path"])
    tfm = pd.read_parquet(spec["tfm_path"])
    truth = pd.read_parquet(spec["truth_path"])
    train_steps = int(spec["train_steps"])
    steps = int(spec["steps"])

    import lightgbm as lgbm

    # The corrector predicts a MULTIPLICATIVE correction in LOG space:
    #     target = log(truth) - log(timesfm_forecast)
    # and the final forecast is  timesfm * exp(predicted correction).
    #
    # Why log-ratio and not the raw level: with only `train_steps` (3) training
    # timesteps the corrector sees 3 x n_clusters rows in which 330 embedding
    # features are CONSTANT per cluster. A level-regression model then simply
    # memorises each cluster's level and returns the SAME value for every
    # horizon year -- the forecast collapses to a flat line and the TimesFM
    # trajectory is destroyed (observed: identical value for all 10 years).
    # Predicting the ratio keeps whatever trend TimesFM found and only rescales
    # it, which is what an "error correction" is supposed to do.
    blocks = []
    for i in range(train_steps):
        f = tfm.iloc[:, i].rename("forecast")
        t = truth.iloc[:, i].rename("label")
        blk = emb[FEATURES].join(f).join(t)
        blk = blk[(blk["forecast"] > 0) & (blk["label"] > 0)]
        blk["target"] = np.log(blk["label"]) - np.log(blk["forecast"])
        blocks.append(blk.dropna(subset=["target"]))
    data = pd.concat(blocks)
    mdl = lgbm.LGBMRegressor(max_leaf_nodes=19, min_samples_leaf=5,
                             learning_rate=0.05, n_estimators=400,
                             feature_fraction=0.8, verbose=-1,
                             random_state=SEED, num_threads=1)
    mdl.fit(data[FEATURES + ["forecast"]], data["target"])
    n_train = len(data)
    print(f"    [worker] correction stats: mean={data['target'].mean():+.4f} "
          f"std={data['target'].std():.4f}")

    # --- apply it to the forecast steps --------------------------------------
    cols = {}
    for i in range(train_steps, steps):
        x = emb[FEATURES].join(tfm.iloc[:, i].rename("forecast")).dropna()
        if x.empty:
            continue
        adj = np.exp(mdl.predict(x[FEATURES + ["forecast"]]))
        cols[i] = pd.Series(x["forecast"].to_numpy(float) * adj, index=x.index)
    out = pd.DataFrame(cols)

    out.to_parquet(spec["out_path"])
    print(f"    [worker] corrector: trained on {n_train} rows, "
          f"wrote {out.shape[0]}x{out.shape[1]} -> {spec['out_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
