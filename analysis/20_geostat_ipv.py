#!/usr/bin/env python
"""
Stage 20 -- Python geostatistical model for IPV prevalence (PrevMap replacement).

Reference implementation: analysis/data-code/code.R

    binomial.logistic.MCML(Pf ~ 1, units.m = ~Ex, coords = ~X+Y, kappa = 0.5)

i.e. a binomial GLMM with a zero-mean Gaussian spatial random field and an
exponential covariance function (Matérn with kappa = 0.5, which reduces to
cov(u) = sigma2 * exp(-u / phi)).  PrevMap is R-only and R is not installed on
this host, so the same model is fitted here with gpboost (Laplace approximation
of the marginal likelihood, the same estimator class as PrevMap's MCML).

Sub-commands (default: all three)
  --fit      fit on all 1691 clusters            -> analysis/out/ipv_geostat_fit.json
  --cv       county-blocked 5-fold CV, GP vs kNN -> analysis/out/ipv_geostat_cv.json
  --predict  predict 4 km grid + stage-13 cells  -> analysis/out/ipv_geostat_grid.csv

Notes
  * Coordinates are EPSG:32737 (UTM 37S, metres), matching pred_grid_4km.csv.
  * DHS cluster coordinates are displaced (urban <=2 km, rural <=5 km, 1% up to
    10 km) to protect respondent confidentiality.  A 79 km covariance range is
    unaffected by that displacement, but fine-scale structure is attenuated.
  * Binomial data carry no nugget: extra-binomial variation is exactly what the
    spatial field absorbs, which is why sigma2 lands near 0.7 rather than the
    0.11 in code.R's starting values.
"""

from __future__ import annotations

import argparse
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
DATA = ROOT / "analysis" / "data-code"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from restricted import require  # noqa: E402

require(DATA / "pred_grid_6km.csv", stage="20_geostat_ipv.py")

SEED = 20221202
# code.R: par0 <- c(coef(glm.fit), 0.1126889, 295057.6, 0.02007121)
#   sigma2 = 0.1127, phi = 295 057.6 m (295 km)
INIT_COV = np.array([0.1127, 295057.6])
KNN_K = 10                      # documented spatial stand-in, stage 13/20
N_SPLITS = 5
NAIROBI_BBOX = (36.65, -1.45, 37.10, -1.16)   # lon_min, lat_min, lon_max, lat_max


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_clusters() -> pd.DataFrame:
    p = pd.read_parquet(OUT / "panel_clusters.parquet")
    df = pd.DataFrame({
        "cluster_id": p["cluster_id"].to_numpy(),
        "county": p["adm1name"].astype(str).to_numpy(),
        "x": p["x_utm37s"].to_numpy(float),
        "y": p["y_utm37s"].to_numpy(float),
        "cases": p["violence_cases"].to_numpy(float),
        "trials": p["women_interviewed"].to_numpy(float),
    })
    df["prev"] = df["cases"] / df["trials"]
    df = df.dropna(subset=["x", "y", "cases", "trials"]).reset_index(drop=True)
    df = df[df["trials"] > 0].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def fit_gp(coords, cases, trials, init_cov=INIT_COV, seed=SEED,
           fix_range_at=None, maxit=300):
    """Binomial GLMM with an exponential-covariance spatial field."""
    import gpboost as gpb

    y = cases / trials
    p0 = (cases.sum() + 0.5) / (trials.sum() + 1.0)
    init = INIT_COV if init_cov is None else np.asarray(init_cov, float)
    if fix_range_at is not None:
        init = np.array([init[0], float(fix_range_at)])

    gp = gpb.GPModel(
        gp_coords=np.asarray(coords, float),
        cov_function="exponential",
        likelihood="binomial",          # alias of binomial_logit
        weights=np.asarray(trials, float),
        seed=seed,
    )
    params = {
        "init_coef": np.array([np.log(p0 / (1.0 - p0))]),
        "init_cov_pars": init,
        "maxit": maxit,
    }
    if fix_range_at is not None:
        params["estimate_cov_par_index"] = np.array([1, 0], dtype=int)
    t0 = time.time()
    gp.fit(y=y, X=np.ones((len(y), 1)), params=params)
    return gp, time.time() - t0


def gp_params(gp) -> dict:
    cp = np.asarray(gp.get_cov_pars(), float).ravel()   # [sigma2, phi]
    coef = np.asarray(gp.get_coef(), float).ravel()
    return {
        "gp_var": float(cp[0]),
        "gp_range": float(cp[1]),
        "intercept": float(coef[0]),
        "neg_log_lik": float(gp.get_current_neg_log_likelihood()),
    }


def predict_prev(gp, coords) -> np.ndarray:
    coords = np.asarray(coords, float)
    out = gp.predict(gp_coords_pred=coords,
                     X_pred=np.ones((len(coords), 1)))
    mu = np.asarray(out["mu"], float).ravel()
    if not np.all(np.isfinite(mu)):          # fall back to the latent scale
        lat = gp.predict(predict_response=False, gp_coords_pred=coords,
                         X_pred=np.ones((len(coords), 1)))
        mu = 1.0 / (1.0 + np.exp(-np.asarray(lat["mu"], float).ravel()))
    return np.clip(mu, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# metrics / baselines
# --------------------------------------------------------------------------- #
def score(obs, pred, baseline) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from scipy.stats import spearmanr

    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    return {
        "n": int(len(obs)),
        "MAE": round(float(mean_absolute_error(obs, pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(obs, pred))), 4),
        "R2": round(float(r2_score(obs, pred)), 4),
        "spearman_rho": round(float(spearmanr(obs, pred).correlation), 4),
        "MAE_predict_mean": round(float(np.mean(np.abs(obs - baseline))), 4),
        "R2_predict_mean": round(float(r2_score(obs, baseline)), 4),
    }


def knn_prev(train_coords, train_prev, train_trials, test_coords, k=KNN_K):
    """Exposure-weighted mean prevalence of the K nearest *training* clusters."""
    from scipy.spatial import cKDTree

    k = int(min(k, len(train_coords)))
    tree = cKDTree(np.asarray(train_coords, float))
    _, idx = tree.query(np.asarray(test_coords, float), k=k)
    idx = np.atleast_2d(idx)
    w = np.asarray(train_trials, float)[idx]
    v = np.asarray(train_prev, float)[idx]
    return (v * w).sum(1) / w.sum(1)


# --------------------------------------------------------------------------- #
# stage: fit
# --------------------------------------------------------------------------- #
PROFILE_RANGES = [1000.0, 10000.0, 40000.0, 80000.0, 200000.0, 600000.0]


def run_fit(df: pd.DataFrame) -> dict:
    coords = df[["x", "y"]].to_numpy(float)
    cases = df["cases"].to_numpy(float)
    trials = df["trials"].to_numpy(float)

    log(f"[fit] n={len(df)}  cases={cases.sum():.0f}  women={trials.sum():.0f}  "
        f"raw prevalence={cases.sum()/trials.sum():.4f}")
    gp, secs = fit_gp(coords, cases, trials)
    par = gp_params(gp)
    fitted = predict_prev(gp, coords)
    log(f"[fit] sigma2={par['gp_var']:.4f}  phi={par['gp_range']/1000:.1f} km  "
        f"intercept={par['intercept']:.4f}  ({secs:.1f}s)  "
        f"fitted mean={fitted.mean():.4f}")

    # Is the range identified, or is the field just soaking up overdispersion?
    # Refit with phi pinned: a flat likelihood profile means "no spatial signal".
    prof = []
    for r in PROFILE_RANGES:
        g, s = fit_gp(coords, cases, trials, fix_range_at=r)
        pp = gp_params(g)
        prof.append({"range_km": round(r / 1000, 1),
                     "gp_var": round(pp["gp_var"], 4),
                     "neg_log_lik": round(pp["neg_log_lik"], 4),
                     "secs": round(s, 1)})
        log(f"[profile] phi={r/1000:8.1f} km  sigma2={pp['gp_var']:.4f}  "
            f"nll={pp['neg_log_lik']:.2f}")

    best_fixed = min(prof, key=lambda d: d["neg_log_lik"])
    # An interior optimum well below both boundary values means the covariance
    # range is identified, i.e. the field is spatial structure and not just a
    # short-range overdispersion term.
    interior = best_fixed["range_km"] not in (PROFILE_RANGES[0] / 1000,
                                              PROFILE_RANGES[-1] / 1000)
    gain = max(prof[0]["neg_log_lik"], prof[-1]["neg_log_lik"]) - best_fixed["neg_log_lik"]
    out = {
        "model": "binomial GLMM, exponential spatial field (Matérn kappa=0.5)",
        "estimator": "gpboost Laplace approximation (PrevMap MCML equivalent)",
        "reference": "analysis/data-code/code.R :: binomial.logistic.MCML(Pf ~ 1)",
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in par.items()},
        "gp_range_km": round(par["gp_range"] / 1000, 2),
        "practical_range_km": round(3 * par["gp_range"] / 1000, 2),
        "intercept_prevalence": round(float(1 / (1 + np.exp(-par["intercept"]))), 4),
        "n_clusters": int(len(df)),
        "n_cases": int(cases.sum()),
        "n_women": int(trials.sum()),
        "observed_prevalence": round(float(cases.sum() / trials.sum()), 4),
        "fitted_prevalence_mean": round(float(fitted.mean()), 4),
        "init_cov": {"sigma2": float(INIT_COV[0]), "phi_km": float(INIT_COV[1] / 1000)},
        "range_profile": prof,
        "profile_best_fixed_range_km": best_fixed["range_km"],
        "range_identified": bool(interior and gain > 2.0),
        "range_profile_gain_nll": round(float(gain), 2),
        "code_r_start_cov_index_bug": (
            "code.R computes start.cov.pars = c(par0[p+2], par0[p+3]/par0[p+1]) which "
            "for p=1 gives sigma2=295057.6 and phi=0.178, i.e. sigma2 and phi are "
            "transposed. The intended starting values are the ones used here."),
        "secs_fit": round(secs, 1),
        "seed": SEED,
    }
    (OUT / "ipv_geostat_fit.json").write_text(json.dumps(out, indent=2))
    log(f"[fit] wrote {OUT / 'ipv_geostat_fit.json'}")
    return out


# --------------------------------------------------------------------------- #
# stage: cv
# --------------------------------------------------------------------------- #
def cv_design(df: pd.DataFrame, mode: str, n_splits: int):
    """Yield (fold_no, n_folds, train_idx, test_idx) for a CV design.

    mode="county"  leave-counties-out: tests EXTRAPOLATION to unseen counties
    mode="random"  random folds: tests INTERPOLATION within the sampled area,
                   which is the task PrevMap's spatial.pred actually performs.
    """
    from sklearn.model_selection import GroupKFold, KFold

    prev = df["prev"].to_numpy(float)
    if mode == "county":
        groups = df["county"].to_numpy()
        k = min(n_splits, len(np.unique(groups)))
        splitter = GroupKFold(n_splits=k)
        it = splitter.split(np.zeros((len(df), 1)), prev, groups)
        label = f"GroupKFold({k}) by adm1name (county-blocked, extrapolation)"
    elif mode == "random":
        k = n_splits
        splitter = KFold(n_splits=k, shuffle=True, random_state=SEED)
        it = splitter.split(np.zeros((len(df), 1)), prev)
        label = f"KFold({k}, shuffle, seed={SEED}) (interpolation, PrevMap-like task)"
    else:
        raise ValueError(f"unknown cv mode {mode!r}")
    return it, k, label


def run_cv(df: pd.DataFrame, n_splits: int = N_SPLITS,
           modes=("county", "random")) -> dict:
    coords = df[["x", "y"]].to_numpy(float)
    cases = df["cases"].to_numpy(float)
    trials = df["trials"].to_numpy(float)
    prev = df["prev"].to_numpy(float)

    blocks = {}
    for mode in modes:
        it, k, label = cv_design(df, mode, n_splits)
        blocks[mode] = _cv_block(df, coords, cases, trials, prev, it, k, label, mode)

    primary = blocks.get("county") or blocks["random"]
    res = dict(primary)                       # county-blocked stays the headline
    res["by_design"] = blocks
    res["knn_k"] = KNN_K
    res["exposure_median"] = float(np.median(trials))
    res["noise_note"] = ("median 9 women interviewed per cluster; binomial SE at "
                         "p=.16, n=9 is ~0.12, the same size as the spatial signal")
    (OUT / "ipv_geostat_cv.json").write_text(json.dumps(res, indent=2))
    log(f"[cv] wrote {OUT / 'ipv_geostat_cv.json'}")
    return res


def _cv_block(df, coords, cases, trials, prev, it, k, label, mode) -> dict:
    oof_gp = np.full(len(df), np.nan)
    oof_knn = np.full(len(df), np.nan)
    oof_mean = np.full(len(df), np.nan)

    for i, (tr, te) in enumerate(it, 1):
        p_tr = (cases[tr].sum() + 0.5) / (trials[tr].sum() + 1.0)
        gp, secs = fit_gp(coords[tr], cases[tr], trials[tr])
        oof_gp[te] = predict_prev(gp, coords[te])
        oof_knn[te] = knn_prev(coords[tr], prev[tr], trials[tr], coords[te])
        oof_mean[te] = p_tr
        log(f"[cv:{mode} {i}/{k}] n_train={len(tr)} n_test={len(te)} "
            f"sigma2={gp_params(gp)['gp_var']:.3f} "
            f"phi={gp_params(gp)['gp_range']/1000:.0f}km ({secs:.0f}s)")

    ok = np.isfinite(oof_gp) & np.isfinite(oof_knn)
    base = oof_mean[ok]
    res = {
        "cv": label,
        "mode": mode,
        "n_scored": int(ok.sum()),
        "geostat_gp": score(prev[ok], oof_gp[ok], base),
        "spatial_knn": score(prev[ok], oof_knn[ok], base),
    }
    # flat aliases so the numbers are greppable without walking the nested dicts
    res.update({
        "geostat_mae": res["geostat_gp"]["MAE"],
        "geostat_r2": res["geostat_gp"]["R2"],
        "geostat_rho": res["geostat_gp"]["spearman_rho"],
        "knn_mae": res["spatial_knn"]["MAE"],
        "knn_r2": res["spatial_knn"]["R2"],
        "knn_rho": res["spatial_knn"]["spearman_rho"],
        "mean_baseline_mae": res["geostat_gp"]["MAE_predict_mean"],
        "mean_baseline_r2": res["geostat_gp"]["R2_predict_mean"],
    })
    d = res["geostat_gp"]["MAE"] - res["spatial_knn"]["MAE"]
    r2d = res["geostat_gp"]["R2"] - res["spatial_knn"]["R2"]
    res["delta"] = {"MAE_gp_minus_knn": round(float(d), 4),
                    "R2_gp_minus_knn": round(float(r2d), 4)}
    d_mean = res["geostat_gp"]["MAE"] - res["geostat_gp"]["MAE_predict_mean"]
    res["delta"]["MAE_gp_minus_mean_baseline"] = round(float(d_mean), 4)
    beats_knn = d < 0 and r2d > 0
    beats_mean = d_mean < 0
    if beats_knn and beats_mean:
        v = "geostat GP beats BOTH the spatial-kNN smoother and the mean baseline"
    elif beats_knn and not beats_mean:
        v = ("geostat GP beats the spatial-kNN smoother but does NOT beat the "
             "intercept-only baseline -> no usable spatial signal in this CV design")
    elif not beats_knn and beats_mean:
        v = ("geostat GP beats the mean baseline but loses to the spatial-kNN "
             "smoother -> mixed result")
    else:
        v = ("geostat GP loses to BOTH the spatial-kNN smoother and the mean "
             "baseline -> negative result")
    res["beats_knn"] = bool(beats_knn)
    res["beats_mean_baseline"] = bool(beats_mean)
    res["verdict"] = v
    log(f"[cv:{mode}] delta={json.dumps(res['delta'])} -> {v}")
    return res


# --------------------------------------------------------------------------- #
# stage: predict
# --------------------------------------------------------------------------- #
def predict_chunked(gp, coords, chunk=4000) -> np.ndarray:
    """Predict in blocks: the cross-covariance is (n_train x n_pred)."""
    coords = np.asarray(coords, float)
    out = np.empty(len(coords), float)
    for i in range(0, len(coords), chunk):
        out[i:i + chunk] = predict_prev(gp, coords[i:i + chunk])
    return out


def run_predict(df: pd.DataFrame) -> dict:
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr

    coords = df[["x", "y"]].to_numpy(float)
    gp, secs = fit_gp(coords, df["cases"].to_numpy(float),
                      df["trials"].to_numpy(float))
    log(f"[predict] refit on {len(df)} clusters ({secs:.0f}s)")

    inv = Transformer.from_crs("EPSG:32737", "EPSG:4326", always_xy=True)

    # --- full 4 km prediction grid (EPSG:32737) ----------------------------
    grid = pd.read_csv(DATA / "pred_grid_4km.csv")
    grid = grid.rename(columns={"X": "X", "Y": "Y"})
    lon, lat = inv.transform(grid["X"].to_numpy(float), grid["Y"].to_numpy(float))
    grid["lon"] = np.asarray(lon, float)
    grid["lat"] = np.asarray(lat, float)
    log(f"[predict] predicting {len(grid)} grid points in blocks ...")
    grid["prev_geostat"] = predict_chunked(gp, grid[["X", "Y"]].to_numpy(float))

    # --- stage-13 S2 surface, same cells, for a like-for-like comparison ---
    s13 = pd.read_csv(OUT / "nairobi_superres_2030.csv")
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:32737", always_xy=True)
    cx, cy = fwd.transform(s13["lon"].to_numpy(float), s13["lat"].to_numpy(float))
    s13 = s13.assign(X=np.asarray(cx, float), Y=np.asarray(cy, float))
    s13["prev_geostat"] = predict_prev(gp, s13[["X", "Y"]].to_numpy(float))
    s13["abs_diff"] = (s13["prev_geostat"] - s13["prevalence"]).abs()

    r = float(np.corrcoef(s13["prev_geostat"], s13["prevalence"])[0, 1])
    rho = float(spearmanr(s13["prev_geostat"], s13["prevalence"]).correlation)
    q = 0.9
    top_gp = set(s13.index[s13["prev_geostat"] >= s13["prev_geostat"].quantile(q)])
    top_s13 = set(s13.index[s13["prevalence"] >= s13["prevalence"].quantile(q)])
    jac = len(top_gp & top_s13) / max(len(top_gp | top_s13), 1)

    # --- attach the stage-13 value to the grid points nearest each cell ----
    tree = cKDTree(np.c_[s13["lon"], s13["lat"]])
    dist, idx = tree.query(np.c_[grid["lon"], grid["lat"]], k=1)
    grid["nearest_s2_l12"] = s13["s2_l12"].to_numpy()[idx]
    grid["stage13_prevalence"] = s13["prevalence"].to_numpy()[idx]
    grid["dist_to_s2_km"] = np.round(np.asarray(dist, float) * 111.32, 3)

    lon0, lat0, lon1, lat1 = NAIROBI_BBOX
    inb = ((grid["lon"] >= lon0) & (grid["lon"] <= lon1)
           & (grid["lat"] >= lat0) & (grid["lat"] <= lat1))
    grid["is_nairobi"] = inb.astype(int)

    out_cols = ["X", "Y", "lon", "lat", "prev_geostat", "is_nairobi",
                "nearest_s2_l12", "stage13_prevalence", "dist_to_s2_km"]
    grid[out_cols].round(6).to_csv(OUT / "ipv_geostat_grid.csv", index=False)

    nai = grid[inb]
    nai_rho = float(spearmanr(nai["prev_geostat"],
                              nai["stage13_prevalence"]).correlation)
    compare = {
        "n_cells": int(len(s13)),
        "pearson_r": round(r, 4),
        "spearman_rho": round(rho, 4),
        "mean_abs_diff": round(float(s13["abs_diff"].mean()), 4),
        "max_abs_diff": round(float(s13["abs_diff"].max()), 4),
        "gp_mean": round(float(s13["prev_geostat"].mean()), 4),
        "stage13_mean": round(float(s13["prevalence"].mean()), 4),
        "top_decile_jaccard": round(float(jac), 4),
        "nairobi_grid_points": int(len(nai)),
        "nairobi_spearman_rho": round(nai_rho, 4),
        "nairobi_gp_mean": round(float(nai["prev_geostat"].mean()), 4),
        "nairobi_stage13_mean": round(float(nai["stage13_prevalence"].mean()), 4),
        "note": ("stage-13 is a kNN-smoothed LightGBM on PDFM-style embeddings + "
                 "geo covariates; this surface is a geostatistical field with no "
                 "covariates at all, so disagreement is expected where covariates "
                 "carry signal and the field alone cannot."),
    }
    summary = {
        "surface_vs_stage13": compare,
        "grid_rows": int(len(grid)),
        "grid_mean_prevalence": round(float(grid["prev_geostat"].mean()), 4),
        "grid_min": round(float(grid["prev_geostat"].min()), 4),
        "grid_max": round(float(grid["prev_geostat"].max()), 4),
        "nairobi_rows": int(len(nai)),
        "secs_fit": round(secs, 1),
    }
    (OUT / "ipv_geostat_surface.json").write_text(json.dumps(summary, indent=2))
    log("[predict] " + json.dumps(compare, indent=2))
    log(f"[predict] wrote {OUT / 'ipv_geostat_grid.csv'} ({len(grid)} rows, "
        f"{int(inb.sum())} in Nairobi)")
    return summary


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    ap.add_argument("--cv-mode", default="both",
                    choices=["county", "random", "both"])
    a = ap.parse_args()
    if not (a.fit or a.cv or a.predict):
        a.fit = a.cv = a.predict = True

    df = load_clusters()
    log(f"clusters={len(df)} counties={df['county'].nunique()} "
        f"cases={df['cases'].sum():.0f} women={df['trials'].sum():.0f}")
    if a.fit:
        run_fit(df)
    if a.cv:
        modes = ("county", "random") if a.cv_mode == "both" else (a.cv_mode,)
        run_cv(df, a.splits, modes)
    if a.predict:
        run_predict(df)
    return 0


if __name__ == "__main__":
    sys.exit(main())
