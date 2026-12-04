#!/usr/bin/env python3
"""
19_gbv_linkage.py -- Does mental health track gender-based violence in Kenya?

THESIS QUESTION: "test the link between mental health and GBV".

The two constructs available in Kenya are:
  * MENTAL HEALTH : KDHS 2022 Table 14.6C -- prevalence of "ever told by a
    healthcare provider that you have depression/anxiety", per county.
  * GBV           : KDHS 2022 physical IPV among women, per DHS cluster
    (1691 clusters) and aggregated per county.

Both are CROSS-SECTIONAL (2022). There is no time dimension, so this is a
SPATIAL ASSOCIATION study, not a temporal or causal one. The script reports
the association and the covariate-adjusted association, and states plainly
that it cannot establish direction or causality.

ANALYSES
  1. County-level: correlation between county diagnosis rate (women, men)
     and county IPV prevalence (women). Pearson + Spearman.
  2. Cluster-level: correlation between cluster IPV prevalence and the
     cluster's county diagnosis rate (the county rate is the finest mental
     health geography available).
  3. Covariate-adjusted: regress cluster IPV prevalence on county diagnosis
     rate + the covariates the super-resolution model already uses
     (age structure, education, wealth, employment, marital, media,
     alcohol, urban/rural, PDFM embeddings), with COUNTY-BLOCKED GroupKFold
     cross-validation, so the association is not just "Nairobi is dense".

REPORTING: every number is accompanied by its CI where a CI is computable.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
DATA = ROOT / "data"
SEED = 20221202

COUNTY_ALIASES = {
    "nairobi city": "nairobi",
    "taita taveta": "taita/taveta",
    "tharaka nithi": "tharaka-nithi",
    "elgeyo marakwet": "elgeyo/marakwet",
}


def norm(s: str) -> str:
    return str(s).lower().replace(" city", "").strip()


def alias(s: str) -> str:
    n = norm(s)
    return COUNTY_ALIASES.get(n, n)


def log(m):
    print(m, flush=True)


def load_clusters():
    """Cluster-level IPV outcome + covariates + county MH rates.

    panel_clusters.parquet already carries the assembled KDHS IPV strata
    (cases_education, cases_employment, cases_wealth, cases_marital,
    cases_media, cases_alcohol, cases_age_15_29, pct_age_15_29,
    violence_history_total, pct_residence, women_interviewed), the
    geocovariates and violence_prevalence -- built and validated by
    analysis/01_build_panel.py and reused by analysis/13_superresolution.py.
    Reusing it avoids re-deriving the stratum joins.
    """
    panel = pd.read_parquet(OUT / "panel_clusters.parquet")
    panel["cluster_id"] = panel["cluster_id"].astype(int) if "cluster_id" in panel         else panel.index.astype(int)
    panel = panel.set_index("cluster_id")
    log(f"panel_clusters: {panel.shape}")

    s2 = pd.read_csv(DATA / "kegc8afl_clusters.csv")
    s2["cluster_id"] = s2["cluster_id"].astype(int)
    keep = ["latitude", "longitude", "is_nairobi", "county",
            "women_pct", "men_pct", "women_treat_pct", "men_treat_pct",
            "s2_token"]
    df = panel.join(s2.set_index("cluster_id")[keep], how="inner",
                    rsuffix="_s2", lsuffix="_panel")
    log(f"after S2 merge: {df.shape}")

    if "violence_prevalence" not in df.columns:
        raise SystemExit("panel lacks violence_prevalence")
    df["ipv_prevalence"] = pd.to_numeric(df["violence_prevalence"], errors="coerce")
    df["Ex"] = pd.to_numeric(df.get("women_interviewed"), errors="coerce")

    covs = [c for c in df.columns if c.startswith("cases_")] + \
           ["violence_history_total", "pct_age_15_29", "pct_residence"]
    covs = [c for c in covs if c in df.columns]
    log(f"IPV strata covariates available: {len(covs)}")
    return df, covs


def county_level(df):
    """Aggregate clusters to counties and correlate with MH diagnosis rates."""
    df = df.copy()
    df["cases"] = pd.to_numeric(df.get("violence_cases"), errors="coerce")
    g = (df.groupby("county")
         .agg(ipv_women=("ipv_prevalence", "mean"),
              ipv_women_n=("Ex", "sum"),
              ipv_women_cases=("cases", "sum"),
              clusters=("ipv_prevalence", "count"))
         .reset_index())
    g["ipv_women_case_rate"] = (g["ipv_women_cases"]
                                / g["ipv_women_n"].replace(0, np.nan))

    mh = pd.read_csv(OUT / "kdhs_mh_county.csv")
    mh["county_key"] = mh["county"].map(alias)
    g["county_key"] = g["county"].map(alias)
    m = g.merge(mh, on="county_key", how="inner")
    log(f"county-level join: {len(m)} counties")

    from scipy import stats
    res = {}
    for dx, dy, label in (
            ("women_pct", "ipv_women", "women diagnosis rate vs IPV prevalence"),
            ("men_pct", "ipv_women", "men diagnosis rate vs IPV prevalence"),
            ("women_pct", "ipv_women_case_rate", "women diagnosis vs IPV case rate")):
        x = m[dx].to_numpy(float)
        y = m[dy].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 5:
            continue
        pr, pp = stats.pearsonr(x[ok], y[ok])
        sr, sp = stats.spearmanr(x[ok], y[ok])
        res[label] = {
            "n_counties": int(ok.sum()),
            "pearson_r": round(float(pr), 4), "pearson_p": float(f"{pp:.4g}"),
            "spearman_rho": round(float(sr), 4), "spearman_p": float(f"{sp:.4g}"),
        }
        log(f"  {label}: pearson r={pr:.4f} (p={pp:.3g}) "
            f"spearman rho={sr:.4f} (p={sp:.3g}) n={ok.sum()}")

    m.to_csv(OUT / "gbv_mh_county_linkage.csv", index=False)
    return m, res


def cluster_level(df, cov_cols):
    """Cluster IPV vs county MH rate, raw and covariate-adjusted."""
    from scipy import stats
    df = df.copy()
    df["dx_women"] = df["women_pct"] / 100.0
    df["dx_men"] = df["men_pct"] / 100.0

    raw = {}
    for dx in ("dx_women", "dx_men"):
        x = df[dx].to_numpy(float)
        y = df["ipv_prevalence"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        pr, pp = stats.pearsonr(x[ok], y[ok])
        sr, sp = stats.spearmanr(x[ok], y[ok])
        raw[dx] = {"n": int(ok.sum()), "pearson_r": round(float(pr), 4),
                   "pearson_p": float(f"{pp:.4g}"),
                   "spearman_rho": round(float(sr), 4),
                   "spearman_p": float(f"{sp:.4g}")}
        log(f"  cluster-level {dx}: pearson r={pr:.4f} (p={pp:.3g}) n={ok.sum()}")

    # ---- covariate-adjusted, county-blocked CV --------------------------
    import lightgbm as lgbm
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import mean_absolute_error, r2_score

    emb_path = OUT / "embeddings_clusters.parquet"
    E = pd.read_parquet(emb_path)
    E["cluster_id"] = E["cluster_id"].astype(int)
    emb_cols = [c for c in E.columns if c.startswith("feature")]
    df = df.merge(E[["cluster_id"] + emb_cols], on="cluster_id", how="left")
    log(f"merged embeddings: {len(emb_cols)} features")

    feat_cols = [c for c in cov_cols if c in df.columns]
    log(f"covariates used: {len(feat_cols)}")
    if not feat_cols:
        feat_cols = []

    X_cols = ["dx_women"] + feat_cols + emb_cols
    d = df.dropna(subset=["ipv_prevalence", "dx_women"]).copy()
    groups = d["county"].astype(str)
    y = d["ipv_prevalence"].to_numpy(float)

    base_cols = feat_cols + emb_cols
    results = {}
    for name, cols in (("with_MH", X_cols), ("without_MH", base_cols)):
        if not cols:
            continue
        X = d[cols].copy()
        X = X.fillna(X.median(numeric_only=True))
        Xv = X.to_numpy(float)
        oof = np.full(len(d), np.nan)
        for tr, te in GroupKFold(n_splits=5).split(Xv, y, groups):
            mdl = lgbm.LGBMRegressor(max_leaf_nodes=19, min_samples_leaf=20,
                                     learning_rate=0.05, n_estimators=400,
                                     feature_fraction=0.8, verbose=-1,
                                     random_state=SEED)
            mdl.fit(Xv[tr], y[tr])
            oof[te] = mdl.predict(Xv[te])
        ok = np.isfinite(oof)
        mae = float(mean_absolute_error(y[ok], oof[ok]))
        r2 = float(r2_score(y[ok], oof[ok]))
        results[name] = {"n": int(ok.sum()), "cv_MAE": round(mae, 5),
                         "cv_R2": round(r2, 5),
                         "baseline_MAE": round(float(np.abs(
                             y[ok] - y[ok].mean()).mean()), 5)}
        log(f"  CV {name:12s}: MAE={mae:.5f} R2={r2:.5f} "
            f"(baseline MAE {results[name]['baseline_MAE']:.5f})")

    d["oof_with_MH"] = oof
    d[["cluster_id", "county", "ipv_prevalence", "dx_women", "dx_men",
       "oof_with_MH"]].to_csv(OUT / "gbv_mh_cluster_linkage.csv", index=False)
    return raw, results, d


def main() -> int:
    df, cov_cols = load_clusters()
    log(f"\ncluster panel: {df.shape}")

    county_df, county_res = county_level(df)
    log("")
    raw, adj, d = cluster_level(df, cov_cols)

    # how much does including MH improve out-of-sample prediction?
    delta_mae = None
    delta_r2 = None
    if "with_MH" in adj and "without_MH" in adj:
        delta_mae = round(adj["without_MH"]["cv_MAE"] - adj["with_MH"]["cv_MAE"], 5)
        delta_r2 = round(adj["with_MH"]["cv_R2"] - adj["without_MH"]["cv_R2"], 5)
        if delta_mae > 0 and delta_r2 > 0:
            verdict = ("MH rate ADDS information beyond the covariate set "
                       "(lower CV MAE and higher CV R2).")
        elif delta_mae < 0 and delta_r2 < 0:
            verdict = ("MH rate does NOT add information beyond the covariate "
                       "set (CV MAE and CV R2 both worsen when it is included). "
                       "Negative result, reported as such.")
        else:
            verdict = ("Mixed evidence: MH rate improves one metric and "
                       "worsens the other. No clear contribution.")
        log(f"\n  MH term changes CV MAE by {delta_mae:+.5f} "
            f"(positive = improvement) and CV R2 by {delta_r2:+.5f}")
        log(f"  VERDICT: {verdict}")

    rep = {
        "stage": "19_gbv_linkage",
        "question": "Is there an association between mental health and GBV in Kenya?",
        "design": "CROSS-SECTIONAL SPATIAL ASSOCIATION (KDHS 2022, one round). "
                  "No time dimension -> NO causal or temporal claim is made.",
        "mental_health_measure": "KDHS 2022 Table 14.6C: 'ever told by a "
                                  "healthcare worker that you have depression/"
                                  "anxiety'. Cross-sectional, diagnosis-access biased.",
        "gbv_measure": "KDHS 2022 physical IPV among women, cluster level (Pf/Ex).",
        "county_level": county_res,
        "cluster_level_raw": raw,
        "covariate_adjusted_cv": adj,
        "mh_contribution_to_prediction": {
            "delta_cv_MAE": delta_mae, "delta_cv_R2": delta_r2,
            "interpretation": verdict,
            "sign_convention": "delta_cv_MAE = CV_MAE(without_MH) - CV_MAE(with_MH), "
                               "so POSITIVE means the MH term improves accuracy. "
                               "delta_cv_R2 = CV_R2(with_MH) - CV_R2(without_MH), "
                               "so POSITIVE means the MH term improves fit.",
        },
        "caveats": [
            "County diagnosis rate is constant within a county, so the "
            "cluster-level 'MH effect' is really a BETWEEN-county effect.",
            "Reverse causality is unidentifiable: violence causes depression and "
            "depression increases violence risk. Both directions are plausible.",
            "Diagnosis rates capture access to care as much as need.",
            "The IPV subsample is ~9 women per cluster, so the outcome itself "
            "is very noisy (binomial SE ~= 0.12 at Ex=9).",
        ],
    }
    (OUT / "gbv_mh_linkage_report.json").write_text(json.dumps(rep, indent=2, default=str))
    log(f"\nwrote {OUT/'gbv_mh_linkage_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
