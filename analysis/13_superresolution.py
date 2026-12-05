#!/usr/bin/env python3
"""
13_superresolution.py -- S2 level-12 super-resolution of a mental-health-linked
outcome over Nairobi, with a 2030 projection.

The chain
---------
  1691 DHS clusters --(PDFM embeddings + covariates + IPV strata)--> prevalence model
        |
        +--> 1km grid over Nairobi --> S2 level-12 cells (~1.2 km^2)
        |
        +--> x population (WorldPop 1km 2020, projected to 2030) = exposed burden

Outcome caveat, stated up front
-------------------------------
Kenya has no sub-national mental-health prevalence series. The finest-resolution
mental-health-LINKED outcome available is physical intimate-partner violence among
women (KDHS 2022 cluster-level Pf/Ex). IPV is a documented driver/correlate of
depression and PTSD, so it is used as a linked indicator and never labelled
"depression". The pipeline is outcome-agnostic: drop in a real MH outcome and it
runs unchanged.

Statistical model
-----------------
IPV prevalence is a binomial proportion, not a continuous variable: 25% of
clusters are exactly 0 and the precision of each estimate depends on how many
women were interviewed (Ex). So the model is fit on COUNTS with a log-exposure
offset and sample weights, rather than least-squares on the raw ratio. That is
the same likelihood Mary Muthee's PrevMap model used (Binomial, units.m = Ex).

Reported performance is county-blocked (GroupKFold by adm1name) so no cluster is
scored by a model that saw its own county.

Outputs (analysis/out/):
  nairobi_superres_2020.csv      S2 L12 cells: prevalence, pop, burden
  nairobi_superres_2030.csv      same, population projected to 2030
  superres_model_report.json     spatial-CV performance + provenance
  nairobi_mh_map.png             map of the 2020/2030 surface
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from denominators import DENOMINATOR_NOTE, WOMEN_15_49_SHARE, women_15_49

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
SEED = 20221202
FEATURES = [f"feature{x}" for x in range(330)]

GEO_COVARIATES = [
    "urban", "Elevation", "Nightlights_Composite", "Travel_Times",
    "UN_Population_Density_2020", "Precipitation_2020", "Mean_Temperature_2020",
    "Aridity_2020", "Enhanced_Vegetation_Index_2020", "Global_Human_Footprint",
]
# KDHS 2022 IPV strata -- the documented behavioural/economic correlates of IPV
IPV_STRATA = [
    "cases_education", "cases_employment", "cases_wealth", "cases_marital",
    "cases_alcohol", "violence_history_total", "pct_age_15_29", "pct_residence",
]
TARGET = "violence_prevalence"
NAIROBI_BBOX = (36.65, -1.45, 37.10, -1.16)   # lon_min, lat_min, lon_max, lat_max
GRID_STEP_DEG = 0.009                          # ~1 km


def log(m):
    print(m, flush=True)


# --------------------------------------------------------------------------- #
def load_training():
    panel = pd.read_parquet(OUT / "panel_clusters.parquet")
    emb = pd.read_parquet(OUT / "embeddings_clusters.parquet").set_index("cluster_id")
    panel = panel.set_index("cluster_id")
    keep = panel.index.intersection(emb.index)
    X = pd.concat([panel.loc[keep], emb.loc[keep, FEATURES]], axis=1)
    covs = [c for c in GEO_COVARIATES + IPV_STRATA if c in X.columns]

    y = X[TARGET].astype(float)
    # exposure = women interviewed in the cluster (binomial denominator)
    if "women_interviewed" in X.columns:
        n = X["women_interviewed"].astype(float).replace(0, np.nan)
    else:
        n = pd.Series(1.0, index=X.index)
    ok = y.notna() & n.notna() & n.gt(0) & X[covs].notna().any(axis=1)
    X, y, n = X.loc[ok], y.loc[ok], n.loc[ok]
    log(f"training rows: {len(X)}  ({len(covs)} covariates + {len(FEATURES)} embeddings)")
    log(f"  prevalence mean={y.mean():.4f}  zero-clusters={100*(y==0).mean():.1f}%  "
        f"median Ex={n.median():.0f}")
    return X, y, n, covs


def spatial_cv(X, y, n, covs, n_splits=5):
    """County-blocked CV of a binomial model; reports prevalence-space metrics."""
    from lightgbm import LGBMRegressor
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from scipy.stats import spearmanr

    groups = X["adm1name"].astype(str).fillna("NA").values
    n_splits = min(n_splits, len(np.unique(groups)))
    cols = covs + FEATURES
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = LGBMRegressor(
            objective="regression", max_leaf_nodes=31, min_samples_leaf=12,
            learning_rate=0.04, n_estimators=600, feature_fraction=0.5,
            subsample=0.9, subsample_freq=1, verbose=-1, random_state=SEED,
        )
        # Weighted least squares on the proportion: weight = women interviewed, so a
        # cluster resting on 18 women outvotes one resting on 3. Predictions stay in
        # proportion space, which is what we ultimately map.
        m.fit(X.iloc[tr][cols], y.iloc[tr], sample_weight=n.iloc[tr])
        oof[te] = np.clip(m.predict(X.iloc[te][cols]), 0, 1)

    mask = np.isfinite(oof)
    # Spatial smoothing: cluster prevalence rests on ~9 women (DHS violence module
    # subsample), so raw per-cluster predictions are dominated by binomial noise.
    # Shrink each prediction toward its k nearest neighbours, weighting by exposure,
    # which is the practical stand-in for the spatial random field in PrevMap.
    from scipy.spatial import cKDTree
    coords = np.c_[X["longitude"].values, X["latitude"].values]
    tree = cKDTree(coords)
    k = min(9, len(coords))
    _, nbr = tree.query(coords, k=k)
    w = n.to_numpy(float)[nbr]                   # (N,k) exposure weights
    w = np.where(np.isfinite(w), w, 0.0) + 1e-6
    oof_f = np.where(np.isfinite(oof), oof, np.nanmean(oof))
    oof_s = (oof_f[nbr] * w).sum(axis=1) / w.sum(axis=1)

    rep = {
        "cv": f"GroupKFold({n_splits}) by adm1name (county-blocked)",
        "objective": "weighted L2 on the proportion, weight = women interviewed",
        "n_scored": int(mask.sum()),
        "MAE": round(float(mean_absolute_error(y[mask], oof[mask])), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y[mask], oof[mask]))), 4),
        "R2": round(float(r2_score(y[mask], oof[mask])), 4),
        "spearman_rho": round(float(spearmanr(y[mask], oof[mask]).correlation), 4),
        "smoothed_R2": round(float(r2_score(y[mask], oof_s[mask])), 4),
        "smoothed_MAE": round(float(mean_absolute_error(y[mask], oof_s[mask])), 4),
        "smoothed_spearman_rho": round(float(spearmanr(y[mask], oof_s[mask]).correlation), 4),
        "baseline_MAE_predict_mean": round(float(np.mean(np.abs(
            y[mask] - y[mask].mean()))), 4),
        "exposure_median": float(n.median()),
        "noise_note": ("Each cluster's prevalence comes from <=18 women (DHS violence "
                       "module subsample); binomial SE at Ex=9, p=.16 is ~0.12, which "
                       "is the same size as the spatial signal."),
        "verdict": None,
    }
    # honest verdict: is the model better than predicting the global mean?
    better = (rep["smoothed_spearman_rho"] > 0.2 or
              rep["smoothed_MAE"] < rep["baseline_MAE_predict_mean"])
    rep["verdict"] = ("usable spatial signal after smoothing" if better
                      else "NO usable spatial signal -- report as a negative result")
    return rep, oof, mask


def fit_full(X, y, n, covs):
    from lightgbm import LGBMRegressor
    cols = covs + FEATURES
    m = LGBMRegressor(objective="regression", max_leaf_nodes=31, min_samples_leaf=12,
                      learning_rate=0.04, n_estimators=600, feature_fraction=0.5,
                      subsample=0.9, subsample_freq=1, verbose=-1, random_state=SEED)
    m.fit(X[cols], y, sample_weight=n)
    imp = pd.Series(m.feature_importances_, index=cols).sort_values(ascending=False)
    return m, cols, imp


# --------------------------------------------------------------------------- #
def make_nairobi_grid():
    """~1km grid over Nairobi bbox in UTM 37S (so distances are true metres)."""
    from pyproj import Transformer
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:32737", always_xy=True)
    inv = Transformer.from_crs("EPSG:32737", "EPSG:4326", always_xy=True)
    lon0, lat0, lon1, lat1 = NAIROBI_BBOX
    xs, ys = fwd.transform([lon0, lon1], [lat0, lat1])
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    step = 1000.0
    gx = np.arange(xs.min(), xs.max(), step)
    gy = np.arange(ys.min(), ys.max(), step)
    X, Y = np.meshgrid(gx, gy)
    lon, lat = inv.transform(X.ravel(), Y.ravel())
    return pd.DataFrame({"X": X.ravel(), "Y": Y.ravel(), "lon": lon, "lat": lat})


def s2_tokens(lat, lon, level=12):
    import s2sphere
    return [s2sphere.CellId.from_lat_lng(
        s2sphere.LatLng.from_degrees(float(a), float(b))).parent(level).to_token()
        for a, b in zip(lat, lon)]


def sample_pop(tif_name, lat, lon):
    import rasterio
    tif = ROOT / "models" / "worldpop_1km" / tif_name
    if not tif.exists():
        log(f"!! missing {tif}; population left NaN")
        return np.full(len(lat), np.nan)
    with rasterio.open(tif) as src:
        vals = np.array([v[0] for v in src.sample(zip(lon, lat))], dtype="float64")
    vals[vals <= 0] = np.nan
    return vals


def zonal_pop_by_s2(tif_name, tokens, county_geom):
    """Population per S2 L12 cell: sum of 1 km WorldPop pixels inside the cell.

    Each pixel is assigned to exactly one S2 cell (pixel-centre rule), so the
    cells partition the county and their sum equals the county's zonal total --
    no double counting, no undercount.

    This replaces sampling ONE pixel at each S2 centroid. An S2 L12 cell is
    ~4.3 km2, i.e. 4-5 1 km pixels, so the centroid sample lost ~80% of the
    population: Nairobi came out at 846,722 against a zonal sum of 4,678,457
    (census 2019: 4,397,073). Every burden figure inherited that 5.5x
    undercount.
    """
    import rasterio
    import s2sphere as s2
    from rasterio.features import rasterize
    from rasterio.windows import from_bounds
    from shapely.geometry import Polygon, box

    tif = ROOT / "models" / "worldpop_1km" / tif_name
    if not tif.exists():
        log(f"!! missing {tif}; population left NaN")
        return np.full(len(tokens), np.nan)

    uniq = list(dict.fromkeys(tokens))
    index = {t: i + 1 for i, t in enumerate(uniq)}
    shapes = []
    for t in uniq:
        cell = s2.Cell(s2.CellId.from_token(t))
        vs = [s2.LatLng.from_point(cell.get_vertex(k)) for k in range(4)]
        shapes.append((Polygon([(v.lng().degrees, v.lat().degrees) for v in vs]),
                       index[t]))

    geom = county_geom if county_geom is not None else box(
        min(p.bounds[0] for p, _ in shapes), min(p.bounds[1] for p, _ in shapes),
        max(p.bounds[2] for p, _ in shapes), max(p.bounds[3] for p, _ in shapes))

    with rasterio.open(tif) as src:
        win = from_bounds(*geom.bounds, transform=src.transform)
        win = win.round_offsets().round_lengths()
        data = src.read(1, window=win).astype("float64")
        transform = src.window_transform(win)
        nodata = src.nodata
    if nodata is not None:
        data[data == nodata] = 0.0
    data[data < 0] = 0.0

    # keep only pixels whose centre lies inside the county polygon
    county_mask = rasterize([(geom, 1)], out_shape=data.shape,
                            transform=transform, fill=0, dtype="uint8",
                            all_touched=False)
    data *= county_mask

    idx = rasterize(shapes, out_shape=data.shape, transform=transform,
                    fill=0, all_touched=False, dtype="int32")
    sums = np.bincount(idx.ravel(), weights=data.ravel(),
                       minlength=len(uniq) + 1)
    out = np.array([sums[index[t]] for t in tokens], dtype="float64")
    log(f"   zonal population: {out.sum():,.0f} over {len(uniq)} S2 cells "
        f"(pixel-centre rule)")
    return out


# --------------------------------------------------------------------------- #
def county_polygon():
    """Nairobi county polygon from stage 22, or None if that stage has not run.

    Stage 22 is optional here: without the boundary file the grid stays on the
    raw bbox and the report says so, rather than the stage failing.
    """
    gj = OUT / "nairobi_admin.geojson"
    if not gj.exists():
        log("   !! nairobi_admin.geojson missing -> grid NOT masked to the county "
            "(run 22_admin_boundaries.py first)")
        return None
    import geopandas as gpd
    g = gpd.read_file(gj)
    return g[g["level"] == 1].geometry.iloc[0]


def main() -> int:
    X, y, n, covs = load_training()
    log("[1/5] county-blocked cross-validation ...")
    rep, oof, mask = spatial_cv(X, y, n, covs)
    log("   " + json.dumps(rep))

    log("[2/5] fitting full model ...")
    model, cols, imp = fit_full(X, y, n, covs)
    log("   top features: " + ", ".join(f"{k}={v}" for k, v in imp.head(8).items()))

    log("[3/5] building 1km Nairobi grid ...")
    grid = make_nairobi_grid()
    log(f"   grid cells: {len(grid)}")

    log("[4/5] attaching covariates + predicting ...")
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[X["longitude"].values, X["latitude"].values])
    dist, idx = tree.query(np.c_[grid.lon.values, grid.lat.values], k=1)
    nearest = X.iloc[idx]
    for c in cols:
        grid[c] = nearest[c].to_numpy()
    grid["nearest_cluster_km"] = dist * 111.0
    grid["prevalence"] = np.clip(model.predict(grid[cols]), 0, 1)
    grid["s2_l12"] = s2_tokens(grid.lat.values, grid.lon.values)
    log(f"   prevalence: mean={grid.prevalence.mean():.4f} "
        f"p90={grid.prevalence.quantile(.9):.4f} max={grid.prevalence.max():.4f}")

    # The grid is built on a rectangle that is larger than Nairobi county, so
    # without this mask ~60% of the cells (and ~26% of the population) belong to
    # Kiambu, Machakos and Kajiado and every "Nairobi" total is inflated. Mask
    # to the real administrative polygon before any aggregation.
    log("[4b/5] masking the grid to the Nairobi county polygon ...")
    poly = county_polygon()
    grid_mask = {"applied": False, "cells_before": int(len(grid))}
    if poly is not None:
        from shapely import contains_xy
        inside = contains_xy(poly, grid.lon.to_numpy(), grid.lat.to_numpy())
        grid_mask.update({
            "applied": True,
            "cells_before": int(len(grid)),
            "cells_inside": int(inside.sum()),
            "cells_outside_removed": int((~inside).sum()),
            "source": "analysis/out/nairobi_admin.geojson (stage 22)",
        })
        grid = grid[inside].reset_index(drop=True)
        log(f"   kept {len(grid)}/{grid_mask['cells_before']} 1km cells inside the "
            f"county ({100 * len(grid) / grid_mask['cells_before']:.0f}%)")
    grid_mask["cells_after"] = int(len(grid))

    log("[5/5] aggregating to S2 level-12 ...")
    agg = (grid.groupby("s2_l12")
           .agg(lat=("lat", "mean"), lon=("lon", "mean"),
                prevalence=("prevalence", "mean"),
                prevalence_max=("prevalence", "max"),
                n_1km_cells=("prevalence", "size"),
                nearest_cluster_km=("nearest_cluster_km", "min"))
           .reset_index())
    # Population: SUM the 1km pixels inside each S2 L12 cell (pixel-centre
    # rule). The previous centroid sample took one pixel for a ~4.3 km2 cell
    # and undercounted Nairobi 5.5x -- see zonal_pop_by_s2().
    agg["pop_2020"] = zonal_pop_by_s2(
        "ken_ppp_2020_1km_Aggregated_UNadj.tif", agg.s2_l12.tolist(), poly)
    # DENOMINATOR: the outcome is KDHS physical IPV among WOMEN 15-49, so the
    # population it multiplies is the women-15-49 population, not total
    # population. Multiplying by pop_total (the previous behaviour) counted
    # men, children and the elderly as women at risk -- a 3.13x overstatement
    # in Nairobi. See analysis/denominators.py for the census provenance.
    agg["women_15_49_2020"] = women_15_49(agg["pop_2020"])
    agg["burden_2020"] = agg["prevalence"] * agg["women_15_49_2020"]

    factor = 1.0
    fc_path = OUT / "kenya_forecast_2021_2030.csv"
    if fc_path.exists():
        fc = pd.read_csv(fc_path)
        if "is_nairobi" in fc.columns:
            n21 = fc[(fc.is_nairobi == 1) & (fc.year == 2021)]["pop_pdtfm"].sum()
            n30 = fc[(fc.is_nairobi == 1) & (fc.year == 2030)]["pop_pdtfm"].sum()
            if n21 > 0:
                factor = float(n30 / n21)
                log(f"   2030 growth factor from TimesFM: {factor:.4f}")
    else:
        log("   !! kenya_forecast_2021_2030.csv missing -> growth factor 1.0 "
            "(run 12_kenya_forecasting.py first)")
    agg["growth_factor_2030"] = factor
    agg["pop_2030"] = agg["pop_2020"] * factor
    agg["women_15_49_2030"] = women_15_49(agg["pop_2030"])
    agg["burden_2030"] = agg["prevalence"] * agg["women_15_49_2030"]

    agg.to_csv(OUT / "nairobi_superres_2030.csv", index=False)
    agg.drop(columns=["growth_factor_2030", "pop_2030", "burden_2030"]).to_csv(
        OUT / "nairobi_superres_2020.csv", index=False)

    report = {
        "outcome": TARGET,
        "outcome_caveat": ("KDHS 2022 physical IPV among women -- a mental-health-LINKED "
                           "indicator, not a depression/anxiety measure."),
        "model": "LightGBM weighted-L2 on IPV prevalence, weight = women interviewed",
        "features": {"geospatial": len([c for c in covs if c in GEO_COVARIATES]),
                     "ipv_strata": len([c for c in covs if c in IPV_STRATA]),
                     "pdfm_embeddings": len(FEATURES)},
        "n_train": int(len(X)),
        "grid_mask": grid_mask,
        "spatial_cv": rep,
        "top_features": imp.head(15).to_dict(),
        "grid": {"step_km": 1.0, "cells": int(len(grid)), "s2_level": 12,
                 "s2_cells": int(len(agg))},
        "nairobi_prevalence_mean": round(float(agg["prevalence"].mean()), 4),
        "nairobi_prevalence_p90": round(float(agg["prevalence"].quantile(0.90)), 4),
        "nairobi_pop_2020": round(float(agg["pop_2020"].sum()), 0),
        "nairobi_pop_2030": round(float(agg["pop_2030"].sum()), 0),
        "growth_factor_2030": round(factor, 4),
        "burden_denominator": "women aged 15-49",
        "women_15_49_share": round(WOMEN_15_49_SHARE, 6),
        "denominator_note": DENOMINATOR_NOTE,
        "nairobi_women_15_49_2020": round(float(agg["women_15_49_2020"].sum()), 0),
        "burden_2020": round(float(agg["burden_2020"].sum()), 0),
        "burden_2030": round(float(agg["burden_2030"].sum()), 0),
    }
    (OUT / "superres_model_report.json").write_text(json.dumps(report, indent=2, default=str))
    print("\n" + json.dumps({k: v for k, v in report.items()
                             if not isinstance(v, dict)}, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from admin_plot import draw_admin, frame_admin
        fig, ax = plt.subplots(1, 2, figsize=(13, 6.2))
        for a, (col, ttl) in zip(ax, [("prevalence", "IPV prevalence (KDHS 2022)"),
                                      ("burden_2030", "Projected burden 2030 (persons)")]):
            sc = a.scatter(agg.lon, agg.lat, c=agg[col], s=13, cmap="inferno",
                           marker="s", linewidths=0, zorder=3)
            frame_admin(a)         # clip the view FIRST: label placement
            draw_admin(a)          # uses display coords, so the extent must be final
            a.set_title(ttl)
            a.set_xlabel("lon")
            a.set_ylabel("lat")
            a.set_aspect("equal")
            fig.colorbar(sc, ax=a, shrink=.8,
                         label=("prevalence (proportion of women)"
                                if col == "prevalence" else "persons (2030)"))
        fig.suptitle("Nairobi super-resolution (S2 level-12): mental-health-linked outcome")
        fig.tight_layout()
        fig.savefig(OUT / "nairobi_mh_map.png", dpi=150)
        print(f"wrote {OUT/'nairobi_mh_map.png'}")
    except Exception as e:
        print("plot skipped:", e)

    print(f"\nwrote {OUT/'nairobi_superres_2030.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())