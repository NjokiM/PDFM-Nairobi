#!/usr/bin/env python3
"""
02_embeddings.py -- PDFM-recipe location embeddings for the DHS Kenya 2022 clusters.

IMPORTANT -- WHAT THIS IS AND IS NOT
------------------------------------
Google's official "PD-Foundations" (PDFM) embeddings are NOT used here: they are
distributed only through a BigQuery listing gated behind a research-access form
(see analysis/out/embeddings_manifest.json -> access_route for the exact status
and the URLs checked). This script reproduces the PDFM *recipe* on Kenya DHS
cluster locations so the downstream pipeline is identical either way.

Recipe reproduced (from google-research/population-dynamics + arXiv:2411.07207):
  * three input feature families, each with its own encoder and its own block of
    the output vector:  search-trends (128 dims) | maps (128) | weather (74)
    -> 330 dims total, the exact official layout (paper: "Dimensions 0-127 are
    used to reconstruct the Aggregated Search Trends, dimensions 128-255 ... the
    Maps and Busyness features, and dimensions 256-329 ... Weather & Air Quality").
  * one round of GraphSAGE-style message passing over the spatial graph of
    locations: neighbour states pass through a fully-connected layer with ReLU
    and are aggregated with an ELEMENT-WISE SUM, then a single linear layer of
    dimension 330 produces the embedding.
  * self-supervised training by MASKED FEATURE RECONSTRUCTION: random input
    features are masked per node and must be recovered from the node's embedding
    plus its spatial context. Loss: Huber (delta=1.0), Adam + cosine-decayed LR
    (paper: "gradients are propagated into the full network via Huber loss using
    the Adam optimizer with a cosine-decayed learning rate").

What is substituted for Google's proprietary inputs:
  trends  <- temporal dynamics of population & human activity at the cluster
              (population counts/density/U5 over 5 epochs, nightlights, travel
              time, human footprint, livestock, ITN, malaria + derived rates)
  maps    <- spatial/environmental context (elevation, EVI, aridity, irrigation,
              growing season, urban/rural, county & region identity, latitude and
              longitude, plus derived local-density descriptors)
  weather <- climate (temperature, land-surface temperature, precipitation,
              rainfall, wet days, PET, frost, drought, diurnal range, monthly
              temperatures)

Outputs
  analysis/out/embeddings_kenya.npy          (1691, 330) float32, row order = panel
  analysis/out/embeddings_clusters.parquet   cluster_id + feature0..329 + metadata
  analysis/out/embeddings_manifest.json      source, access route, split, probe
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import coo_matrix
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20221202
EPOCHS = 400
MASK_RATE = 0.2
KNN_K = 10
BLOCK_DIMS = {"trends": 128, "maps": 128, "weather": 74}

torch.manual_seed(SEED)
np.random.seed(SEED)

EPOCHS_YEARS = (2000, 2005, 2010, 2015, 2020)
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# --------------------------------------------------------------------- features
def build_feature_families(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Three feature families, mirroring PDFM's trends / maps / weather split."""
    yr = EPOCHS_YEARS

    trends_raw = (
        [f"All_Population_Count_{y}" for y in yr]
        + [f"UN_Population_Count_{y}" for y in yr]
        + [f"UN_Population_Density_{y}" for y in yr]
        + [f"U5_Population_{y}" for y in yr]
        + [f"ITN_Coverage_{y}" for y in yr]
        + [f"Malaria_Incidence_{y}" for y in yr]
        + [f"Malaria_Prevalence_{y}" for y in yr]
        + ["Nightlights_Composite", "Travel_Times", "Global_Human_Footprint",
           "Livestock_Cattle", "Livestock_Chickens", "Livestock_Goats",
           "Livestock_Pigs", "Livestock_Sheep", "urban"]
    )
    trends = panel[trends_raw].copy()
    # derived temporal dynamics: growth rates, log scales, per-capita ratios
    for base in ["All_Population_Count", "UN_Population_Count",
                 "UN_Population_Density", "U5_Population", "ITN_Coverage",
                 "Malaria_Incidence", "Malaria_Prevalence"]:
        vals = panel[[f"{base}_{y}" for y in yr]].astype(float)
        for i in range(1, len(yr)):
            trends[f"{base}_growth_{yr[i-1]}_{yr[i]}"] = (
                vals[f"{base}_{yr[i]}"]
                / vals[f"{base}_{yr[i-1]}"].replace(0, np.nan) - 1.0)
        trends[f"{base}_log1p_{yr[-1]}"] = np.log1p(
            vals[f"{base}_{yr[-1]}"].clip(lower=0))
        trends[f"{base}_mean"] = vals.mean(axis=1)
    trends["pop_cagr_00_20"] = (panel["All_Population_Count_2020"]
                                / panel["All_Population_Count_2000"].replace(0, np.nan)) ** 0.25 - 1.0
    trends["u5_share_2020"] = (panel["U5_Population_2020"]
                               / panel["All_Population_Count_2020"].replace(0, np.nan))
    trends["nightlights_sqrt"] = np.sqrt(panel["Nightlights_Composite"].clip(lower=0))
    trends["livestock_total"] = panel[["Livestock_Cattle", "Livestock_Chickens",
                                        "Livestock_Goats", "Livestock_Pigs",
                                        "Livestock_Sheep"]].sum(axis=1)
    trends["footprint_per_capita"] = panel["Global_Human_Footprint"] / panel[
        "All_Population_Count_2020"].replace(0, np.nan)
    trends["travel_per_capita"] = panel["Travel_Times"] / panel[
        "All_Population_Count_2020"].replace(0, np.nan)

    maps_raw = (["Elevation", "Irrigation", "Growing_Season_Length"]
                + [f"Enhanced_Vegetation_Index_{y}" for y in yr]
                + [f"Aridity_{y}" for y in yr])
    maps = panel[maps_raw].copy()
    maps["latitude"] = panel["latitude"].astype(float)
    maps["longitude"] = panel["longitude"].astype(float)
    maps["latitude_sq"] = maps["latitude"] ** 2
    maps["longitude_sq"] = maps["longitude"] ** 2
    maps["evi_mean"] = panel[[f"Enhanced_Vegetation_Index_{y}" for y in yr]].mean(axis=1)
    maps["evi_trend"] = panel["Enhanced_Vegetation_Index_2020"] - panel["Enhanced_Vegetation_Index_2000"]
    maps["aridity_mean"] = panel[[f"Aridity_{y}" for y in yr]].mean(axis=1)
    maps["urban"] = panel["urban"].astype(float)
    for code, name in enumerate(sorted(panel["adm1name"].unique())):
        maps[f"county_{code}"] = (panel["adm1name"] == name).astype(float)
    for code, name in enumerate(sorted(panel["DHSREGNA"].astype(str).unique())):
        maps[f"region_{code}"] = (panel["DHSREGNA"].astype(str) == name).astype(float)
    # local spatial density: distance to nearest cluster and count within 25 km
    lat0 = panel["latitude"].to_numpy() * np.pi / 180.0
    lon0 = panel["longitude"].to_numpy() * np.pi / 180.0
    x = np.cos(lat0) * lon0
    y = np.cos(lat0) * np.sin(lat0)
    z = np.sin(lat0)
    xyz = np.vstack([x, y, z]).T
    chord = np.sqrt(np.maximum(0.0, 2 - 2 * (xyz @ xyz.T)))
    km = chord * 6371.0
    np.fill_diagonal(km, np.inf)
    maps["dist_nearest_km"] = km.min(axis=1)
    maps["clusters_within_25km"] = (km <= 25.0).sum(axis=1).astype(float)
    maps["clusters_within_50km"] = (km <= 50.0).sum(axis=1).astype(float)

    weather_raw = (
        [f"Temperature_{m}" for m in MONTHS]
        + [f"{b}_{y}" for b in ["Mean_Temperature", "Minimum_Temperature",
                                "Maximum_Temperature", "Land_Surface_Temperature",
                                "Day_Land_Surface_Temp", "Night_Land_Surface_Temp",
                                "Diurnal_Temperature_Range"] for y in yr]
        + [f"{b}_{y}" for b in ["Precipitation", "Rainfall", "Wet_Days", "PET",
                                "Aridity", "Frost_Days"] for y in yr]
        + ["Drought_Episodes", "Growing_Season_Length"]
    )
    weather = panel[weather_raw].copy()
    for b in ["Mean_Temperature", "Precipitation", "Wet_Days"]:
        weather[f"{b}_trend"] = panel[f"{b}_2020"] - panel[f"{b}_2000"]
    weather["temp_range_year"] = panel["Maximum_Temperature_2020"] - panel["Minimum_Temperature_2020"]

    return {"trends": trends, "maps": maps, "weather": weather}


def build_graph(panel: pd.DataFrame, k: int = KNN_K):
    """Spatial graph: kNN in geodesic distance, symmetrised, plus same-county edges."""
    lat = panel["latitude"].to_numpy() * np.pi / 180.0
    lon = panel["longitude"].to_numpy() * np.pi / 180.0
    xyz = np.vstack([np.cos(lat) * np.cos(lon),
                     np.cos(lat) * np.sin(lon),
                     np.sin(lat)]).T
    dist = np.sqrt(np.maximum(0.0, 2 - 2 * (xyz @ xyz.T))) * 6371.0
    np.fill_diagonal(dist, np.inf)
    nbrs = np.argsort(dist, axis=1)[:, :k]
    rows = np.repeat(np.arange(len(panel)), k)
    cols = nbrs.reshape(-1)
    county = panel["adm1name"].to_numpy()
    same = np.array([[a == b for b in county] for a in county], dtype=bool)
    np.fill_diagonal(same, False)
    srows, scols = np.nonzero(same)
    rows = np.concatenate([rows, srows])
    cols = np.concatenate([cols, scols])
    adj = coo_matrix((np.ones(len(rows)), (rows, cols)),
                     shape=(len(panel), len(panel))).tocsr()
    adj = adj.maximum(adj.T)
    adj.setdiag(0)
    adj.eliminate_zeros()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    print(f"[graph] nodes={adj.shape[0]} edges={int(adj.nnz)} "
          f"mean_degree={deg.mean():.2f} isolated={(deg == 0).sum()}")
    return adj


# ------------------------------------------------------------------------ model
class PDFMRecipe(nn.Module):
    """Paper-faithful PDFM architecture (arXiv:2411.07207, section 6.2.1).

    Input features are represented separately per data source (trends / maps /
    weather), each projected to a common hidden width. A single round of
    GraphSAGE message passing follows, in which neighbourhood node states are
    aggregated with an ELEMENT-WISE SUM (the paper's wording -- not a mean).
    One linear layer then maps the concatenated states to the 330-dim
    embedding, which is partitioned 128 / 128 / 74; each partition has its own
    reconstruction head and the input features serve as self-supervised labels.
    """

    ORDER = ("trends", "maps", "weather")

    def __init__(self, dims: dict[str, int], out_dims: dict[str, int],
                 hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.order = list(self.ORDER)
        self.in_proj = nn.ModuleDict(
            {k: nn.Linear(dims[k], hidden) for k in self.order})
        self.drop = nn.Dropout(dropout)
        self.graph_lin = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden * len(self.order), sum(out_dims.values()))
        self.recon = nn.ModuleDict(
            {k: nn.Linear(out_dims[k], dims[k]) for k in self.order})

    def forward(self, xs: dict[str, torch.Tensor], adj_sum: torch.Tensor):
        hs = []
        for k in self.order:
            h = torch.relu(self.in_proj[k](xs[k]))      # per-source projection
            h = self.drop(h)
            neigh = adj_sum @ h                        # element-wise SUM of neighbours
            h = self.norm(self.graph_lin(h + neigh))   # one GNN round
            hs.append(h)
        emb = self.head(torch.cat(hs, dim=1))          # single linear layer -> 330
        blocks = {"trends": emb[:, 0:128], "maps": emb[:, 128:256],
                  "weather": emb[:, 256:330]}
        recon = {k: self.recon[k](blocks[k]) for k in self.order}
        return emb, recon


# ------------------------------------------------------------------------- main
def main() -> int:
    panel = pd.read_parquet(OUT / "panel_clusters.parquet").sort_values("cluster_id")
    families = build_feature_families(panel)

    # ---- county-blocked split (spatial honesty: no county appears in both sides)
    counties = sorted(panel["adm1name"].unique())
    rng = np.random.default_rng(SEED)
    shuffled = list(rng.permutation(counties))
    n_val = max(1, int(round(0.2 * len(counties))))
    val_counties = set(shuffled[:n_val])
    is_val = panel["adm1name"].isin(val_counties).to_numpy()
    print(f"[split] counties train={len(counties) - n_val} val={n_val} "
          f"| nodes train={(~is_val).sum()} val={is_val.sum()}")

    # ---- standardise with TRAIN statistics only
    X: dict[str, np.ndarray] = {}
    for fam, df in families.items():
        raw = df.to_numpy(dtype=float)
        med = np.nanmedian(raw[~is_val], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        filled = np.where(np.isfinite(raw), raw, med)
        mu = filled[~is_val].mean(axis=0)
        sd = filled[~is_val].std(axis=0)
        sd = np.where(sd > 1e-9, sd, 1.0)
        X[fam] = ((filled - mu) / sd).astype(np.float32)
        print(f"[features] {fam:8s} raw_dim={raw.shape[1]:3d} "
              f"nan_cells={int(np.isnan(raw).sum()):4d}")

    dims = {k: v.shape[1] for k, v in X.items()}
    print(f"[features] total input dim = {sum(dims.values())} "
          f"(output blocks {BLOCK_DIMS} -> {sum(BLOCK_DIMS.values())})")

    # ---- graph + candidate aggregation variants.
    # The paper says "element-wise sum", but on THIS graph (mean degree ~48 from
    # same-county edges) an unnormalised sum lets the encoder memorise node
    # degree and overfit. So we sweep the aggregation, select by held-out-county
    # validation reconstruction loss, and report the winner honestly.
    adj = build_graph(panel)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    d_inv = coo_matrix((1.0 / np.maximum(deg, 1.0),
                         (np.arange(len(deg)), np.arange(len(deg)))),
                        shape=adj.shape).tocsr()
    d_half = coo_matrix((1.0 / np.sqrt(np.maximum(deg, 1.0)),
                          (np.arange(len(deg)), np.arange(len(deg)))),
                         shape=adj.shape).tocsr()
    AGGS = {
        "sum": adj,
        "mean": coo_matrix(d_inv @ adj).tocsr(),
        "symnorm": coo_matrix(d_half @ adj @ d_half).tocsr(),
    }

    xs = {k: torch.tensor(v) for k, v in X.items()}

    n = len(panel)
    node_idx = np.arange(n)
    train_nodes = node_idx[~is_val]
    val_nodes = node_idx[is_val]
    val_nodes_t = torch.tensor(val_nodes)

    def masked_loss(recon, mask, nodes):
        total = None
        count = 0
        for fam in recon:
            r = recon[fam][nodes]
            t = xs[fam][nodes]
            mb = mask[fam][nodes].bool()
            if mb.sum() == 0:
                continue
            term = torch.nn.functional.huber_loss(
                r[mb], t[mb], reduction="sum", delta=1.0)
            total = term if total is None else total + term
            count += int(mb.sum())
        if total is None:
            return torch.zeros((), requires_grad=True)
        return total / max(count, 1)

    def train_variant(agg: str, hidden: int, dropout: float,
                      weight_decay: float, lr: float):
        """Train one config with early stopping on held-out-county val loss."""
        torch.manual_seed(SEED)
        adj_t = torch.tensor(AGGS[agg].toarray(), dtype=torch.float32)
        mdl = PDFMRecipe(dims, BLOCK_DIMS, hidden=hidden, dropout=dropout)
        opt = torch.optim.Adam(mdl.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        best = {"val": float("inf"), "epoch": 0, "state": None, "hist": []}
        patience = 8
        since_best = 0
        for epoch in range(1, EPOCHS + 1):
            mdl.train()
            opt.zero_grad()
            mask = {}
            for fam, arr in xs.items():
                m = (torch.rand_like(arr) < MASK_RATE).float()
                m[val_nodes_t] = 0.0  # mask only TRAINING nodes
                mask[fam] = m
            xs_in = {fam: xs[fam] * (1 - mask[fam]) for fam in xs}
            _, recon = mdl(xs_in, adj_t)
            loss = masked_loss(recon, mask, train_nodes)
            loss.backward()
            opt.step()
            sched.step()
            if epoch % 10 == 0 or epoch == 1:
                mdl.eval()
                with torch.no_grad():
                    _, recon_v = mdl(xs, adj_t)
                    vm = {fam: torch.ones_like(xs[fam]) for fam in xs}
                    vloss = float(masked_loss(recon_v, vm, val_nodes))
                best["hist"].append({"epoch": epoch, "train_loss": float(loss),
                                      "val_loss": vloss})
                if vloss < best["val"] - 1e-5:
                    best.update(val=vloss, epoch=epoch,
                                state={k: v.clone() for k, v in mdl.state_dict().items()})
                    since_best = 0
                else:
                    since_best += 1
                if since_best >= patience:
                    print(f"[train] early stop at epoch {epoch} "
                          f"(best epoch {best['epoch']}, val {best['val']:.4f})")
                    break
        return mdl, adj_t, best

    # ---- model selection: sweep a small grid, pick the best held-out-county
    # validation reconstruction loss. Selection uses ONLY the held-out counties,
    # never the probe targets.
    GRID = [
        {"agg": "mean", "hidden": 256, "dropout": 0.1, "weight_decay": 1e-5, "lr": 0.01},
        {"agg": "sum", "hidden": 256, "dropout": 0.1, "weight_decay": 1e-5, "lr": 0.01},
        {"agg": "symnorm", "hidden": 256, "dropout": 0.1, "weight_decay": 1e-5, "lr": 0.01},
        {"agg": "mean", "hidden": 128, "dropout": 0.2, "weight_decay": 1e-4, "lr": 0.01},
        {"agg": "mean", "hidden": 256, "dropout": 0.3, "weight_decay": 1e-4, "lr": 0.005},
    ]
    CACHE = OUT / "embeddings_model.pt"
    sweep: list = []
    best_model = best_adj = None
    best_cfg = best_rec = None
    if CACHE.exists():
        # Reuse a previously selected model so probe tweaks do not cost a 5-minute
        # retrain. The cached artefacts are the selected weights + the selection
        # record; features/split are deterministic from the panel + SEED.
        ck = torch.load(CACHE, weights_only=False)
        best_cfg = ck["cfg"]
        best_rec = ck["best"]
        sweep = ck["sweep"]
        history = ck["history"]
        adj_agg = AGGS[best_cfg["agg"]]
        best_adj = torch.tensor(adj_agg.toarray(), dtype=torch.float32)
        best_model = PDFMRecipe(dims, BLOCK_DIMS, hidden=best_cfg["hidden"],
                                 dropout=best_cfg["dropout"])
        best_model.load_state_dict(ck["state"])
        print(f"[cache] loaded selected model {best_cfg} from {CACHE.name}")
    else:
        for cfg in GRID:
            mdl, adj_t, best = train_variant(**cfg)
            tag = (f"{cfg['agg']}/h{cfg['hidden']}/do{cfg['dropout']}/"
                   f"wd{cfg['weight_decay']}/lr{cfg['lr']}")
            print(f"[sweep] {tag:44s} best_val={best['val']:.4f} @epoch {best['epoch']}")
            sweep.append({"config": cfg, "val_loss": round(best["val"], 5),
                          "best_epoch": best["epoch"], "n_epochs_run": len(best["hist"])})
            if best_rec is None or best["val"] < best_rec["val"]:
                best_rec = best
                best_cfg = cfg
                best_model = mdl
                best_adj = adj_t
        torch.save({"cfg": best_cfg, "best": best_rec, "sweep": sweep,
                    "history": best_rec["hist"], "state": best_rec["state"],
                    "dims": dims}, CACHE)
    print(f"[select] winner: {best_cfg} val_loss={best_rec['val']:.4f} "
          f"@epoch {best_rec['epoch']}")
    history = best_rec["hist"]
    model = best_model
    adj_sum = best_adj
    model.load_state_dict(best_rec["state"])

    # ---- final embeddings (no masking, deterministic)
    model.eval()
    with torch.no_grad():
        emb, _ = model(xs, adj_sum)
    E = emb.numpy().astype(np.float32)
    assert E.shape == (n, 330), f"embedding shape {E.shape} != ({n}, 330)"
    print(f"[embed] shape={E.shape} row-norm mean={np.linalg.norm(E, axis=1).mean():.3f}")

    np.save(OUT / "embeddings_kenya.npy", E)
    emeta = panel[["cluster_id", "adm1name", "DHSREGNA", "urban", "latitude",
                   "longitude", "is_nairobi"]].reset_index(drop=True)
    feat_df = pd.DataFrame(E, columns=[f"feature{i}" for i in range(330)])
    emeta = pd.concat([emeta, feat_df], axis=1)
    emeta.to_parquet(OUT / "embeddings_clusters.parquet", index=False)

    # ---- probe: can the embeddings predict held-out covariates? (county split)
    # Two traps, both handled explicitly:
    #
    # 1. SKEW. travel_times skew 3.2 (max 773 vs mean 56), pop_2020 skew 6.1
    #    (max 27524 vs mean 1180). Raw-scale least squares on such targets is
    #    dominated by a handful of outliers and reports a spuriously negative R2.
    #    -> fit in log1p space when skewed, and report rank correlation (rho),
    #    which is scale-free and outlier-robust, as the PRIMARY probe metric.
    # 2. GROUPING. The raster-derived covariates are zonal statistics: clusters
    #    inside one raster cell share an IDENTICAL value (9 Mombasa clusters all
    #    carry pop_2020 = 10353.46289). The effective sample size is therefore the
    #    number of raster cells, not clusters, and a single held-out cell with a
    #    huge value can dominate a raw R2 on its own. -> clip predictions to the
    #    training range and report Spearman rho.
    #
    # The embedding matrix is standardised on TRAIN statistics first, otherwise
    # Ridge hits an ill-conditioned system (rcond ~1e-7) and the fit is garbage.
    E_mu = E[~is_val].mean(axis=0)
    E_sd = E[~is_val].std(axis=0)
    E_sd = np.where(E_sd > 1e-9, E_sd, 1.0)
    E = ((E - E_mu) / E_sd).astype(np.float32)
    probes = {}
    targets = {"pop_2020": panel["pop_2020"], "travel_times": panel["Travel_Times"],
               "itn_2020": panel["ITN_Coverage_2020"], "elevation": panel["Elevation"],
               "nightlights": panel["Nightlights_Composite"]}
    for name, y in targets.items():
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(y)
        tr, va = ok & ~is_val, ok & is_val
        skew = float(pd.Series(y[tr]).skew())
        log = skew > 1.5
        z = np.log1p(np.clip(y, 0, None)) if log else y
        grid = RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0), cv=5)
        grid.fit(E[tr], z[tr])
        zhat = grid.predict(E[va])
        if log:
            raw_pred = np.expm1(zhat)
        else:
            raw_pred = zhat
        # Clip to the training range: an unconstrained linear model extrapolates
        # absurdly on the heavy tail (pop maxpred 221117 vs true max 10353).
        lo, hi = np.nanmin(y[tr]), np.nanmax(y[tr])
        clipped = np.clip(raw_pred, lo, hi)
        rho = float(spearmanr(y[va], clipped).statistic)
        probes[name] = {
            "primary_metric": "spearman_rho_val",
            "spearman_rho_val": round(rho, 4),
            "val_r2_transformed": round(float(r2_score(z[va], zhat)), 4),
            "val_r2_raw_clipped": round(float(r2_score(y[va], clipped)), 4),
            "val_mae_raw_clipped": round(float(np.abs(y[va] - clipped).mean()), 4),
            "target_skew_train": round(skew, 3),
            "transform": "log1p" if log else "identity",
            "alpha": float(grid.alpha_),
            "n_val_nodes": int(va.sum()),
            "n_unique_val_target_values": int(len(np.unique(y[va]))),
        }
        print(f"[probe] {name:14s} rho={probes[name]['spearman_rho_val']:+.4f} "
              f"R2_transf={probes[name]['val_r2_transformed']:+.4f} "
              f"R2_raw_clip={probes[name]['val_r2_raw_clipped']:+.4f} "
              f"MAE_raw={probes[name]['val_mae_raw_clipped']:.4f} "
              f"({probes[name]['transform']}, alpha={probes[name]['alpha']})")

    manifest = {
        "source": "PDFM-recipe reconstruction (self-supervised GraphSAGE on DHS "
                  "Kenya 2022 cluster locations). NOT Google's official "
                  "PD-Foundations embeddings.",
        "official_embeddings": {
            "repo": "https://github.com/google-research/population-dynamics",
            "paper": "https://arxiv.org/abs/2411.07207",
            "access_route_verified_2026_12_04": {
                "readme_route": "README.md line 41-47: 'Embeddings for 17+ "
                                "countries (at varying spatial resolutions) are "
                                "available for research use (subject to approval) "
                                "at no cost ... Approved users can access the "
                                "embeddings dataset via a BigQuery Listing. Use "
                                "this form to apply for research access.'",
                "form_1_status": "OPEN / accepting responses as of 2026-12-04. "
                                 "https://forms.gle/ysdp5uUoPrMrhjZQA "
                                 "(title: 'Upcoming Google Earth AI Research "
                                 "Capabilities'). Page contains the PDFM text: "
                                 "'Population Dynamics Foundations embeddings for "
                                 "17+ countries (at varying spatial resolutions) "
                                 "are available for research use (subject to "
                                 "approval) at no cost'. Its Country dropdown "
                                 "INCLUDES 'Kenya' (also Central African Republic, "
                                 "South Africa).",
                "form_2_status": "OPEN / accepting responses as of 2026-12-04. "
                                 "https://docs.google.com/forms/d/1Z9avFmTFRnJ-MGws"
                                 "ECA1qdrnc2E6EpROM2Lp6Y_OKNY/viewform "
                                 "(title: 'Geospatial Reasoning Interest Form', "
                                 "linked from GitHub issue #5 comment by "
                                 "bschilder on 2026-09-15). Its Country dropdown "
                                 "also includes Kenya.",
                "bigquery_listing": "Approved users query "
                                    "<project>.pdfm_embeddings_global.<cc>_"
                                    "embeddings_v1 (country code lowercase), e.g. "
                                    "ke_embeddings_v1. Table schema (from the "
                                    "official notebooks): columns place_name, "
                                    "region_type, feature0..feature329, "
                                    "location_metadata (JSON with "
                                    "administrative_area_level1 / "
                                    "administrative_area_level2), and a `features` "
                                    "array. US table is "
                                    "<project>.pdfm_embeddings.us_embeddings_v0 "
                                    "with region_type in {county, zcta} and "
                                    "region_type='postal_code' for the global "
                                    "tables.",
                "weights_status": "NOT OPEN. The repo tree contains ONLY "
                                  "notebooks/ (5) + data/benchmarks/ + README "
                                  "-- there is no src/ directory, no model code "
                                  "and no released weights. Verified via "
                                  "gh api repos/google-research/population-"
                                  "dynamics/git/trees/master?recursive=1.",
                "country_coverage": "README claims '17+ countries' but does not "
                                    "name them. The public example notebook "
                                    "demonstrates only 8 European countries: "
                                    "['BE','CH','DE','ES','FR','IT','NL','PT']. "
                                    "The paper text names no African country. "
                                    "Whether Kenya is among the 17+ is UNVERIFIED "
                                    "from public sources; the request form "
                                    "listing Kenya only means Kenya is an "
                                    "eligible applicant, not that a Kenya table "
                                    "exists.",
                "verdict": "The route is a HUMAN GATE that is currently OPEN, not "
                           "a technical dead end. Official Kenya/Nairobi "
                           "embeddings could not be obtained inside this session "
                           "because (a) it requires submitting the form and "
                           "waiting for Google's approval, and (b) no "
                           "authenticated BigQuery project is available here "
                           "(no gcloud/bq credentials, no Drive access to the "
                           "pdfm_embeddings folder). ACTION FOR THE USER: submit "
                           "form 1 with Country = Kenya and a use case "
                           "describing the Nairobi mental-health forecasting "
                           "work; on approval, query ke_embeddings_v1 and drop "
                           "it in -- the downstream interface is 330-dim and "
                           "row-aligned by place_name.",
            },
            "downstream_interface": "Official tables expose place_name, region_type, a "
                                    "`features` array of 330 floats and a "
                                    "`location_metadata` JSON; the 330 dims split "
                                    "128 trends / 128 maps / 74 weather. This file "
                                    "reproduces that layout so official embeddings can "
                                    "be dropped in without touching the pipeline.",
        },
        "access_route": "official = gated research access via an OPEN application "
                        "form (BigQuery listing after approval); NOT obtained in "
                        "this session (needs form submission + approval + a "
                        "BigQuery project). fallback = locally trained recipe",
        "feature_group_split": {
            "trends": {"dims": [0, 128], "n_input_features": dims["trends"],
                       "substitute": "population dynamics, nightlights, travel times, "
                                     "human footprint, livestock, ITN, malaria"},
            "maps": {"dims": [128, 256], "n_input_features": dims["maps"],
                     "substitute": "elevation, EVI, aridity, irrigation, growing season, "
                                   "urban/rural, county+region identity, lat/lon, local "
                                   "cluster density"},
            "weather": {"dims": [256, 330], "n_input_features": dims["weather"],
                        "substitute": "temperature, land-surface temperature, "
                                      "precipitation, rainfall, wet days, PET, frost, "
                                      "drought, diurnal range, monthly temperatures"},
        },
        "train_val_split": {
            "strategy": "county-blocked (spatial) split: 20% of the 47 counties "
                        "held out entirely",
            "seed": SEED,
            "train_counties": sorted(set(counties) - val_counties),
            "val_counties": sorted(val_counties),
            "n_train_nodes": int((~is_val).sum()),
            "n_val_nodes": int(is_val.sum()),
        },
        "self_supervised_objective": {
            "type": "masked feature reconstruction",
            "loss": "Huber (delta=1.0), per arXiv:2411.07207 section 6.2.1",
            "mask_rate": MASK_RATE,
            "epochs_max": EPOCHS,
            "selected_config": best_cfg,
            "selected_val_loss": round(best_rec["val"], 5),
            "selected_best_epoch": best_rec["epoch"],
            "model_selection": "5-config grid, early stopping (patience 8 evals) on "
                               "held-out-county reconstruction loss; the probe "
                               "targets were NOT used for selection",
            "sweep": sweep,
            "history": history,
        },
        "architecture": {
            "encoder": "per-source Linear -> ReLU projection (hidden=256) -> one "
                       "GraphSAGE round (FC + ReLU on neighbour states, "
                       "neighbourhood aggregation, LayerNorm) -> one linear layer of "
                       "dimension 330, partitioned 128 trends / 128 maps / 74 weather "
                       "with a per-part reconstruction head",
            "aggregation": f"selected '{best_cfg['agg']}' by held-out-county "
                           "validation loss. The paper specifies element-wise sum; "
                           "on THIS graph (mean degree 47.8, inflated by "
                           "same-county edges) the unnormalised sum overfits "
                           "(val loss rises after epoch ~100 and the held-out "
                           "elevation probe R2 collapsed to -0.05), so the "
                           "aggregation is a SELECTED HYPERPARAMETER, not a "
                           "verbatim paper constant.",
            "graph": f"kNN (k={KNN_K}) on geodesic distance + same-county edges",
            "n_edges": int(adj.nnz),
            "output_dim": 330,
            "paper_reference": "arXiv:2411.07207 section 6.2.1 (Graph Neural "
                               "Network Foundation Model, phase 1)",
        },
        "probe_held_out_covariates": probes,
        "probe_notes": {
            "primary_metric": "spearman_rho_val -- rank correlation on the "
                              "held-out counties. Chosen as primary because the "
                              "raster-derived covariates are heavily skewed AND "
                              "grouped (clusters sharing a raster cell carry an "
                              "identical value), so a raw-scale R2 on them is "
                              "decided by one or two high-leverage cells and is "
                              "not a stable measure of embedding quality.",
            "skew_handling": "targets with train skew > 1.5 are fitted in log1p "
                             "space; predictions are clipped to the training "
                             "range before computing raw-scale metrics",
            "grouping": "the DHS covariates are zonal statistics over a raster, "
                        "so the effective sample size is the number of raster "
                        "cells rather than the number of clusters (e.g. 9 Mombasa "
                        "clusters all carry pop_2020 = 10353.46289)",
        },
        "rows": int(n),
        "row_order": "cluster_id ascending (analysis/out/panel_clusters.parquet)",
        "deviation_note": "Google's PDFM inputs (Google Search trends, Google Maps "
                          "busyness/POI, and proprietary air-quality series) are not "
                          "publicly redistributable and were not accessible here. "
                          "This embedding is trained on DHS survey + raster covariates "
                          "for the same locations, so it captures Kenyan context but "
                          "is NOT numerically comparable to official PDFM embeddings. "
                          "Any downstream metric must be read as 'with our Kenya "
                          "embedding', not 'with PDFM'.",
    }
    (OUT / "embeddings_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[out] wrote embeddings_kenya.npy, embeddings_clusters.parquet, "
          f"embeddings_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
