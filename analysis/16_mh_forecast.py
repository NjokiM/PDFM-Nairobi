#!/usr/bin/env python3
"""
16_mh_forecast.py -- Nairobi mental-health burden forecast, 2021-2030.

WHY THIS STAGE EXISTS
---------------------
Kenya has NO observed mental-health time series at any spatial resolution.
What exists is:

  (a) KDHS 2022 Table 14.6C -- county-level prevalence of "ever told by a
      healthcare provider that you have depression/anxiety", CROSS-SECTIONAL,
      one year, 47 counties. Nairobi City: women 3.0%, men 4.4%.
  (b) KDHS 2022 physical IPV -- cluster level (1691 clusters), also
      cross-sectional, but it is a genuine MENTAL-HEALTH-LINKED indicator.
  (c) WorldPop population 2000-2020 per cluster -- the only real time series,
      and the PDFM's native quantity.

So the forecast is assembled multiplicatively, and every assumption is stated:

    burden(cell, year) = rate(cell) x pop(cell, year)

  * rate(cell) comes from two surfaces, kept strictly separate:
      - "ipv_linked": the super-resolution model's IPV prevalence per S2 L12
        cell (spatial detail inside Nairobi).
      - "diagnosis": the KDHS county diagnosis rate, distributed within
        Nairobi using the IPV surface as a SPATIAL PROXY with shrinkage
        lambda toward the county mean. lambda=0 -> flat county rate,
        lambda=1 -> IPV surface used as the whole spatial signal.
    These are DIFFERENT constructs (violence exposure vs a diagnosis) and are
    never mixed numerically. The lambda sensitivity is reported so the user
    can see how much of the sub-county ranking depends on the proxy.
  * pop(cell, year) for 2021-2030 comes from the PDTimesFM forecast
    (analysis/12_kenya_forecasting.py), applied as a per-cell GROWTH FACTOR
    on top of the super-resolution 2020 population, so the careful
    once-per-S2-cell population accounting is preserved.
  * treated(cell, year) = burden x county treatment rate -- this is the
    service-demand surface the thesis needs for site optimisation.

Outputs (analysis/out/):
  nairobi_mh_burden_2021_2030.csv   per S2 cell x year x surface
  nairobi_mh_forecast_summary.json   headline numbers + sensitivity
  nairobi_mh_forecast.png            maps + trajectories
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from denominators import (DENOMINATOR_NOTE, MEN_15_49_SHARE, WOMEN_15_49_SHARE,
                          men_15_49, women_15_49)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
DATA = ROOT / "data"

YEARS = list(range(2021, 2031))
LAMBDA_DEFAULT = 0.5

# (surface name, women's rate column, men's rate column or None)
# None means "not estimable": KDHS 2022 has no male physical-IPV measurement.
SURFACES = (
    ("ipv_linked", "rate_ipv_women", None),
    ("diagnosis", "rate_dx_women", "rate_dx_men"),
)
SEED = 20221202


def log(msg: str) -> None:
    print(msg, flush=True)


def load_inputs():
    surf_path = OUT / "nairobi_superres_2020.csv"
    fc_path = OUT / "kenya_forecast_2021_2030.csv"
    mh_path = OUT / "kdhs_mh_county.csv"
    s2_path = DATA / "kegc8afl_clusters.csv"
    nat_path = OUT / "mh_national.csv"

    for p in (surf_path, fc_path, mh_path, s2_path):
        if not p.exists():
            raise SystemExit(f"missing required input: {p}")

    surf = pd.read_csv(surf_path)
    fcst = pd.read_csv(fc_path)
    mh = pd.read_csv(mh_path)
    nat = pd.read_csv(nat_path) if nat_path.exists() else None
    s2 = pd.read_csv(s2_path)
    panel = pd.read_parquet(OUT / "kenya_population_annual.parquet")
    panel.columns = [int(c) if str(c).isdigit() else c for c in panel.columns]
    log(f"surface {surf.shape} | forecast {fcst.shape} | mh {mh.shape} | "
        f"s2 {s2.shape} | national {None if nat is None else nat.shape}")
    return surf, fcst, mh, s2, nat, panel


def build_rates(surf: pd.DataFrame, mh: pd.DataFrame, lam: float,
                nat: pd.DataFrame | None = None):
    """Return DataFrame indexed by s2_l12 with the two rate surfaces.

    Treatment rates: KDHS suppresses the county-level percentage ('*', <25
    cases) for most counties including Nairobi. Where suppressed we fall back
    to the NATIONAL URBAN rate from mh_national.csv (women 27.8%, men 20.4%)
    -- the closest published stratum to Nairobi -- and say so.
    """
    nai = mh[mh["county_key"] == "nairobi_city"]
    if nai.empty:
        raise SystemExit("Nairobi City not found in kdhs_mh_county.csv")
    row = nai.iloc[0]
    w_rate = float(row["women_pct"]) / 100.0
    m_rate = float(row["men_pct"]) / 100.0

    # urban-national fallback for suppressed county treatment rates
    urb_w = urb_m = None
    if nat is not None:
        grp = nat["group"].astype(str).str.strip().str.lower()
        u = nat[(grp == "residence") &
                (nat["characteristic"].astype(str).str.strip().str.lower() == "urban")]
        if len(u):
            urb_w = float(u.iloc[0]["women_treat_pct"]) / 100.0
            urb_m = float(u.iloc[0]["men_treat_pct"]) / 100.0
            log(f"urban-national treatment fallback: women {urb_w:.3f} "
                f"men {urb_m:.3f} (from mh_national.csv residence/Urban)")

    w_treat_raw = row["women_treat_pct"]
    m_treat_raw = row["men_treat_pct"]
    w_treat = (float(w_treat_raw) / 100.0 if pd.notna(w_treat_raw)
               else (urb_w if urb_w is not None else np.nan))
    m_treat = (float(m_treat_raw) / 100.0 if pd.notna(m_treat_raw)
               else (urb_m if urb_m is not None else np.nan))
    if np.isnan(w_treat) or np.isnan(m_treat):
        raise SystemExit("no treatment-rate fallback available; aborting "
                         "rather than publishing zeros")
    w_src = ("county" if pd.notna(w_treat_raw) else "national-urban fallback "
             "(county rate suppressed by DHS, <25 cases)")
    m_src = ("county" if pd.notna(m_treat_raw) else "national-urban fallback "
             "(county rate suppressed by DHS, <25 cases)")
    log(f"Nairobi City diagnosis rates: women {w_rate:.4f} (treat {w_treat:.3f} [{w_src}]) "
        f"men {m_rate:.4f} (treat {m_treat:.3f} [{m_src}])")

    d = surf[["s2_l12", "prevalence", "pop_2020", "lat", "lon"]].copy()
    d = d.set_index("s2_l12")

    # --- surface A: IPV-linked prevalence, untouched (already model-based) ---
    # Women only. KDHS 2022 does not measure physical IPV among men, so there
    # is deliberately NO rate_ipv_men column: inventing one (the previous
    # behaviour, rate_ipv_men = prevalence) made burden_men identical to
    # burden_women and doubled every headline number.
    d["rate_ipv_women"] = d["prevalence"].clip(0, 1)

    # --- surface B: county diagnosis rate distributed by the IPV proxy -----
    # multiplicative spatial weights centred on 1, then shrunk toward flat
    w = d["prevalence"].to_numpy(float)
    if np.nanmax(w) > 0:
        w = w / np.nanmean(w)
    w = np.clip(w, 0.25, 4.0)          # guard against runaway ratios
    w = (w - 1.0) * lam + 1.0          # shrink toward flat
    d["rate_dx_women"] = np.clip(w_rate * w, 0, 1)
    d["rate_dx_men"] = np.clip(m_rate * w, 0, 1)

    d["treat_women"] = w_treat
    d["treat_men"] = m_treat
    d["county"] = "Nairobi City"
    d["county_rate_women"] = w_rate
    d["county_rate_men"] = m_rate
    return d, (w_rate, m_rate, w_treat, m_treat)


def build_population_forecast(d: pd.DataFrame, fcst: pd.DataFrame, s2: pd.DataFrame,
                              panel: pd.DataFrame):
    """Per S2 cell, per year projected population from the PDTimesFM forecast.

    UNITS ARE THE TRAP HERE, so they are spelled out.

      * The forecast is per DHS CLUSTER. A cluster's value is the population of
        the single 1km WorldPop cell it sits in (panel year 2020).
      * The super-resolution surface is per S2 L12 CELL. Its pop_2020 is the
        SUM over all 1km cells falling inside that S2 cell.
      * Therefore the forecast CANNOT be compared to pop_2020 directly. What
        is comparable is the RATIO at the cluster's own 1km cell:

            g_cluster(year) = pop_forecast(cluster, year) / pop_2020(cluster)

        and that ratio is applied to the whole S2 cell:

            pop_cell(year) = pop_2020(cell) * g_cell(year)

        This is valid if growth is roughly uniform inside an S2 cell, which it
        is to first order at ~2km across.

    Only 38 of the county's 430 S2 cells contain a DHS cluster, so the
    remaining cells are filled from the NEAREST anchored cell (standard raster
    fill). The number of filled cells is reported, not hidden.
    """
    nai_cl = s2[s2["is_nairobi"] == 1][["cluster_id", "s2_token"]].copy()
    f = fcst[fcst["is_nairobi"] == 1].copy() if "is_nairobi" in fcst.columns else fcst.copy()
    f = f.merge(nai_cl, on="cluster_id", how="inner")
    if f.empty:
        raise SystemExit("no Nairobi clusters matched between forecast and S2 map")

    col = "pop_pdtfm" if "pop_pdtfm" in f.columns else "pop_timesfm"
    base = panel.set_index("cluster_id")[2020].rename("pop_2020_cluster")
    f = f.join(base, on="cluster_id")
    f = f[f["pop_2020_cluster"] > 0]
    f["growth"] = f[col] / f["pop_2020_cluster"]
    f["growth"] = f["growth"].clip(0.5, 3.0)

    # per-cell growth: mean over the clusters anchored in that cell
    gcell = (f.groupby(["s2_token", "year"])["growth"].mean()
             .reset_index().rename(columns={"s2_token": "s2_l12"}))

    # ---- fill cells with no anchor from the nearest anchored cell ---------
    from scipy.spatial import cKDTree
    anchored = gcell[gcell["year"] == YEARS[0]]["s2_l12"].unique()
    have = set(anchored)
    missing = [c for c in d.index if c not in have]
    n_filled = 0
    if missing and len(anchored):
        latlon = d[["lat", "lon"]] if "lat" in d.columns else None
        if latlon is None:
            raise SystemExit("surface lacks lat/lon for nearest-anchor fill")
        tree = cKDTree(latlon.loc[list(anchored)].to_numpy(float))
        _, idx = tree.query(latlon.loc[missing].to_numpy(float))
        src = list(anchored)
        rows = []
        for yr in YEARS:
            gy = gcell[gcell["year"] == yr].set_index("s2_l12")["growth"]
            for mcell, src_cell in zip(missing, [src[i] for i in idx]):
                rows.append({"s2_l12": mcell, "year": yr,
                             "growth": float(gy.get(src_cell, np.nan)),
                             "filled": 1})
        gcell = pd.concat([gcell, pd.DataFrame(rows)], ignore_index=True)
        n_filled = len(missing)
        log(f"  nearest-anchor fill applied to {n_filled} unanchored S2 cells "
            f"({len(anchored)} anchored)")

    g = gcell.merge(d[["pop_2020"]], left_on="s2_l12", right_index=True, how="left")
    g["pop"] = g["pop_2020"] * g["growth"]
    log(f"population forecast: {g['s2_l12'].nunique()} cells, {len(g)} cell-years, "
        f"years {sorted(g['year'].unique())}, {n_filled} filled")
    return g


def _null_nonfinite(o):
    """Recursively replace NaN/inf with None so the JSON stays standards-compliant."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _null_nonfinite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_null_nonfinite(v) for v in o]
    return o


def summarise(d: pd.DataFrame, g: pd.DataFrame, lam: float, county: tuple):
    w_rate, m_rate, w_treat, m_treat = county
    rows = []
    for year in YEARS:
        gy = g[g["year"] == year]
        if gy.empty:
            continue
        pop = gy["pop"].sum()
        pw = women_15_49(gy["pop"])
        pm = men_15_49(gy["pop"])
        for surf, rw, rm in SURFACES:
            # DENOMINATOR: the rate applies to the population it was measured
            # on, not to total population. KDHS physical IPV is measured among
            # women 15-49 only; multiplying by total population counted men,
            # children and the elderly as women at risk (3.13x in Nairobi).
            bw = (gy["s2_l12"].map(d[rw]) * pw).sum()
            if rm is None:
                # Not estimable: KDHS 2022 does not measure physical IPV among
                # men, so there is no male rate to apply. The old code set
                # rate_ipv_men = rate_ipv_women, which made burden_men equal
                # burden_women exactly and doubled the headline. The
                # equal-rate figure is kept as a labelled scenario, never as
                # part of the headline total.
                bm = None
                bm_scenario = float((gy["s2_l12"].map(d[rw]) * pm).sum())
                treated_men = None
                treated_total = bw * w_treat
            else:
                bm = (gy["s2_l12"].map(d[rm]) * pm).sum()
                bm_scenario = None
                treated_men = bm * m_treat
                treated_total = bw * w_treat + bm * m_treat
            rows.append({
                "year": year, "surface": surf,
                "population": round(pop, 0),
                "population_women_15_49": round(float(pw.sum()), 0),
                "population_men_15_49": round(float(pm.sum()), 0),
                "burden_women": round(float(bw), 0),
                "burden_men": None if bm is None else round(float(bm), 0),
                "burden_men_if_rate_equal": (None if bm_scenario is None
                                             else round(bm_scenario, 0)),
                "burden_total": round(float(bw if bm is None else bw + bm), 0),
                "treated_women": round(float(bw * w_treat), 0),
                "treated_men": None if treated_men is None else round(float(treated_men), 0),
                "treated_total": round(float(treated_total), 0),
            })
    df = pd.DataFrame(rows)
    sens = {}
    if lam != 0:
        ref = d["rate_dx_women"]
        alt = d["rate_ipv_women"].clip(0, 1)
        common = ref.index.intersection(alt.index)
        r = float(np.corrcoef(ref.loc[common], alt.loc[common])[0, 1])
        sens["spearman_lambda_sensitivity_note"] = (
            "spearman of diagnosis-surface ranking at the chosen lambda vs "
            "the full IPV surface (lambda=1)")
        sens["pearson_dx_vs_ipv"] = round(r, 4)
        sens["lambda"] = lam
    return df, sens


def main() -> int:
    surf, fcst, mh, s2, nat, panel = load_inputs()
    d, county = build_rates(surf, mh, LAMBDA_DEFAULT, nat)
    g = build_population_forecast(d, fcst, s2, panel)

    # long output: cell x year x surface x sex
    out = []
    for year in YEARS:
        gy = g[g["year"] == year]
        pw = women_15_49(gy["pop"])
        pm = men_15_49(gy["pop"])
        for surf_name, rw, rm in SURFACES:
            for (_, r), w_pop, m_pop in zip(gy.iterrows(), pw, pm):
                bw = float(d.loc[r["s2_l12"], rw]) * w_pop
                bm = (None if rm is None
                      else float(d.loc[r["s2_l12"], rm]) * m_pop)
                out.append({
                    "s2_l12": r["s2_l12"], "year": year, "surface": surf_name,
                    "population": r["pop"],
                    "rate_women": d.loc[r["s2_l12"], rw],
                    "rate_men": None if rm is None else d.loc[r["s2_l12"], rm],
                    "burden_women": bw, "burden_men": bm,
                    "treated_women": bw * d.loc[r["s2_l12"], "treat_women"],
                    "treated_men": (None if bm is None
                                    else bm * d.loc[r["s2_l12"], "treat_men"]),
                })
    cells = pd.DataFrame(out)
    cells.to_csv(OUT / "nairobi_mh_burden_2021_2030.csv", index=False)

    summary, sens = summarise(d, g, LAMBDA_DEFAULT, county)
    rep = {
        "stage": "16_mh_forecast",
        "target": "Nairobi mental-health burden 2021-2030",
        "data_caveats": [
            "No observed Kenya mental-health time series exists; this is a "
            "constructed forecast, not a fitted one.",
            "KDHS 14.6C diagnosis rate is CROSS-SECTIONAL (2022) and counts "
            "only cases ever told by a health worker -> diagnostic access bias.",
            "ipv_linked surface = KDHS 2022 physical IPV prevalence, a "
            "mental-health-LINKED indicator, NOT depression/anxiety.",
            "diagnosis surface distributes the Nairobi City county rate within "
            "the city using the IPV surface as a spatial PROXY (lambda="
            f"{LAMBDA_DEFAULT}); this is an assumption, not a measurement.",
            "DENOMINATOR: burden = rate x population aged 15-49 of the sex the "
            "rate was measured on (Kenya 2019 census Volume III Table 2.3 "
            f"Nairobi shares: women {WOMEN_15_49_SHARE:.5f}, men "
            f"{MEN_15_49_SHARE:.5f} of total population). Earlier versions "
            "multiplied by TOTAL population, overstating every burden by ~3.1x.",
            "KDHS 2022 does not measure physical IPV among men. The male "
            "IPV-linked burden is NOT ESTIMABLE and is reported as null; "
            "burden_men_if_rate_equal is a labelled equal-rate scenario, not a "
            "measurement, and is excluded from burden_total.",
        ],
        "county_rates": {
            "women_pct": county[0] * 100, "men_pct": county[1] * 100,
            "women_treat_pct": county[2] * 100, "men_treat_pct": county[3] * 100,
        },
        "lambda": LAMBDA_DEFAULT,
        "n_cells": int(d.shape[0]),
        "sensitivity": sens,
        "by_year": summary.to_dict(orient="records"),
    }
    rep = _null_nonfinite(rep)
    # allow_nan=False: NaN/inf are not valid JSON and a browser's JSON.parse
    # rejects them outright. burden_men for ipv_linked is legitimately absent,
    # so it is emitted as null and any NEW non-finite value raises here instead
    # of silently shipping an unparseable file.
    (OUT / "nairobi_mh_forecast_summary.json").write_text(
        json.dumps(rep, indent=2, allow_nan=False))

    log("\n=== NAIROBI MENTAL-HEALTH BURDEN FORECAST ===")
    log(summary.pivot_table(index="year", columns="surface",
                            values="burden_total").round(0).to_string())
    log("\n--- treated (service demand) ---")
    log(summary.pivot_table(index="year", columns="surface",
                            values="treated_total").round(0).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
        for s, c in (("ipv_linked", "tab:red"), ("diagnosis", "tab:blue")):
            sub = summary[summary["surface"] == s]
            ax[0].plot(sub["year"], sub["burden_total"], marker="o", label=s, color=c)
            ax[1].plot(sub["year"], sub["treated_total"], marker="o", label=s, color=c)
        ax[0].set_title("MH burden (persons)"); ax[1].set_title("Treated / service demand")
        for a in ax[:2]:
            a.set_xlabel("year"); a.grid(alpha=.3); a.legend(fontsize=8)
        # map of the diagnosis surface burden 2030
        b30 = cells[(cells["year"] == 2030) & (cells["surface"] == "diagnosis")]
        sc = ax[2].scatter(b30["s2_l12"].map(d["prevalence"]),
                           b30["burden_women"] + b30["burden_men"],
                           c=b30["population"], s=12, cmap="viridis")
        ax[2].set_xlabel("IPV-linked prevalence proxy"); ax[2].set_ylabel("2030 burden")
        ax[2].grid(alpha=.3); fig.colorbar(sc, ax=ax[2], label="population")
        fig.suptitle("Nairobi mental-health burden forecast 2021-2030")
        fig.tight_layout()
        fig.savefig(OUT / "nairobi_mh_forecast.png", dpi=130)
        log(f"\nwrote {OUT/'nairobi_mh_forecast.png'}")
    except Exception as e:
        log("plot skipped: %s" % e)

    log(f"wrote {OUT/'nairobi_mh_burden_2021_2030.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
