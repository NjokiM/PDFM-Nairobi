# PDFM Nairobi Mental-Health Forecasting — Working Notes

Project root: `/Users/njoki/Desktop/Stuff/Doing/Projects/Masters Thesis/PDFM`
Env: `.venv/bin/python` (python3.11). **numpy pinned 1.26.4** (torch 2.2.2 needs numpy<2)
and **pyarrow pinned 14.0.2** (pyarrow 26 needs numpy>=2). CPU only, no MPS, 8GB RAM.
No jax (no macOS x86 wheels). timesfm 3.0.2 installed in `.venv`.

## Plan
Checklist "PDFM-based mental-health forecasting for Nairobi" — 6 tasks.

## Status
- [x] T1 `analysis/01_build_panel.py` -> `analysis/out/panel_clusters.parquet` (1691x178),
      58 Nairobi clusters. UTM 37S round-trip exact to 1e-8.
- [x] T2 `analysis/02_embeddings.py` -> `embeddings_kenya.npy` (1691,330),
      `embeddings_clusters.parquet`, `embeddings_manifest.json`.
      Model cached at `analysis/out/embeddings_model.pt` (re-run 14s, not 6.5min).
- [ ] T3 `analysis/03_outcomes.py` -> `mh_outcomes.csv` + `OUTCOMES_NOTES.md`  <-- IN PROGRESS
- [ ] T4 `analysis/04_forecasting.py` -> `pop_forecast.csv` + `pop_forecast_metrics.json`
- [ ] T5 `analysis/05_superresolution.py` -> `nairobi_mh_forecast_grid.csv` + `nairobi_forecast_map.png`
- [ ] T6 `REPORT.md`, `analysis/README.md`, `analysis/tests/` pytest

## CRITICAL SCIENTIFIC CAVEAT (carry into REPORT.md limitations)
The outcome in this folder is **GBV physical violence**, NOT depression.
`analysis/data-code/outcome_converted.csv` has `Pf`/`Ex` (national prevalence 0.1676).
Depression (DHS `chd17`) exists only in the **individual recode** files, which are
NOT in this folder. So "forecasting mental health" currently means forecasting a
GBV-linked proxy. Must be stated plainly, never dressed up as mental health.

## Official PDFM access — VERIFIED 2026-12-04 (this OVERTURNS the earlier "form closed" claim)
- Repo `google-research/population-dynamics` = notebooks/ (5) + data/benchmarks/ ONLY.
  **No src/, no model code, no weights.**
- Application form https://forms.gle/ysdp5uUoPrMrhjZQA is **OPEN / accepting
  responses**, Country dropdown **includes Kenya**. Second form (Geospatial
  Reasoning Interest Form, issue #5, 2026-09-15) is also open and lists Kenya.
- On approval: query `<project>.pdfm_embeddings_global.ke_embeddings_v1`
  (cols: place_name, region_type, feature0..329, location_metadata JSON).
- "17+ countries" is UNVERIFIED — only 8 EU countries demoed publicly.
- No BigQuery creds / gcloud / rclone / Drive mount on this machine.
- => Human gate that is OPEN. USER ACTION: submit the form with Country=Kenya.

## PDFM recipe implemented (paper-faithful, arXiv:2411.07207 sec 6.2.1)
per-source Linear+ReLU -> ONE GraphSAGE round -> single Linear to 330 dims
(128 trends / 128 maps / 74 weather) -> per-part reconstruction heads.
Huber(delta=1.0) loss, Adam + cosine LR. Masked feature reconstruction (SSL).
**Deviation:** aggregation is a SELECTED hyperparameter (winner `mean`/h128/do0.2,
val_loss 0.1245 @ epoch 100) — paper's literal element-wise sum overfits on this
graph (mean degree 47.84 from same-county edges).

## Probe results (held-out 9 counties, 321 nodes; primary metric = Spearman rho
## because raster covariates are skewed AND grouped)
| target | rho | R2 transformed |
|---|---|---|
| pop_2020 | +0.9506 | +0.8375 |
| travel_times | +0.7433 | +0.5455 |
| itn_2020 | +0.8858 | +0.6496 |
| elevation | +0.8947 | +0.8797 |
| nightlights | +0.8242 | +0.6852 |

Gotcha: raster covariates are zonal stats -> clusters in one raster cell share an
IDENTICAL value (9 Mombasa clusters all have pop_2020 = 10353.46289). Raw R2 on
them is decided by 1-2 cells and is unstable. Use rho.

## Known input files
`Data/GPS dataset/KEGE8AFL/coordinates.csv` (1691), `Data/GPS dataset/KEGC8AFL/KEGC8AFL.csv`
(1691 + ~130 covariates), `analysis/data-code/outcome_converted.csv`,
`analysis/data-code/{Education,employment,wealth,marital,media,alcohol}.csv`
(all shape Cluster ID,X,Y,Ex,Pf), `analysis/data-code/pred_grid_4km.csv` (36964),
`pred_grid_6km.csv` (16445), `analysis/data-code/code.R` (PrevMap MCML),
`Reports/KDHS report2022.pdf`, `Reports/PDFM for mental wellness.pdf`,
`Reports/Minutes_Njoki.pdf`, `Embeddings/pdfm_embeddings/v0/us/county_embeddings.csv` (US only).

## Thesis framing (Dr Frank Oloo + Mary Muthee)
Model/map MH at super-pixel level with PDFM super-resolution; MH<->GBV link;
accessibility of MH facilities (her 2019 BSc web geodatabase, UoN
F19/1919/2014); optimise new fixed/mobile sites; dashboard.

## RESOLVED 2026-12-04 (session: checkpoint + corrector alignment)
- TimesFM 1.0-200m checkpoint: downloaded via hf-mirror.com in 8 parallel
  range-chunks (HF direct was throttled to 0.04 MB/s; mirror 1.16 MB/s).
  `models/timesfm-1.0-200m-pytorch/torch_model.ckpt` = 814,370,168 bytes, exact.
- Installed API is `timesfm==1.3.0` (TimesFm / TimesFmHparams / TimesFmCheckpoint).
  `forecast()` has NO `forecast_steps` kwarg -> horizon comes from
  `hparams.horizon_len`; returns (mean, quantile). Call as
  `m.forecast(inputs=blk, freq=np.full(n, 2))` (freq=2 = annual).
- **BUG FOUND + FIXED (important):** the corrector was trained on TimesFM
  columns forecasting AFTER the history end while the labels were the tail of
  history -> (forecast, truth) pairs were misaligned by train_steps years.
  Reference notebook cell 14 feeds TimesFM `history.iloc[:, :-train_time_steps]`
  so its first columns ARE forecasts of the tail. Fixed in
  `analysis/12_kenya_forecasting.py` (`hist_base`, and
  `series.iloc[:, :-FINAL_TRAIN_STEPS]` for the final fit).
  Effect on backtest A (200 clusters): PDTimesFM wMAPE 0.1038 (broken) ->
  0.1145 vs TimesFM 0.1391 (fixed). The correction now HELPS, as intended.
- train_time_steps set to 3 to match the notebook.
- ARIMA baseline parallelised with joblib (4 cores; was the bottleneck).
- Year columns in `kenya_population_annual.parquet` are STRINGS -> coerce to int
  in load_data().

## Mental-health forecast construction (analysis/16_mh_forecast.py)
Kenya has NO observed MH time series. burden(cell,year) = rate(cell) x pop(cell,year).
Two strictly separated rate surfaces:
  * ipv_linked  = KDHS 2022 physical IPV prevalence per S2 L12 cell
                  (mental-health-LINKED proxy, NEVER call it depression)
  * diagnosis   = KDHS 14.6C Nairobi City county rate (women 3.0%, men 4.4%),
                  distributed within the city using the IPV surface as a SPATIAL
                  PROXY with shrinkage lambda toward flat (default 0.5).
pop for 2021-2030 = super-res 2020 pop x per-cell growth factor from the
PDTimesFM forecast (growth factor was hardcoded 1.0 before this stage).

## Stage 20 + validation closure (2026-12-04)

- `analysis/20_results_metrics.py` (NEW) → `results/nairobi_forecast_metrics.csv`
  (60 rows: backtest x model x horizon). Nairobi-only, 58 clusters.
- **Bug caught:** `analysis/_arima_worker.py` passed `maxiter=60` to
  `ARIMA.fit()`, which does not accept it → every fit raised TypeError → blanket
  `except` replaced ALL forecasts with a flat last-value repeat. The
  `arima_btB_2016_2020` cache was fully degenerate (median step std 0.0).
  Fixed by dropping the kwarg + regenerating the B cache (median step std 2.35).
  The full-panel JSON summary predates the bug and is sound.
- **Bug caught:** first draft of stage 20 reindexed `cluster_id`-keyed forecast
  caches against a *positional* panel index → truth shuffled, Nairobi wMAPE came
  out 0.75 and R² negative. Fixed with `set_index("cluster_id")`.
- Final Nairobi wMAPE: ARIMA 0.0554/0.0399, PDTimesFM 0.1154/0.0686,
  Naive 0.1041/0.0827, TimesFM 0.1430/0.0979, Spatial-kNN 0.5517/0.5432.
- PrevMap baseline NOT run: R is not installed on this host. Spatial-kNN (K=10)
  is the documented stand-in; no PrevMap figure is claimed.
- `analysis/16_mh_forecast.py` fixed: `load_inputs()` now returns
  (surf, fcst, mh, s2, nat, panel); treatment fallback reads the `group` column
  ("residence"/"Urban"), not `characteristic`.
- Nairobi MH burden 2021→2030: diagnosis 85,286→89,619; ipv_linked
  338,951→356,705; treated 19,957→20,971.

## Administrative boundaries + the 61% grid lie (2026-12-05)

- `analysis/22_admin_boundaries.py` (NEW) → `analysis/out/nairobi_admin.geojson`
  (3 levels: 1 county, 17 sub-counties, 85 wards) + `nairobi_admin_report.json`.
  Also writes the webapp copy `webapp/data/nairobi_admin.json` (simplified).
- `analysis/tests/verify_admin_boundaries.py` (NEW): independent re-parse of the
  geojson, **28 checks, 0 failed**. It does NOT import stage 22.
- **The finding that matters:** adding the county polygon exposed that
  **262 of the 430 "Nairobi" S2 L12 cells (61%) lie outside Nairobi county** —
  274,820 of 1,056,960 people and 51,326 of the 182,989 burden were Kiambu /
  Machakos spillover from a bbox-cropped grid. Stage 13 now masks the 1 km grid
  to the county polygon before clustering (`grid_mask` recorded in
  `superres_model_report.json`): 1,683 → 707 cells kept, 976 removed.
- Corrected Nairobi totals (S2 L12, county-masked):
  pop 2020 846,722 → 2030 924,972; burden 2020 128,059 → 2030 139,894.
  Previous unmasked webapp totals were pop 1,056,961 / burden 182,988.
- **Ward-layer defect:** the FAO ward layer ships "Makongeni" as a 57.32 km²
  polygon reaching -1.0486°S (it is ~1 km² in Makadara). `clip_wards()`
  intersects wards with the county and flags >2% loss; `ward_source_spill`
  records Makongeni 57.32→2.42 km² (95.8% outside), Mwiki 16.86→15.76 (6.5%).
  The ward layer is a 2016 PDF digitisation — supplementary, not authoritative.
- `analysis/admin_plot.py` (NEW): shared `draw_admin()` / `frame_admin()` used by
  stages 13 and 18. Label placement uses `Text.get_window_extent` (NOT
  `Annotation.get_window_extent`, which includes the leader arrow and collides
  with everything); `frame_admin()` must run BEFORE `draw_admin()` because
  placement needs final display coords. 15/17 sub-county labels place;
  Embakasi North gets a leader line.
- Downstream re-runs after the mask: 13 → 16 → 20_geostat → 21. Webapp
  `cells.json` is now 196 cells (was 430), totals corrected.
- `analysis/cache/`, `analysis/out/*_rerun.log`, `analysis/out/*.npy` are now
  gitignored (the admin cache alone is 69 MB).

## The doubled burden was three bugs stacked (2026-12-03)

Supersedes the totals quoted in the 2026-12-05 section above. That section's
pop 846,722 / burden 128,059 were themselves wrong for a reason nobody had
checked: the numbers were internally consistent, so nothing flagged them.

- **Bug 1 — invented male IPV rate.** Stage 16 did
  `d["rate_ipv_men"] = d["prevalence"]`, reusing the women's column, so
  `burden_men` equalled `burden_women` to the last digit in all 10 years. KDHS
  2022 does not measure physical IPV among men at all. `SURFACES` is now
  `(("ipv_linked","rate_ipv_women",None), ("diagnosis","rate_dx_women","rate_dx_men"))`;
  a `None` male rate emits `burden_men = null`, keeps the labelled
  `burden_men_if_rate_equal` scenario, and excludes it from `burden_total`.
- **Bug 2 — total population as the denominator.** Both stage 13
  (`burden_2020 = prevalence * pop_2020`) and stage 16 (`bw = rate * gy["pop"]`)
  multiplied the women-15-49 rate by **total** population. Kenya 2019 census
  Vol. III (openAFRICA CSV mirror; the KNBS PDF and repo URLs 404) gives Nairobi
  women 15-49 = 1,405,171 of 4,396,828 = **0.319587**, men 15-49 = **0.309910**.
  The national share (0.2543) would have understated the urban county by 20%, so
  the county's own share is used. Overstatement factor: **3.13×**.
  New module `analysis/denominators.py` is the single source of truth.
- **Bug 3 — one pixel per 4.3 km² cell.** `sample_pop()` took a single WorldPop
  pixel at each S2 centroid to represent a cell covering 4–5 pixels, which is
  how Nairobi ended up at 846,722 against a census 4,397,073. New
  `zonal_pop_by_s2()` rasterises pixel centres and sums with `np.bincount`.
  `sample_pop()` is retained for its other callers.
- Measured bbox phantom population: **1,075,228 of 5,753,529 (18.7%)** — the
  earlier 274,820 was an artifact of the undercounted sampling, not a smaller
  bbox error.
- Corrected county-masked totals — stage 13 (2020/2030): pop **4,673,267** →
  **5,105,149**; women 15-49 **1,493,517** → **1,631,626**; IPV-linked burden
  **257,217** → **280,987**. Stage 13 emits the IPV-linked burden only; the
  diagnosis surface lives in stage 16.
  Stage 16 (2021→2030): ipv_linked **260,261 → 277,603**, diagnosis
  **117,594 → 125,091**, treated **27,582 → 29,340**.
- Stage 16's 2030 population (**5,011,543**) differs from stage 13's
  (**5,105,149**) by 1.8% because stage 16 applies cluster-level growth factors
  per cell where stage 13 reads the super-resolution column. Both are reported
  in README/REPORT; neither is a measured 2030 population.
- Webapp re-verified in the browser against stage 16: all four surface/year
  sums match to rounding (117,595 / 125,090 / 260,261 / 277,603). 29 tests pass.
