# Data sources and licensing

Generated from `refresh/registry.py` -- do not edit by hand.
Regenerate with `python -m refresh.run --write-data-sources`.

## Licensing summary

| Source | Licence | Redistributable | Cadence | Used by |
|---|---|---|---|---|
| DHS GPS cluster coordinates (KEGE8AFL) | RESTRICTED - DHS Terms of Use, no redistribution | **NO** | static | 01_build_panel.py, 15_s2_clusters.py, 16_mh_forecast.py, 19_gbv_linkage.py |
| DHS Program API (Kenya) | DHS Terms of Use (restricted) | **NO** | static | 03_outcomes.py |
| Google Trends (PDFM search signals) | Google Terms - no redistribution of raw series | **NO** | continuous | 03_trends_probe.py, trends_client.py |
| HDX COD-AB Kenya admin boundaries | CC BY-IGO | yes | continuous | 22_admin_boundaries.py |
| HDX HOTOSM Kenya health facilities | ODbL | yes | continuous | 18_facilities.py |
| HDX Kenya admin level 3 (wards) | CC BY | yes | continuous | 22_admin_boundaries.py |
| HDX Kenya Healthsites | ODbL | yes | continuous | 17_facilities.py, 18_facilities.py |
| KDHS 2022 report (Table 14.6C) | DHS report - cite, do not redistribute microdata | yes | static | 14_kdhs_mh_county.py |
| OpenStreetMap Overpass API | ODbL | yes | continuous | overpass_fetch.py |
| TimesFM model weights | Apache-2.0 | yes | model | 04_population_forecast.py, 12_kenya_forecasting.py |
| WorldPop 1km UNadj 2000-2020 | CC BY 4.0 | yes | annual | 04_population_forecast.py, 11_kenya_timeseries.py |
| WorldPop 1km UNadj 2021+ (newer vintage) | CC BY 4.0 | yes | annual | 04_population_forecast.py |

## Restricted sources

These may not be redistributed. Raw files are held locally and git-ignored; only derived aggregates leave the machine.

### DHS Program API (Kenya)

- Licence: DHS Terms of Use (restricted)
- Terms: https://dhsprogram.com/data/terms-of-use.cfm
- Consumed by: 03_outcomes.py
- Local artifacts (never committed): analysis/out/dhs_api_probe.json
- Note: No mental-health indicators exist (verified negative: 0 of 4126). DV_* domestic-violence indicators only. Metadata is still worth re-probing each quarter in case a new wave lands.

### DHS GPS cluster coordinates (KEGE8AFL)

- Licence: RESTRICTED - DHS Terms of Use, no redistribution
- Terms: https://dhsprogram.com/data/terms-of-use.cfm
- Consumed by: 01_build_panel.py, 15_s2_clusters.py, 16_mh_forecast.py, 19_gbv_linkage.py
- Local artifacts (never committed): Data/GPS dataset/, Data/KE_2022_DHS_09242023_959_193785/, Data/Original Raw data/, analysis/data-code/*.csv (cluster-level DHS extracts), analysis/data-code/*.xlsx, .RData, .Rhistory, analysis/out/mh_cluster_outcomes.csv, analysis/out/pop_series_clusters.csv, analysis/out/panel_clusters.parquet, analysis/out/embeddings_clusters.parquet, analysis/out/gbv_mh_cluster_linkage.csv, Data/kegc8afl_clusters.csv
- Note: Coordinates joined to IPV outcomes, at a finer resolution than DHS displacement. The Terms of Use bar redistribution 'directly or within any tool/dashboard'. Must stay off the public repo; derived county aggregates are fine.

### Google Trends (PDFM search signals)

- Licence: Google Terms - no redistribution of raw series
- Terms: https://policies.google.com/terms
- Consumed by: 03_trends_probe.py, trends_client.py
- Local artifacts (never committed): analysis/out/trends_cache/
- Note: Unofficial endpoint; rate-limited and brittle. Cached locally, never committed (raw series not redistributable). Kenya has no sub-national Trends geography; the probe documents that.


## Per-source detail

### DHS GPS cluster coordinates (KEGE8AFL)

- Landing page: https://dhsprogram.com/data/
- Probe: `localfile`
- Cadence: static
- Last fingerprinted: 2026-12-07T17:21:47+00:00
- Caveat: Coordinates joined to IPV outcomes, at a finer resolution than DHS displacement. The Terms of Use bar redistribution 'directly or within any tool/dashboard'. Must stay off the public repo; derived county aggregates are fine.

### DHS Program API (Kenya)

- Landing page: https://api.dhsprogram.com/rest/dhs/indicators?countryIds=KE
- Probe: `dhs`
- Cadence: static
- Last fingerprinted: 2026-12-07T17:21:47+00:00
- Caveat: No mental-health indicators exist (verified negative: 0 of 4126). DV_* domestic-violence indicators only. Metadata is still worth re-probing each quarter in case a new wave lands.

### Google Trends (PDFM search signals)

- Landing page: https://trends.google.com/trends/
- Probe: `status`
- Cadence: continuous
- Last fingerprinted: 2026-12-07T17:22:02+00:00
- Caveat: Unofficial endpoint; rate-limited and brittle. Cached locally, never committed (raw series not redistributable). Kenya has no sub-national Trends geography; the probe documents that.

### HDX COD-AB Kenya admin boundaries

- Landing page: https://data.humdata.org/dataset/cod-ab-ken
- Probe: `hdx`
- Cadence: continuous
- Last fingerprinted: 2026-12-07T17:21:56+00:00
- Caveat: County geometry drives every per-capita rate and the county clip. A silent boundary edit would move the Nairobi population total; the reconciliation check guards that.

### HDX HOTOSM Kenya health facilities

- Landing page: https://data.humdata.org/dataset/hotosm_ken_health_facilities
- Probe: `hdx`
- Cadence: continuous
- Last fingerprinted: 2026-12-07T17:21:55+00:00
- Caveat: Second facility layer, merged with healthsites. Divergence between the two is itself a signal worth reporting.

### HDX Kenya admin level 3 (wards)

- Landing page: https://data.humdata.org/dataset/kenya-admin-level-3-wards
- Probe: `hdx`
- Cadence: continuous
- Last fingerprinted: 2026-12-07T17:21:57+00:00
- Caveat: Ward polygons; the finest official boundary the platform shows.

### HDX Kenya Healthsites

- Landing page: https://data.humdata.org/dataset/kenya-healthsites
- Probe: `hdx`
- Cadence: continuous
- Last fingerprinted: 2026-12-07T17:21:53+00:00
- Caveat: The one source that genuinely drifts month to month. The MH facility count (5 defensible) is the headline supply number, so a re-pull must re-derive it, not just re-download.

### KDHS 2022 report (Table 14.6C)

- Landing page: https://dhsprogram.com/pubs/pdf/FR380/FR380.pdf
- Probe: `localfile`
- Cadence: static
- Last fingerprinted: 2026-12-07T17:21:47+00:00
- Caveat: The thesis OUTCOME anchor. Numbers come from parsing this PDF, not from the API, so the integrity check is a re-parse + diff against the recorded national totals.

### OpenStreetMap Overpass API

- Landing page: https://overpass-api.de/api/interpreter
- Probe: `status`
- Cadence: continuous
- Last fingerprinted: 2026-12-07T17:14:29+00:00
- Caveat: Live OSM query for facilities. Third-party mirror uptime varies, which is why the pipeline falls back across three endpoints.

### TimesFM model weights

- Landing page: https://huggingface.co/google/timesfm-1.0-200m-pytorch
- Probe: `status`
- Cadence: model
- Last fingerprinted: 2026-12-07T17:22:02+00:00
- Caveat: Pinned by checksum in the lockfile; a new upstream revision is a deliberate upgrade decision, not an automatic pull.

### WorldPop 1km UNadj 2000-2020

- Landing page: https://data.worldpop.org/GIS/Population/Global_2000_2020_1km_UNadj
- Probe: `dirls`
- Cadence: annual
- Last fingerprinted: 2026-12-07T17:21:48+00:00
- Caveat: The 2000-2020 archive is frozen; WorldPop will not revise it. New years appear in a SEPARATE vintage (see worldpop-2021plus).

### WorldPop 1km UNadj 2021+ (newer vintage)

- Landing page: https://data.worldpop.org/GIS/Population/Global_2021_2022_1km_UNadj/unconstrained
- Probe: `dirls`
- Cadence: annual
- Last fingerprinted: 2026-12-07T17:21:51+00:00
- Caveat: 2021 and 2022 exist as ESTIMATES. The pipeline currently forecasts 2021-2025, so these can replace forecast years and score the forecast out-of-sample.
