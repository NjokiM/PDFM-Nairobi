# Data refresh report

**Generated:** 2026-12-07T17:28:42+00:00  
**Previous run:** 2026-12-07T17:22:02+00:00  
**Verdict:** **INCOMPLETE - retry the unreachable sources**

BREAK: 0  |  drift: 0  |  ok: 11

## Standing opportunities

Known upstream data that the pipeline does not yet use. These do not change on their own; they need a decision.

- **WorldPop 1km UNadj 2021+ (newer vintage)**: 2021 and 2022 exist as ESTIMATES. The pipeline currently forecasts 2021-2025, so these can replace forecast years and score the forecast out-of-sample.

## Unreachable sources

These could not be probed. Absence of news is not evidence of no change - retry before trusting them.

- OpenStreetMap Overpass API

## Integrity checks

| Check | Status | Detail |
|---|---|---|
| rate_stability | OK | effective rates constant across years and within bounds (diagnosis/men 0.0472; diagnosis/women 0.0322; ipv_linked/women 0.1728) |
| male_ipv_not_invented | OK | ipv_linked surface correctly emits null for men (unmeasured, not zero) |
| treated_le_burden | OK | treated never exceeds burden in any year/sex |
| burden_total | OK | burden_total equals the sum of non-null sex components |
| cell_sums | OK | 20 (year, surface) groups reconcile: cell sums equal the summary totals |
| population_vs_lock | OK | 2021/2030 populations within tolerance of the lockfile |
| kdhs_parse_vs_published | OK | parsed weighted totals match published; 47 counties |
| nairobi_rates_agree | OK | Nairobi rates consistent (women 3.0%, men 4.4%) |
| mh_facility_count | OK | 5 defensible MH facilities (unchanged) |
| admin_boundaries | OK | admin boundary report PASS |
| cache_freshness | OK | 4 cached file(s) at or newer than the upstream release date |

## Sources

| Source | Licence | Cadence | Status | Detail |
|---|---|---|---|---|
| DHS Program API (Kenya) | DHS Terms of Use (restricted) | static | OK | indicator pages=4153, data pages=21528 |
| DHS GPS cluster coordinates (KEGE8AFL) | RESTRICTED - DHS Terms of Use, no redistribution | static | OK | 5,413,565 bytes, sha256 7a1478cc9b11 |
| KDHS 2022 report (Table 14.6C) | DHS report - cite, do not redistribute microdata | static | OK | 20,459,167 bytes, sha256 47b7ace10bc9 |
| WorldPop 1km UNadj 2000-2020 | CC BY 4.0 | annual | OK | 1 file(s); e.g. ken_ppp_2020_1km_Aggregated_UNadj.tif |
| WorldPop 1km UNadj 2021+ (newer vintage) | CC BY 4.0 | annual | OK | 1 file(s); e.g. ken_ppp_2021_1km_UNadj.tif |
| HDX Kenya Healthsites | ODbL | continuous | OK | modified 2026-09-29, 5 resources, lic=ODbL |
| HDX HOTOSM Kenya health facilities | ODbL | continuous | OK | modified 2026-12-03, 8 resources, lic=hdx-odc-odbl |
| HDX COD-AB Kenya admin boundaries | CC BY-IGO | continuous | OK | modified 2026-11-23, 4 resources, lic=cc-by-igo |
| HDX Kenya admin level 3 (wards) | CC BY | continuous | OK | modified 2025-02-25, 1 resources, lic=cc-by |
| OpenStreetMap Overpass API | ODbL | continuous | ERROR | server error HTTP 502 |
| Google Trends (PDFM search signals) | Google Terms - no redistribution of raw series | continuous | OK | HTTP 200 |
| TimesFM model weights | Apache-2.0 | model | OK | HTTP 200 |

Status ladder: **OK** unchanged | **DRIFT** upstream release changed | **NEW DATA** a new vintage/year exists | **BREAK** artifacts contradict themselves | **ERROR** could not reach the source.
