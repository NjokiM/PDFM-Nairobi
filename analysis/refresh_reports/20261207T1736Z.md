# Data refresh report

**Generated:** 2026-12-07T17:36:20+00:00  
**Previous run:** 2026-12-07T17:22:02+00:00  
**Verdict:** **ALL CLEAR**

BREAK: 0  |  drift: 0  |  ok: 10  |  skipped: 1

## Standing opportunities

Known upstream data that the pipeline does not yet use. These do not change on their own; they need a decision.

- **WorldPop 1km UNadj 2021+ (newer vintage)**: 2021 and 2022 exist as ESTIMATES. The pipeline currently forecasts 2021-2025, so these can replace forecast years and score the forecast out-of-sample.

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
| cache_freshness | skip | offline mode: no upstream release dates to compare |

## Sources

| Source | Licence | Cadence | Status | Detail |
|---|---|---|---|---|

Status ladder: **OK** unchanged | **DRIFT** upstream release changed | **NEW DATA** a new vintage/year exists | **BREAK** artifacts contradict themselves | **ERROR** could not reach the source.
