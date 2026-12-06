// Methods — provenance, assumptions, limitations. The page that makes the rest
// of the platform auditable: every headline number traces back to a stage and
// a dataset, and every honesty rule is stated in one place.

import { loadJSON, fmt, esc, sectionHead } from "./util.js";

const PROVENANCE = [
  { figure: "Population by cell, 2021–2030", stage: "04 → 12 → 13", source:
    "WorldPop 2020 100 m raster super-resolved to 196 S2 L12 cells (~4 km² each); grown to 2021–2030 with per-cell PDTimesFM growth factors (ARIMA, Naive, TimesFM backtested on 58 DHS clusters)." },
  { figure: "Women / men 15–49 denominators", stage: "13 + census", source:
    "Kenya 2019 census Vol. III Table 2.3 Nairobi age shares (women 0.31959, men 0.30991 of total population), applied to each cell's forecast population." },
  { figure: "IPV-linked burden", stage: "14 → 16 → 22", source:
    "KDHS 2022 physical IPV prevalence among women 15–49 × women 15–49 population per cell per year. A mental-health-LINKED exposure proxy — never depression." },
  { figure: "Diagnosis burden", stage: "14 → 16 → 22", source:
    "KDHS county diagnosis rate (14.6C, cross-sectional 2022, 'ever told by a health worker'), distributed within the city using the IPV surface as a spatial proxy (λ=0.5)." },
  { figure: "Treated / untreated / coverage", stage: "16 → 22", source:
    "treated = burden × county treatment rate (KDHS women 27.8%, men 20.4%; urban-national fallback where suppressed). untreated = burden − treated." },
  { figure: "Facility layer", stage: "17 → 19", source:
    "OSM / OCHA facility extracts classified by tier: 5 specialist (T1 psychiatry, T2 psychotherapist), 52 broad counselling points in the county bounding box." },
  { figure: "Access distances", stage: "22", source:
    "Haversine great-circle km from each cell centroid to the nearest specialist / broad facility. Straight-line — a floor on real travel time, never a journey time." },
  { figure: "Sub-county & ward roll-ups", stage: "22", source:
    "Areal weighting: each cell's true S2 footprint (clipped to the county polygon) is intersected with every area; the area receives value × footprint share. Reconciles to 0.2 people across 84 wards." },
];

const HONESTY = [
  { rule: "IPV is a mental-health-linked proxy, never depression",
    body: "The ipv_linked surface is KDHS 2022 physical IPV prevalence. It is an exposure strongly associated with mental ill-health, not a psychiatric measurement, and it is never labelled or summed as depression or anxiety. The two surfaces are different constructs and are never mixed numerically." },
  { rule: "The forecast is constructed, not fitted",
    body: "No observed Kenya mental-health time series exists. Burden = fixed 2022 rate × forecast population. The accuracy table backtests the POPULATION forecast only. Read the trend as demand driven by population growth, nothing more." },
  { rule: "Access distances are a floor",
    body: "Straight-line km from cell centroid to facility point. Real journeys are longer — transport, security, queues, the facility actually having capacity. Every distance figure on the platform carries this label." },
  { rule: "The male IPV-linked burden is not estimable",
    body: "KDHS 2022 did not measure physical IPV among men. The male IPV-linked burden is reported as null — never zero. A labelled equal-rate scenario (burden_men_if_rate_equal) exists in the data but is excluded from every total." },
  { rule: "Unmeasured is null, never zero",
    body: "Anywhere the pipeline has no measurement — a ward with no cell overlap, a male burden, a suppressed county rate — the platform shows “—”. A zero would silently claim 'nothing here'." },
  { rule: "Coverage arithmetic is arithmetic",
    body: "The planning slider runs target × burden − treated and nothing else. It says nothing about workforce, beds, cost or feasibility. Facilities are counted, not capacity-weighted — no capacity data exists here." },
];

export async function mount(root) {
  root.innerHTML = `<div class="wrap"><header class="sec-head">
    <p class="micro">Methods</p><h1>Loading the methods page…</h1></header></div>`;

  const S = await loadJSON("platform/summary.json");
  const acc = S.accuracy;
  const rec = S.reconciliation;

  const provRows = PROVENANCE.map((p) => `<tr>
    <td><b>${esc(p.figure)}</b></td>
    <td><code>${esc(p.stage)}</code></td>
    <td>${esc(p.source)}</td>
  </tr>`).join("");

  const accRows = [...acc.by_backtest_model]
    .sort((a, b) => a.backtest.localeCompare(b.backtest) || a.mean_wmape - b.mean_wmape)
    .map((r) => {
      const best = r.backtest === acc.best.backtest && r.model === acc.best.model;
      return `<tr${best ? ' class="best"' : ""}>
        <td>${esc(r.backtest.replace("_", " · "))}</td><td>${esc(r.model)}</td>
        <td class="num">${(r.mean_wmape * 100).toFixed(2)}%</td>
        <td>${(r.mean_mape * 100).toFixed(2)}%</td><td>${r.mean_r2.toFixed(4)}</td>
      </tr>`;
    }).join("");

  root.innerHTML = `<div class="wrap">
    ${sectionHead(
      "Methods · provenance and limitations",
      "Every number traces back to a stage and a dataset",
      `This platform is a planning aid built from public data. This page states where each figure
       comes from, which assumptions are load-bearing, and what the platform deliberately does not claim.`
    )}

    <h2 class="sec">Provenance: figure → stage → dataset</h2>
    <div class="table-scroll">
      <table class="data">
        <thead><tr><th scope="col">Figure on the platform</th><th scope="col">Stage</th><th scope="col">Source &amp; method</th></tr></thead>
        <tbody>${provRows}</tbody>
      </table>
    </div>
    <p class="small muted">Pipeline entry point: <code>analysis/22_platform_data.py</code>, which exports
      <code>webapp/data/platform/{summary,cells,admin,facilities_all}.json</code> — the only files the
      platform reads. Rebuild with <code>.venv/bin/python analysis/22_platform_data.py</code>.</p>

    <h2 class="sec">Honesty rules</h2>
    <div class="statrow-list">
      ${HONESTY.map((hh) => `<div class="statrow">
        <span><b>${esc(hh.rule)}</b><span class="small muted" style="display:block">${esc(hh.body)}</span></span>
      </div>`).join("")}
    </div>

    <h2 class="sec">Data caveats, verbatim from the pipeline</h2>
    <ul class="caveat-list">${S.caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
    <h3 class="sub">Access &amp; facilities</h3>
    <ul class="caveat-list">${S.platform_caveats.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>

    <h2 class="sec">How accurate is the population forecast?</h2>
    <div class="table-scroll">
      <table class="data">
        <thead><tr><th scope="col">Backtest window</th><th scope="col">Model</th>
          <th scope="col">Mean wMAPE</th><th scope="col">Mean MAPE</th><th scope="col">Mean R²</th></tr></thead>
        <tbody>${accRows}</tbody>
      </table>
    </div>
    <p class="small muted"><b>${esc(acc.note)}</b> ${esc(acc.scope)}. Best:
      ${esc(acc.best.model)} at ${(acc.best.mean_wmape * 100).toFixed(2)}% weighted error over a
      ${acc.best.horizons}-year horizon.</p>

    <h2 class="sec">Internal reconciliation</h2>
    <p class="small muted">
      City totals shown in the Overview and Forecast sections are the sum of the per-cell values, not the
      model's own output. They reconcile to
      <b>${rec.ipv_linked.max_abs_diff_burden.toFixed(1)} people</b> on IPV-linked burden and
      <b>${rec.ipv_linked.max_abs_diff_treated.toFixed(1)}</b> on treated. Ward roll-ups close to
      <b>0.2 people</b> against the county total in 2021 (areal weighting across ${fmt(84)} wards).
    </p>
  </div>`;
}
