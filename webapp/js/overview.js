// Overview — the current-state brief and the 2030 outlook on one screen.
// Reads only platform/summary.json; every figure is a pipeline output.

import { loadJSON, fmt, pct, changePct, esc, sectionHead } from "./util.js";

const S = {};   // cached summary

const rel = (a, b) => (a == null || b == null || !a ? null : ((b - a) / a) * 100);

function kpi(label, value, sub, cls = "") {
  return `<div class="kpi-card">
    <span class="label">${esc(label)}</span>
    <span class="value ${cls}">${value}</span>
    <span class="sub">${sub}</span>
  </div>`;
}

/** One treated/untreated bar: two segments scaled to the burden total. */
function splitBar(label, burden, treated, untreated, coverage) {
  const t = burden ? (treated / burden) * 100 : 0;
  return `<div class="split">
    <div class="split-head"><span>${esc(label)}</span><span class="small muted">${pct(coverage / 100, 1)} treated</span></div>
    <div class="split-bar" role="img" aria-label="${fmt(treated)} treated, ${fmt(untreated)} untreated of ${fmt(burden)}">
      <span class="seg-treated" style="width:${t.toFixed(2)}%"></span>
    </div>
    <div class="split-legend">
      <span><i class="dot treated"></i>${fmt(treated)} treated</span>
      <span><i class="dot untreated"></i>${fmt(untreated)} untreated</span>
    </div>
  </div>`;
}

function row(label, a, b, note = "", fmtFn = fmt) {
  const d = rel(a, b);
  return `<tr>
    <td>${esc(label)}${note ? `<span class="small muted"> ${esc(note)}</span>` : ""}</td>
    <td>${fmtFn(a)}</td>
    <td class="num">${fmtFn(b)}</td>
    <td class="${d != null && d > 0 ? "" : "dim"}">${d == null ? "—" : changePct(d)}</td>
  </tr>`;
}

export async function mount(root) {
  root.innerHTML = `<div class="wrap"><header class="sec-head">
    <p class="micro">Overview</p><h1>Loading the current-state brief…</h1></header></div>`;

  Object.assign(S, await loadJSON("platform/summary.json"));

  const y21 = S.snapshot["2021"], y30 = S.snapshot["2030"];
  const ipv21 = y21.ipv_linked, ipv30 = y30.ipv_linked;
  const dx21 = y21.diagnosis, dx30 = y30.diagnosis;
  const f = S.facilities, a = S.access, p = S.priority;

  root.innerHTML = `<div class="wrap">
    ${sectionHead(
      "Overview · Nairobi County",
      `${fmt(a.people_per_specialist_2030)} people per specialist mental-health facility by 2030`,
      `Nairobi's population reaches <b>${fmt(ipv30.population)}</b> by 2030, and
       <b>${fmt(ipv30.burden)}</b> women are living with mental-health-linked IPV burden — of whom
       <b>${fmt(ipv30.untreated)}</b> are untreated at today's coverage. Against that, the county has
       <b>${f.specialist}</b> facilities that pass a defensibility check for specialist mental-health care.`
    )}

    <div class="kpis">
      ${kpi("Population · 2030", fmt(ipv30.population), `${fmt(ipv21.population)} in 2021 · ${changePct(rel(ipv21.population, ipv30.population))}`)}
      ${kpi("Women 15–49 · 2030", fmt(ipv30.women_15_49), `the IPV-linked denominator · ${changePct(rel(ipv21.women_15_49, ipv30.women_15_49))}`)}
      ${kpi("IPV-linked burden · 2030", fmt(ipv30.burden), `mental-health-<i>linked</i> proxy, women only · ${changePct(S.change_2021_2030.ipv_burden_pct)}`, "gold")}
      ${kpi("Untreated · 2030", fmt(ipv30.untreated), `of ${fmt(ipv30.burden)} in need · ${pct(ipv30.coverage_pct / 100, 1)} covered today`, "red")}
      ${kpi("Specialist facilities", fmt(f.specialist), `${f.broad} broad-MH points · ${fmt(f.total_in_bbox)} facilities in the OSM extract`)}
      ${kpi("People per specialist", fmt(a.people_per_specialist_2030), `${fmt(a.people_per_specialist_2021)} in 2021 · ${a.specialist_per_100k_2030} per 100,000`, "red")}
    </div>

    <p class="small muted" style="margin:12px 0 0">
      "IPV-linked" counts women 15–49 on a mental-health-linked intimate-partner-violence surface. It is a
      proxy for a care need, not a diagnosis, and male IPV is not measured — so no male burden is shown.
    </p>

    <h2 class="sec">Current state against 2030</h2>
    <div class="table-scroll">
      <table class="data">
        <thead><tr>
          <th scope="col">Measure</th><th scope="col">2021</th><th scope="col">2030</th><th scope="col">Change</th>
        </tr></thead>
        <tbody>
          ${row("Population", ipv21.population, ipv30.population)}
          ${row("Women 15–49", ipv21.women_15_49, ipv30.women_15_49)}
          ${row("Men 15–49", ipv21.men_15_49, ipv30.men_15_49)}
          ${row("IPV-linked burden", ipv21.burden, ipv30.burden, "(women)")}
          ${row("IPV-linked treated", ipv21.treated, ipv30.treated, `(${pct(ipv30.coverage_pct / 100, 1)} coverage)`)}
          ${row("IPV-linked untreated", ipv21.untreated, ipv30.untreated)}
          ${row("Diagnosis burden", dx21.burden, dx30.burden, "(women + men)")}
          ${row("Diagnosis treated", dx21.treated, dx30.treated, `(${pct(dx30.coverage_pct / 100, 1)} coverage)`)}
          ${row("Diagnosis untreated", dx21.untreated, dx30.untreated)}
        </tbody>
      </table>
    </div>
    <p class="small muted">
      Diagnosis burden sits far below the IPV-linked surface because it counts only depression and anxiety
      recorded at KDHS 2022 diagnosis rates — a measure of care contact as much as of need.
    </p>

    <div class="grid2" style="margin-top:26px">
      <section class="panel">
        <h3 class="sec" style="margin-top:0">Treated against untreated · 2030</h3>
        ${splitBar("IPV-linked (women)", ipv30.burden, ipv30.treated, ipv30.untreated, ipv30.coverage_pct)}
        ${splitBar("Diagnosis (women + men)", dx30.burden, dx30.treated, dx30.untreated, dx30.coverage_pct)}
        <p class="small muted" style="margin:12px 0 0">
          Coverage is the KDHS 2022 treatment rate held constant: ${pct(S.rates.women_treat_pct / 100, 1)} of women and
          ${pct(S.rates.men_treat_pct / 100, 1)} of men in need are treated. The platform does not assume that rate improves.
        </p>
      </section>

      <section class="panel">
        <h3 class="sec" style="margin-top:0">Where the need concentrates</h3>
        <div class="statrow"><span>Priority cells</span><b>${p.n_cells}</b></div>
        <div class="statrow"><span>Untreated in those cells · 2030</span><b>${fmt(Math.round(p.untreated_2030_in_priority_cells))}</b></div>
        <div class="statrow"><span>Share of the county's untreated burden</span><b class="gold">${pct(p.share_of_city_untreated_2030, 1)}</b></div>
        <div class="statrow"><span>Median straight-line km to a specialist</span><b>${fmt(a.median_d_spec_km, 1)}</b></div>
        <div class="statrow"><span>Median, weighted by population</span><b>${fmt(a.pop_weighted_median_d_spec_km, 1)}</b></div>
        <div class="statrow"><span>2030 population more than 3 km away</span><b>${pct(a.share_pop_2030_gt_3km_specialist, 1)}</b></div>
        <p class="small muted" style="margin:12px 0 0">
          ${p.n_cells} of ${a.cells} grid cells hold half of the county's untreated 2030 burden. The full rule is on the
          <a href="#/planning">planning</a> section; the cells themselves are on the <a href="#/map?lens=priority">map</a>.
        </p>
      </section>
    </div>

    <h2 class="sec">Read this before quoting a number</h2>
    <ul class="caveats">
      ${(S.platform_caveats ?? []).map((c) => `<li>${esc(c)}</li>`).join("")}
      ${(S.caveats ?? []).slice(0, 3).map((c) => `<li>${esc(c)}</li>`).join("")}
    </ul>

    <div class="controls">
      <a class="btn primary" href="#/map?lens=priority">Open the priority map</a>
      <a class="btn" href="#/areas">Rank areas</a>
      <a class="btn" href="#/planning">Plan coverage</a>
      <a class="btn" href="#/methods">Methods and limits</a>
    </div>
  </div>`;
}