// Forecast — 2021–2030 city totals per surface, as a hand-rolled SVG chart plus a
// per-year table and a client-side CSV. Reads only platform/summary.json.

import { loadJSON, $, fmt, pct, esc, downloadCSV, sectionHead } from "./util.js";

const SERIES = [
  { key: "ipv_linked", color: "#f0716a", label: "IPV-linked burden" },
  { key: "diagnosis", color: "#e8c05a", label: "Diagnosis burden" },
];

const W = 780, H = 330;
const PAD = { l: 66, r: 16, t: 16, b: 40 };
const CW = W - PAD.l - PAD.r, CH = H - PAD.t - PAD.b;

/** Round tick step for a 0..max axis, ~5 ticks. */
function tickStep(max) {
  const raw = max / 5;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const n = raw / mag;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * mag;
}

export async function mount(root) {
  root.innerHTML = `<div class="wrap"><header class="sec-head">
    <p class="micro">Forecast</p><h1>Loading the forecast…</h1></header></div>`;

  const S = await loadJSON("platform/summary.json");
  const years = S.years;
  const ipv = S.totals.ipv_linked;
  const dx = S.totals.diagnosis;
  const by = (arr) => Object.fromEntries(arr.map((r) => [r.year, r]));
  const I = by(ipv), D = by(dx);
  const maxV = Math.max(...ipv.map((r) => r.burden), ...dx.map((r) => r.burden));
  const step = tickStep(maxV * 1.06);
  const top = Math.ceil((maxV * 1.06) / step) * step;

  const x = (yr) => PAD.l + ((yr - years[0]) / (years[years.length - 1] - years[0])) * CW;
  const y = (v) => PAD.t + CH - (v / top) * CH;

  const line = (rows) => rows.map((r, i) => `${i ? "L" : "M"}${x(r.year).toFixed(1)},${y(r.burden).toFixed(1)}`).join(" ");
  const ticks = [];
  for (let v = 0; v <= top + 1e-9; v += step) ticks.push(v);

  const svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"
      aria-label="IPV-linked and diagnosis burden, Nairobi, ${years[0]} to ${years[years.length - 1]}">
    ${ticks.map((v) => `<line class="grid-line" x1="${PAD.l}" x2="${W - PAD.r}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}"/>
      <text class="axis-label" x="${PAD.l - 8}" y="${(y(v) + 3.5).toFixed(1)}" text-anchor="end">${fmt(v)}</text>`).join("")}
    ${years.map((yr) => `<text class="axis-label" x="${x(yr).toFixed(1)}" y="${H - PAD.b + 17}" text-anchor="middle">${yr}</text>`).join("")}
    <path d="${line(ipv)}" fill="none" stroke="${SERIES[0].color}" stroke-width="2.2" stroke-linejoin="round"/>
    <path d="${line(dx)}" fill="none" stroke="${SERIES[1].color}" stroke-width="2.2" stroke-linejoin="round"/>
    ${ipv.map((r) => `<circle class="point" data-surface="ipv_linked" data-year="${r.year}" data-v="${r.burden}" cx="${x(r.year).toFixed(1)}" cy="${y(r.burden).toFixed(1)}" r="3" fill="${SERIES[0].color}"/>`).join("")}
    ${dx.map((r) => `<circle class="point" data-surface="diagnosis" data-year="${r.year}" data-v="${r.burden}" cx="${x(r.year).toFixed(1)}" cy="${y(r.burden).toFixed(1)}" r="3" fill="${SERIES[1].color}"/>`).join("")}
    <g id="fc-cursor" style="display:none">
      <line x1="0" x2="0" y1="${PAD.t}" y2="${PAD.t + CH}" stroke="#5d7086" stroke-width="1" stroke-dasharray="3 3"/>
      <circle id="fc-dot-ipv" r="4.5" fill="none" stroke="${SERIES[0].color}" stroke-width="2"/>
      <circle id="fc-dot-dx" r="4.5" fill="none" stroke="${SERIES[1].color}" stroke-width="2"/>
    </g>
    ${years.map((yr) => `<rect class="hit" data-year="${yr}" x="${(x(yr) - CW / (years.length - 1) / 2).toFixed(1)}"
      y="${PAD.t}" width="${(CW / (years.length - 1)).toFixed(1)}" height="${CH}" fill="transparent"/>`).join("")}
  </svg>`;

  const rowsHTML = years.map((yr) => {
    const i = I[yr], d = D[yr];
    return `<tr data-year="${yr}">
      <td>${yr}</td>
      <td class="num">${fmt(i.burden)}</td>
      <td>${fmt(d.burden)}</td>
      <td>${fmt(i.treated)}</td>
      <td class="dim">${fmt(i.untreated)}</td>
      <td>${fmt(d.treated)}</td>
      <td class="dim">${fmt(d.untreated)}</td>
    </tr>`;
  }).join("");

  const acc = S.accuracy;
  const accRows = [...acc.by_backtest_model]
    .sort((a, b) => a.backtest.localeCompare(b.backtest) || a.mean_wmape - b.mean_wmape)
    .map((r) => {
      const best = r.backtest === acc.best.backtest && r.model === acc.best.model;
      return `<tr${best ? ' class="best"' : ""}>
        <td>${esc(r.backtest.replace("_", " · "))}</td>
        <td>${esc(r.model)}</td>
        <td class="num">${(r.mean_wmape * 100).toFixed(2)}%</td>
        <td>${(r.mean_mape * 100).toFixed(2)}%</td>
        <td>${r.mean_r2.toFixed(4)}</td>
      </tr>`;
    }).join("");

  const rec = S.reconciliation;
  root.innerHTML = `<div class="wrap">
    ${sectionHead(
      "Forecast · 2021–2030",
      `Untreated IPV-linked burden grows from ${fmt(ipv[0].untreated)} to ${fmt(ipv[ipv.length - 1].untreated)}`,
      `The forecast multiplies a fixed 2022 rate by a forecast population — it is <b>constructed</b>, not a fitted
       mental-health time series, because no observed Kenya mental-health series exists. Read the shape as demand
       driven by population, and nothing more.`
    )}

    <section class="panel">
      <div class="fc-legend">
        ${SERIES.map((s) => `<span><i class="dot" style="background:${s.color}"></i>${esc(s.label)}</span>`).join("")}
        <span class="small muted">people in need, city total</span>
      </div>
      <div class="chart-wrap" tabindex="0" role="application"
           aria-label="Burden chart. Use the left and right arrow keys to read a year.">
        ${svg}
        <div id="fc-tip" class="chart-tip" hidden></div>
      </div>
      <p id="fc-readout" class="fc-readout" aria-live="polite"></p>
    </section>

    <div class="controls">
      <button class="btn" id="fc-csv" type="button">Download CSV</button>
      <span class="small muted">
        Columns: year, ipv_linked, diagnosis, treated, untreated — treated and untreated are the IPV-linked
        (women-only) surface; the table below also shows the diagnosis split.
      </span>
    </div>

    <h2 class="sec">Year by year</h2>
    <div class="table-scroll">
      <table class="data">
        <thead><tr>
          <th scope="col">Year</th>
          <th scope="col">IPV-linked</th>
          <th scope="col">Diagnosis</th>
          <th scope="col">IPV treated</th>
          <th scope="col">IPV untreated</th>
          <th scope="col">Dx treated</th>
          <th scope="col">Dx untreated</th>
        </tr></thead>
        <tbody>${rowsHTML}</tbody>
      </table>
    </div>

    <h2 class="sec">How accurate is the population forecast behind this?</h2>
    <div class="table-scroll">
      <table class="data">
        <thead><tr>
          <th scope="col">Backtest window</th><th scope="col">Model</th>
          <th scope="col">Mean wMAPE</th><th scope="col">Mean MAPE</th><th scope="col">Mean R²</th>
        </tr></thead>
        <tbody>${accRows}</tbody>
      </table>
    </div>
    <p class="small muted">
      <b>${esc(acc.note)}</b> ${esc(acc.scope)}. Best: ${esc(acc.best.model)} at
      ${(acc.best.mean_wmape * 100).toFixed(2)}% weighted error over a ${acc.best.horizons}-year horizon.
    </p>

    <h2 class="sec">Arithmetic check</h2>
    <p class="small muted">
      The city totals above are the sum of the per-cell forecast, not the model's own output. They reconcile to
      ${rec.ipv_linked.max_abs_diff_burden.toFixed(1)} people on IPV-linked burden and
      ${rec.ipv_linked.max_abs_diff_treated.toFixed(1)} on treated — rounding in the cell grid, nothing else.
    </p>
  </div>`;

  // ---- chart interaction ----
  const wrap = $(".chart-wrap", root);
  const tip = $("#fc-tip", root);
  const readout = $("#fc-readout", root);
  const cursor = $("#fc-cursor", root);
  const dotI = $("#fc-dot-ipv", root);
  const dotD = $("#fc-dot-dx", root);
  let active = years[years.length - 1];   // a YEAR, not an index

  function show(yr) {
    const i = I[yr], d = D[yr];
    if (!i || !d) return;
    active = yr;
    const px = x(yr), py = y(i.burden), pd = y(d.burden);
    cursor.style.display = "";
    cursor.querySelector("line").setAttribute("x1", px);
    cursor.querySelector("line").setAttribute("x2", px);
    dotI.setAttribute("cx", px); dotI.setAttribute("cy", py);
    dotD.setAttribute("cx", px); dotD.setAttribute("cy", pd);
    readout.textContent = `${yr} · IPV-linked ${fmt(i.burden)} in need, ${fmt(i.untreated)} untreated · `
      + `diagnosis ${fmt(d.burden)} in need, ${fmt(d.untreated)} untreated`;
    const r = wrap.getBoundingClientRect();
    const sx = r.width / W;
    tip.innerHTML = `<b>${yr}</b>
      <span><i class="dot" style="background:${SERIES[0].color}"></i>${fmt(i.burden)}</span>
      <span><i class="dot" style="background:${SERIES[1].color}"></i>${fmt(d.burden)}</span>`;
    tip.hidden = false;
    const tw = tip.offsetWidth || 120;
    tip.style.left = `${Math.min(Math.max(px * sx - tw / 2, 4), r.width - tw - 4)}px`;
    tip.style.top = `${Math.max(py, pd) * sx + 8}px`;
  }

  for (const hit of wrap.querySelectorAll("rect.hit")) {
    hit.addEventListener("mouseenter", () => show(+hit.dataset.year));
    hit.addEventListener("focus", () => show(+hit.dataset.year));
  }
  wrap.addEventListener("mouseleave", () => { tip.hidden = true; });
  wrap.addEventListener("keydown", (e) => {
    const k = e.key;
    if (k === "ArrowLeft" || k === "ArrowRight" || k === "Home" || k === "End") {
      e.preventDefault();
      const next = k === "Home" ? 0 : k === "End" ? years.length - 1
        : Math.min(years.length - 1, Math.max(0, years.indexOf(active) + (k === "ArrowRight" ? 1 : -1)));
      show(years[next]);
    }
  });
  show(active);

  // ---- CSV ----
  $("#fc-csv", root).onclick = () => {
    const rows = [["year", "ipv_linked", "diagnosis", "treated", "untreated"]];
    for (const yr of years) {
      rows.push([yr, Math.round(I[yr].burden), Math.round(D[yr].burden),
        Math.round(I[yr].treated), Math.round(I[yr].untreated)]);
    }
    downloadCSV("nairobi-mh-forecast-2021-2030.csv", rows);
  };
}