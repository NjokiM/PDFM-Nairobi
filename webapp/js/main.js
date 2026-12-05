// pdfm-nbo — boot the map, lenses, year slider, KPIs, legend, info card.

import { makeProjection } from "./geo.js";
import { MapView } from "./map.js";

const $ = (s) => document.querySelector(s);
const loadJSON = async (n) => (await fetch(`data/${n}`)).json();
const fmt = (v, d = 0) => (v == null ? "—" : v.toLocaleString("en-GB", { maximumFractionDigits: d }));

// ---- colour ramps (dark -> gold -> hot, in the kenyaciv palette) ----
const RAMP_WARM = ["#12202e", "#1d3a52", "#2a5a78", "#3e7f8f", "#7ba86a", "#d9a93a", "#f0716a", "#e33b5f"];
const RAMP_GOLD = ["#0f1c29", "#25344a", "#3d4a5e", "#6a6a52", "#b98f2e", "#e8c05a", "#f2dfa6"];
const RAMP_COOL = ["#101b28", "#1c2c44", "#274468", "#33618e", "#4f83b8", "#8fb4d9", "#d7e6f2"];

function rampColor(ramp, t) {  // t in [0,1]
  t = Math.max(0, Math.min(1, t));
  const i = Math.min(ramp.length - 2, Math.floor(t * (ramp.length - 1)));
  const f = t * (ramp.length - 1) - i;
  const hex = (c) => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)];
  const [a, b] = [hex(ramp[i]), hex(ramp[i + 1])];
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}

// ---- lens catalogue ----
const LENSES = [
  { id: "ipv_prev", name: "IPV prevalence", icon: "◈", ramp: RAMP_WARM,
    note: "Geostatistical surface (binomial spatial GLMM, gpboost), KDHS 2022. Range 79 km.",
    get: (c) => c.prev, unit: "%", scale: (v) => v * 100, fmt: (v) => fmt(v * 100, 1) + "%" },
  { id: "ipv_burden", name: "IPV-linked burden", icon: "◆", ramp: RAMP_WARM, surface: "ipv_linked",
    note: "Women + men affected, ipv-linked surface, per forecast year.", unit: "people", isYear: true },
  { id: "mh_diagnosis", name: "Diagnosis burden", icon: "❤", ramp: RAMP_GOLD, surface: "diagnosis",
    note: "Depression/anxiety burden at KDHS 2022 diagnosis rates (Table 14.6C) applied to forecast population.", unit: "people", isYear: true },
  { id: "population", name: "Population", icon: "◉", ramp: RAMP_COOL,
    note: "WorldPop 1 km annual 2000–2020; 2021–2030 = PDTimesFM forecast.", unit: "people", isYear: true },
  { id: "evidence", name: "Distance to evidence", icon: "◇", ramp: RAMP_GOLD,
    note: "Distance from each cell to the nearest surveyed DHS cluster. Far cells lean on spatial smoothing alone.",
    get: (c) => c.near_km, unit: "km", fmt: (v) => fmt(v, 1) + " km" },
];

async function main() {
  const [cellsDoc, burdenDoc, facilitiesDoc, countiesDoc, metricsDoc, fit, adminDoc] = await Promise.all([
    loadJSON("cells.json"), loadJSON("burden.json"), loadJSON("facilities.json"),
    loadJSON("counties.json"), loadJSON("metrics.json"), loadJSON("fit.json"),
    loadJSON("nairobi_admin.json").catch(() => ({ features: [] })),
  ]);
  const cells = cellsDoc.cells;
  const series = burdenDoc.series;

  const proj = makeProjection({});
  const view = new MapView($("#map"), proj);
  view.setFacilities(facilitiesDoc);
  // County + sub-county (+ ward) frame from stage 22 — county outline, sub-county
  // lines, wards only when zoomed. Without it the cells float on empty axes.
  view.setBoundaries(adminDoc.features ?? []);
  view.onPick = (c) => selectCell(c);

  let year = 2030;
  let lens = LENSES[1];

  // ---- DHS clusters for the evidence layer (Nairobi only, from cells? use counties none) ----
  // clusters come with the facilities doc? no — skip; use empty until provided.
  view.setClusters([]);

  // ---- value lookup per lens+year ----
  function cellValue(c) {
    if (lens.isYear) {
      if (lens.id === "population") {
        const t = Math.min(1, Math.max(0, (year - 2020) / 10));
        return c.pop2020 * (1 - t) + c.pop2030 * t;
      }
      const s = series[c.id]?.[lens.surface];
      return s ? s[year] ?? s[String(year)] ?? null : null;
    }
    return lens.get(c);
  }

  function paint() {
    const list = Object.entries(cells).map(([id, c]) => ({ id, ...c, value: cellValue({ id, ...c }) }));
    const vals = list.map((c) => c.value).filter((v) => v != null);
    const vmin = Math.min(...vals), vmax = Math.max(...vals);
    // Colour is clipped to the 2nd-98th percentile. A handful of extreme cells
    // (one cell hits 74.9% prevalence) would otherwise flatten the whole surface
    // into a single shade; the legend prints the clipped and the true range.
    const sorted = [...vals].sort((a, b) => a - b);
    const q = (pct) => sorted[Math.min(sorted.length - 1,
      Math.max(0, Math.round((sorted.length - 1) * pct)))] ?? 0;
    const lo = q(0.02), hi = q(0.98);
    for (const c of list) {
      const f = (c.value - lo) / (hi - lo || 1);
      c.color = c.value == null || !vals.length
        ? "#1b2836"
        : rampColor(lens.ramp, Math.min(1, Math.max(0, f)));
    }
    view.setCells(list);
    view.draw();
    renderLegend(lo, hi, vals, vmin, vmax);
    renderKpis(list);
    $("#yearbar").style.opacity = lens.isYear ? 1 : 0.35;
    $("#year-slider").disabled = !lens.isYear;
  }

  function renderLegend(vmin, vmax, vals, rawMin, rawMax) {
    $("#legend-title").textContent = lens.name;
    const body = $("#legend-body");
    body.innerHTML = "";
    const ramp = document.createElement("div");
    ramp.className = "lg-ramp";
    ramp.innerHTML = lens.ramp.map((c) => `<span style="background:${c}"></span>`).join("");
    body.appendChild(ramp);
    const labels = document.createElement("div");
    labels.className = "lg-labels";
    const f = lens.fmt ?? ((v) => fmt(v));
    const [a, b] = lens.scale ? [vmin * 100, vmax * 100] : [vmin, vmax];
    labels.innerHTML = `<span>${fmt(a, a < 10 ? 1 : 0)}</span><span>${fmt(b, b < 10 ? 1 : 0)} ${lens.unit}</span>`;
    body.appendChild(labels);
    $("#legend-note").textContent = lens.note + (lens.isYear ? ` Year ${year}.` : "");
    let note = ` n=${vals.length} cells with data; unknown cells drawn dark.`;
    if (rawMin != null && (Math.abs(rawMin - vmin) > 1e-9 || Math.abs(rawMax - vmax) > 1e-9)) {
      const sc = lens.scale ? 100 : 1;
      note += ` Colour spans the 2nd-98th percentile (${fmt(vmin * sc, 1)}-${fmt(vmax * sc, 1)});`
        + ` full range ${fmt(rawMin * sc, 1)}-${fmt(rawMax * sc, 1)} ${lens.unit}.`;
    }
    $("#legend-note").textContent += note;
  }

  function renderKpis(list) {
    const withV = list.filter((c) => c.value != null);
    const total = withV.reduce((s, c) => s + c.value, 0);
    const avg = withV.length ? total / withV.length : 0;
    const kpis = lens.id === "population"
      ? [["i", "Σ"], ["b", `${fmt(total)} people`]]
      : lens.id === "evidence"
        ? [["i", "⌀"], ["b", `${fmt(avg, 1)} km`]]
        : lens.id === "ipv_prev"
          ? [["i", "⌀"], ["b", `${fmt(avg * 100, 1)}% prevalence`]]
          : [["i", "Σ"], ["b", `${fmt(total)} people`], ["i", "⌀"], ["b", `${fmt(avg, 1)}/cell`]];
    const wrap = $("#kpis");
    wrap.innerHTML = "";
    wrap.appendChild(document.createElement("span")).className = "kpi";
    wrap.innerHTML = `<span class="kpi"><i>${kpis[0][1]}</i><b>${kpis[1][1]}</b></span>` +
      kpis.slice(2).map(([t, v]) => `<span class="kpi"><${t === "b" ? "b" : "i"}>${v}</${t === "b" ? "b" : "i"}></span>`).join("");
    wrap.insertAdjacentHTML("beforeend", `<span class="kpi"><i>⦿</i><b>${year}</b></span>`);
  }

  // ---- toolbar ----
  const tb = $("#toolbar");
  LENSES.forEach((l, i) => {
    const b = document.createElement("button");
    b.className = "tb-item";
    b.innerHTML = `<i>${l.icon}</i>${l.name}`;
    b.onclick = () => setLens(l);
    b.dataset.id = l.id;
    tb.appendChild(b);
  });
  function setLens(l) {
    lens = l;
    document.querySelectorAll(".tb-item").forEach((b) => b.classList.toggle("active", b.dataset.id === l.id));
    history.replaceState(null, "", `#${l.id}`);
    paint();
  }

  // ---- year slider ----
  $("#year-slider").oninput = (e) => { year = +e.target.value; $("#year-label").textContent = year; paint(); };
  let playTimer = null;
  $("#year-play").onclick = () => {
    if (playTimer) { clearInterval(playTimer); playTimer = null; $("#year-play").textContent = "▶"; return; }
    $("#year-play").textContent = "⏸";
    playTimer = setInterval(() => {
      year = year >= 2030 ? 2021 : year + 1;
      $("#year-slider").value = year; $("#year-label").textContent = year; paint();
    }, 600);
  };

  // ---- info card ----
  let selected = null;
  function selectCell(c) {
    selected = c?.id ?? null;
    view.setSelected(selected);
    $("#info").hidden = !c;
    if (!c) { view.draw(); return; }
    const d = cells[c.id];
    $("#info-title").textContent = `Cell ${c.id}`;
    $("#info-sub").textContent = `${d.lat.toFixed(4)}°S, ${d.lon.toFixed(3)}°E · ${d.n1km}×1 km cells · ${fmt(d.near_km, 1)} km from evidence`;
    // sparkline: total burden per year (both surfaces)
    const s1 = series[c.id]?.ipv_linked ?? {}, s2 = series[c.id]?.diagnosis ?? {};
    const years = Array.from({ length: 10 }, (_, i) => 2021 + i);
    const v1 = years.map((y) => s1[y] ?? s1[String(y)] ?? 0), v2 = years.map((y) => s2[y] ?? s2[String(y)] ?? 0);
    const all = [...v1, ...v2];
    const vmax = Math.max(...all, 1);
    const svg = $("#spark");
    const W = 280, H = 90, P = 6;
    const pt = (v, i) => `${P + (i / (years.length - 1)) * (W - 2 * P)},${H - P - (v / vmax) * (H - 2 * P)}`;
    const path = (v) => v.map((vv, i) => `${i ? "L" : "M"}${pt(vv, i)}`).join(" ");
    svg.innerHTML =
      `<path d="${path(v1)}" fill="none" stroke="#f0716a" stroke-width="2"/>` +
      `<path d="${path(v2)}" fill="none" stroke="#e8c05a" stroke-width="2"/>` +
      years.map((y, i) => y % 3 === 1 ? `<text x="${pt(0, i).split(",")[0]}" y="${H - 1}" font-size="7" fill="#6e7d8d" text-anchor="middle">${y}</text>` : "").join("");
    const rows = [
      ["IPV prevalence", `${fmt(d.prev * 100, 1)}%`],
      [`IPV burden ${year}`, fmt(s1[year] ?? s1[String(year)])],
      [`Diagnosis burden ${year}`, fmt(s2[year] ?? s2[String(year)])],
      [`Population ${year}`, fmt(d.pop2020 * (1 - Math.min(1, (year - 2020) / 10)) + d.pop2030 * Math.min(1, (year - 2020) / 10))],
      ["Burden 2020 → 2030", `${fmt(d.burden2020)} → ${fmt(d.burden2030)}`],
    ];
    $("#info-rows").innerHTML = rows.map(([k, v]) => `<div class="ir-row"><span>${k}</span><span>${v}</span></div>`).join("");
    $("#info-note").textContent = "Red: ipv-linked burden. Gold: diagnosis burden (people). Both scaled to the cell's own max.";
    view.draw();
  }
  $("#info-close").onclick = () => selectCell(null);

  // ---- layers menu ----
  $("#ov-facilities").onchange = (e) => { view.showFacilities = e.target.checked; view.draw(); };
  $("#ov-dhs").onchange = (e) => { view.showClusters = e.target.checked; view.draw(); };
  $("#ov-grid").onchange = (e) => { view.showGrid = e.target.checked; view.draw(); };

  // ---- zoom buttons + keyboard ----
  $("#zoom-in").onclick = () => { proj.zoomBy(1.3, proj.w / 2, proj.h / 2); view.draw(); };
  $("#zoom-out").onclick = () => { proj.zoomBy(0.75, proj.w / 2, proj.h / 2); view.draw(); };
  $("#zoom-home").onclick = () => { proj.reset(); view.draw(); };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { $("#info").hidden = true; $("#help").hidden = true; $("#methods").hidden = true; selectCell(null); }
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "0") { proj.reset(); view.draw(); }
    if (e.key === "+" || e.key === "=") { proj.zoomBy(1.3, proj.w / 2, proj.h / 2); view.draw(); }
    if (e.key === "-") { proj.zoomBy(0.75, proj.w / 2, proj.h / 2); view.draw(); }
    if (e.key === " ") { e.preventDefault(); $("#year-play").click(); }
    const n = +e.key;
    if (n >= 1 && n <= LENSES.length) setLens(LENSES[n - 1]);
  });

  // ---- help / methods ----
  $("#btn-help").onclick = () => { $("#help").hidden = !$("#help").hidden; };
  $("#help-close").onclick = () => { $("#help").hidden = true; };
  $("#btn-methods").onclick = () => { renderMethods(); $("#methods").hidden = false; };
  $("#methods-close").onclick = () => { $("#methods").hidden = true; };

  function renderMethods() {
    const m = metricsDoc.rows ?? [];
    const bts = [...new Set(m.map((r) => r.backtest ?? r.window ?? ""))];
    const models = [...new Set(m.map((r) => r.model))];
    const tbl = models.map((mo) => {
      const row = bts.map((bt) => {
        const r = m.find((x) => x.model === mo && (x.backtest ?? x.window) === bt);
        return `<td>${r ? (r.wmape ?? r.wMAPE ?? r.mape ?? "—") : "—"}</td>`;
      }).join("");
      return `<tr><td>${mo}</td>${row}</tr>`;
    }).join("");
    $("#methods-body").innerHTML = `
      <h3>Embeddings</h3>
      <p>Google's official PDFM embeddings cover 17 countries and Kenya is not one of them
      (research access form open). This project rebuilds the PDFM recipe for Kenya:
      ${fit.n_clusters} DHS cluster locations, 330-d features (128 trends / 128 maps / 74 weather),
      GraphSAGE masked-feature reconstruction, 400 epochs. Held-out probes: population R² 0.87,
      elevation 0.93, nightlights 0.78.</p>
      <h3>Forecasting</h3>
      <p>TimesFM 1.0-200m on annual WorldPop population 2000–2020, corrected by a LightGBM
      adapter on [TimesFM forecast + embeddings] — the PDFM paper §3.5 recipe. Backtests A (2011–15)
      and B (2016–20):</p>
      <table><tr><th>model</th>${bts.map((b) => `<th>${b}</th>`).join("")}</tr>${tbl}</table>
      <h3>IPV surface</h3>
      <p>Binomial GLMM with exponential spatial field, gpboost Laplace approximation (pure Python
      replacement for PrevMap MCML). σ²=${fit.gp_var.toFixed(3)}, range=${fit.gp_range_km.toFixed(0)} km
      (interior optimum on a 6-point profile). ${fit.n_cases} cases / ${fit.n_women} women in
      ${fit.n_clusters} clusters; median 9 women/cluster is the noise floor.</p>
      <h3>Caveats</h3>
      <p>IPV prevalence is a mental-health-<i>linked</i> proxy, not diagnosed depression. Diagnosis
      rates conflate prevalence with healthcare access. County treatment rates suppressed (&lt;25
      cases) fall back to national-urban rates (women 27.8%, men 20.4%). Travel/access figures are
      straight-line, not routed.</p>`;
  }

  // ---- boot ----
  const hash = location.hash.slice(1);
  setLens(LENSES.find((l) => l.id === hash) ?? LENSES[0]);
  window.addEventListener("resize", () => view.draw());
}

main().catch((err) => {
  document.body.insertAdjacentHTML("beforeend", `<div style="position:fixed;inset:auto 0 0 0;background:#3a1620;color:#f0716a;padding:10px;font:12px monospace;z-index:99">${err.message}</div>`);
  console.error(err);
});
