// Map section: canvas map, lenses, year slider, KPIs, legend, info card.
// Mounted once by the router when #/map is first shown.

import { makeProjection } from "./geo.js";
import { MapView } from "./map.js";
import { $, fmt, loadJSON } from "./util.js";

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
// `surface` + `isYear` -> per-year series; `get` -> a static per-cell value.
const LENSES = [
  { id: "ipv_prev", name: "IPV prevalence", icon: "◈", ramp: RAMP_WARM,
    note: "Geostatistical surface (binomial spatial GLMM, gpboost), KDHS 2022. Women 15-49.",
    get: (c) => c.prev, unit: "%", scale: (v) => v * 100, fmt: (v) => fmt(v * 100, 1) + "%" },
  { id: "ipv_burden", name: "IPV-linked burden", icon: "◆", ramp: RAMP_WARM, surface: "ipv_linked",
    note: "Women affected on the IPV-linked surface — a mental-health-linked proxy, not depression. Per forecast year.",
    unit: "people", isYear: true },
  { id: "mh_diagnosis", name: "Diagnosis burden", icon: "❤", ramp: RAMP_GOLD, surface: "diagnosis",
    note: "Depression/anxiety burden at KDHS 2022 diagnosis rates (Table 14.6C) applied to forecast population.",
    unit: "people", isYear: true },
  { id: "population", name: "Population", icon: "◉", ramp: RAMP_COOL,
    note: "WorldPop 1 km annual 2000–2020; 2021–2030 = PDTimesFM forecast.",
    unit: "people", isYear: true },
  { id: "evidence", name: "Distance to evidence", icon: "◇", ramp: RAMP_GOLD,
    note: "Distance from each cell to the nearest surveyed DHS cluster. Far cells lean on spatial smoothing alone.",
    get: (c) => c.near_km, unit: "km", fmt: (v) => fmt(v, 1) + " km" },
  // ---- planning lenses (stage-22 platform bundle) ----
  { id: "access", name: "Distance to care", icon: "⇢", ramp: RAMP_WARM,
    note: "Straight-line km to the nearest specialist mental-health facility (T1 psychiatry or T2 psychotherapy)."
      + " Straight-line is a floor, not travel time: real journeys are longer.",
    get: (c) => c.d_spec_km, unit: "km", fmt: (v) => fmt(v, 1) + " km" },
  { id: "untreated", name: "Untreated cases", icon: "⊘", ramp: RAMP_WARM,
    note: "Women in need on the IPV-linked surface, minus those treated. This is the gap the priority rule ranks.",
    unit: "people", isYear: true, kind: "untreated" },
  { id: "priority", name: "Priority cells", icon: "★", ramp: ["#1b2836", "#e33b5f"], kind: "priority",
    note: "Flagged when a cell is in the top quartile of untreated burden AND more than 3 km straight-line from a specialist facility.",
    unit: "flag" },
];

let ctx = null;   // { cells, summary, view, proj, lens, ... }

export async function initMap(root) {
  const [cellsDoc, facDoc, summary, metricsDoc, fit, adminDoc] = await Promise.all([
    loadJSON("platform/cells.json"), loadJSON("platform/facilities_all.json"),
    loadJSON("platform/summary.json"),
    loadJSON("metrics.json"), loadJSON("fit.json"),
    loadJSON("nairobi_admin.json").catch(() => ({ features: [] })),
  ]);
  const cells = cellsDoc.cells;
  const PRIORITY = new Set(summary.priority.cells);
  const YEAR0 = summary.years[0];

  // Facilities carry a `_spec` flag so one toggle can switch between the five
  // specialist facilities and the wider counselling/psychotherapy layer.
  const facilities = [
    ...facDoc.specialist.map((f) => ({ ...f, _spec: true })),
    ...facDoc.broad.map((f) => ({ ...f, _spec: false })),
  ];

  const proj = makeProjection({});
  const view = new MapView($("#map", root), proj);
  view.setFacilities(facilities);
  // County + sub-county (+ ward) frame — county outline, sub-county lines,
  // wards only when zoomed. Without it the cells float on empty axes.
  view.setBoundaries(adminDoc.features ?? []);
  // Frame on the data, not a hard-coded window. The county reaches 37.09E while
  // the old fixed view stopped at 37.07E, so the map shipped with its east edge
  // cut off and half the canvas empty above.
  {
    let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;
    const grow = (lon, lat) => {
      if (lon < minLon) minLon = lon; if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat; if (lat > maxLat) maxLat = lat;
    };
    for (const c of Object.values(cells)) grow(c.lon, c.lat);
    for (const f of adminDoc.features ?? []) for (const ring of f.rings ?? []) for (const [lon, lat] of ring) grow(lon, lat);
    if (Number.isFinite(minLon)) view.setExtent({ minLon, minLat, maxLon, maxLat });
  }
  view.onPick = (c) => selectCell(c);
  view.setClusters([]);

  let year = 2030;
  let lens = LENSES[1];
  let selected = null;

  // ---- value lookup per lens+year ----
  const yi = () => Math.max(0, Math.min(summary.years.length - 1, year - YEAR0));
  function cellValue(c) {
    if (lens.kind === "priority") return PRIORITY.has(c.id) ? 1 : 0;
    if (lens.kind === "untreated") {
      const b = c.burden?.ipv_linked?.[yi()], t = c.treated?.ipv_linked?.[yi()];
      return b == null || t == null ? null : b - t;
    }
    if (lens.isYear) {
      if (lens.id === "population") return c.pop?.[yi()] ?? null;
      const arr = c.burden?.[lens.surface];
      return arr ? arr[yi()] ?? null : null;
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
    const q = (p) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.round((sorted.length - 1) * p)))] ?? 0;
    const lo = q(0.02), hi = q(0.98);
    for (const c of list) {
      const f = (c.value - lo) / (hi - lo || 1);
      c.color = c.value == null || !vals.length
        ? "#1b2836"
        : rampColor(lens.ramp, Math.min(1, Math.max(0, lens.reverse ? 1 - f : f)));
    }
    view.setCells(list);
    view.draw();
    renderLegend(lo, hi, vals, vmin, vmax);
    renderKpis(list);
    $("#yearbar", root).style.opacity = lens.isYear ? 1 : 0.35;
    $("#year-slider", root).disabled = !lens.isYear;
  }

  function renderLegend(vmin, vmax, vals, rawMin, rawMax) {
    $("#legend-title", root).textContent = lens.name;
    const body = $("#legend-body", root);
    body.innerHTML = "";

    // Priority is a flag, not a gradient: one swatch plus the count.
    if (lens.kind === "priority") {
      const n = vals.filter((v) => v === 1).length;
      body.innerHTML = `<div class="lg-flags"><span class="lg-flag"></span>`
        + `<b>${n}</b> of ${vals.length} cells flagged</div>`;
      $("#legend-note", root).textContent = lens.note
        + ` Threshold: ${fmt(summary.priority.threshold_untreated_2030, 0)} untreated people (75th percentile, 2030).`
        + ` These ${n} cells hold ${fmt(summary.priority.untreated_2030_in_priority_cells, 0)} untreated people —`
        + ` ${fmt(summary.priority.share_of_city_untreated_2030 * 100, 1)}% of the city's 2030 gap.`;
      return;
    }

    const ramp = document.createElement("div");
    ramp.className = "lg-ramp";
    const stops = lens.reverse ? [...lens.ramp].reverse() : lens.ramp;
    ramp.innerHTML = stops.map((c) => `<span style="background:${c}"></span>`).join("");
    body.appendChild(ramp);
    const labels = document.createElement("div");
    labels.className = "lg-labels";
    const [a, b] = lens.scale ? [vmin * 100, vmax * 100] : [vmin, vmax];
    labels.innerHTML = `<span>${fmt(a, a < 10 ? 1 : 0)}</span><span>${fmt(b, b < 10 ? 1 : 0)} ${lens.unit}</span>`;
    body.appendChild(labels);
    $("#legend-note", root).textContent = lens.note + (lens.isYear ? ` Year ${year}.` : "");
    let note = ` n=${vals.length} cells with data; unknown cells drawn dark.`;
    if (rawMin != null && (Math.abs(rawMin - vmin) > 1e-9 || Math.abs(rawMax - vmax) > 1e-9)) {
      const sc = lens.scale ? 100 : 1;
      note += ` Colour spans the 2nd-98th percentile (${fmt(vmin * sc, 1)}-${fmt(vmax * sc, 1)});`
        + ` full range ${fmt(rawMin * sc, 1)}-${fmt(rawMax * sc, 1)} ${lens.unit}.`;
    }
    $("#legend-note", root).textContent += note;
  }

  function renderKpis(list) {
    const withV = list.filter((c) => c.value != null);
    const total = withV.reduce((s, c) => s + c.value, 0);
    const avg = withV.length ? total / withV.length : 0;
    const sortedV = withV.map((c) => c.value).sort((a, b) => a - b);
    const med = sortedV.length ? sortedV[Math.floor((sortedV.length - 1) / 2)] : 0;
    let kpis;
    if (lens.kind === "priority") {
      const n = withV.filter((c) => c.value === 1).length;
      kpis = [["i", "★"], ["b", `${n} priority cells`], ["i", "Σ"], ["b", `${fmt(summary.priority.untreated_2030_in_priority_cells, 0)} untreated`]];
    } else if (lens.id === "population") kpis = [["i", "Σ"], ["b", `${fmt(total)} people`]];
    else if (lens.id === "access") {
      const far = withV.filter((c) => c.value > 3).length;
      kpis = [["i", "⌀"], ["b", `${fmt(med, 1)} km median`], ["i", "≫"], ["b", `${far}/${withV.length} beyond 3 km`]];
    } else if (lens.id === "evidence") kpis = [["i", "⌀"], ["b", `${fmt(avg, 1)} km`]];
    else if (lens.id === "ipv_prev") kpis = [["i", "⌀"], ["b", `${fmt(avg * 100, 1)}% prevalence`]];
    else kpis = [["i", "Σ"], ["b", `${fmt(total)} people`], ["i", "⌀"], ["b", `${fmt(avg, 1)}/cell`]];
    const wrap = $("#map-kpis", root);
    wrap.innerHTML = `<span class="kpi"><i>${kpis[0][1]}</i><b>${kpis[1][1]}</b></span>`
      + kpis.slice(2).map(([t, v]) => `<span class="kpi"><${t === "b" ? "b" : "i"}>${v}</${t === "b" ? "b" : "i"}></span>`).join("")
      + `<span class="kpi"><i>⦿</i><b>${year}</b></span>`;
  }

  // ---- toolbar ----
  const tb = $("#toolbar", root);
  LENSES.forEach((l) => {
    const b = document.createElement("button");
    b.className = "tb-item";
    b.innerHTML = `<i>${l.icon}</i>${l.name}`;
    b.onclick = () => setLens(l);
    b.dataset.id = l.id;
    tb.appendChild(b);
  });

  function setLens(l) {
    lens = l;
    for (const b of root.querySelectorAll(".tb-item")) b.classList.toggle("active", b.dataset.id === l.id);
    history.replaceState(null, "", `#/map?lens=${l.id}`);
    paint();
  }

  // ---- year slider ----
  $("#year-slider", root).oninput = (e) => { year = +e.target.value; $("#year-label", root).textContent = year; paint(); };
  let playTimer = null;
  $("#year-play", root).onclick = () => {
    if (playTimer) { clearInterval(playTimer); playTimer = null; $("#year-play", root).textContent = "▶"; return; }
    $("#year-play", root).textContent = "⏸";
    playTimer = setInterval(() => {
      year = year >= 2030 ? 2021 : year + 1;
      $("#year-slider", root).value = year;
      $("#year-label", root).textContent = year;
      paint();
    }, 600);
  };

  // ---- info card ----
  function selectCell(c) {
    selected = c?.id ?? null;
    view.setSelected(selected);
    $("#info", root).hidden = !c;
    if (!c) { view.draw(); return; }
    const d = cells[c.id];
    $("#info-title", root).textContent = `${d.ward ?? "Cell"} · ${d.sub_county ?? ""}`.replace(/ · $/, "");
    $("#info-sub", root).textContent =
      `${Math.abs(d.lat).toFixed(4)}°S, ${d.lon.toFixed(3)}°E · cell ${c.id} · ${d.n1km}×1 km · ${fmt(d.near_km, 1)} km from evidence`;
    // sparkline: burden per year (both surfaces), straight from the platform arrays
    const years = summary.years;
    const v1 = d.burden?.ipv_linked ?? [];
    const v2 = d.burden?.diagnosis ?? [];
    const vmax = Math.max(...v1, ...v2, 1);
    const svg = $("#spark", root);
    const W = 280, H = 90, P = 6;
    const pt = (v, i) => `${P + (i / (years.length - 1)) * (W - 2 * P)},${H - P - ((v || 0) / vmax) * (H - 2 * P)}`;
    const path = (v) => v.map((vv, i) => `${i ? "L" : "M"}${pt(vv, i)}`).join(" ");
    svg.innerHTML =
      `<path d="${path(v1)}" fill="none" stroke="#f0716a" stroke-width="2"/>` +
      `<path d="${path(v2)}" fill="none" stroke="#e8c05a" stroke-width="2"/>` +
      years.map((y, i) => (y % 3 === 1 ? `<text x="${pt(0, i).split(",")[0]}" y="${H - 1}" font-size="7" fill="#6e7d8d" text-anchor="middle">${y}</text>` : "")).join("");
    const iy = Math.max(0, Math.min(years.length - 1, year - years[0]));
    const bI = v1[iy], tI = d.treated?.ipv_linked?.[iy];
    const rows = [
      ["IPV prevalence", `${fmt(d.prev * 100, 1)}%`],
      [`Population ${year}`, fmt(d.pop?.[iy])],
      [`IPV-linked burden ${year}`, fmt(bI)],
      [`Diagnosis burden ${year}`, fmt(v2[iy])],
      [`Untreated (IPV) ${year}`, bI == null || tI == null ? "—" : fmt(bI - tI)],
      ["Nearest specialist", `${fmt(d.d_spec_km, 1)} km · ${d.d_spec_name ?? "—"}`],
      ["Nearest broad MH", `${fmt(d.d_broad_km, 1)} km · ${d.d_broad_name ?? "—"}`],
      ["Priority cell", PRIORITY.has(c.id) ? "yes — top-quartile untreated, >3 km from care" : "no"],
    ];
    $("#info-rows", root).innerHTML = rows.map(([k, v]) => `<div class="ir-row"><span>${k}</span><span>${v}</span></div>`).join("");
    $("#info-note", root).textContent = "Red: IPV-linked burden. Gold: diagnosis burden (people). Both scaled to the cell's own max. Distances are straight-line.";
    view.draw();
  }
  $("#info-close", root).onclick = () => selectCell(null);

  // ---- layers menu ----
  $("#ov-facilities", root).onchange = (e) => { view.showFacilities = e.target.checked; view.draw(); };
  // Specialist-only by default: the five T1/T2 facilities are the ones that can
  // actually diagnose and treat. The broader counselling layer is context, not capacity.
  $("#ov-broad", root).onchange = (e) => { view.showBroad = e.target.checked; view.draw(); };
  $("#ov-dhs", root).onchange = (e) => { view.showClusters = e.target.checked; view.draw(); };
  $("#ov-grid", root).onchange = (e) => { view.showGrid = e.target.checked; view.draw(); };

  // ---- zoom buttons + keyboard ----
  $("#zoom-in", root).onclick = () => { proj.zoomBy(1.3, proj.w / 2, proj.h / 2); view.draw(); };
  $("#zoom-out", root).onclick = () => { proj.zoomBy(0.75, proj.w / 2, proj.h / 2); view.draw(); };
  $("#zoom-home", root).onclick = () => { proj.reset(); view.draw(); };
  document.addEventListener("keydown", (e) => {
    if (document.body.dataset.route !== "map") return;
    if (e.key === "Escape") {
      $("#info", root).hidden = true;
      $("#help", root).hidden = true;
      $("#map-methods", root).hidden = true;
      selectCell(null);
    }
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.key === "0") { proj.reset(); view.draw(); }
    if (e.key === "+" || e.key === "=") { proj.zoomBy(1.3, proj.w / 2, proj.h / 2); view.draw(); }
    if (e.key === "-") { proj.zoomBy(0.75, proj.w / 2, proj.h / 2); view.draw(); }
    if (e.key === " ") { e.preventDefault(); $("#year-play", root).click(); }
    const n = +e.key;
    if (n >= 1 && n <= LENSES.length) setLens(LENSES[n - 1]);
  });

  // ---- help / methods ----
  $("#btn-help", root).onclick = () => { $("#help", root).hidden = !$("#help", root).hidden; };
  $("#help-close", root).onclick = () => { $("#help", root).hidden = true; };
  $("#btn-methods", root).onclick = () => { renderMethods(); $("#map-methods", root).hidden = false; };
  $("#methods-close", root).onclick = () => { $("#map-methods", root).hidden = true; };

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
    $("#map-methods-body", root).innerHTML = `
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
      cases) fall back to national-urban rates (women 27.8%, men 20.4%). Access figures are
      straight-line, not routed.</p>`;
  }

  ctx = {
    cells, summary, view, proj,
    get lens() { return lens; },
    setLens,
    paint,
    root,
  };

  // boot on the default lens, honouring a ?lens= from the URL
  const want = new URLSearchParams(location.hash.split("?")[1] || "").get("lens");
  setLens(LENSES.find((l) => l.id === want) ?? LENSES[0]);
}

/** Called by the router every time #/map is shown (canvas may have been 0x0). */
export function showMap() {
  if (!ctx) return;
  ctx.view.draw();
}

/** Switch lens by id (used by the router for #/map?lens=...). */
export function setMapLens(id) {
  const l = ctx && LENSES.find((x) => x.id === id);
  if (l) ctx.setLens(l);
}
