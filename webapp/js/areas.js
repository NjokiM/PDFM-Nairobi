// Areas — where the need sits: a sortable, searchable table of sub-counties and
// wards built from platform/admin.json (areal-weighted), plus a top-10 chart and CSV.
// Every figure is a pipeline output; areas without cells show "—", never 0.

import { loadJSON, fmt, esc, downloadCSV, sectionHead } from "./util.js";

const COLS = [
  { key: "name", label: "Area", num: false },
  { key: "parent", label: "Sub-county", num: false },
  { key: "pop", label: "Population 2030", num: true, fmt: (v) => fmt(v) },
  { key: "women", label: "Women 15–49 · 2030", num: true, fmt: (v) => fmt(v) },
  { key: "burden", label: "IPV-linked burden 2030", num: true, fmt: (v) => fmt(v) },
  { key: "treated", label: "Treated", num: true, fmt: (v) => fmt(v) },
  { key: "untreated", label: "Untreated", num: true, fmt: (v) => fmt(v) },
  { key: "coverage", label: "Coverage", num: true, fmt: (v) => (v == null ? "—" : (v * 100).toFixed(1) + "%") },
  { key: "d_spec", label: "Median km → specialist", num: true, fmt: (v) => (v == null ? "—" : v.toFixed(1) + " km") },
  { key: "spec", label: "Specialist facilities", num: true, fmt: (v) => fmt(v) },
];

/** Flatten admin.json into sortable row objects, one array per level. */
export function flatten(admin) {
  const row = (a) => ({
    name: a.name,
    parent: a.parent,
    pop: a.pop_2030,
    women: a.women_2030,
    burden: a.burden?.ipv_linked?.["2030"] ?? null,
    treated: a.treated?.ipv_linked?.["2030"] ?? null,
    untreated: a.untreated?.ipv_linked?.["2030"] ?? null,
    coverage: a.treated?.ipv_linked?.["2030"] != null && a.burden?.ipv_linked?.["2030"]
      ? a.treated.ipv_linked["2030"] / a.burden.ipv_linked["2030"] : null,
    d_spec: a.d_spec_km?.median ?? null,
    spec: a.facilities?.specialist ?? null,
    has_cells: a.has_cells,
  });
  return {
    county: [row(admin.county)],
    subcounties: admin.subcounties.map(row),
    wards: admin.wards.map(row),
  };
}

/** Top-N rows by untreated, descending, skipping areas without cells. */
export function topUntreated(rows, n = 10) {
  return rows.filter((r) => r.untreated != null)
    .sort((a, b) => b.untreated - a.untreated).slice(0, n);
}

const BAR_W = 760, BAR_H = 330, BAR_PAD = { l: 128, r: 70, t: 8, b: 8 };

function barsSVG(top) {
  const max = Math.max(...top.map((r) => r.untreated));
  const slot = (BAR_H - BAR_PAD.t - BAR_PAD.b) / top.length;
  return `<svg class="chart" viewBox="0 0 ${BAR_W} ${BAR_H}" role="img"
      aria-label="Top ${top.length} sub-counties by untreated IPV-linked burden in 2030">
    ${top.map((r, i) => {
      const y = BAR_PAD.t + i * slot + slot / 2;
      const w = ((BAR_W - BAR_PAD.l - BAR_PAD.r) * r.untreated) / max;
      return `<text class="axis-label" x="${BAR_PAD.l - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(r.name)}</text>
        <rect x="${BAR_PAD.l}" y="${(y - slot * 0.32).toFixed(1)}" width="${w.toFixed(1)}" height="${(slot * 0.64).toFixed(1)}"
              rx="2" fill="#f0716a"/>
        <text class="axis-label num" x="${(BAR_PAD.l + w + 6).toFixed(1)}" y="${(y + 3.5).toFixed(1)}">${fmt(r.untreated)}</text>`;
    }).join("")}
  </svg>`;
}

export async function mount(root) {
  root.innerHTML = `<div class="wrap"><header class="sec-head">
    <p class="micro">Areas</p><h1>Loading the area tables…</h1></header></div>`;

  const [admin, S] = await Promise.all([
    loadJSON("platform/admin.json"),
    loadJSON("platform/summary.json"),
  ]);
  const rows = flatten(admin);

  root.innerHTML = `<div class="wrap">
    ${sectionHead(
      "Areas · sub-counties and wards",
      `${fmt(admin.subcounties.length)} sub-counties, ${fmt(admin.wards.length)} wards, one county`,
      `Cell values are spread onto administrative polygons by <b>areal weighting</b>: each cell's true
       S2 footprint (clipped to the county) is intersected with every area, and the area receives the
       cell value times the share of the footprint that falls inside it. Areas with no cell overlap
       show "—", never zero.`
    )}

    <div class="controls" aria-label="Area level">
      <div class="seg" id="ar-level" role="tablist">
        <button class="seg-btn" data-level="county" role="tab" aria-selected="false">County</button>
        <button class="seg-btn is-on" data-level="subcounties" role="tab" aria-selected="true">Sub-counties</button>
        <button class="seg-btn" data-level="wards" role="tab" aria-selected="false">Wards</button>
      </div>
      <input id="ar-search" class="input" type="search" placeholder="Search area…" aria-label="Search areas"/>
      <button class="btn" id="ar-csv" type="button">Download CSV</button>
    </div>

    <div class="table-scroll">
      <table class="data" id="ar-table">
        <thead><tr>
          ${COLS.map((c) => `<th scope="col" data-key="${c.key}" tabindex="0"
              ${c.num ? 'class="num"' : ""} aria-sort="none">${esc(c.label)}<span class="sort-mark"></span></th>`).join("")}
        </tr></thead>
        <tbody id="ar-body"></tbody>
      </table>
    </div>
    <p class="small muted" id="ar-count"></p>

    <h2 class="sec">Where the untreated need concentrates · sub-counties, 2030</h2>
    <div class="chart-wrap">${barsSVG(topUntreated(rows.subcounties, 10))}</div>

    <h2 class="sec">How the polygons were filled</h2>
    <p class="small muted">${esc(admin.assignment)}</p>
    <p class="small muted">
      Ward-layer reconciliation: ward sums differ from the county total by at most
      <b>${admin.closure.max_abs_diff.toFixed(1)} people</b> in 2021
      (${Math.round(admin.closure.ward_pop_2021_sum).toLocaleString("en-GB")} across ${admin.wards.length} wards).
      The ward layer itself covers ${(admin.closure.ward_layer_raw_coverage * 100).toFixed(1)}% of the
      county polygon — the remainder sits in unattributed edges and is carried by the areal weighting.
    </p>
  </div>`;

  // ---- table state ----
  let level = "subcounties";
  let sortKey = "untreated";
  let sortDir = -1;
  let query = "";

  const body = root.querySelector("#ar-body");
  const countEl = root.querySelector("#ar-count");

  function render() {
    const list = rows[level].filter((r) =>
      !query || (r.name + " " + (r.parent || "")).toLowerCase().includes(query))
      .sort((a, b) => {
        const va = a[sortKey], vb = b[sortKey];
        if (va == null && vb == null) return 0;
        if (va == null) return 1;          // unmeasured sinks to the bottom, never masquerades as 0
        if (vb == null) return -1;
        const cmp = typeof va === "string" ? va.localeCompare(vb) : va - vb;
        return cmp * sortDir;
      });
    body.innerHTML = list.map((r) => `<tr${r.has_cells ? "" : ' class="dim"'}>
      ${COLS.map((c) => `<td${c.num ? ' class="num"' : ""}>${c.fmt ? c.fmt(r[c.key]) : esc(r[c.key] ?? "—")}</td>`).join("")}
    </tr>`).join("") || `<tr><td colspan="${COLS.length}" class="dim">No area matches “${esc(query)}”.</td></tr>`;
    countEl.textContent = `${list.length} of ${rows[level].length} areas shown · `
      + `${level === "county" ? "county total" : level === "wards" ? "wards" : "sub-counties"} · `
      + `city untreated 2030: ${fmt(S.snapshot["2030"].ipv_linked.untreated)}`;
    for (const th of root.querySelectorAll("#ar-table th")) {
      const on = th.dataset.key === sortKey;
      th.setAttribute("aria-sort", on ? (sortDir === 1 ? "ascending" : "descending") : "none");
      th.querySelector(".sort-mark").textContent = on ? (sortDir === 1 ? " ▲" : " ▼") : "";
    }
  }

  root.querySelectorAll("#ar-table th").forEach((th) => {
    const flip = () => {
      if (th.dataset.key === sortKey) sortDir *= -1;
      else { sortKey = th.dataset.key; sortDir = th.classList.contains("num") ? -1 : 1; }
      render();
    };
    th.addEventListener("click", flip);
    th.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } });
  });

  root.querySelector("#ar-level").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-level]");
    if (!btn) return;
    level = btn.dataset.level;
    for (const b of root.querySelectorAll("#ar-level .seg-btn")) {
      const on = b === btn;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-selected", String(on));
    }
    render();
  });

  root.querySelector("#ar-search").addEventListener("input", (e) => {
    query = e.target.value.trim().toLowerCase();
    render();
  });

  root.querySelector("#ar-csv").onclick = () => {
    const list = rows[level].filter((r) =>
      !query || (r.name + " " + (r.parent || "")).toLowerCase().includes(query));
    const head = ["area", "parent", "population_2030", "women_15_49_2030", "ipv_linked_burden_2030",
      "treated_2030", "untreated_2030", "coverage_pct", "median_km_to_specialist", "specialist_facilities"];
    const out = [head, ...list.map((r) => [r.name, r.parent ?? "",
      r.pop?.toFixed(0) ?? "", r.women?.toFixed(0) ?? "", r.burden?.toFixed(1) ?? "",
      r.treated?.toFixed(1) ?? "", r.untreated?.toFixed(1) ?? "",
      r.coverage != null ? (r.coverage * 100).toFixed(1) : "",
      r.d_spec?.toFixed(3) ?? "", r.spec ?? ""])];
    downloadCSV(`nairobi-mh-areas-${level}.csv`, out);
  };

  render();
}
