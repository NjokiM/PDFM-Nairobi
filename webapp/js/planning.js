// Planning — the arithmetic a decision-maker actually runs: what it would take to
// raise treatment coverage, how thin specialist capacity is, and which cells to
// target first. Everything is labelled as arithmetic or a straight-line floor —
// this section deliberately models nothing.

import { loadJSON, fmt, esc, sectionHead } from "./util.js";

/** Additional people needing treatment to reach `target` coverage of the 2030 burden.
    Pure arithmetic, never a projection: max(0, target*burden − alreadyTreated). */
export function additionalPeople(target, burden, treated) {
  if (burden == null || treated == null) return null;
  return Math.max(0, Math.round(target * burden - treated));
}

/** Build one scatter point per cell: x = straight-line km to nearest specialist,
    y = untreated IPV-linked burden in 2030 (last element of the 2021…2030 arrays). */
export function scatterPoints(cells, priorityIds) {
  const prio = new Set(priorityIds);
  return cells.map((c) => ({
    id: c.id,
    x: c.d_spec_km,
    y: (c.burden?.ipv_linked?.[9] ?? 0) - (c.treated?.ipv_linked?.[9] ?? 0),
    priority: prio.has(c.id),
    ward: c.ward,
    sub: c.sub_county,
  }));
}

export async function mount(root) {
  root.innerHTML = `<div class="wrap"><header class="sec-head">
    <p class="micro">Planning</p><h1>Loading the planning arithmetic…</h1></header></div>`;

  const [S, cellsBlob] = await Promise.all([
    loadJSON("platform/summary.json"),
    loadJSON("platform/cells.json"),
  ]);
  // cells.json stores the 196 cells as an object keyed by cell id.
  const cells = Array.isArray(cellsBlob.cells) ? cellsBlob.cells : Object.values(cellsBlob.cells);
  const A = S.access, P = S.priority, F = S.facilities, y30 = S.snapshot["2030"].ipv_linked;
  const dx30 = S.snapshot["2030"].diagnosis;
  const points = scatterPoints(cells, P.cells);
  const medUntreated = (() => {
    const ys = points.map((p) => p.y).sort((a, b) => a - b);
    return (ys[97] + ys[98]) / 2;   // 196 points
  })();

  const SW = 780, SH = 420, PAD = { l: 96, r: 18, t: 18, b: 46 };
  const CW = SW - PAD.l - PAD.r, CH = SH - PAD.t - PAD.b;
  const maxX = Math.max(...points.map((p) => p.x)) * 1.05;
  const maxY = Math.max(...points.map((p) => p.y)) * 1.05;
  const sx = (v) => PAD.l + (v / maxX) * CW;
  const sy = (v) => PAD.t + CH - (v / maxY) * CH;

  const yTicks = [];
  for (let i = 0; i <= 4; i++) yTicks.push((maxY / 4) * i);
  const xTicks = [];
  for (let v = 0; v <= maxX; v += 5) xTicks.push(v);

  const scatter = `<svg class="chart" id="pl-scatter" viewBox="0 0 ${SW} ${SH}" role="img"
      aria-label="Each dot is one grid cell: straight-line distance to the nearest specialist
        facility against untreated IPV-linked burden in 2030. Red dots are the ${P.n_cells} priority cells.">
    ${yTicks.map((v) => `<line class="grid-line" x1="${PAD.l}" x2="${SW - PAD.r}" y1="${sy(v).toFixed(1)}" y2="${sy(v).toFixed(1)}"/>
      <text class="axis-label" x="${PAD.l - 8}" y="${(sy(v) + 3.5).toFixed(1)}" text-anchor="end">${fmt(v)}</text>`).join("")}
    ${xTicks.map((v) => `<text class="axis-label" x="${sx(v).toFixed(1)}" y="${SH - PAD.b + 17}" text-anchor="middle">${v}</text>`).join("")}
    <text class="axis-label" transform="rotate(-90)" x="${-(PAD.t + CH / 2).toFixed(1)}" y="14" text-anchor="middle">untreated 2030 (people)</text>
    <text class="axis-label" x="${SW - PAD.r}" y="${SH - PAD.b + 34}" text-anchor="end">km → nearest specialist (straight line)</text>
    <line x1="${sx(3).toFixed(1)}" x2="${sx(3).toFixed(1)}" y1="${PAD.t}" y2="${PAD.t + CH}" stroke="#d9a93a" stroke-width="1.4" stroke-dasharray="5 4"/>
    <line x1="${PAD.l}" x2="${SW - PAD.r}" y1="${sy(P.threshold_untreated_2030).toFixed(1)}" y2="${sy(P.threshold_untreated_2030).toFixed(1)}" stroke="#d9a93a" stroke-width="1.4" stroke-dasharray="5 4"/>
    ${points.map((p) => `<circle class="sc-pt${p.priority ? " is-prio" : ""}" data-id="${p.id}"
        cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${p.priority ? 5 : 3.5}"
        fill="${p.priority ? "#e33b5f" : "#e8c05a"}" fill-opacity="${p.priority ? 0.92 : 0.62}"/>`).join("")}
    <g id="pl-hover" style="display:none">
      <circle id="pl-hover-ring" r="7" fill="none" stroke="#a7b4c2" stroke-width="1.5"/>
    </g>
  </svg>`;

  const facList = F.specialist_list.map((f) =>
    `<li>${esc(f.name)} — <span class="muted">${esc(f.tier)}</span></li>`).join("");

  const coverageRows = [
    { key: "ipv", label: "IPV-linked (women 15–49)", burden: y30.burden, treated: y30.treated, base: y30.coverage_pct },
    { key: "dx", label: "Diagnosis burden", burden: dx30.burden, treated: dx30.treated,
      base: dx30.burden ? (dx30.treated / dx30.burden) * 100 : null },
  ];

  root.innerHTML = `<div class="wrap">
    ${sectionHead(
      "Planning · capacity and targets",
      `${fmt(A.people_per_specialist_2030)} people per specialist facility in 2030`,
      `This page runs the numbers a planner can act on: capacity per specialist facility, what raising
       coverage would take, and where the highest-need, worst-access cells sit. It contains
       <b>planning arithmetic, not a model</b> — every line is an input or a subtraction you can redo by hand.`
    )}

    <div class="kpi-grid">
      <div class="kpi-card"><span class="label">Specialist facilities</span>
        <span class="value">${F.specialist}</span>
        <span class="sub">${F.broad} broad counselling points in the same footprint</span></div>
      <div class="kpi-card"><span class="label">People per specialist · 2021</span>
        <span class="value">${fmt(A.people_per_specialist_2021)}</span>
        <span class="sub">rising with population, flat capacity</span></div>
      <div class="kpi-card"><span class="label">People per specialist · 2030</span>
        <span class="value warn">${fmt(A.people_per_specialist_2030)}</span>
        <span class="sub">${A.specialist_per_100k_2030.toFixed(1)} specialists per 100,000 people</span></div>
      <div class="kpi-card"><span class="label">Beyond 3 km of a specialist</span>
        <span class="value warn">${(A.share_pop_2030_gt_3km_specialist * 100).toFixed(1)}%</span>
        <span class="sub">of 2030 population (straight-line floor)</span></div>
    </div>

    <h2 class="sec">The five specialist facilities</h2>
    <ul class="fac-list">${facList}</ul>
    <p class="small muted">
      Access metric: ${esc(F.accessibility_method.distance)}, shown as a straight-line floor —
      detour-adjusted travel time would be haversine × ${F.accessibility_method.detour_factor} ÷
      ${F.accessibility_method.speed_kmh} km/h. ${esc(F.caveats?.[0] ?? "")}
    </p>

    <h2 class="sec">Coverage arithmetic <span class="small muted">— planning arithmetic, not a model</span></h2>
    <div class="panel">
      <div class="controls">
        <label class="slider-label" for="pl-slider">
          Target coverage of the 2030 burden: <b id="pl-target">27.8%</b>
          <span class="small muted">(current: women ${y30.coverage_pct.toFixed(1)}%)</span>
        </label>
        <input type="range" id="pl-slider" min="0" max="100" step="0.1" value="${y30.coverage_pct.toFixed(1)}"
               aria-label="Target treatment coverage of the 2030 burden, percent"/>
      </div>
      <div id="pl-cov" class="statrow-list"></div>
      <p class="small muted">
        Each row is one subtraction: <code>target × burden − already treated</code>, floored at zero.
        At the current coverage the figure is zero by construction — that is the check that the
        arithmetic is honest. It says nothing about capacity, workforce or cost.
      </p>
    </div>

    <h2 class="sec">Where to intervene first</h2>
    <p class="lede">
      ${P.n_cells} cells sit above both lines — <b>${fmt(P.untreated_2030_in_priority_cells)}</b> untreated
      people, <b>${(P.share_of_city_untreated_2030 * 100).toFixed(1)}%</b> of the city's 2030 gap, all more
      than 3 km from a specialist facility.
    </p>
    <div class="chart-wrap" id="pl-wrap">${scatter}<div id="pl-tip" class="chart-tip" hidden></div></div>
    <p class="small muted"><b>Priority rule:</b> ${esc(P.rule)}. Gold dots are the other
      ${196 - P.n_cells} cells; dashed gold lines mark the two thresholds.</p>
  </div>`;

  // ---- coverage slider ----
  const slider = root.querySelector("#pl-slider");
  const targetEl = root.querySelector("#pl-target");
  const covEl = root.querySelector("#pl-cov");

  function renderCoverage() {
    const t = +slider.value / 100;
    targetEl.textContent = `${(+slider.value).toFixed(1)}%`;
    covEl.innerHTML = coverageRows.map((r) => {
      const add = additionalPeople(t, r.burden, r.treated);
      return `<div class="statrow">
        <span>${esc(r.label)}</span>
        <span class="num">${add == null ? "—" : fmt(add)}</span>
        <span class="small muted">additional people in treatment by 2030
          (base burden ${fmt(r.burden)}, treated ${fmt(r.treated)})</span>
      </div>`;
    }).join("") + `<div class="statrow">
      <span>Specialist capacity check</span>
      <span class="num">${fmt(A.people_per_specialist_2030)}</span>
      <span class="small muted">people per specialist facility in 2030 — added patients land here</span>
    </div>`;
  }
  slider.addEventListener("input", renderCoverage);
  renderCoverage();

  // ---- scatter hover ----
  const wrapEl = root.querySelector("#pl-wrap");
  const tip = root.querySelector("#pl-tip");
  const ring = root.querySelector("#pl-hover-ring");
  const hoverG = root.querySelector("#pl-hover");
  const svgEl = root.querySelector("#pl-scatter");

  function showTip(p, cx, cy) {
    ring.setAttribute("cx", cx);
    ring.setAttribute("cy", cy);
    hoverG.style.display = "";
    tip.innerHTML = `<b>${esc(p.ward)}</b> <span class="muted">${esc(p.sub)}</span>
      <span>${fmt(p.y)} untreated · ${p.x.toFixed(1)} km to specialist</span>
      ${p.priority ? '<span class="prio-tag">★ priority cell</span>' : ""}`;
    tip.hidden = false;
    const r = wrapEl.getBoundingClientRect();
    const s = r.width / SW;
    const tw = tip.offsetWidth || 150;
    tip.style.left = `${Math.min(Math.max(cx * s - tw / 2, 4), r.width - tw - 4)}px`;
    tip.style.top = `${cy * s + 10}px`;
  }
  svgEl.addEventListener("mousemove", (e) => {
    const r = svgEl.getBoundingClientRect();
    const mx = ((e.clientX - r.left) / r.width) * SW;
    const my = ((e.clientY - r.top) / r.height) * SH;
    let best = null, bd = 1e9;
    for (const p of points) {
      const d = (sx(p.x) - mx) ** 2 + (sy(p.y) - my) ** 2;
      if (d < bd) { bd = d; best = p; }
    }
    if (best && bd < 30 * 30) showTip(best, sx(best.x), sy(best.y));
    else { hoverG.style.display = "none"; tip.hidden = true; }
  });
  svgEl.addEventListener("mouseleave", () => { hoverG.style.display = "none"; tip.hidden = true; });
}
