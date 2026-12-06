// Platform shell: hash router over six sections. No framework, no build step.
//
//   #/overview  #/map  #/forecast  #/areas  #/planning  #/methods
//
// A section module exports mount(root) and is initialised once, the first time
// its route is shown; later visits just call show(). Unknown hashes fall back to
// Overview, and the old lens hashes (#ipv_burden) redirect to the map.

import * as overview from "./overview.js";
import * as forecast from "./forecast.js";
import * as areas from "./areas.js";
import * as planning from "./planning.js";
import * as methods from "./methods.js";
import { initMap, showMap, setMapLens } from "./main.js";
import { $, $$ } from "./util.js";

const SECTIONS = {
  overview: { mod: overview, el: "#view-overview" },
  map: { mod: { mount: initMap, show: showMap }, el: "#view-map" },
  forecast: { mod: forecast, el: "#view-forecast" },
  areas: { mod: areas, el: "#view-areas" },
  planning: { mod: planning, el: "#view-planning" },
  methods: { mod: methods, el: "#view-methods" },
};
const ROUTES = Object.keys(SECTIONS);
const DEFAULT_ROUTE = "overview";
const LEGACY_LENSES = ["ipv_prev", "ipv_burden", "mh_diagnosis", "population", "evidence"];

const state = new Map();   // route -> { mounted: bool, error: string|null }

/** "#/map?lens=ipv_burden" -> { route: "map", params: URLSearchParams } */
export function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, qs] = raw.split("?");
  const params = new URLSearchParams(qs || "");

  // legacy: "#ipv_burden" was a lens hash before the platform existed
  if (LEGACY_LENSES.includes(path)) {
    params.set("lens", path);
    return { route: "map", params };
  }
  return { route: ROUTES.includes(path) ? path : DEFAULT_ROUTE, params };
}

export function go(route, params) {
  const qs = params && [...params].length ? `?${params}` : "";
  const next = `#/${route}${qs}`;
  if (location.hash === next) render();
  else location.hash = next;
}

async function render() {
  const { route, params } = parseHash();
  const target = SECTIONS[route];

  for (const el of $$(".view")) el.hidden = el.id !== target.el.slice(1);
  for (const a of $$("#nav a")) {
    const on = a.dataset.route === route;
    a.classList.toggle("active", on);
    if (on) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.body.dataset.route = route;
  document.title = `${route[0].toUpperCase()}${route.slice(1)} · Nairobi mental health planning`;

  const root = $(target.el);
  const st = state.get(route) ?? { mounted: false, error: null };

  if (!st.mounted) {
    st.mounted = true;
    state.set(route, st);
    try {
      await target.mod.mount?.(root, params);
    } catch (err) {
      st.error = err.message || String(err);
      console.error(`[${route}] mount failed`, err);
      root.innerHTML = `<div class="wrap"><div class="panel error">
        <h2>This section failed to load</h2>
        <p><code>${st.error}</code></p>
        <p class="muted">The rest of the platform still works. Reload to retry.</p></div></div>`;
      return;
    }
  }
  target.mod.show?.(root, params);

  if (route === "map" && params.get("lens")) setMapLens(params.get("lens"));
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", render);
render();
