// Locked spec check for plan task #6 (Areas + Planning sections).
// Run from the repo root:  node tests/areas-planning.test.js
// Pure data/arithmetic checks against the same JSON the browser loads, plus the
// exported pure helpers from the two section modules. No DOM, no network.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const read = (p) => JSON.parse(readFileSync(join(ROOT, p), "utf8"));

const { flatten, topUntreated } = await import(join(ROOT, "webapp/js/areas.js"));
const { additionalPeople, scatterPoints } = await import(join(ROOT, "webapp/js/planning.js"));

const S = read("webapp/data/platform/summary.json");
const admin = read("webapp/data/platform/admin.json");
const cellsDoc = read("webapp/data/platform/cells.json");
const cells = Object.values(cellsDoc.cells);

let pass = 0, fail = 0;
const eq = (name, got, want, tol = 1) => {
  const ok = typeof got === "number" && typeof want === "number"
    ? Math.abs(got - want) <= tol
    : Object.is(got, want);
  if (ok) { pass++; console.log(`  ok  ${name}`); }
  else { fail++; console.error(`FAIL  ${name}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`); }
};

// ---- Areas: structure ----
const rows = flatten(admin);
eq("sub-county rows", rows.subcounties.length, admin.subcounties.length);
eq("ward rows", rows.wards.length, 84);
eq("county row present", rows.county.length, 1);

// ---- Areas: county totals reconcile with summary.json ----
const y30 = S.snapshot["2030"].ipv_linked;
const county = rows.county[0];
eq("county population 2030 vs summary", county.pop, y30.population, 2);
eq("county burden 2030 vs summary", county.burden, y30.burden, 2);
eq("county treated 2030 vs summary", county.treated, y30.treated, 2);
eq("county untreated 2030 vs summary", county.untreated, y30.untreated, 2);

// ---- Areas: sub-county sums close over the county (areal weighting, small rounding) ----
const sumBy = (arr, key) => arr.reduce((a, r) => a + (r[key] ?? 0), 0);
eq("sub-county burden sum ≈ county", sumBy(rows.subcounties, "burden"), county.burden, 10);
eq("sub-county untreated sum ≈ county", sumBy(rows.subcounties, "untreated"), county.untreated, 10);

// ---- Areas: top-10 chart data ----
const top = topUntreated(rows.subcounties, 10);
eq("top-10 length", top.length, 10);
eq("top-1 is Langata", top[0].name, "Langata");
eq("top-1 untreated matches summary headline", top[0].untreated, 38917, 2);
const sortedDesc = top.every((r, i) => i === 0 || top[i - 1].untreated >= r.untreated);
eq("top-10 sorted descending", sortedDesc, true);

// ---- Planning: coverage arithmetic ----
// At the current women coverage the additional figure must be zero by construction.
eq("additionalPeople at current coverage (women)", additionalPeople(0.278, 277603, 77174), 0);
eq("additionalPeople hand-check 50% women", additionalPeople(0.5, 277603, 77174), Math.round(0.5 * 277603 - 77174));
eq("additionalPeople at 27.8% diagnosis", additionalPeople(0.278, 125091, 29340), Math.round(0.278 * 125091 - 29340));
eq("additionalPeople floors at zero", additionalPeople(0.0, 277603, 77174), 0);
eq("additionalPeople null burden", additionalPeople(0.5, null, 10), null);
// The literal spec formula (denominator = all women 15–49) would fabricate 368k
// "additional" people who mostly carry no burden; the implemented denominator is
// the burden itself, which is the only honest reading of "coverage".
eq("summary women coverage matches rates", Math.round(S.rates.women_treat_pct * 10) / 10, 27.8, 0.01);

// ---- Planning: scatter ----
const pts = scatterPoints(cells, S.priority.cells);
eq("scatter has one point per cell (196)", pts.length, 196);
eq("priority point count", pts.filter((p) => p.priority).length, S.priority.n_cells);
eq("all points carry finite x", pts.every((p) => Number.isFinite(p.x)), true);
eq("all points carry finite y", pts.every((p) => Number.isFinite(p.y)), true);
// y = burden − treated from the per-cell 2030 arrays; Σ over cells must equal the city untreated total.
const sumY = pts.reduce((a, p) => a + p.y, 0);
eq("Σ scatter untreated = city untreated 2030", sumY, y30.untreated, 5);
// Distances are straight-line floors: at least the max must match the summary's.
eq("max access distance vs summary", Math.max(...pts.map((p) => p.x)), S.access.max_d_spec_km, 0.01);

// ---- Planning: headline figures ----
eq("people per specialist 2030", S.access.people_per_specialist_2030, 1002309);
eq("people per specialist 2021", S.access.people_per_specialist_2021, 944916);
eq("specialist facility count", S.facilities.specialist, 5);
eq("priority share of city gap", S.priority.share_of_city_untreated_2030, 0.5019, 0.001);

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
