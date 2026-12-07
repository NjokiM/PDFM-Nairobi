#!/usr/bin/env python3
"""
refresh/reconcile.py -- arithmetic integrity checks on the committed artifacts.

Two different failures, deliberately separated:

  BREAK  the artifacts contradict THEMSELVES. burden != population*rate,
         treated > burden, parsed totals disagree with published totals.
         That is a code or data bug and must block a release.

  DRIFT  the artifacts are internally consistent but a headline number has
         moved since the lockfile was recorded. Data changed upstream, the
         pipeline was re-run, and someone must decide whether that is wanted.

Every check returns a Check with name, status, detail, values. No network.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

OUT = Path("analysis/out")

# Absolute tolerances, scaled to what each number means.
POP_TOL = 0.02          # 2% on a population total
RATE_TOL = 0.05         # 0.05 percentage points on a rate
SHARE_TOL = 0.01        # 1% relative on derived shares


@dataclass
class Check:
    name: str
    status: str                       # ok | drift | break | skip
    detail: str
    values: dict = field(default_factory=dict)
    critical: bool = False            # a break here blocks a push


def _load(rel: str) -> dict | None:
    p = OUT / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError:
        return None


def _rel_diff(a: float, b: float) -> float:
    if b == 0:
        return abs(a - b)
    return abs(a - b) / abs(b)


# --------------------------------------------------------------- checks ---

# Plausible bounds for the effective rate on each surface. Wide on purpose:
# they catch unit errors and invented rates, not ordinary model variation.
SURFACE_BOUNDS = {
    "ipv_linked": (0.05, 0.35),     # IPV prevalence among women 15-49
    "diagnosis": (0.005, 0.15),     # ever-diagnosed depression/anxiety
}


def check_rate_stability(summ: dict) -> Check:
    """Per surface and sex, the effective burden rate must be constant in time.

    Stage 16 applies a fixed cell weight surface each year, so
    burden/population is the same number for every year on the same surface.
    If it is not, the population and the burden are being computed from
    different cells -- a real coherence bug.
    """
    groups: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for row in summ.get("by_year", []):
        surface = row.get("surface", "?")
        for sex in ("women", "men"):
            pop = row.get(f"population_{sex}_15_49")
            bur = row.get(f"burden_{sex}")
            if pop and bur:
                groups.setdefault((surface, sex), []).append(
                    (row.get("year"), bur / pop))

    problems, summary_lines = [], []
    for (surface, sex), vals in sorted(groups.items()):
        rates = [v for _, v in vals]
        mean = sum(rates) / len(rates)
        lo, hi = min(rates), max(rates)
        spread = (hi - lo) / mean if mean else 0.0
        bound = SURFACE_BOUNDS.get(surface)
        out_of_bounds = bound and not (bound[0] <= mean <= bound[1])
        if spread > 0.02 or out_of_bounds:
            problems.append({
                "surface": surface, "sex": sex,
                "mean_rate": round(mean, 4),
                "spread_pct": round(spread * 100, 3),
                "bounds": bound,
                "n_years": len(rates),
            })
        summary_lines.append(f"{surface}/{sex} {mean:.4f}")

    if problems:
        return Check("rate_stability", "break",
                     f"effective rate not stable or out of bounds: {problems}",
                     {"problems": problems}, critical=True)
    return Check("rate_stability", "ok",
                 "effective rates constant across years and within bounds "
                 f"({'; '.join(summary_lines)})",
                 {"rates": summary_lines})


def check_male_not_invented(summ: dict) -> Check:
    """KDHS does not measure male IPV. The ipv_linked surface must emit null.

    This is a regression guard, not a formality: an earlier version copied the
    women's prevalence onto men and doubled every headline number.
    """
    bad = []
    for row in summ.get("by_year", []):
        if row.get("surface") == "ipv_linked":
            if row.get("burden_men") is not None:
                bad.append((row.get("year"), row.get("burden_men")))
            if row.get("treated_men") is not None:
                bad.append((row.get("year"), row.get("treated_men")))
    if bad:
        return Check("male_ipv_not_invented", "break",
                     "ipv_linked surface emits a male burden, but KDHS has no "
                     f"male IPV measurement: {bad[:3]}",
                     {"violations": bad}, critical=True)
    return Check("male_ipv_not_invented", "ok",
                 "ipv_linked surface correctly emits null for men "
                 "(unmeasured, not zero)")


def check_treated_le_burden(summ: dict) -> Check:
    bad = []
    for row in summ.get("by_year", []):
        for sex in ("women", "men"):
            t, b = row.get(f"treated_{sex}"), row.get(f"burden_{sex}")
            if t is not None and b is not None and t > b + 1:
                bad.append((row.get("year"), sex, b, t))
    if bad:
        return Check("treated_le_burden", "break",
                     f"treated > burden in {len(bad)} case(s): {bad[:3]}",
                     {"violations": bad}, critical=True)
    return Check("treated_le_burden", "ok",
                 "treated never exceeds burden in any year/sex")


def check_burden_total(summ: dict) -> Check:
    bad = []
    for row in summ.get("by_year", []):
        parts = [row.get(f"burden_{s}") for s in ("women", "men")]
        parts = [p for p in parts if p is not None]
        tot = row.get("burden_total")
        if tot is None or not parts:
            continue
        if abs(sum(parts) - tot) > 1.0:
            bad.append((row.get("year"), sum(parts), tot))
    if bad:
        return Check("burden_total", "break",
                     f"total != sum(parts) in {len(bad)} year(s): {bad[:3]}",
                     {"violations": bad}, critical=True)
    return Check("burden_total", "ok",
                 "burden_total equals the sum of non-null sex components")


def check_kdhs_parse(kdhs: dict) -> Check:
    """Parsed weighted totals must agree with the published national figures."""
    pairs = [
        ("women", kdhs.get("parsed_weighted_women_pct"), kdhs.get("national_women_pct")),
        ("men", kdhs.get("parsed_weighted_men_pct"), kdhs.get("national_men_pct")),
    ]
    bad = []
    for sex, parsed, published in pairs:
        if parsed is None or published is None:
            bad.append((sex, "missing"))
        elif abs(float(parsed) - float(published)) > RATE_TOL * 2:
            bad.append((sex, parsed, published))
    if bad:
        return Check("kdhs_parse_vs_published", "break",
                     f"parsed county table disagrees with report totals: {bad}",
                     {"mismatches": bad}, critical=True)
    n = kdhs.get("n_counties")
    if n != 47:
        return Check("kdhs_parse_vs_published", "break",
                     f"expected 47 counties, parsed {n}", {"n_counties": n},
                     critical=True)
    return Check("kdhs_parse_vs_published", "ok",
                 "parsed weighted totals match published; 47 counties")


def check_rates_agree(summ: dict, kdhs: dict) -> Check:
    """summary.county_rates (Nairobi) must equal kdhs nairobi_* values."""
    rates = summ.get("county_rates", {})
    pairs = [
        ("women_pct", rates.get("women_pct"), kdhs.get("nairobi_women_pct")),
        ("men_pct", rates.get("men_pct"), kdhs.get("nairobi_men_pct")),
    ]
    bad = []
    for label, a, b in pairs:
        if a is None or b is None:
            bad.append((label, "missing"))
        elif abs(float(a) - float(b)) > RATE_TOL:
            bad.append((label, a, b))
    if bad:
        return Check("nairobi_rates_agree", "break",
                     f"county_rates drift from parsed KDHS: {bad}",
                     {"mismatches": bad}, critical=True)
    return Check("nairobi_rates_agree", "ok",
                 f"Nairobi rates consistent (women {rates.get('women_pct')}%, "
                 f"men {rates.get('men_pct')}%)")


def check_population_moved(summ: dict, lock: dict) -> Check:
    """Headline populations vs lockfile. Movement here is DRIFT, not BREAK."""
    rows = {r.get("year"): r for r in summ.get("by_year", [])
            if r.get("surface") == "diagnosis"}
    if not rows:                      # fall back if only one surface is present
        rows = {r.get("year"): r for r in summ.get("by_year", [])}
    base = lock.get("headline", {})
    if not base:
        return Check("population_vs_lock", "skip",
                     "no baseline recorded yet; run --seed-lock once")
    moved = []
    for year, key in ((2021, "pop_2021"), (2030, "pop_2030")):
        row = rows.get(year)
        if not row:
            continue
        cur, old = row.get("population"), base.get(key)
        if old is None:
            moved.append((year, None, cur))
        elif _rel_diff(cur, old) > POP_TOL:
            moved.append((year, old, cur))
    if moved:
        return Check("population_vs_lock", "drift",
                     f"population moved beyond {POP_TOL:.0%}: {moved}",
                     {"moved": moved})
    return Check("population_vs_lock", "ok",
                 "2021/2030 populations within tolerance of the lockfile")


def check_facilities(fac: dict, lock: dict) -> Check:
    cur = fac.get("mh_defensible_count")
    old = lock.get("headline", {}).get("mh_defensible_count")
    if cur is None:
        return Check("mh_facility_count", "break",
                     "facility_report.json has no mh_defensible_count",
                     critical=True)
    if old is not None and cur != old:
        return Check("mh_facility_count", "drift",
                     f"defensible MH facilities {old} -> {cur}; "
                     f"per-facility ratios and the 2030 supply gap must be "
                     f"recomputed", {"old": old, "now": cur})
    per_capita = fac.get("accessibility_summary")
    return Check("mh_facility_count", "ok",
                 f"{cur} defensible MH facilities (unchanged)",
                 {"mh_defensible_count": cur,
                  "summary_present": per_capita is not None})


def check_admin(admin: dict) -> Check:
    checks = admin.get("checks")
    delta = admin.get("county_area_delta_pct")
    status = "ok"
    detail = "admin boundary report PASS"
    if isinstance(checks, str) and checks.upper() != "PASS":
        status, detail = "break", f"admin boundary report {checks}"
    elif isinstance(checks, dict) and not all(
            str(v).upper() in ("PASS", "OK", "TRUE") for v in checks.values()):
        status, detail = "break", f"admin boundary checks failed: {checks}"
    if delta is not None and abs(float(delta)) > 2.0:
        status = "drift" if status == "ok" else status
        detail += f"; county area off published by {delta}%"
    return Check("admin_boundaries", status, detail,
                 {"checks": checks, "county_area_delta_pct": delta},
                 critical=(status == "break"))


def check_cell_sums(summ: dict) -> Check:
    """Re-derive the summary by summing the cell-level output.

    This is the only check that validates the headline against a DIFFERENT
    aggregation path: nairobi_mh_burden_2021_2030.csv is per S2 cell, while
    the summary is per year. If someone hand-edited the summary, or a rerun
    wrote cells without regenerating it, the two diverge here.

    Uses csv, not pandas, so the reconciler has no heavy dependencies.
    """
    import csv

    path = OUT / "nairobi_mh_burden_2021_2030.csv"
    if not path.exists():
        return Check("cell_sums", "skip",
                     "nairobi_mh_burden_2021_2030.csv not present")

    sums: dict[tuple[int, str], dict[str, float]] = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                key = (int(row["year"]), row["surface"])
            except (KeyError, ValueError):
                return Check("cell_sums", "break",
                             "cell CSV has an unparseable year/surface column",
                             critical=True)
            acc = sums.setdefault(key, {"pop": 0.0, "w": 0.0, "m": 0.0, "n": 0})
            acc["n"] += 1
            for col, tag in (("population", "pop"),
                             ("burden_women", "w"), ("burden_men", "m")):
                val = row.get(col, "")
                if val not in ("", None):
                    try:
                        acc[tag] += float(val)
                    except ValueError:
                        pass

    mismatches = []
    for row in summ.get("by_year", []):
        key = (row.get("year"), row.get("surface"))
        got = sums.get(key)
        if got is None:
            mismatches.append((key, "no cell rows for this year/surface"))
            continue
        for field, tag, tol in (("population", "pop", 2.0),
                                ("burden_women", "w", 2.0),
                                ("burden_men", "m", 2.0)):
            declared, computed = row.get(field), got[tag]
            if declared is None:
                if computed > tol:
                    mismatches.append((key, f"{field} null but cells sum "
                                            f"{computed:.0f}"))
                continue
            if abs(float(declared) - computed) > max(tol, abs(computed) * 0.005):
                mismatches.append((key, f"{field} summary={declared} "
                                        f"cells={computed:.1f}"))

    if mismatches:
        return Check("cell_sums", "break",
                     f"summary disagrees with cell-level sums in "
                     f"{len(mismatches)} place(s): {mismatches[:3]}",
                     {"mismatches": mismatches[:10]}, critical=True)
    return Check("cell_sums", "ok",
                 f"{len(sums)} (year, surface) groups reconcile: cell sums "
                 f"equal the summary totals",
                 {"groups": len(sums)})


def check_cache_freshness(probes: list[dict], registry_by_id: dict) -> Check:
    """Is our cached copy older than the current upstream release?

    The probes tell us what upstream HAS. This compares that against the mtime
    of the file we actually used, so a stale cache is caught even when the
    fingerprint was seeded from the same stale state.

    Only meaningful where upstream publishes a release date (HDX does).
    """
    from datetime import datetime, timezone

    stale, checked = [], 0
    for p in probes:
        if p.get("status") != "ok":
            continue
        fp = p.get("fingerprint") or {}
        # Prefer the newest RESOURCE publish date: metadata_modified changes
        # when someone edits a description, which is not a data release.
        release = None
        resources = fp.get("resources")
        if isinstance(resources, dict) and resources:
            stamps = [r.get("created") or r.get("last_modified") or ""
                      for r in resources.values()]
            stamps = [s for s in stamps if s]
            if stamps:
                release = max(stamps)
        if not release:
            release = fp.get("metadata_modified")
        if not release:
            continue
        entry = registry_by_id.get(p.get("source_id"))
        if entry is None:
            continue
        cached = None
        for art in entry.artifacts:
            if "*" in art or art.endswith("/"):
                continue
            candidate = Path(art)
            if candidate.exists() and candidate.is_file():
                cached = candidate
                break
        if cached is None:
            continue
        checked += 1
        try:
            rel = datetime.fromisoformat(release.replace("Z", "+00:00"))
            if rel.tzinfo is None:
                rel = rel.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        mtime = datetime.fromtimestamp(cached.stat().st_mtime, tz=timezone.utc)
        # Compare DATES, not instants: the cache was written in local time and
        # the release stamp is UTC, so same-day means current. Stale requires
        # the cached copy to be a full day behind the published release.
        if mtime.date() < rel.date():
            stale.append({
                "source": entry.id,
                "cached_file": str(cached),
                "cached_mtime": mtime.date().isoformat(),
                "upstream_release": rel.date().isoformat(),
            })

    if stale:
        return Check("cache_freshness", "drift",
                     f"{len(stale)} cached file(s) predate the current "
                     f"upstream release: "
                     f"{[(s['source'], s['cached_mtime']) for s in stale]}",
                     {"stale": stale})
    return Check("cache_freshness", "ok",
                 f"{checked} cached file(s) at or newer than the upstream "
                 f"release date")


# ------------------------------------------------------------------ api ---

def run_all(lock: dict, probes: list[dict] | None = None,
            registry_by_id: dict | None = None) -> list[Check]:
    """Run every available check. Missing artifacts become 'skip', not fail."""
    checks: list[Check] = []
    summ = _load("nairobi_mh_forecast_summary.json")
    kdhs = _load("kdhs_mh_county.json")
    fac = _load("facility_report.json")
    admin = _load("nairobi_admin_report.json")

    if summ:
        checks.append(check_rate_stability(summ))
        checks.append(check_male_not_invented(summ))
        checks.append(check_treated_le_burden(summ))
        checks.append(check_burden_total(summ))
        checks.append(check_cell_sums(summ))
        checks.append(check_population_moved(summ, lock))
    else:
        checks.append(Check("forecast_summary", "skip",
                            "nairobi_mh_forecast_summary.json not present"))

    if kdhs:
        checks.append(check_kdhs_parse(kdhs))
        if summ:
            checks.append(check_rates_agree(summ, kdhs))
    else:
        checks.append(Check("kdhs_anchor", "skip",
                            "kdhs_mh_county.json not present"))

    if fac:
        checks.append(check_facilities(fac, lock))
    else:
        checks.append(Check("facilities", "skip",
                            "facility_report.json not present"))

    if admin:
        checks.append(check_admin(admin))
    else:
        checks.append(Check("admin_boundaries", "skip",
                            "nairobi_admin_report.json not present"))

    if probes and registry_by_id:
        checks.append(check_cache_freshness(probes, registry_by_id))
    else:
        checks.append(Check("cache_freshness", "skip",
                            "offline mode: no upstream release dates to compare"))

    return checks


def summarise(checks: list[Check]) -> dict:
    """Worst status across checks. A 'skip' is a coverage gap, not a verdict."""
    order = {"break": 0, "drift": 1, "ok": 2}
    judged = [c.status for c in checks if c.status in order]
    worst = min(judged, key=lambda s: order[s]) if judged else "ok"
    skipped = [c.name for c in checks if c.status == "skip"]
    return {
        "status": worst,
        "counts": {s: sum(1 for c in checks if c.status == s)
                   for s in ("ok", "drift", "skip", "break")},
        "critical_breaks": [c.name for c in checks
                            if c.status == "break" and c.critical],
        "skipped": skipped,
    }