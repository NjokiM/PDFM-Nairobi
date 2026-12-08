#!/usr/bin/env python3
"""
refresh/run.py -- quarterly data refresh + integrity check.

    python -m refresh.run                 # check: probe + reconcile (default)
    python -m refresh.run --verify        # offline: reconcile committed artifacts only
    python -m refresh.run --refresh       # check, pull new upstream, re-run stages
    python -m refresh.run --source hdx-healthsites    # one source
    python -m refresh.run --seed-lock     # record current state as the baseline
    python -m refresh.run --update-lock   # accept current state after a deliberate refresh
    python -m refresh.run --json          # machine-readable summary on stdout

Exit codes (so a cron wrapper can branch without parsing text):
    0  all clear
    1  drift / new data / unreachable source  -> review, no emergency
    2  integrity BREAK                        -> do not publish

Design rule: checking is cheap and never downloads bulk data. Only --refresh
touches the network for payloads, and even then it delegates to the existing
numbered stage scripts rather than reimplementing their logic.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import fetch as fetch_mod
from . import probe as probe_mod
from . import reconcile as rec_mod
from . import report as report_mod
from .registry import BY_ID, SOURCES

LOCK = Path("refresh/lockfile.json")
ROOT = Path(__file__).resolve().parent.parent

# A drift on these sources means re-run these stages to re-derive the numbers.
# Order matters: later stages consume earlier outputs.
STAGE_BY_SOURCE = {
    "hdx-healthsites": ["17_facilities.py", "18_facilities.py",
                        "16_mh_forecast.py", "21_webapp_data.py",
                        "22_platform_data.py"],
    "hdx-hotosm-health": ["18_facilities.py", "16_mh_forecast.py",
                          "22_platform_data.py"],
    "hdx-cod-ab": ["22_admin_boundaries.py", "13_superresolution.py",
                   "16_mh_forecast.py", "22_platform_data.py"],
    "hdx-wards": ["22_admin_boundaries.py", "22_platform_data.py"],
    "worldpop-2000-2020": ["04_population_forecast.py", "11_kenya_timeseries.py",
                           "13_superresolution.py", "16_mh_forecast.py"],
    "worldpop-2021plus": ["04_population_forecast.py", "11_kenya_timeseries.py",
                          "13_superresolution.py", "16_mh_forecast.py"],
    "kdhs-2022-report": ["14_kdhs_mh_county.py", "16_mh_forecast.py"],
    "dhs-api": ["03_outcomes.py"],
}


# ------------------------------------------------------------------ lock ---

def load_lock() -> dict:
    if LOCK.exists():
        try:
            return json.loads(LOCK.read_text())
        except ValueError:
            pass
    return {"version": 1, "last_run": None, "sources": {}, "headline": {}}


def save_lock(lock: dict) -> None:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def headline_now() -> dict:
    """The numbers a reader would quote. Recorded so drift is detectable.

    Keyed by SURFACE: the pipeline emits two surfaces per year (ipv_linked and
    diagnosis) whose burdens differ by ~5x. Mixing them in one key would make
    the drift check noise.
    """
    out: dict = {}
    summary = ROOT / "analysis/out/nairobi_mh_forecast_summary.json"
    if summary.exists():
        d = json.loads(summary.read_text())
        for row in d.get("by_year", []):
            surface, year = row.get("surface", "?"), row.get("year")
            if year in (2021, 2030):
                out[f"pop_{year}"] = row.get("population")
                for sex in ("women", "men"):
                    key = f"burden_{surface}_{sex}_{year}"
                    out[key] = row.get(f"burden_{sex}")
                out[f"burden_{surface}_total_{year}"] = row.get("burden_total")
        out["n_cells"] = d.get("n_cells")
        out["county_rates"] = d.get("county_rates")
    fac = ROOT / "analysis/out/facility_report.json"
    if fac.exists():
        f = json.loads(fac.read_text())
        out["mh_defensible_count"] = f.get("mh_defensible_count")
        out["facilities_total"] = f.get("nairobi_facilities_total")
    return out


def cmd_seed_lock(sources: list) -> int:
    lock = load_lock()
    for e in sources:
        res = probe_mod.probe(e)
        if res["status"] == "ok":
            lock["sources"][e.id] = {
                "fingerprint": res["fingerprint"],
                "recorded_at": res["probed_at"],
            }
    lock["headline"] = headline_now()
    lock["last_run"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_lock(lock)
    print(f"[lock] seeded {len(lock['sources'])} source fingerprints "
          f"and {len(lock['headline'])} headline values -> {LOCK}")
    return 0


# --------------------------------------------------------------- compare ---

def compare(lock: dict, probes: list[dict]) -> list[dict]:
    """Annotate each probe with whether its fingerprint moved vs the lock."""
    for p in probes:
        sid = p.get("source_id")
        prev = lock.get("sources", {}).get(sid, {}).get("fingerprint")
        p["changed"] = None
        if p.get("status") != "ok" or prev is None:
            continue
        cur = p.get("fingerprint", {})
        # For HDX, compare metadata_modified + resource created stamps only;
        # a resource's last_modified can churn without a data change.
        if "metadata_modified" in cur:
            p["changed"] = (cur.get("metadata_modified") !=
                            prev.get("metadata_modified"))
        else:
            p["changed"] = (cur != prev)
    return probes


# ---------------------------------------------------------------- refresh ---

def run_stages(stages: list[str], dry: bool) -> list[dict]:
    results = []
    for stage in stages:
        script = ROOT / "analysis" / stage
        if not script.exists():
            results.append({"stage": stage, "ok": False,
                            "detail": "script missing"})
            continue
        if dry:
            results.append({"stage": stage, "ok": True, "detail": "dry-run"})
            continue
        print(f"  [refresh] running analysis/{stage} ...", flush=True)
        cp = subprocess.run([sys.executable, str(script)],
                            cwd=str(ROOT / "analysis"),
                            capture_output=True, text=True)
        results.append({
            "stage": stage,
            "ok": cp.returncode == 0,
            "detail": (cp.stdout or cp.stderr).strip().splitlines()[-1]
                      if (cp.stdout or cp.stderr).strip() else "",
        })
    return results


# ------------------------------------------------------------------ main ---

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true",
                    help="offline: reconciliation checks only, no network")
    ap.add_argument("--refresh", action="store_true",
                    help="check, then re-run the pipeline stages behind drifted sources")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --refresh: report the stages it would run")
    ap.add_argument("--source", action="append", metavar="ID",
                    help="restrict to one or more registry source ids")
    ap.add_argument("--seed-lock", action="store_true",
                    help="record current fingerprints + headline values")
    ap.add_argument("--update-lock", action="store_true",
                    help="accept current state as the new baseline after review")
    ap.add_argument("--json", action="store_true",
                    help="print the summary payload as JSON")
    ap.add_argument("--write-data-sources", action="store_true",
                    help="regenerate DATA_SOURCES.md from the registry and exit")
    args = ap.parse_args(argv)

    sources = list(SOURCES)
    if args.source:
        unknown = [s for s in args.source if s not in BY_ID]
        if unknown:
            print(f"unknown source id(s): {unknown}. known: {sorted(BY_ID)}",
                  file=sys.stderr)
            return 2
        sources = [BY_ID[s] for s in args.source]

    lock = load_lock()

    if args.seed_lock or args.update_lock:
        return cmd_seed_lock(sources)

    if args.write_data_sources:
        path = report_mod.write_data_sources(BY_ID, lock, ROOT / "DATA_SOURCES.md")
        n_restricted = sum(1 for e in BY_ID.values() if not e.redistributable)
        print(f"[data-sources] wrote {path} ({len(BY_ID)} sources, "
              f"{n_restricted} restricted)")
        return 0

    if args.verify:
        probes: list[dict] = []
    else:
        print(f"[check] probing {len(sources)} source(s) ...", flush=True)
        probes = [probe_mod.probe(e) for e in sources]
        probes = compare(lock, probes)

    checks = rec_mod.run_all(lock, probes, BY_ID)
    summary = rec_mod.summarise(checks)

    # Fold probe problems into the verdict.
    unreachable = [p["source_id"] for p in probes if p.get("status") == "error"]
    novel = [p["source_id"] for p in probes if p.get("novel")]
    moved = [p["source_id"] for p in probes if p.get("changed")]

    stamp = datetime.now(timezone.utc)
    payload = report_mod.build(stamp, probes, checks, summary, BY_ID, lock)
    payload["drifted"] = moved
    payload["probe_errors"] = unreachable
    payload["actionable"] = [e.id for e in SOURCES if "actionable" in e.tags]

    # -------- refresh: pull the new upstream, then re-run the stages behind
    # anything that moved. Fetching FIRST is the point: re-running a stage
    # against a stale cache just reproduces the old numbers and calls it a
    # successful refresh.
    refresh_results = []
    fetch_results = []
    to_refresh = set(moved) | set(novel)
    if args.refresh and to_refresh:
        for sid in sorted(to_refresh):
            e = BY_ID.get(sid)
            if e is None or not e.fetch:
                continue
            print(f"[fetch] {sid} ...", flush=True)
            r = fetch_mod.fetch_entry(e, ROOT, dry=args.dry_run)
            fetch_results.append(r)
            print(f"  -> {r['status']}: {r['detail']}", flush=True)
        stages: list[str] = []
        for sid in sorted(to_refresh):
            for st in STAGE_BY_SOURCE.get(sid, []):
                if st not in stages:
                    stages.append(st)
        print(f"[refresh] {len(stages)} stage(s) to re-run: {stages}", flush=True)
        refresh_results = run_stages(stages, args.dry_run)
        payload["refresh"] = refresh_results
        payload["fetch"] = fetch_results
        # A fetch that failed means we could NOT confirm the new upstream, so
        # the source is not verified -- it must not be allowed to read as
        # "all clear" just because the probe itself was fine.
        for fr in fetch_results:
            if fr.get("status") == "error":
                unreachable.append(fr["source_id"])
                payload["unreachable"] = unreachable
                payload["probe_errors"] = unreachable

    # ---- fold probe problems into the verdict BEFORE rendering, so the
    # markdown and the JSON can never disagree.
    if summary["status"] == "break":
        verdict = "break"
    elif novel or moved:
        verdict = "drift"
    elif unreachable:
        verdict = "incomplete"       # could not confirm -- not the same as clear
    else:
        verdict = "ok"
    payload["verdict"] = verdict

    jpath, mpath = report_mod.write(payload, BY_ID)

    code = {"ok": 0, "drift": 1, "incomplete": 1, "break": 2}.get(verdict, 2)

    if args.json:
        print(json.dumps({
            "verdict": verdict,
            "counts": summary["counts"],
            "critical_breaks": summary["critical_breaks"],
            "new_data": novel,
            "drifted": moved,
            "unreachable": unreachable,
            "report_md": str(mpath),
            "report_json": str(jpath),
            "refresh": refresh_results,
        }, indent=2))
    else:
        print(report_mod.render_md(payload, BY_ID))
        print(f"\n[report] {mpath}")
        print(f"[report] {jpath}")

    return code


if __name__ == "__main__":
    raise SystemExit(main())