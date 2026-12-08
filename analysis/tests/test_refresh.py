#!/usr/bin/env python3
"""
test_refresh.py -- pins the behaviour of the quarterly data-integrity layer.

The refresh module exists to catch silent upstream changes and to stop the
three bugs this thesis already had from coming back. These tests are offline:
every network probe is monkeypatched, so the suite is fast and deterministic.

What is pinned here
-------------------
1. Registry sanity -- unique ids, a licence on every source, and the DHS
   entries marked non-redistributable (the whole reason the purge exists).
2. Probe parsing -- HDX / dir-listing / DHS payloads become the fingerprint
   we expect, and a 5xx is an ERROR rather than a silent pass.
3. Reconcile -- a fabricated male IPV burden, a broken rate, and matched
   KDHS totals are each classified correctly.
4. Report -- the verdict in the markdown matches the payload.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from refresh import fetch as fetch_mod          # noqa: E402
from refresh import probe as probe_mod          # noqa: E402
from refresh import reconcile as rec_mod        # noqa: E402
from refresh import report as report_mod        # noqa: E402
from refresh.registry import BY_ID, SOURCES     # noqa: E402


@pytest.fixture(autouse=True)
def _no_backoff_sleeps(monkeypatch):
    """The retries are real; the wall-clock cost is not. Keeps the suite fast."""
    monkeypatch.setattr(probe_mod, "_sleep", lambda s: None)


# ------------------------------------------------------------- registry ---

def test_registry_ids_unique():
    ids = [e.id for e in SOURCES]
    assert len(ids) == len(set(ids)), "duplicate source id in registry"


def test_every_source_declares_a_licence():
    for e in SOURCES:
        assert e.licence, f"{e.id} has no licence"
        assert e.licence_url.startswith("http"), f"{e.id} has no licence URL"
        assert e.cadence in {"static", "annual", "continuous", "model"}, e.id


def test_dhs_sources_are_not_redistributable():
    """The DHS Terms of Use bar redistribution -- the purge depends on this."""
    assert BY_ID["dhs-api"].redistributable is False
    assert BY_ID["google-trends"].redistributable is False


def test_probe_kinds_are_known():
    known = {"head", "status", "hdx", "dhs", "dirls", "localfile"}
    for e in SOURCES:
        assert e.probe["kind"] in known, f"{e.id} uses unknown probe kind"


# ---------------------------------------------------------------- probes ---

def test_hdx_probe_parses_payload(monkeypatch):
    payload = {"result": {
        "metadata_modified": "2026-11-23T09:37:54",
        "license_id": "cc-by-igo",
        "resources": [
            {"name": "k.shp.zip", "format": "SHP",
             "created": "2026-08-14T07:15:03", "last_modified": ""},
        ],
    }}
    monkeypatch.setattr(probe_mod, "_get",
                        lambda u, m="GET": (200, {}, json.dumps(payload).encode()))
    r = probe_mod.probe_hdx("cod-ab-ken")
    assert r["status"] == "ok"
    assert r["fingerprint"]["metadata_modified"] == "2026-11-23T09:37:54"
    assert r["fingerprint"]["licence_id"] == "cc-by-igo"
    assert r["fingerprint"]["resources"]


def test_status_probe_5xx_is_error(monkeypatch):
    monkeypatch.setattr(probe_mod, "_get",
                        lambda u, m="GET": (502, {}, b""))
    r = probe_mod.probe_status("https://example.test")
    assert r["status"] == "error"
    assert "502" in r["detail"]


def test_status_probe_4xx_is_not_a_failure(monkeypatch):
    """A bot wall on a landing page is not evidence of a data change."""
    monkeypatch.setattr(probe_mod, "_get",
                        lambda u, m="GET": (403, {}, b""))
    assert probe_mod.probe_status("https://example.test")["status"] == "ok"


# ------------------------------------- transient failures: retry + mirrors
#
# This gate BLOCKS on NEEDS REVIEW, so it fails in both directions if written
# carelessly: an upstream that is merely busy must not stop a quarterly run,
# and an upstream that is genuinely down must not be shrugged off. Overpass
# does both -- it answers 502 "at capacity" for seconds at a time and hangs
# outright at others -- which is why analysis/overpass_fetch.py already cycles
# three instances and the probe was the last part of the pipeline still
# pinned to one host.

def test_status_probe_recovers_from_a_transient_5xx(monkeypatch):
    calls = []

    def fake(url, method="GET"):
        calls.append(url)
        return (502, {}, b"") if len(calls) < 3 else (200, {}, b"")

    monkeypatch.setattr(probe_mod, "_get", fake)
    r = probe_mod.probe_status("https://overpass-api.de/api/status")
    assert r["status"] == "ok", r
    assert len(calls) == 3, "a transient failure should be retried, not believed"


def test_status_probe_falls_through_to_a_mirror(monkeypatch):
    def fake(url, method="GET"):
        return (502, {}, b"") if "a.test" in url else (200, {}, b"")

    monkeypatch.setattr(probe_mod, "_get", fake)
    r = probe_mod.probe_status("https://a.test/status", ["https://b.test/status"])
    assert r["status"] == "ok", r
    assert "b.test" in r["detail"] and "a.test" in r["detail"], r["detail"]


def test_mirror_answer_does_not_change_the_fingerprint(monkeypatch):
    """
    The fingerprint is diffed against the lock to decide DRIFT, so it must not
    record which host answered. If it did, every mirror rotation would be
    reported as an upstream data change and the gate would cry wolf.
    """
    monkeypatch.setattr(probe_mod, "_get", lambda u, m="GET": (200, {}, b""))
    via_primary = probe_mod.probe_status("https://a.test/status",
                                        ["https://b.test/status"])

    def flaky(url, method="GET"):
        return (502, {}, b"") if "a.test" in url else (200, {}, b"")

    monkeypatch.setattr(probe_mod, "_get", flaky)
    via_mirror = probe_mod.probe_status("https://a.test/status",
                                       ["https://b.test/status"])
    assert via_primary["status"] == via_mirror["status"] == "ok"
    assert via_primary["fingerprint"] == via_mirror["fingerprint"], \
        "mirror rotation must not look like a release change"


def test_status_probe_error_names_every_host_tried(monkeypatch):
    """A real outage must be diagnosable from the report line alone."""
    monkeypatch.setattr(probe_mod, "_get", lambda u, m="GET": (503, {}, b""))
    r = probe_mod.probe_status("https://a.test/status", ["https://b.test/status"])
    assert r["status"] == "error", r
    assert "a.test" in r["detail"] and "b.test" in r["detail"], r["detail"]


def test_a_hung_host_is_not_hammered(monkeypatch):
    """
    A timeout already cost TIMEOUT seconds and a stalled peer usually stalls
    again, so repetition is the wrong lever there -- host diversity is. This
    pins the budget so nobody "fixes" a slow gate by raising RETRIES.
    """
    calls = []

    def fake(url, method="GET"):
        calls.append(url)
        return 0, {}, b"timed out"

    monkeypatch.setattr(probe_mod, "_get", fake)
    r = probe_mod.probe_status("https://a.test/status", ["https://b.test/status"])
    assert r["status"] == "error", r
    assert calls.count("https://a.test/status") == probe_mod.CONN_TRIES
    assert calls.count("https://b.test/status") == probe_mod.CONN_TRIES


def test_backoff_sleeps_between_attempts_but_not_after_the_last(monkeypatch):
    slept = []
    monkeypatch.setattr(probe_mod, "_sleep", slept.append)
    monkeypatch.setattr(probe_mod, "_get", lambda u, m="GET": (502, {}, b""))
    probe_mod.probe_status("https://a.test/status")
    assert len(slept) == probe_mod.RETRIES - 1, slept
    assert all(s <= probe_mod.BACKOFF_CAP for s in slept), slept


def test_retry_policy_is_per_failure_class():
    assert probe_mod._retry_limit(502) == probe_mod.RETRIES   # fast, transient
    assert probe_mod._retry_limit(0) == probe_mod.CONN_TRIES  # slow, stalled
    assert probe_mod._retry_limit(200) == 1                   # an answer
    assert probe_mod._retry_limit(403) == 1                   # a bot wall


def test_a_changed_failure_class_is_reported_in_full(monkeypatch):
    """
    A host that answers 502 and then times out is NOT the same story as one
    that merely times out, and the report line is the only diagnostic an
    operator gets -- so the whole sequence has to survive into the detail.
    """
    codes = iter([502, 0])

    def fake(url, method="GET"):
        return next(codes), {}, b""

    monkeypatch.setattr(probe_mod, "_get", fake)
    r = probe_mod.probe_status("https://a.test/status")
    assert r["status"] == "error", r
    assert "502" in r["detail"] and "timeout" in r["detail"], r["detail"]
    assert "a.test" in r["detail"], r["detail"]


def test_overpass_probe_is_not_pinned_to_one_host():
    """The fetch path cycles three instances; the probe must not be the lone
    single-host dependency left in the pipeline."""
    from urllib.parse import urlparse

    spec = BY_ID["osm-overpass"].probe
    assert spec["kind"] == "status"
    hosts = {urlparse(spec["url"]).netloc}
    for m in spec.get("mirrors", []):
        assert urlparse(m).netloc, f"mirror is not a URL: {m}"
        hosts.add(urlparse(m).netloc)
    assert len(hosts) >= 2, "osm-overpass probe still depends on one host"


# ------------------------------------------------------------------ fetch ---
#
# The fetcher is the only thing in the refresh layer that WRITES upstream
# data, so its guard rails are the tests that matter most: a fetch must never
# be able to damage a published artifact, and a bad download must never be
# able to replace a good cache file.

def test_fetch_refuses_to_write_outside_the_cache(tmp_path):
    """
    Derived outputs (analysis/out, webapp/data) are published results. The
    fetcher writes the cache; the analysis stages write the outputs. If the
    fetcher could write anywhere, a half-downloaded file could silently
    become a published number.
    """
    for bad in ("analysis/out/nairobi_admin.geojson",
                "webapp/data/nairobi_admin.json",
                "refresh/lockfile.json",
                "../escape.txt"):
        with pytest.raises(ValueError):
            fetch_mod._cache_target(tmp_path, bad)


def test_fetch_allows_the_cache(tmp_path):
    for good in ("analysis/cache/admin/ken_admin1.geojson",
                 "analysis/cache/admin/kenya_wards.zip"):
        assert fetch_mod._cache_target(tmp_path, good) is not None


def test_fetch_rejects_a_truncated_download(tmp_path, monkeypatch):
    """A short download must fail loudly instead of replacing a good file."""
    dest = tmp_path / "analysis/cache/admin/x.zip"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"GOOD ARCHIVE")

    chunks = [b"TRUNC"]

    class R:
        def read(self, n=-1):
            return chunks.pop(0) if chunks else b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(fetch_mod.urllib.request, "urlopen",
                        lambda req, timeout=None: R())
    monkeypatch.setattr(fetch_mod.time, "sleep", lambda s: None)
    with pytest.raises(IOError):
        fetch_mod._download("https://x.test/a.zip", dest, expected_size=999)
    assert dest.read_bytes() == b"GOOD ARCHIVE", \
        "a bad download replaced a good file"


def test_fetch_verifies_the_advertised_size(tmp_path, monkeypatch):
    """HDX advertises a size; if the bytes disagree, we do not trust the file."""
    dest = tmp_path / "analysis/cache/admin/x.zip"
    dest.parent.mkdir(parents=True)

    class R:
        def read(self, n=-1):
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(fetch_mod.urllib.request, "urlopen",
                        lambda req, timeout=None: R())
    with pytest.raises(IOError):
        fetch_mod._download("https://x.test/a.zip", dest, expected_size=1234)
    assert not dest.exists(), "a mismatched download was left in place"


def test_fetch_reports_an_unknown_resource_without_raising(monkeypatch):
    """A renamed upstream resource is a fact to report, not a crash."""
    monkeypatch.setattr(fetch_mod, "_package", lambda d: {
        "resources": [{"name": "other.zip", "url": "https://x.test/o.zip",
                       "size": 1, "created": "2026-01-01T00:00:00"}]})

    def no_network(*a, **k):
        raise AssertionError("fetch reached the download step on a bad spec")

    monkeypatch.setattr(fetch_mod, "_download", no_network)
    r = fetch_mod.fetch_entry(BY_ID["hdx-cod-ab"], root=ROOT)
    assert r["status"] == "error", r
    assert "ken_admin_boundaries" in r["detail"], r["detail"]


def test_fetch_leaves_non_fetchable_sources_alone():
    r = fetch_mod.fetch_entry(BY_ID["dhs-api"], root=ROOT)
    assert r["status"] == "skipped" and r["bytes"] == 0


def test_every_fetch_target_is_inside_the_cache():
    """Registry-level: no fetch spec may aim outside the cache."""
    for e in SOURCES:
        if not e.fetch:
            continue
        spec = e.fetch
        paths = [spec.get("archive", "")] + list(spec.get("members", {}).values())
        if spec.get("extract_to"):
            paths.append(spec["extract_to"])
        for p in paths:
            assert p.startswith("analysis/cache/"), f"{e.id} would write {p}"


def test_dirls_probe_detects_new_year(monkeypatch):
    """A year directory beyond what we cache must surface as NEW DATA."""
    index = {2021: ["ken_ppp_2021_1km_UNadj.tif"],
             2022: ["ken_ppp_2022_1km_UNadj.tif"],
             2023: ["ken_ppp_2023_1km_UNadj.tif"],
             2024: []}

    def fake_get(url, method="GET"):
        for year, files in index.items():
            if f"/{year}/KEN/" in url:
                if not files:
                    return 404, {}, b""
                body = "".join(f'<a href="{f}">{f}</a>' for f in files)
                return 200, {}, body.encode()
        return 404, {}, b""

    monkeypatch.setattr(probe_mod, "_get", fake_get)
    spec = {"url": "https://x/2021/KEN/", "pattern": r"ken_ppp_\d{4}_1km_UNadj\.tif",
            "year_dir_base": "https://x", "max_year_probe": 2,
            "_expected_year": 2022}
    r = probe_mod.probe_dirls(spec)
    assert r["status"] == "ok"
    assert any("2023" in n for n in r["novel"]), r


def test_dirls_probe_empty_listing_is_error(monkeypatch):
    monkeypatch.setattr(probe_mod, "_get", lambda u, m="GET": (404, {}, b""))
    r = probe_mod.probe_dirls({"url": "https://x/", "pattern": r".*"})
    assert r["status"] == "error"


# ------------------------------------------------------------- reconcile ---

def _summary(ipv_men=None, rate_drift=False):
    """A minimal by_year block shaped like stage 16's real output."""
    rows = []
    for i, year in enumerate((2021, 2030)):
        pop = 1_000_000.0
        w_rate = 0.03 * (1.1 if (rate_drift and i == 1) else 1.0)
        rows.append({
            "year": year, "surface": "diagnosis",
            "population": pop, "population_women_15_49": 500_000.0,
            "population_men_15_49": 500_000.0,
            "burden_women": 500_000.0 * w_rate,
            "burden_men": 500_000.0 * 0.044,
            "burden_total": 500_000.0 * (w_rate + 0.044),
            "treated_women": 1000.0, "treated_men": 1000.0,
        })
        rows.append({
            "year": year, "surface": "ipv_linked",
            "population": pop, "population_women_15_49": 500_000.0,
            "population_men_15_49": 500_000.0,
            "burden_women": 500_000.0 * 0.172,
            "burden_men": ipv_men,
            "burden_total": 500_000.0 * (0.172 + (ipv_men or 0) / 500_000.0),
            "treated_women": 1000.0, "treated_men": None,
        })
    return {"county_rates": {"women_pct": 3.0, "men_pct": 4.4},
            "by_year": rows, "n_cells": 196}


def test_rate_stability_passes_on_coherent_output():
    c = rec_mod.check_rate_stability(_summary())
    assert c.status == "ok", c.detail


def test_rate_stability_breaks_on_temporal_incoherence():
    c = rec_mod.check_rate_stability(_summary(rate_drift=True))
    assert c.status == "break"
    assert c.critical


def test_male_ipv_guard_catches_the_original_bug():
    """Stage 16 once copied women's prevalence onto men, doubling the total."""
    c = rec_mod.check_male_not_invented(_summary(ipv_men=86_000.0))
    assert c.status == "break"
    assert c.critical


def test_male_ipv_guard_passes_on_null():
    assert rec_mod.check_male_not_invented(_summary()).status == "ok"


def test_treated_le_burden_breaks_on_impossible_treatment():
    s = _summary()
    s["by_year"][0]["treated_women"] = s["by_year"][0]["burden_women"] * 2
    assert rec_mod.check_treated_le_burden(s).status == "break"


def test_kdhs_parse_matches_published_totals():
    kdhs = {"n_counties": 47, "parsed_weighted_women_pct": 4.016,
            "national_women_pct": 4.0, "parsed_weighted_men_pct": 3.08,
            "national_men_pct": 3.1}
    assert rec_mod.check_kdhs_parse(kdhs).status == "ok"


def test_kdhs_parse_breaks_on_county_shortfall():
    kdhs = {"n_counties": 46, "parsed_weighted_women_pct": 4.016,
            "national_women_pct": 4.0, "parsed_weighted_men_pct": 3.08,
            "national_men_pct": 3.1}
    assert rec_mod.check_kdhs_parse(kdhs).status == "break"


def test_population_check_skips_without_a_baseline():
    c = rec_mod.check_population_moved(_summary(), {"headline": {}})
    assert c.status == "skip"


def test_population_check_flags_movement_as_drift():
    lock = {"headline": {"pop_2021": 1_200_000.0, "pop_2030": 1_300_000.0}}
    c = rec_mod.check_population_moved(_summary(), lock)
    assert c.status == "drift"


def test_summarise_ignores_skip_for_verdict():
    checks = [rec_mod.Check("a", "ok", ""), rec_mod.Check("b", "skip", "")]
    assert rec_mod.summarise(checks)["status"] == "ok"


def test_summarise_reports_critical_breaks():
    checks = [rec_mod.Check("a", "ok", ""),
              rec_mod.Check("b", "break", "", critical=True)]
    s = rec_mod.summarise(checks)
    assert s["status"] == "break"
    assert s["critical_breaks"] == ["b"]


# ---------------------------------------------------------------- report ---

def test_report_markdown_verdict_matches_payload():
    payload = {
        "generated_at": "2026-12-07T17:00:00+00:00",
        "previous_run": None, "verdict": "break",
        "counts": {"ok": 2, "drift": 0, "skip": 0, "break": 1},
        "critical_breaks": ["rate_stability"],
        "new_data": [], "unreachable": [], "sources": [],
        "checks": [{"name": "rate_stability", "status": "break",
                    "detail": "x", "critical": True}],
    }
    md = report_mod.render_md(payload, BY_ID)
    assert "BROKEN" in md
    assert "rate_stability" in md


def test_report_flags_new_data_and_actionables():
    payload = {
        "generated_at": "2026-12-07T17:00:00+00:00", "previous_run": None,
        "verdict": "drift", "counts": {"ok": 1, "drift": 0, "skip": 0, "break": 0},
        "critical_breaks": [], "unreachable": [], "checks": [], "sources": [],
        "new_data": [{"source": "worldpop-2021plus",
                      "detail": "WorldPop 2023 Kenya available"}],
        "actionable": ["worldpop-2021plus"],
    }
    md = report_mod.render_md(payload, BY_ID)
    assert "New data available" in md
    assert "Standing opportunities" in md
    assert "2023" in md

# ------------------------------------------------- cell sums / freshness ---

def _write_cells(path, rows):
    """Write a minimal cell-level CSV in the shape stage 16 emits."""
    lines = ["s2_l12,year,surface,population,rate_women,rate_men,"
             "burden_women,burden_men,treated_women,treated_men"]
    for r in rows:
        lines.append(
            f"{r['cell']},{r['year']},{r['surface']},{r['pop']},0.1,,"
            f"{r['bw']},{r.get('bm','')},1,"
        )
    path.write_text("\n".join(lines) + "\n")


def test_cell_sums_reconcile_with_summary(tmp_path, monkeypatch):
    rows = [
        {"cell": "a", "year": 2021, "surface": "ipv_linked",
         "pop": 600.0, "bw": 60.0},
        {"cell": "b", "year": 2021, "surface": "ipv_linked",
         "pop": 400.0, "bw": 40.0},
    ]
    _write_cells(tmp_path / "nairobi_mh_burden_2021_2030.csv", rows)
    monkeypatch.setattr(rec_mod, "OUT", tmp_path)
    summ = {"by_year": [{"year": 2021, "surface": "ipv_linked",
                         "population": 1000.0, "burden_women": 100.0,
                         "burden_men": None}]}
    c = rec_mod.check_cell_sums(summ)
    assert c.status == "ok", c.detail


def test_cell_sums_break_on_hand_edited_summary(tmp_path, monkeypatch):
    """A summary that no longer equals its own cells must fail loudly."""
    rows = [{"cell": "a", "year": 2021, "surface": "ipv_linked",
             "pop": 1000.0, "bw": 100.0}]
    _write_cells(tmp_path / "nairobi_mh_burden_2021_2030.csv", rows)
    monkeypatch.setattr(rec_mod, "OUT", tmp_path)
    summ = {"by_year": [{"year": 2021, "surface": "ipv_linked",
                         "population": 1000.0, "burden_women": 999.0,
                         "burden_men": None}]}
    c = rec_mod.check_cell_sums(summ)
    assert c.status == "break"
    assert c.critical


def test_cell_sums_break_when_male_burden_hidden_in_cells(tmp_path, monkeypatch):
    """Cells carrying a male burden the summary reports as null is a break."""
    rows = [{"cell": "a", "year": 2021, "surface": "ipv_linked",
             "pop": 1000.0, "bw": 100.0, "bm": 80.0}]
    _write_cells(tmp_path / "nairobi_mh_burden_2021_2030.csv", rows)
    monkeypatch.setattr(rec_mod, "OUT", tmp_path)
    summ = {"by_year": [{"year": 2021, "surface": "ipv_linked",
                         "population": 1000.0, "burden_women": 100.0,
                         "burden_men": None}]}
    c = rec_mod.check_cell_sums(summ)
    assert c.status == "break"


def test_cache_freshness_flags_a_stale_cache(tmp_path, monkeypatch):
    cached = tmp_path / "data.geojson"
    cached.write_text("{}")
    # Backdate the cached file to well before the release.
    import os
    old = 1_600_000_000
    os.utime(cached, (old, old))

    from refresh.registry import Entry
    entry = Entry(id="x", name="X", kind="dataset", licence="CC0",
                  licence_url="https://x", redistributable=True,
                  cadence="continuous", url="https://x",
                  probe={"kind": "hdx", "dataset": "x"},
                  artifacts=(str(cached),))
    probes = [{"source_id": "x", "status": "ok",
               "fingerprint": {"metadata_modified": "2026-12-01T00:00:00",
                               "resources": {"f": {"created": "2026-12-01T00:00:00"}}}}]
    c = rec_mod.check_cache_freshness(probes, {"x": entry})
    assert c.status == "drift"
    assert c.values["stale"][0]["source"] == "x"


def test_cache_freshness_ok_when_same_day(tmp_path):
    """A same-day cache must not be called stale (timezone, not staleness)."""
    from datetime import datetime, timezone
    from refresh.registry import Entry

    cached = tmp_path / "data.geojson"
    cached.write_text("{}")
    stamp = "2026-12-01T07:15:00"
    epoch = datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc).timestamp()
    import os
    os.utime(cached, (epoch + 7200, epoch + 7200))   # +2h: still the same day

    entry = Entry(id="x", name="X", kind="dataset", licence="CC0",
                  licence_url="https://x", redistributable=True,
                  cadence="continuous", url="https://x",
                  probe={"kind": "hdx", "dataset": "x"},
                  artifacts=(str(cached),))
    probes = [{"source_id": "x", "status": "ok",
               "fingerprint": {"resources": {"f": {"created": stamp}}}}]
    assert rec_mod.check_cache_freshness(probes, {"x": entry}).status == "ok"


def test_cache_freshness_skips_unreachable_sources():
    """An unreachable probe must not be read as 'fresh' or 'stale'."""
    c = rec_mod.check_cache_freshness(
        [{"source_id": "x", "status": "error", "fingerprint": {}}],
        {"x": object()})
    assert c.status == "ok"     # nothing checked, nothing claimed stale
