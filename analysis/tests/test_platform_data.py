#!/usr/bin/env python3
"""test_platform_data.py — invariants of the planning-platform bundle (stage 22).

The platform is the decision-support surface of this thesis: a wrong number here
is a wrong decision, not a wrong chart. These tests pin the properties that are
cheap to check and catastrophic to get wrong:

  * denominators — a burden is a rate times women 15-49, never total population
  * closure       — ward / sub-county / county totals add up
  * estimability  — untreated <= burden, and the male IPV half stays absent
  * geometry      — a specialist facility is a subset of the broad set, so its
                    distance can never exceed the broad-set distance
  * priority rule — top-quartile untreated burden AND > 3 km from a specialist
  * serialisation — every file parses, and nothing is NaN

Run: .venv/bin/python -m pytest analysis/tests/test_platform_data.py -q
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "webapp" / "data" / "platform"
OUT = ROOT / "analysis" / "out"

sys.path.insert(0, str(ROOT / "analysis"))

pytestmark = pytest.mark.skipif(
    not (P / "summary.json").exists(),
    reason="run analysis/22_platform_data.py first",
)

PRIORITY_KM = 3.0


def load(name: str):
    text = (P / name).read_text()

    def no_constants(x):
        raise ValueError(f"non-finite constant {x!r} in {name}")

    return json.loads(text, parse_constant=no_constants)


@pytest.fixture(scope="module")
def summary():
    return load("summary.json")


@pytest.fixture(scope="module")
def cells():
    return load("cells.json")["cells"]


@pytest.fixture(scope="module")
def admin():
    return load("admin.json")


@pytest.fixture(scope="module")
def facilities():
    return load("facilities_all.json")


# --- serialisation -----------------------------------------------------------

def test_every_platform_file_parses_and_is_finite():
    """allow_nan=False at write time; parse_constant catches a NaN that slipped in."""
    for name in ("summary.json", "cells.json", "admin.json", "facilities_all.json"):
        doc = load(name)
        assert doc, f"{name} is empty"


def test_no_unmeasured_value_is_zero():
    """The male IPV half is unmeasured, so it must be null, never 0."""
    doc = load("summary.json")
    for r in doc["by_year"]:
        if r["surface"] == "ipv_linked":
            assert r["burden_men"] is None
            assert r["treated_men"] is None


# --- denominators ------------------------------------------------------------

def test_cell_women_share_matches_the_census_share(cells):
    """Each cell keeps stage 13's women-15-49 share; it must stay near census."""
    from denominators import WOMEN_15_49_SHARE

    ratios = []
    for c in cells.values():
        for w, p in zip(c["women"], c["pop"]):
            if w and p:
                ratios.append(w / p)
    assert ratios
    assert min(ratios) == pytest.approx(WOMEN_15_49_SHARE, abs=0.01)
    assert max(ratios) == pytest.approx(WOMEN_15_49_SHARE, abs=0.01)


def test_city_women_share_is_the_census_share(summary):
    """City women 15-49 / population is 0.3196, not the national 0.2543."""
    t = summary["totals"]["ipv_linked"][0]
    assert t["women_15_49"] / t["population"] == pytest.approx(0.3196, abs=0.002)


# --- closure -----------------------------------------------------------------

def test_areas_close_on_the_county(admin):
    """Ward and sub-county sums reproduce the county within rounding of 1 dp."""
    county = admin["county"]["pop_2021"]
    ward_sum = math.fsum(w["pop_2021"] or 0.0 for w in admin["wards"])
    sub_sum = math.fsum(s["pop_2021"] or 0.0 for s in admin["subcounties"])
    assert ward_sum == pytest.approx(county, rel=1e-6)
    assert sub_sum == pytest.approx(county, rel=1e-6)
    assert admin["closure"]["max_abs_diff"] < 1.0


def test_every_sub_county_has_a_value(admin):
    """17 sub-counties, all with cells: areal weighting leaves no hole."""
    assert len(admin["subcounties"]) == 17
    assert all(s["has_cells"] for s in admin["subcounties"])
    assert all(s["pop_2030"] for s in admin["subcounties"])
    assert len(admin["wards"]) == 84


def test_each_cell_names_exactly_one_sub_county(cells, admin):
    names = {s["name"] for s in admin["subcounties"]}
    for c in cells.values():
        assert isinstance(c["sub_county"], str)
        assert c["sub_county"] in names
        assert c["ward"] in {w["name"] for w in admin["wards"]}


# --- estimability ------------------------------------------------------------

def test_untreated_never_exceeds_burden(cells):
    for c in cells.values():
        for s, series in c["burden"].items():
            for b, t in zip(series, c["treated"][s]):
                if b is None or t is None:
                    continue
                assert 0 <= t <= b + 1e-9, f"{c['id']} {s}: treated {t} > burden {b}"


def test_cell_totals_reconcile_with_stage_16(summary):
    """Stage 16 rounds to 1 dp; the cell sum may differ by a couple of people."""
    for s in summary["surfaces"]:
        for ref, ct in zip(summary["totals"][s], summary["cell_totals"][s]):
            assert ct["year"] == ref["year"]
            assert abs(ct["burden"] - ref["burden"]) < 2.0
            assert abs(ct["treated"] - ref["treated"]) < 2.0
            assert ct["untreated"] == pytest.approx(ct["burden"] - ct["treated"], abs=0.11)


# --- geometry ----------------------------------------------------------------

def test_specialist_distance_never_exceeds_broad_distance(cells):
    """The 5 specialist facilities are a subset of the 52 broad ones."""
    for c in cells.values():
        assert c["d_spec_km"] >= c["d_broad_km"] - 1e-9, c["id"]


def test_access_distances_are_plausible(cells):
    d = [c["d_spec_km"] for c in cells.values()]
    assert 0 < min(d) < 2.0, "some cell should sit on top of Mathari / KNH"
    assert max(d) < 40.0, "Nairobi is ~40 km across; a larger distance means bad geometry"


def test_facility_sets_are_nested(facilities):
    assert facilities["counts"]["specialist"] == 5
    assert facilities["counts"]["broad"] == 52
    spec = {(f["name"], f["lat"], f["lon"]) for f in facilities["specialist"]}
    broad = {(f["name"], f["lat"], f["lon"]) for f in facilities["broad"]}
    assert spec <= broad


# --- the planning rule -------------------------------------------------------

def _priority(cells, km=PRIORITY_KM, q=0.75):
    vals = np.array([(c["burden"]["ipv_linked"][-1] or 0.0) - (c["treated"]["ipv_linked"][-1] or 0.0)
                     for c in cells.values()])
    thr = float(np.quantile(vals, q))
    return {c["id"] for c in cells.values()
            if ((c["burden"]["ipv_linked"][-1] or 0.0) - (c["treated"]["ipv_linked"][-1] or 0.0)) >= thr
            and c["d_spec_km"] > km}, thr


def test_priority_rule_flags_top_quartile_and_far(cells):
    flagged, thr = _priority(cells)
    assert flagged, "the priority rule should flag some cells"
    for cid in flagged:
        c = cells[cid]
        assert c["d_spec_km"] > PRIORITY_KM
        assert (c["burden"]["ipv_linked"][-1] - c["treated"]["ipv_linked"][-1]) >= thr


def test_priority_rule_on_a_synthetic_cell():
    """A cell in the top quartile AND far from care is flagged; near care is not."""
    base = {"burden": {"ipv_linked": [0] * 9 + [1000.0]}, "treated": {"ipv_linked": [0] * 9 + [100.0]}}
    near = {"id": "near", **base, "d_spec_km": 1.0}
    far = {"id": "far", **base, "d_spec_km": 9.0}
    low = {"id": "low", "burden": {"ipv_linked": [0] * 9 + [1.0]},
           "treated": {"ipv_linked": [0] * 9 + [0.0]}, "d_spec_km": 9.0}
    flagged, _thr = _priority({"near": near, "far": far, "low": low})
    assert flagged == {"far"}


def test_summary_priority_block_matches_the_rule(cells, summary):
    flagged, _thr = _priority(cells)
    assert set(summary["priority"]["cells"]) == flagged
    assert summary["priority"]["threshold_km"] == PRIORITY_KM
