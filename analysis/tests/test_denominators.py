#!/usr/bin/env python3
"""
test_denominators.py - the population denominator is the whole ballgame.

`analysis/denominators.py` is the single source of truth for the women-15-49
and men-15-49 shares that turn a prevalence into a burden. Two bugs lived here
before it existed:

  1. burden = prevalence * TOTAL population, which multiplies a women-only
     prevalence by men, children and the elderly -- a 3.13x overstatement in
     Nairobi.
  2. stage 16 set rate_ipv_men = rate_ipv_women, inventing a male IPV rate that
     KDHS never measured, and doubling the headline.

These tests pin the shares to the census values, guard against a "simplification"
to the national share, and check the emitted forecast actually obeys the
no-male-IPV invariant. They are cheap and they fail loudly if the constant is
edited without re-deriving it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "out"

sys.path.insert(0, str(ROOT / "analysis"))

import denominators as D  # noqa: E402


# --- the census constants ---------------------------------------------------

def test_census_shares_match_volume_iii():
    """Shares are 1,405,171/4,396,828 = 0.3195874 and 1,362,609/4,396,828 = 0.3099073."""
    assert D.WOMEN_15_49_SHARE == pytest.approx(0.319587, abs=1e-6)
    assert D.MEN_15_49_SHARE == pytest.approx(0.309907, abs=1e-6)


def test_shares_come_from_the_census_counts():
    """The shares must be derived, not hand-typed: recompute from the counts."""
    assert D.WOMEN_15_49_SHARE == pytest.approx(
        D.NAIROBI_CENSUS_FEMALE_15_49 / D.NAIROBI_CENSUS_TOTAL, rel=1e-12
    )
    assert D.MEN_15_49_SHARE == pytest.approx(
        D.NAIROBI_CENSUS_MALE_15_49 / D.NAIROBI_CENSUS_TOTAL, rel=1e-12
    )


def test_nairobi_share_exceeds_the_national_share():
    """Nairobi is far more adult than Kenya: 0.3196 vs the national 0.2543.

    Substituting the national share would understate Nairobi's women 15-49
    population by 20%, so this is a regression guard, not a tautology.
    """
    NATIONAL_WOMEN_15_49_SHARE = 0.2543  # 12,094,679 / 47,564,296
    assert D.WOMEN_15_49_SHARE > NATIONAL_WOMEN_15_49_SHARE
    assert D.WOMEN_15_49_SHARE / NATIONAL_WOMEN_15_49_SHARE == pytest.approx(
        1.257, abs=0.01
    )


def test_women_and_men_shares_leave_room_for_children_and_elderly():
    """15-49 of both sexes is ~63% of Nairobi, not ~100%."""
    combined = D.WOMEN_15_49_SHARE + D.MEN_15_49_SHARE
    assert 0.60 < combined < 0.66
    # women are the majority in the 15-49 band in Nairobi, but only slightly
    assert 1.0 < D.WOMEN_15_49_SHARE / D.MEN_15_49_SHARE < 1.10


def test_total_to_women_ratio_is_the_documented_overstatement():
    """The 3.13x figure quoted in REPORT.md/README is this ratio."""
    assert 1.0 / D.WOMEN_15_49_SHARE == pytest.approx(3.13, abs=0.01)


# --- the helper functions ---------------------------------------------------

def test_women_15_49_reproduces_the_census_count():
    """Applying the share to the census total returns the census female count."""
    assert D.women_15_49(D.NAIROBI_CENSUS_TOTAL) == pytest.approx(
        D.NAIROBI_CENSUS_FEMALE_15_49, rel=1e-9
    )
    assert D.men_15_49(D.NAIROBI_CENSUS_TOTAL) == pytest.approx(
        D.NAIROBI_CENSUS_MALE_15_49, rel=1e-9
    )


def test_helpers_are_linear_in_population():
    """A cell with twice the population has twice the women 15-49."""
    for pop in (0.0, 1.0, 500.0, 4_673_267.0):
        assert D.women_15_49(2 * pop) == pytest.approx(2 * D.women_15_49(pop))
        assert D.men_15_49(2 * pop) == pytest.approx(2 * D.men_15_49(pop))
    assert D.women_15_49(0.0) == 0.0


def test_helpers_are_strictly_smaller_than_total_population():
    """The bug being guarded: a burden can never exceed the people it counts."""
    for pop in (1.0, 1_000.0, 4_673_267.0):
        assert D.women_15_49(pop) < pop
        assert D.men_15_49(pop) < pop


def test_denominator_note_states_the_estimability_limit():
    note = D.DENOMINATOR_NOTE.lower()
    assert "women" in note and "men" in note
    assert "not estimable" in note
    assert "15-49" in note


# --- the emitted forecast obeys the invariant -------------------------------

SUMMARY = OUT / "nairobi_mh_forecast_summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="run analysis/16_mh_forecast.py first")
def test_ipv_surface_reports_no_male_burden():
    """1,960/1,960 ipv_linked cell-years carry burden_men = null.

    This is the invariant that kills the doubled headline: if a male IPV rate is
    ever reintroduced, burden_men becomes non-null and this fails.
    """
    rows = json.loads(SUMMARY.read_text())["by_year"]
    ipv = [r for r in rows if r["surface"] == "ipv_linked"]
    assert ipv, "no ipv_linked rows in the summary"
    for r in ipv:
        assert r["burden_men"] is None, f"male IPV burden invented for {r['year']}"
        assert r["burden_total"] == r["burden_women"]
        # the equal-rate scenario is retained, labelled, and excluded
        assert r["burden_men_if_rate_equal"] is not None
        assert r["burden_men_if_rate_equal"] < r["burden_total"] * 1.1


@pytest.mark.skipif(not SUMMARY.exists(), reason="run analysis/16_mh_forecast.py first")
def test_diagnosis_surface_does_report_both_sexes():
    """KDHS does measure diagnosis for men, so that surface keeps both."""
    rows = json.loads(SUMMARY.read_text())["by_year"]
    dx = [r for r in rows if r["surface"] == "diagnosis"]
    assert dx
    for r in dx:
        assert r["burden_men"] is not None and r["burden_men"] > 0
        # parts are rounded to whole persons independently of the total, so a
        # +/-1 person gap is expected arithmetic, not a bug
        assert r["burden_total"] == pytest.approx(
            r["burden_women"] + r["burden_men"], abs=2.0
        )


@pytest.mark.skipif(not SUMMARY.exists(), reason="run analysis/16_mh_forecast.py first")
def test_summary_carries_the_denominator_caveat():
    caveats = " ".join(json.loads(SUMMARY.read_text())["data_caveats"]).lower()
    assert "denominator" in caveats
    assert "3.1" in caveats or "3.13" in caveats
    assert "not estimable" in caveats
