#!/usr/bin/env python3
"""
test_geo.py - coordinate round-trips for the geospatial primitives.

Covers the two places a silent sign flip or degree/radian mix-up would survive
all the way into the report: S2 cell tokens (stage 13's grid identity) and the
great-circle distance used for facility accessibility (stage 18).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))

pytest.importorskip("s2sphere", reason="s2sphere is required by stage 13")

from importlib import import_module  # noqa: E402

s13 = import_module("13_superresolution")


def test_s2_token_is_stable_for_the_same_point():
    a = s13.s2_tokens([-1.2921], [36.8219])[0]
    b = s13.s2_tokens([-1.2921], [36.8219])[0]
    assert a == b


def test_s2_token_round_trips_back_to_the_input_point():
    """Decode the token and check the centre lands back inside the cell."""
    import s2sphere

    lat, lon = -1.2921, 36.8219
    token = s13.s2_tokens([lat], [lon])[0]
    cell = s2sphere.CellId.from_token(token)
    got = cell.to_lat_lng()
    assert cell.level() == 12
    # An L12 cell is ~1 km, so the centre must be well under 0.01 deg away.
    assert abs(got.lat().degrees - lat) < 0.01
    assert abs(got.lng().degrees - lon) < 0.01
    # and re-encoding the decoded centre must give the same token back
    assert s13.s2_tokens([got.lat().degrees], [got.lng().degrees])[0] == token


def test_s2_token_isolates_neighbouring_1km_cells():
    """Two points 0.02 deg apart must not collapse to the same L12 token."""
    lat, lon = -1.2921, 36.8219
    a = s13.s2_tokens([lat], [lon])[0]
    b = s13.s2_tokens([lat + 0.02], [lon + 0.02])[0]
    assert a != b


def test_s2_token_level_changes_with_level():
    lat, lon = -1.2921, 36.8219
    t12 = s13.s2_tokens([lat], [lon], level=12)[0]
    t10 = s13.s2_tokens([lat], [lon], level=10)[0]
    assert t12 != t10
    assert len(t10) <= len(t12)


def test_haversine_is_zero_and_symmetric():
    s18 = import_module("18_facilities")
    h = s18.haversine
    assert h(-1.2921, 36.8219, -1.2921, 36.8219) == pytest.approx(0.0, abs=1e-9)
    d1 = h(-1.2921, 36.8219, -1.3000, 36.9000)
    d2 = h(-1.3000, 36.9000, -1.2921, 36.8219)
    assert d1 == pytest.approx(d2, rel=1e-12)


def test_haversine_matches_a_known_distance():
    """Nairobi CBD -> Mombasa island is ~440 km great-circle."""
    s18 = import_module("18_facilities")
    d = float(s18.haversine(-1.2921, 36.8219, -4.0435, 39.6682))
    assert 430.0 < d < 450.0


def test_haversine_one_degree_of_latitude_is_about_111_km():
    s18 = import_module("18_facilities")
    d = float(s18.haversine(0.0, 36.0, 1.0, 36.0))
    assert d == pytest.approx(111.19, abs=0.2)


def test_haversine_antimeridian_is_short_not_long():
    """179E -> 179W is 2 degrees apart, not 358."""
    s18 = import_module("18_facilities")
    d = float(s18.haversine(0.0, 179.0, 0.0, -179.0))
    assert d == pytest.approx(222.4, abs=1.0)


def test_haversine_handles_arrays():
    import numpy as np

    s18 = import_module("18_facilities")
    lats = np.array([-1.2921, -1.30, -1.35])
    d = s18.haversine(lats, np.full(3, 36.8219), -1.2921, 36.8219)
    assert d.shape == (3,)
    assert math.isclose(float(d[0]), 0.0, abs_tol=1e-9)
    assert float(d[2]) > 0.0
