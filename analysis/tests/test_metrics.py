#!/usr/bin/env python3
"""
test_metrics.py - the forecast metric computation must not flatter the model.

Stage 04 reports MAE / RMSE / R2 / R2_log / MAPE / sMAPE. Each has a trap:
R2 goes negative on a worse-than-mean forecast (and must be allowed to),
MAPE explodes on tiny clusters (hence the 500-person floor), and sMAPE must
stay bounded when the truth is zero. These tests pin those behaviours down.
"""
from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))

pop = import_module("04_population_forecast")


def test_perfect_forecast_scores_zero_error():
    y = np.array([100.0, 500.0, 5000.0, 20000.0])
    m = pop.metrics(y, y)
    assert m["n"] == 4
    assert m["MAE"] == 0.0
    assert m["RMSE"] == 0.0
    assert m["R2"] == 1.0
    assert m["sMAPE"] == 0.0
    assert m["MAPE"] == 0.0


def test_r2_is_allowed_to_go_negative():
    """A forecast worse than the mean must be reported as such, not clamped."""
    y = np.array([10.0, 20.0, 30.0, 40.0])
    m = pop.metrics(y, np.full(4, 1000.0))
    assert m["R2"] < 0


def test_mape_ignores_clusters_below_the_floor():
    """The 3-person cluster with a 40-person error must not enter MAPE."""
    y = np.array([3.0, 600.0, 900.0])
    p = np.array([43.0, 660.0, 990.0])
    m = pop.metrics(y, p)
    assert m["MAPE_floor_people"] == 500.0
    assert m["MAPE_n"] == 2                    # only the two big clusters
    assert m["MAPE"] == pytest.approx(0.10, abs=1e-6)   # 60/600, 90/900


def test_mape_is_none_when_every_cluster_is_small():
    y = np.array([3.0, 8.0, 40.0])
    m = pop.metrics(y, y * 2)
    assert m["MAPE"] is None
    assert m["MAPE_n"] == 0


def test_smape_stays_bounded_at_zero_truth():
    """sMAPE must not divide by zero when the truth is 0."""
    y = np.array([0.0, 100.0])
    m = pop.metrics(y, np.array([50.0, 100.0]))
    assert 0.0 <= m["sMAPE"] <= 2.0
    assert np.isfinite(m["sMAPE"])


def test_nan_rows_are_dropped_not_zeroed():
    y = np.array([100.0, np.nan, 300.0, 400.0])
    p = np.array([110.0, 500.0, 300.0, 400.0])
    m = pop.metrics(y, p)
    assert m["n"] == 3                      # the NaN pair is excluded
    assert m["MAE"] == pytest.approx(3.333, abs=1e-3)


def test_too_few_observations_reports_only_n():
    m = pop.metrics(np.array([5.0]), np.array([6.0]))
    assert m == {"n": 1}
    m0 = pop.metrics(np.array([]), np.array([]))
    assert m0 == {"n": 0}


def test_r2_log_tolerates_negative_predictions():
    """TimesFM emitted negative populations; log1p(clip) must not produce NaN."""
    y = np.array([100.0, 200.0, 300.0])
    p = np.array([-5.0, 200.0, 300.0])
    m = pop.metrics(y, p)
    assert np.isfinite(m["R2_log"])


def test_mae_and_rmse_are_consistent():
    y = np.array([100.0, 200.0])
    p = np.array([110.0, 180.0])
    m = pop.metrics(y, p)
    assert m["MAE"] == pytest.approx(15.0, abs=1e-6)
    assert m["RMSE"] == pytest.approx(np.sqrt((100 + 400) / 2), abs=1e-3)
