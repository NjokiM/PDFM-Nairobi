#!/usr/bin/env python3
"""
test_panel.py - join integrity for the DHS cluster panel and its embeddings.

The panel is built by joining cluster coordinates, WorldPop rasters, weather,
nightlights and the 330-dim embedding matrix on cluster_id. A duplicated key
anywhere in that chain silently inflates every downstream total, which is
exactly the class of bug that produced the 291k double-count noted in
REPORT.md. These tests guard the key itself, not the values.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "out"

PANEL = OUT / "panel_clusters.parquet"
EMB = OUT / "embeddings_clusters.parquet"

pytestmark = pytest.mark.skipif(
    not PANEL.exists(),
    reason="needs DHS restricted microdata, which is not redistributable (see DATA_SOURCES.md)",
)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_parquet(PANEL)


@pytest.fixture(scope="module")
def emb() -> pd.DataFrame:
    if not EMB.exists():
        pytest.skip("needs DHS restricted microdata, which is not redistributable")
    return pd.read_parquet(EMB)


def test_cluster_id_is_unique(panel):
    assert panel.cluster_id.is_unique, (
        f"{int(panel.cluster_id.duplicated().sum())} duplicated cluster_id values"
    )


def test_cluster_id_has_no_nulls(panel):
    assert not panel.cluster_id.isna().any()


def test_no_duplicate_coordinate_pairs(panel):
    """Two clusters at the same coordinate would be a coordinate-join artifact."""
    assert not panel.duplicated(["LATNUM", "LONGNUM"]).any()


def test_coordinates_are_inside_kenya(panel):
    assert panel.LATNUM.between(-5.0, 5.1).all()
    assert panel.LONGNUM.between(33.8, 42.0).all()


def test_nairobi_cluster_count_is_stable(panel):
    """The report quotes 58 Nairobi clusters; a join that drops or duplicates
    rows would move this number and every Nairobi total with it."""
    nai = panel[panel.ADM1NAME.str.strip().str.lower() == "nairobi"]
    assert len(nai) == 58


def test_every_panel_cluster_has_an_embedding(panel, emb):
    missing = set(panel.cluster_id) - set(emb.cluster_id)
    assert not missing, f"{len(missing)} clusters have no embedding row"


def test_embedding_key_is_unique_and_complete(emb):
    assert emb.cluster_id.is_unique
    assert not emb.cluster_id.isna().any()


META_COLS = {"cluster_id", "latitude", "longitude",
             "adm1name", "DHSREGNA", "urban", "is_nairobi"}


def test_embedding_block_has_330_features(emb):
    """128 trends + 128 maps + 74 weather = 330, the PDFM recipe width."""
    feat_cols = [c for c in emb.columns if c not in META_COLS]
    assert len(feat_cols) == 330, (
        f"{len(feat_cols)} feature columns, expected 330: "
        f"{sorted(set(emb.columns) - set(feat_cols))}"
    )


def test_embedding_values_are_finite(emb):
    feat = emb.drop(columns=list(META_COLS)).to_numpy(dtype="float64")
    assert np.isfinite(feat).all(), "non-finite values in the embedding matrix"


def test_population_columns_are_positive_or_nan(panel):
    """Zero population is a raster no-data sentinel and must never reach a sum."""
    pop_cols = [c for c in panel.columns if c.startswith("All_Population_Count_")]
    assert pop_cols, "no WorldPop columns on the panel"
    vals = panel[pop_cols].to_numpy(dtype="float64")
    finite = vals[np.isfinite(vals)]
    assert (finite > 0).all(), "zero/negative population values survived the join"


def test_merging_panel_and_embeddings_does_not_inflate_rows(panel, emb):
    """The exact check that catches a many-to-many join."""
    merged = panel.merge(emb, on="cluster_id", how="inner", validate="one_to_one")
    assert len(merged) == len(panel)
