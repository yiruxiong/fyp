"""Tests for aggregate.py -- weighted averaging per hexagon."""

import warnings

import pandas as pd
import pytest

from postcode_smoothing.aggregate import aggregate_by_hex, weighted_global_mean


def test_aggregate_unweighted_is_plain_mean():
    # Two rows in hex "A", one in hex "B", no weight column supplied ->
    # should behave like a simple (unweighted) average per group.
    df = pd.DataFrame({
        "h3_cell": ["A", "A", "B"],
        "value": [10.0, 20.0, 5.0],
    })
    out = aggregate_by_hex(df, hex_col="h3_cell", value_col="value")
    out = out.set_index("h3_cell")

    assert out.loc["A", "n_records"] == 2
    assert out.loc["A", "total_weight"] == 2.0
    assert out.loc["A", "raw_mean"] == pytest.approx(15.0)
    assert out.loc["B", "raw_mean"] == pytest.approx(5.0)


def test_aggregate_weighted_average_matches_hand_calc():
    # hex "A": value=10 with weight=1, value=20 with weight=3
    # weighted mean = (10*1 + 20*3) / (1+3) = 70/4 = 17.5
    df = pd.DataFrame({
        "h3_cell": ["A", "A"],
        "value": [10.0, 20.0],
        "exposure": [1.0, 3.0],
    })
    out = aggregate_by_hex(df, hex_col="h3_cell", value_col="value", weight_col="exposure")
    assert out.loc[0, "raw_mean"] == pytest.approx(17.5)
    assert out.loc[0, "total_weight"] == pytest.approx(4.0)


def test_aggregate_drops_non_positive_weights_with_warning():
    df = pd.DataFrame({
        "h3_cell": ["A", "A", "A"],
        "value": [10.0, 20.0, 999.0],
        "exposure": [1.0, 1.0, 0.0],  # last row has zero exposure
    })
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = aggregate_by_hex(df, hex_col="h3_cell", value_col="value", weight_col="exposure")
        assert any("non-positive" in str(w.message) for w in caught)

    # The zero-exposure row must not have influenced the mean at all.
    assert out.loc[0, "n_records"] == 2
    assert out.loc[0, "raw_mean"] == pytest.approx(15.0)


def test_weighted_global_mean_matches_hand_calc():
    hex_df = pd.DataFrame({
        "h3_cell": ["A", "B"],
        "total_weight": [1.0, 3.0],
        "raw_mean": [10.0, 20.0],
    })
    # (10*1 + 20*3) / 4 = 17.5
    assert weighted_global_mean(hex_df) == pytest.approx(17.5)
