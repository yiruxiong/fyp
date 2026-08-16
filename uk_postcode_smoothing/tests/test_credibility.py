"""
Tests for credibility.py -- the core smoothing maths (neighbour pooling +
Buhlmann credibility blending).
"""

import h3
import pandas as pd
import pytest

from postcode_smoothing.aggregate import weighted_global_mean
from postcode_smoothing.credibility import credibility_z, smooth_hex_values


# --- credibility_z: pure formula sanity checks -----------------------------

def test_credibility_z_zero_exposure_is_zero_trust():
    assert credibility_z(0, k=100) == pytest.approx(0.0)


def test_credibility_z_at_k_is_exactly_half():
    # By definition Z = n/(n+k), so when n == k, Z must be exactly 0.5.
    assert credibility_z(100, k=100) == pytest.approx(0.5)


def test_credibility_z_monotonic_increasing_with_exposure():
    z_small = credibility_z(10, k=100)
    z_medium = credibility_z(100, k=100)
    z_large = credibility_z(10_000, k=100)
    assert 0 <= z_small < z_medium < z_large < 1


# --- smooth_hex_values: k_ring=0 (credibility only, no spatial pooling) ----

def test_smooth_hex_values_k_ring_zero_is_pure_credibility_shrinkage():
    cell = h3.latlng_to_cell(51.5007, -0.1246, 9)
    hex_df = pd.DataFrame({
        "h3_cell": [cell],
        "n_records": [5],
        "total_weight": [5.0],
        "raw_mean": [42.0],
    })
    out = smooth_hex_values(hex_df, resolution=9, k_ring=0, credibility_k=100.0, distance_decay=0.5)

    # With only one hexagon in the whole dataset, the "global mean" and
    # the hexagon's own raw_mean are the same number (42.0), so the blend
    # must also be exactly 42.0 regardless of the credibility weight.
    assert out.loc[0, "neighborhood_mean"] == pytest.approx(42.0)
    assert out.loc[0, "smoothed_value"] == pytest.approx(42.0)
    # Sanity-check the credibility weight itself: n=5, k=100 -> Z = 5/105.
    assert out.loc[0, "credibility_z"] == pytest.approx(5 / 105)


# --- smooth_hex_values: neighbour pooling with a known hex geometry -------

def _ring1_neighbors(cell):
    return sorted(set(h3.grid_disk(cell, 1)) - {cell})


def test_smooth_hex_values_pools_only_present_neighbors_no_decay():
    resolution = 9
    center = h3.latlng_to_cell(51.5007, -0.1246, resolution)
    neighbors = _ring1_neighbors(center)
    n1, n2 = neighbors[0], neighbors[1]  # only include 2 of the 6 real neighbours

    hex_df = pd.DataFrame({
        "h3_cell": [center, n1, n2],
        "n_records": [10, 10, 10],
        "total_weight": [10.0, 5.0, 5.0],
        "raw_mean": [100.0, 200.0, 0.0],
    })

    out = smooth_hex_values(
        hex_df, resolution=resolution, k_ring=1, credibility_k=1e9,  # huge k -> Z ~ 0 for everyone
        distance_decay=1.0,  # no distance decay: ring-1 counts same as self
    )

    # Hand calc for `center`'s neighborhood_mean: weighted avg of the
    # THREE present cells (center + n1 + n2); the other 4 real H3
    # neighbours are absent from hex_df and must be ignored entirely.
    # (100*10 + 200*5 + 0*5) / (10+5+5) = 2000/20 = 100.0
    center_row = out[out["h3_cell"] == center].iloc[0]
    assert center_row["neighborhood_mean"] == pytest.approx(100.0)

    # With credibility_k enormous, Z is ~0 for every hexagon (tiny
    # exposure relative to k), so smoothed_value collapses to the global
    # mean for ALL hexagons, regardless of their own neighborhood_mean.
    global_mean = weighted_global_mean(hex_df)
    assert out["credibility_z"].max() < 1e-6
    assert out["smoothed_value"].apply(lambda v: v == pytest.approx(global_mean, rel=1e-6)).all()


def test_smooth_hex_values_high_credibility_trusts_neighborhood_mean():
    resolution = 9
    center = h3.latlng_to_cell(51.5007, -0.1246, resolution)
    neighbors = _ring1_neighbors(center)
    n1 = neighbors[0]

    hex_df = pd.DataFrame({
        "h3_cell": [center, n1],
        "n_records": [1000, 1000],
        "total_weight": [1_000_000.0, 1_000_000.0],  # huge exposure -> Z ~ 1
        "raw_mean": [100.0, 100.0],
    })
    out = smooth_hex_values(hex_df, resolution=resolution, k_ring=1, credibility_k=1.0, distance_decay=1.0)

    assert out["credibility_z"].min() > 0.999999
    # Both cells have the same raw_mean, so neighborhood_mean and
    # smoothed_value should both land essentially on 100.0.
    assert out["smoothed_value"].apply(lambda v: v == pytest.approx(100.0, rel=1e-6)).all()


def test_smooth_hex_values_rejects_bad_params():
    hex_df = pd.DataFrame({
        "h3_cell": ["dummy"], "n_records": [1], "total_weight": [1.0], "raw_mean": [1.0],
    })
    with pytest.raises(ValueError):
        smooth_hex_values(hex_df, resolution=9, distance_decay=0.0)
    with pytest.raises(ValueError):
        smooth_hex_values(hex_df, resolution=9, k_ring=-1)
    with pytest.raises(ValueError):
        smooth_hex_values(hex_df, resolution=9, credibility_k=0)
