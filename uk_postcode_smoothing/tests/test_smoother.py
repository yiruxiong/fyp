"""
End-to-end tests for smoother.py: the public API most users will call.

These use small synthetic "postcode" datasets (a cluster of points around
central London) rather than real postcode data, since the package itself
is coordinate-source agnostic -- it only needs lat/lon, however you got
them (e.g. from the ONS NSPL file).
"""

import numpy as np
import pandas as pd
import pytest

from postcode_smoothing import PostcodeSmoother, smooth_postcode_risk


def _make_synthetic_portfolio(n=300, seed=0):
    rng = np.random.default_rng(seed)
    # Scatter points in a small box around central London.
    lat = 51.50 + rng.normal(0, 0.01, n)
    lon = -0.12 + rng.normal(0, 0.01, n)
    exposure = rng.uniform(0.1, 2.0, n)
    # A residual centred at 1.0 (actual/expected) with noise -- this
    # stands in for a claims-cost residual from an upstream rating model.
    residual = rng.normal(1.0, 0.3, n)
    return pd.DataFrame({"lat": lat, "lon": lon, "exposure": exposure, "residual": residual})


def test_smooth_postcode_risk_adds_expected_columns_and_no_nans():
    df = _make_synthetic_portfolio()
    out = smooth_postcode_risk(
        df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure",
        resolution=8,
    )
    assert "h3_cell" in out.columns
    assert "smoothed_residual" in out.columns
    assert len(out) == len(df)
    assert out["smoothed_residual"].notna().all()


def test_smoothing_reduces_variance_vs_raw_postcode_level_noise():
    # The whole point of smoothing: the spread of smoothed values across
    # rows should be materially SMALLER than the spread of the raw,
    # per-row residuals, because thin-data hexagons get pulled towards
    # neighbourhood/global estimates instead of keeping their own noise.
    df = _make_synthetic_portfolio(n=500, seed=1)
    out = smooth_postcode_risk(
        df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure",
        resolution=9, credibility_k=50.0,
    )
    assert out["smoothed_residual"].std() < out["residual"].std()


def test_high_exposure_hex_stays_close_to_its_own_mean_low_exposure_shrinks_more():
    # Build a portfolio with two well-separated clusters at a coarse
    # resolution so each cluster is its own hexagon (or small set of
    # hexagons) with no neighbours in the dataset -- isolating the
    # credibility effect from spatial pooling.
    rng = np.random.default_rng(2)

    # Cluster A: lots of policies (high exposure), consistently high residual.
    n_a = 200
    lat_a = 51.50 + rng.normal(0, 0.0005, n_a)
    lon_a = -0.12 + rng.normal(0, 0.0005, n_a)
    exposure_a = np.full(n_a, 5.0)
    residual_a = np.full(n_a, 2.0)

    # Cluster B: a single policy (low exposure), an extreme residual.
    n_b = 1
    lat_b = 52.50 + rng.normal(0, 0.0005, n_b)
    lon_b = -1.90 + rng.normal(0, 0.0005, n_b)
    exposure_b = np.full(n_b, 0.01)
    residual_b = np.full(n_b, 10.0)

    df = pd.DataFrame({
        "lat": np.concatenate([lat_a, lat_b]),
        "lon": np.concatenate([lon_a, lon_b]),
        "exposure": np.concatenate([exposure_a, exposure_b]),
        "residual": np.concatenate([residual_a, residual_b]),
    })

    out = smooth_postcode_risk(
        df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure",
        resolution=9, credibility_k=10.0,
    )

    smoothed_a = out.loc[out["residual"] == 2.0, "smoothed_residual"].iloc[0]
    smoothed_b = out.loc[out["residual"] == 10.0, "smoothed_residual"].iloc[0]

    # Cluster A has huge exposure (200 * 5.0 = 1000 >> credibility_k=10),
    # so it should stay very close to its own raw mean of 2.0.
    assert smoothed_a == pytest.approx(2.0, abs=0.05)
    # Cluster B has almost no exposure, so its wild raw value of 10.0
    # must be pulled substantially towards the portfolio average -- it
    # should end up much closer to cluster A's level than to 10.0.
    assert smoothed_b < 6.0


def test_postcode_smoother_fit_transform_matches_one_shot_function():
    df = _make_synthetic_portfolio(n=200, seed=3)

    one_shot = smooth_postcode_risk(
        df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure",
        resolution=8, credibility_k=50.0,
    )

    smoother = PostcodeSmoother(resolution=8, credibility_k=50.0)
    smoother.fit(df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure")
    transformed = smoother.transform(df, lat_col="lat", lon_col="lon")

    np.testing.assert_allclose(
        transformed.to_numpy(), one_shot["smoothed_residual"].to_numpy(), rtol=1e-9,
    )


def test_postcode_smoother_transform_handles_unseen_location_via_fallback():
    df = _make_synthetic_portfolio(n=200, seed=4)
    smoother = PostcodeSmoother(resolution=9, credibility_k=50.0)
    smoother.fit(df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure")

    # A point far from anything seen during fit (middle of the North Sea) ->
    # must fall back to the global mean rather than erroring or returning NaN.
    unseen = pd.DataFrame({"lat": [56.0], "lon": [3.0]})
    result = smoother.transform(unseen, lat_col="lat", lon_col="lon", max_neighbor_search=2)

    assert result.notna().all()
    assert result.iloc[0] == pytest.approx(smoother.global_mean_)


def test_postcode_smoother_transform_before_fit_raises():
    smoother = PostcodeSmoother()
    with pytest.raises(RuntimeError):
        smoother.transform(pd.DataFrame({"lat": [51.5], "lon": [-0.1]}), "lat", "lon")
