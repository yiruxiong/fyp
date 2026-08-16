"""
quickstart.py
==============

A runnable, end-to-end demo of the postcode_smoothing package using
SYNTHETIC data (no real UK postcode file is required to run this).

What this script does
----------------------
1. Fakes up a small motor insurance portfolio scattered around England,
   with a "hidden" high-risk hotspot cluster (imagine: an area with a lot
   of theft or a flood-prone postcode sector) plus pure random noise
   everywhere else.
2. Shows why using the RAW per-point residual directly would be a bad
   rating factor: most points are near-unique, so the raw value is just
   noise, and it wouldn't generalise to a new policy at a nearby but
   previously-unseen address.
3. Runs `smooth_postcode_risk` to get a smoothed, credibility-weighted
   geographic factor per point, and shows that:
     a) the smoothed values are far less noisy (lower variance) than the
        raw values, and
     b) the hidden hotspot cluster is still clearly visible in the
        smoothed output -- i.e. smoothing removes noise without erasing
        genuine geographic signal.
4. Demonstrates the fit/transform workflow for scoring brand-new
   postcodes that were never in the historical ("training") data.

Run with:  python examples/quickstart.py
(after `pip install -e .` from the project root)
"""

import numpy as np
import pandas as pd

from postcode_smoothing import PostcodeSmoother, smooth_postcode_risk

rng = np.random.default_rng(42)


def make_synthetic_portfolio(n_background=800, n_hotspot=60):
    """
    Build a fake portfolio dataframe with columns:
      lat, lon   : WGS84 coordinates (stand-in for geocoded postcodes)
      exposure   : vehicle-years on cover (weight column)
      residual   : actual/expected claims ratio from an (imaginary)
                   upstream rating model that already accounts for
                   driver/vehicle factors -- so on average it should be
                   about 1.0 EXCEPT where there's a real geographic effect
    """
    # Background: policies scattered across a wide area of England, with
    # residuals noisily centred on 1.0 (no real geographic signal here --
    # just naturally noisy, especially where exposure is thin).
    lat_bg = rng.uniform(51.3, 53.5, n_background)
    lon_bg = rng.uniform(-2.5, 0.2, n_background)
    exposure_bg = rng.uniform(0.05, 1.5, n_background)  # mostly thin exposure
    residual_bg = rng.normal(1.0, 0.35, n_background)

    # Hidden hotspot: a tight cluster of policies around a single
    # postcode-sector-sized area with a genuinely elevated residual
    # (~1.6x expected), e.g. a real theft/flood hotspot.
    lat_hot = 52.48 + rng.normal(0, 0.01, n_hotspot)   # around Birmingham
    lon_hot = -1.90 + rng.normal(0, 0.01, n_hotspot)
    exposure_hot = rng.uniform(0.1, 1.0, n_hotspot)
    residual_hot = rng.normal(1.6, 0.3, n_hotspot)

    df = pd.DataFrame({
        "lat": np.concatenate([lat_bg, lat_hot]),
        "lon": np.concatenate([lon_bg, lon_hot]),
        "exposure": np.concatenate([exposure_bg, exposure_hot]),
        "residual": np.concatenate([residual_bg, residual_hot]),
    })
    return df


def main():
    df = make_synthetic_portfolio()

    print(f"Synthetic portfolio: {len(df)} policies")
    print(f"Raw residual: mean={df['residual'].mean():.3f}, std={df['residual'].std():.3f}\n")

    # --- One-shot smoothing -------------------------------------------------
    # resolution=8 (~460m hexagons, roughly "postcode sector"-sized) is a
    # reasonable starting point for UK motor business; credibility_k=20
    # means a hexagon needs ~20 vehicle-years of exposure to be "50%
    # credible" on its own number.
    result = smooth_postcode_risk(
        df,
        lat_col="lat", lon_col="lon",
        value_col="residual", weight_col="exposure",
        resolution=8, k_ring=1, credibility_k=20.0,
    )

    print(f"Smoothed residual: mean={result['smoothed_residual'].mean():.3f}, "
          f"std={result['smoothed_residual'].std():.3f}")
    print("-> smoothed std should be noticeably lower than raw std: noise reduced.\n")

    # Does the hotspot survive smoothing? Compare the average smoothed
    # value inside vs. outside the hotspot's bounding box.
    in_hotspot = (result["lat"].between(52.4, 52.56)) & (result["lon"].between(-2.0, -1.8))
    print(f"Mean smoothed value INSIDE hotspot area:  {result.loc[in_hotspot, 'smoothed_residual'].mean():.3f}")
    print(f"Mean smoothed value OUTSIDE hotspot area: {result.loc[~in_hotspot, 'smoothed_residual'].mean():.3f}")
    print("-> the hotspot should still be clearly elevated: real signal is preserved.\n")

    # --- Fit / transform workflow (production-style) ------------------------
    # Fit on the historical portfolio above, then score a few brand-new
    # quote postcodes -- including one right in the hotspot, one in a
    # thin-data area, and one somewhere never seen before (e.g. Cornwall).
    smoother = PostcodeSmoother(resolution=8, k_ring=1, credibility_k=20.0)
    smoother.fit(df, lat_col="lat", lon_col="lon", value_col="residual", weight_col="exposure")

    new_quotes = pd.DataFrame({
        "postcode_label": ["near hotspot centre", "background area", "unseen area (Cornwall)"],
        "lat": [52.481, 52.00, 50.26],
        "lon": [-1.898, -1.20, -5.05],
    })
    new_quotes["geo_factor"] = smoother.transform(new_quotes, lat_col="lat", lon_col="lon")
    print("New quotes scored with the fitted smoother:")
    print(new_quotes.to_string(index=False))


if __name__ == "__main__":
    main()
