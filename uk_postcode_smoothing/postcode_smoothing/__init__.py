"""
postcode_smoothing
===================

A small, dependency-light package for spatially smoothing UK postcode-level
insurance risk data using Uber's H3 hexagonal grid
(https://www.uber.com/us/en/blog/h3/), combined with actuarial credibility
weighting.

Quickstart
----------
    from postcode_smoothing import smooth_postcode_risk

    result = smooth_postcode_risk(
        df,
        lat_col="lat", lon_col="lon",
        value_col="ae_ratio",      # e.g. actual/expected claims residual
        weight_col="exposure",     # e.g. vehicle-years
    )
    # result["smoothed_ae_ratio"] is your geographic rating factor

For a fit-once/apply-to-new-quotes workflow, see `PostcodeSmoother`.

See the top-level README.md for the full worked example and an
explanation of the underlying method (spatial pooling + Buhlmann
credibility).
"""

from .aggregate import aggregate_by_hex, weighted_global_mean
from .credibility import credibility_z, smooth_hex_values
from .hexgrid import DEFAULT_RESOLUTION, RESOLUTION_GUIDE, add_h3_cell, cell_centroid
from .smoother import PostcodeSmoother, smooth_postcode_risk

__all__ = [
    "smooth_postcode_risk",
    "PostcodeSmoother",
    "add_h3_cell",
    "cell_centroid",
    "aggregate_by_hex",
    "weighted_global_mean",
    "smooth_hex_values",
    "credibility_z",
    "RESOLUTION_GUIDE",
    "DEFAULT_RESOLUTION",
]

__version__ = "0.1.0"
