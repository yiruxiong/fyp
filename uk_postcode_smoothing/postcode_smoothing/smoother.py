"""
smoother.py
===========

The "easy to use" front door of the package. Most users will only ever
touch what's in this file:

  - `smooth_postcode_risk(...)`  : one-shot function, good for exploring
    a single historical dataset (fit and apply in one call).

  - `PostcodeSmoother`           : a small scikit-learn-style class with
    `.fit(...)` / `.transform(...)`, which is what you want in a real
    pricing pipeline: FIT the smoothed hexagon table once on your
    historical experience, then TRANSFORM (look up) that table for new
    postcodes at quote/renewal time, without recomputing the smoothing
    from scratch every time.

Both are thin wrappers around hexgrid.py / aggregate.py / credibility.py
-- read those modules' docstrings for the underlying maths.
"""

from __future__ import annotations

import h3
import pandas as pd

from .aggregate import aggregate_by_hex, weighted_global_mean
from .credibility import smooth_hex_values
from .hexgrid import DEFAULT_RESOLUTION, add_h3_cell


def smooth_postcode_risk(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    value_col: str,
    weight_col: str | None = None,
    resolution: int = DEFAULT_RESOLUTION,
    k_ring: int = 1,
    credibility_k: float = 100.0,
    distance_decay: float = 0.5,
    hex_col: str = "h3_cell",
    out_col: str | None = None,
) -> pd.DataFrame:
    """
    One-shot convenience function: given a row-per-postcode (or
    row-per-policy) dataframe, return it with an added column of
    spatially-smoothed, credibility-weighted values.

    Typical usage in a motor insurance pricing context
    ----------------------------------------------------
        1. Fit your main rating model (GLM/GBM) on everything EXCEPT
           location (driver age, vehicle group, NCD, annual mileage...).
        2. Compute a residual per policy: actual claims / expected claims
           from that model (a ratio around 1.0), or a working residual if
           using a log-link GLM.
        3. Call this function with `value_col` = that residual and
           `weight_col` = exposure (e.g. vehicle-years), so the geographic
           smoothing only has to explain risk your other factors could
           NOT already explain, and each postcode's contribution reflects
           how much you actually observed there.
        4. The resulting `smoothed_<value_col>` per postcode is your
           geographic rating factor / relativity, multiplied onto the
           base premium from step 1.

    See PostcodeSmoother below if you need to fit on historical data and
    then apply the result to a separate batch of new postcodes (the more
    common production setup).

    Parameters mirror hexgrid.add_h3_cell / aggregate.aggregate_by_hex /
    credibility.smooth_hex_values -- see those docstrings for details on
    resolution, k_ring, credibility_k and distance_decay.

    Returns
    -------
    A copy of `df` with two extra columns: `hex_col` (the H3 cell each
    row fell in) and `out_col` (default: "smoothed_<value_col>"), holding
    the smoothed geographic estimate for that row's hexagon.
    """
    out_col = out_col or f"smoothed_{value_col}"

    with_cells = add_h3_cell(df, lat_col, lon_col, resolution=resolution, out_col=hex_col)
    hex_stats = aggregate_by_hex(with_cells, hex_col=hex_col, value_col=value_col, weight_col=weight_col)
    hex_stats = smooth_hex_values(
        hex_stats,
        resolution=resolution,
        hex_col=hex_col,
        k_ring=k_ring,
        credibility_k=credibility_k,
        distance_decay=distance_decay,
    )

    lookup = hex_stats.set_index(hex_col)["smoothed_value"]
    result = with_cells.copy()
    result[out_col] = result[hex_col].map(lookup)
    return result


class PostcodeSmoother:
    """
    Fit-once, apply-many-times version of the smoothing pipeline.

    Fit it on historical policy/claims data (with known outcomes), then
    use `.transform()` to look up the smoothed geographic factor for any
    postcode -- including brand-new postcodes at quote time that never
    appeared in the historical data, thanks to the neighbour/global-mean
    fallback described in `.transform()` below.

    Example
    -------
        smoother = PostcodeSmoother(resolution=7, credibility_k=200)
        smoother.fit(historical_df, lat_col="lat", lon_col="lon",
                     value_col="ae_ratio", weight_col="exposure")

        # ... later, for a new batch of quotes ...
        quotes["geo_factor"] = smoother.transform(
            quotes, lat_col="lat", lon_col="lon"
        )
    """

    def __init__(
        self,
        resolution: int = DEFAULT_RESOLUTION,
        k_ring: int = 1,
        credibility_k: float = 100.0,
        distance_decay: float = 0.5,
        hex_col: str = "h3_cell",
    ):
        self.resolution = resolution
        self.k_ring = k_ring
        self.credibility_k = credibility_k
        self.distance_decay = distance_decay
        self.hex_col = hex_col

        # Populated by .fit()
        self.hex_table_: pd.DataFrame | None = None
        self.global_mean_: float | None = None

    def fit(
        self,
        df: pd.DataFrame,
        lat_col: str,
        lon_col: str,
        value_col: str,
        weight_col: str | None = None,
    ) -> "PostcodeSmoother":
        """
        Build the smoothed hexagon lookup table from historical data.
        Stores the result on the instance (`self.hex_table_`); does not
        modify or return `df`.
        """
        with_cells = add_h3_cell(df, lat_col, lon_col, resolution=self.resolution, out_col=self.hex_col)
        hex_stats = aggregate_by_hex(with_cells, hex_col=self.hex_col, value_col=value_col, weight_col=weight_col)
        hex_stats = smooth_hex_values(
            hex_stats,
            resolution=self.resolution,
            hex_col=self.hex_col,
            k_ring=self.k_ring,
            credibility_k=self.credibility_k,
            distance_decay=self.distance_decay,
        )
        self.hex_table_ = hex_stats.set_index(self.hex_col)
        self.global_mean_ = weighted_global_mean(hex_stats)
        return self

    def transform(
        self,
        df: pd.DataFrame,
        lat_col: str,
        lon_col: str,
        max_neighbor_search: int = 5,
    ) -> pd.Series:
        """
        Look up the smoothed geographic value for every row of `df`.

        Three cases, in order:
          1. The row's postcode falls in a hexagon we saw during `fit()`
             -> return that hexagon's smoothed_value directly.
          2. It falls in a hexagon we've never seen (e.g. a new-build
             estate, or just sparse historical data there), but a nearby
             hexagon (within `max_neighbor_search` rings) WAS seen during
             fit -> return the nearest seen hexagon's smoothed_value.
             This reuses the same "borrow from your neighbours" logic as
             the main smoothing step, just applied at lookup time.
          3. Nothing was seen anywhere nearby -> fall back to the overall
             portfolio average from `fit()` (`self.global_mean_`), which
             is always a safe, defined answer.

        Returns
        -------
        A pandas Series aligned with `df`'s index, ready to assign to a
        new column (e.g. `df["geo_factor"] = smoother.transform(...)`).
        """
        if self.hex_table_ is None:
            raise RuntimeError("PostcodeSmoother.transform() called before .fit()")

        with_cells = add_h3_cell(df, lat_col, lon_col, resolution=self.resolution, out_col="_lookup_cell")
        known_cells = set(self.hex_table_.index)

        values = []
        for cell in with_cells["_lookup_cell"]:
            if cell in known_cells:
                values.append(self.hex_table_.loc[cell, "smoothed_value"])
                continue

            # Expand outward ring by ring until we find ANY previously-fit
            # hexagon, then use its smoothed value. This only runs for
            # cells that were entirely unseen during fit(), so it does not
            # slow down the common case above.
            found = None
            for k in range(1, max_neighbor_search + 1):
                ring_cells = set(h3.grid_disk(cell, k)) & known_cells
                if ring_cells:
                    # Multiple fit-time hexagons at the same ring distance:
                    # average their smoothed values (exposure-weighted).
                    subset = self.hex_table_.loc[list(ring_cells)]
                    found = (subset["smoothed_value"] * subset["total_weight"]).sum() / subset["total_weight"].sum()
                    break
            values.append(found if found is not None else self.global_mean_)

        return pd.Series(values, index=df.index)
