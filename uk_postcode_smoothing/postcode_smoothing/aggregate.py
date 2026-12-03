"""
aggregate.py
============

Step 2 of the pipeline: collapse row-level records (one row per postcode /
policy / claim) down to one row per H3 hexagon, computing a
weighted-average "raw" statistic per hexagon.

This is plain weighted averaging -- no smoothing happens here yet. The
point is just to go from "thousands of individual postcodes, most with
almost no data" to "hundreds of hexagons, each pooling several postcodes
worth of data together", which is already a big head start before we do
any neighbour-smoothing or credibility weighting in credibility.py.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def aggregate_by_hex(
    df: pd.DataFrame,
    hex_col: str,
    value_col: str,
    weight_col: str | None = None,
) -> pd.DataFrame:
    """
    Collapse `df` to one row per hexagon in `hex_col`.

    Parameters
    ----------
    df : output of `hexgrid.add_h3_cell` (must contain `hex_col`).
    value_col : the column to average per hexagon. In an insurance
        setting this is usually a RESIDUAL from your main rating model
        (e.g. actual claims / expected claims from a GLM that already
        accounts for driver age, vehicle group, NCD, etc.), NOT the raw
        claims cost. Smoothing residuals means you are only asking H3 to
        explain the geographic risk that your other rating factors
        couldn't already explain -- see the package README for the full
        worked example.
    weight_col : optional column of positive weights (e.g. exposure in
        vehicle-years, or claim count). If omitted, every row gets
        weight 1, i.e. a plain average.

    Returns
    -------
    DataFrame with one row per hexagon and columns:
      - hex_col           : the H3 cell id
      - "n_records"       : number of input rows in that hexagon
      - "total_weight"    : sum of weights in that hexagon (== n_records
                             if weight_col is None)
      - "raw_mean"        : weight_col-weighted average of value_col in
                             that hexagon (this is the noisy, un-smoothed
                             estimate -- credibility.py turns this into a
                             smoothed_value)
    """
    work = df[[hex_col, value_col]].copy()

    if weight_col is None:
        work["_weight"] = 1.0
    else:
        work["_weight"] = df[weight_col].astype(float)
        n_bad = (work["_weight"] <= 0).sum()
        if n_bad:
            # Zero/negative exposure rows would either divide-by-zero or
            # silently cancel out other rows' contribution, so we drop
            # them rather than let them corrupt the weighted average.
            warnings.warn(
                f"Dropping {n_bad} row(s) with non-positive '{weight_col}' "
                "before aggregating (weights must be > 0)."
            )
            work = work[work["_weight"] > 0]

    work["_weighted_value"] = work[value_col] * work["_weight"]

    grouped = work.groupby(hex_col, sort=False).agg(
        n_records=(value_col, "size"),
        total_weight=("_weight", "sum"),
        _weighted_value_sum=("_weighted_value", "sum"),
    )
    grouped["raw_mean"] = grouped["_weighted_value_sum"] / grouped["total_weight"]
    grouped = grouped.drop(columns="_weighted_value_sum").reset_index()

    return grouped


def weighted_global_mean(hex_df: pd.DataFrame, weight_col: str = "total_weight",
                          value_col: str = "raw_mean") -> float:
    """
    The overall, portfolio-wide weighted average across all hexagons.

    This is the "prior" that thin-data hexagons get pulled towards in
    credibility.py -- i.e. "if I know nothing about this specific area,
    my best guess is the national average".
    """
    weights = hex_df[weight_col].to_numpy()
    values = hex_df[value_col].to_numpy()
    return float(np.average(values, weights=weights))
