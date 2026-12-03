"""
credibility.py
===============

Step 3 of the pipeline, and the mathematical heart of the package: turn
each hexagon's noisy `raw_mean` (from aggregate.py) into a `smoothed_value`
by combining two well-known ideas:

1. SPATIAL SMOOTHING (the H3 / Uber-blog idea)
   A hexagon's estimate is pooled with its H3 neighbours ("k-ring"),
   with farther rings counting for less ("distance decay"). This is
   exactly the trick Uber describes using H3 for: instead of trusting one
   sparse cell's number in isolation, borrow strength from the
   surrounding area, which is usually similar in risk (same town, same
   flood plain, same traffic density, etc.).

2. CREDIBILITY WEIGHTING (a standard actuarial technique, "Buhlmann
   credibility")
   Even after spatial pooling, some neighbourhoods still have very little
   total exposure. Credibility theory blends the area's own estimate with
   the overall portfolio average, and the blend ratio (Z, between 0 and 1)
   increases as the area accumulates more exposure/evidence:

       smoothed_value = Z * area_estimate + (1 - Z) * global_mean
       Z = n / (n + k)

   where `n` is the exposure/weight backing the area estimate, and `k` is
   a tunable constant: "the amount of exposure needed to be, roughly,
   50% credible". Small n -> Z near 0 -> mostly the global average
   (safe, low-variance). Large n -> Z near 1 -> mostly trust the area's
   own (spatially pooled) number.

Together: first borrow strength from your neighbours, then decide how
much to trust the result vs. falling back to the portfolio average.
"""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd

from .aggregate import weighted_global_mean


def credibility_z(n: np.ndarray | float, k: float) -> np.ndarray | float:
    """
    Buhlmann-style credibility weight, Z = n / (n + k), for exposure/
    weight array (or scalar) `n` and credibility constant `k`.

    Z is always in [0, 1):
      - n = 0            -> Z = 0   (no data -> zero trust, use global mean)
      - n = k            -> Z = 0.5 (exactly "half credible" by definition)
      - n -> infinity     -> Z -> 1  (lots of data -> fully trust the area)

    `k` is the main "how aggressive is the smoothing" dial in this whole
    package: a bigger `k` means you demand more exposure before trusting
    a hexagon's own number, i.e. more smoothing / more shrinkage towards
    the national average.
    """
    n = np.asarray(n, dtype=float)
    return n / (n + k)


def smooth_hex_values(
    hex_df: pd.DataFrame,
    resolution: int,
    hex_col: str = "h3_cell",
    weight_col: str = "total_weight",
    mean_col: str = "raw_mean",
    n_col: str = "n_records",
    k_ring: int = 1,
    credibility_k: float = 100.0,
    distance_decay: float = 0.5,
) -> pd.DataFrame:
    """
    Compute a spatially-smoothed, credibility-weighted value per hexagon.

    Parameters
    ----------
    hex_df : output of `aggregate.aggregate_by_hex`.
    resolution : the H3 resolution `hex_df`'s cells were built at (needed
        so we know we're comparing cells at the same grid level).
    k_ring : how many rings of neighbours to pool with (0 = no spatial
        pooling at all, just credibility-shrink each hexagon's own raw
        mean towards the global mean; 1 = pool with immediate neighbours;
        2 = pool with neighbours-of-neighbours too, etc.). Bigger k_ring
        = smoother map, but risks blurring together genuinely different
        areas -- start small (1) and increase only if the map still looks
        noisy.
    credibility_k : the credibility constant `k` described in the module
        docstring above. Set it to roughly the amount of exposure
        (whatever units `weight_col` is in -- e.g. vehicle-years) you'd
        want to see in a hexagon before you'd trust its number at 50%
        weight. If unsure, start with the default and eyeball the
        resulting map; increase it if isolated hexagons still look like
        noisy outliers, decrease it if the whole map looks too flat.
    distance_decay : how much less influence each additional ring of
        distance has, applied as `distance_decay ** grid_distance`. Must
        be in (0, 1]. 1.0 = no decay (every hexagon within k_ring counts
        equally); smaller values fade neighbours out quickly with
        distance. Default 0.5 means each extra ring counts for half as
        much as the one before.

    Returns
    -------
    `hex_df` with three extra columns:
      - "neighborhood_mean" : the exposure- and distance-weighted average
                               of raw_mean across the hexagon and its
                               k_ring neighbours (step 1, spatial pooling)
      - "credibility_z"     : the Z weight described above (step 2)
      - "smoothed_value"    : Z * neighborhood_mean + (1-Z) * global_mean
                               -- this is the number you actually use as
                               your geographic rating factor / relativity.
    """
    if not (0 < distance_decay <= 1):
        raise ValueError(f"distance_decay must be in (0, 1], got {distance_decay}")
    if k_ring < 0:
        raise ValueError(f"k_ring must be >= 0, got {k_ring}")
    if credibility_k <= 0:
        raise ValueError(f"credibility_k must be > 0, got {credibility_k}")

    hex_df = hex_df.reset_index(drop=True).copy()
    global_mean = weighted_global_mean(hex_df, weight_col=weight_col, value_col=mean_col)

    # Fast lookup from cell id -> (raw_mean, weight) for neighbour pooling.
    means = dict(zip(hex_df[hex_col], hex_df[mean_col]))
    weights = dict(zip(hex_df[hex_col], hex_df[weight_col]))

    neighborhood_means = []
    for cell in hex_df[hex_col]:
        # grid_disk gives every cell within k_ring hops, INCLUDING `cell`
        # itself (distance 0) -- so a hexagon always pools with its own
        # data too, not just its neighbours'.
        candidate_cells = h3.grid_disk(cell, k_ring)

        weighted_sum = 0.0
        weight_total = 0.0
        for neighbor in candidate_cells:
            if neighbor not in means:
                continue  # neighbour hexagon has no data in this dataset
            distance = h3.grid_distance(cell, neighbor)
            decay = distance_decay ** distance
            w = weights[neighbor] * decay
            weighted_sum += means[neighbor] * w
            weight_total += w

        if weight_total > 0:
            neighborhood_means.append(weighted_sum / weight_total)
        else:
            # Should only happen if every candidate (including the cell
            # itself) somehow had zero weight; fall back to the global
            # mean rather than producing a NaN.
            neighborhood_means.append(global_mean)

    hex_df["neighborhood_mean"] = neighborhood_means

    # Credibility weight is based on the hexagon's OWN exposure (not the
    # pooled neighbourhood exposure) -- pooling already happened above to
    # build a *better central estimate*; credibility separately controls
    # how much we trust that estimate for THIS hexagon vs. the portfolio
    # average.
    hex_df["credibility_z"] = credibility_z(hex_df[weight_col], credibility_k)
    hex_df["smoothed_value"] = (
        hex_df["credibility_z"] * hex_df["neighborhood_mean"]
        + (1 - hex_df["credibility_z"]) * global_mean
    )

    return hex_df
