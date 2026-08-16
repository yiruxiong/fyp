"""
hexgrid.py
==========

Thin, well-commented wrappers around Uber's H3 hexagonal grid library
(https://www.uber.com/us/en/blog/h3/).

WHY H3 AT ALL?
--------------
A UK postcode (e.g. "SW1A 1AA") is a single point on the map with, very
often, only a handful of insurance policies sitting on it. If you compute
a loss ratio / claim frequency *per postcode* directly, most postcodes
will have 0, 1 or 2 policies -- way too little data to trust as a rating
factor. The number is almost pure noise.

H3 solves this by tiling the whole world into hexagonal cells of a chosen
size ("resolution"). Instead of asking "what is the risk AT this exact
point", you ask "what is the risk in the hexagon this point falls in, and
in the hexagons around it". Hexagons are a nice choice (vs. squares)
because every neighbour is equidistant from the centre, so "smoothing
with your neighbours" behaves consistently in every direction.

This module only deals with turning (lat, lon) points into H3 cell ids
and finding neighbouring cells. The actual statistics (averaging,
credibility weighting, etc.) live in aggregate.py and credibility.py.

A NOTE ON COORDINATES
----------------------
H3 expects WGS84 decimal-degree latitude/longitude (the usual GPS-style
lat/lon, e.g. 51.5007, -0.1246 for Westminster). The UK's official
postcode file (ONS "NSPL" - National Statistics Postcode Lookup) already
publishes a `lat`/`long` column in this format for every live UK
postcode, so in most insurance workflows you will not need to do any
coordinate conversion yourself. If you only have British National Grid
easting/northing, convert with `pyproj` first.
"""

from __future__ import annotations

import pandas as pd
import h3

# ---------------------------------------------------------------------------
# Resolution guide
# ---------------------------------------------------------------------------
# H3 has 16 resolutions (0 = huge cells covering whole continents, down to
# 15 = ~1m cells). Picking a resolution is really the only "modelling"
# decision this package makes for you -- everything else is averaging.
#
# Rule of thumb: pick a resolution whose hexagons are roughly the size of
# the geography you'd trust to be reasonably homogeneous in risk (e.g.
# "this neighbourhood" rather than "this exact house"). The table below
# gives the *average* edge length of a hexagon at each resolution (values
# published by Uber in the H3 documentation) alongside a rough UK-postcode
# analogy to help build intuition -- treat the postcode comparison as an
# approximate mental model, not a precise mapping, since postcode
# geography is irregular and hex geography is not.
RESOLUTION_GUIDE = {
    4:  {"avg_edge_km": 22.6,  "roughly_like": "Postcode AREA (e.g. 'SW')"},
    5:  {"avg_edge_km": 8.5,   "roughly_like": "Large town / multiple districts"},
    6:  {"avg_edge_km": 3.2,   "roughly_like": "Postcode DISTRICT (e.g. 'SW1')"},
    7:  {"avg_edge_km": 1.2,   "roughly_like": "A few postcode sectors (DEFAULT)"},
    8:  {"avg_edge_km": 0.46,  "roughly_like": "Postcode SECTOR (e.g. 'SW1A 1')"},
    9:  {"avg_edge_km": 0.17,  "roughly_like": "A handful of streets"},
    10: {"avg_edge_km": 0.066, "roughly_like": "Postcode UNIT (e.g. 'SW1A 1AA') / a street"},
}
DEFAULT_RESOLUTION = 7


def add_h3_cell(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    resolution: int = DEFAULT_RESOLUTION,
    out_col: str = "h3_cell",
) -> pd.DataFrame:
    """
    Attach an H3 cell id to every row of `df`, based on its lat/lon.

    This is the very first step of the pipeline: every postcode-level
    record (a policy, a claim, a residual) gets tagged with "which hexagon
    do I live in". Everything downstream (aggregation, smoothing) groups
    records by this cell id instead of by exact postcode.

    Parameters
    ----------
    df : DataFrame with at least `lat_col` and `lon_col`.
    lat_col, lon_col : column names holding WGS84 decimal-degree lat/lon.
    resolution : H3 resolution (0-15). See RESOLUTION_GUIDE above.
    out_col : name of the new column to create.

    Returns
    -------
    A *copy* of `df` with the new `out_col` column added (string cell id,
    e.g. "8726c36d3ffffff"). The original `df` is not modified.
    """
    if not (0 <= resolution <= 15):
        raise ValueError(f"H3 resolution must be 0-15, got {resolution}")

    out = df.copy()
    # h3.latlng_to_cell is the H3 v4 function that maps a point -> cell id.
    # It is applied row-by-row; for very large dataframes (millions of
    # rows) this is the main cost of the whole pipeline, but it is still
    # a simple O(n) pass with no spatial index needed.
    out[out_col] = [
        h3.latlng_to_cell(lat, lon, resolution)
        for lat, lon in zip(out[lat_col], out[lon_col])
    ]
    return out


def cell_centroid(cell: str) -> tuple[float, float]:
    """Return the (lat, lon) centre of an H3 cell. Handy for plotting."""
    return h3.cell_to_latlng(cell)


def neighbors_within(cell: str, k: int) -> set[str]:
    """
    Return every H3 cell within `k` "rings" of `cell`, INCLUDING `cell`
    itself. k=0 -> just the cell. k=1 -> the cell plus its 6 immediate
    neighbours. k=2 -> those plus the next ring out, etc.

    This is the H3 operation that makes spatial smoothing possible: it is
    how we find "the hexagons near this one" to borrow data from.
    """
    return set(h3.grid_disk(cell, k))


def grid_distance(cell_a: str, cell_b: str) -> int:
    """
    Number of hexagon "hops" between two cells (0 if they're the same
    cell, 1 if they're direct neighbours, etc.). Used to down-weight
    farther-away neighbours when smoothing ("distance decay").
    """
    return h3.grid_distance(cell_a, cell_b)


def parent_cell(cell: str, coarser_resolution: int) -> str:
    """
    Return the ancestor of `cell` at a coarser (lower-number) resolution.

    Useful as a fallback: if a hexagon has almost no data even after
    pooling with its neighbours, you can "zoom out" to a bigger parent
    hexagon that aggregates more area (and therefore more data), at the
    cost of losing some spatial precision. This is the same idea Uber
    describes in the H3 blog post for handling sparse regions.
    """
    return h3.cell_to_parent(cell, coarser_resolution)
