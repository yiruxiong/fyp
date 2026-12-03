"""Tests for hexgrid.py -- basic point-to-cell and neighbour lookups."""

import pandas as pd
import h3

from postcode_smoothing.hexgrid import add_h3_cell, cell_centroid, grid_distance, neighbors_within, parent_cell


def test_add_h3_cell_produces_valid_cells():
    # Two well-known UK points: Westminster and Edinburgh Castle.
    df = pd.DataFrame({
        "lat": [51.5007, 55.9486],
        "lon": [-0.1246, -3.1999],
    })
    out = add_h3_cell(df, "lat", "lon", resolution=7)

    assert "h3_cell" in out.columns
    assert len(out) == len(df)
    # Every produced id should be a cell H3 itself recognises as valid.
    assert out["h3_cell"].apply(h3.is_valid_cell).all()
    # Original dataframe must be untouched (function returns a copy).
    assert "h3_cell" not in df.columns


def test_add_h3_cell_same_point_same_cell():
    # Two rows at the exact same coordinates must land in the same hexagon.
    df = pd.DataFrame({"lat": [51.5007, 51.5007], "lon": [-0.1246, -0.1246]})
    out = add_h3_cell(df, "lat", "lon", resolution=8)
    assert out["h3_cell"].iloc[0] == out["h3_cell"].iloc[1]


def test_add_h3_cell_invalid_resolution_raises():
    df = pd.DataFrame({"lat": [51.5], "lon": [-0.1]})
    try:
        add_h3_cell(df, "lat", "lon", resolution=99)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_cell_centroid_roundtrip_is_close_to_original_point():
    lat, lon = 51.5007, -0.1246
    cell = h3.latlng_to_cell(lat, lon, 9)
    centroid_lat, centroid_lon = cell_centroid(cell)
    # At resolution 9 (~170m hexagons) the centroid must be within a
    # fraction of a degree of the original point.
    assert abs(centroid_lat - lat) < 0.01
    assert abs(centroid_lon - lon) < 0.01


def test_neighbors_within_includes_self_and_grows_with_k():
    cell = h3.latlng_to_cell(51.5007, -0.1246, 8)
    ring0 = neighbors_within(cell, 0)
    ring1 = neighbors_within(cell, 1)
    ring2 = neighbors_within(cell, 2)

    assert ring0 == {cell}
    assert cell in ring1 and cell in ring2
    assert len(ring1) > len(ring0)
    assert len(ring2) > len(ring1)
    # k=1 result must be a subset of k=2 result (rings only grow).
    assert ring1.issubset(ring2)


def test_grid_distance_symmetric_and_zero_for_self():
    a = h3.latlng_to_cell(51.50, -0.12, 8)
    b = h3.latlng_to_cell(51.51, -0.10, 8)
    assert grid_distance(a, a) == 0
    assert grid_distance(a, b) == grid_distance(b, a)
    assert grid_distance(a, b) > 0


def test_parent_cell_is_coarser_and_contains_child_centroid():
    child = h3.latlng_to_cell(51.5007, -0.1246, 9)
    parent = parent_cell(child, 7)
    assert h3.get_resolution(parent) == 7
    # The centroid of the child cell should fall within its own parent.
    lat, lon = cell_centroid(child)
    assert h3.latlng_to_cell(lat, lon, 7) == parent
