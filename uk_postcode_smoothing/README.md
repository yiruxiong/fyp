# uk-postcode-smoothing

A small, dependency-light Python package for spatially smoothing UK
postcode-level risk data for motor insurance pricing, built on Uber's
[H3 hexagonal grid](https://www.uber.com/us/en/blog/h3/) and a standard
actuarial technique called **credibility weighting**.

```bash
pip install -e .          # from this directory
pip install -e ".[dev]"   # + pytest, to run the test suite
```

```python
from postcode_smoothing import smooth_postcode_risk

result = smooth_postcode_risk(
    df,
    lat_col="lat", lon_col="lon",
    value_col="ae_ratio",      # e.g. actual/expected claims residual
    weight_col="exposure",     # e.g. vehicle-years
)
# result["smoothed_ae_ratio"] is your geographic rating factor
```

Run `python examples/quickstart.py` for a full worked demo on synthetic
data (no real postcode file needed).

---

## Why does postcode-level pricing need "smoothing" at all?

If you compute a loss ratio, claim frequency, or model residual **per
individual postcode**, you will find that most UK postcodes in your book
have only a handful of policies on them, if that. A number computed from
1–3 policies is almost entirely noise, not signal, and using it directly
as a rating factor means you'd be pricing individual streets based on
pure chance rather than real risk differences — and it wouldn't
generalise: a brand-new quote at a nearby postcode you've never seen
before would have no number at all.

The fix used across the industry (and by companies like Uber for spatial
data such as pricing, ETAs, and demand) is to **not treat each point in
isolation**. Instead:

1. **Tile the map into cells** (H3 hexagons) so that many nearby
   postcodes share a cell, pooling their data together.
2. **Smooth spatially**: blend each cell's estimate with its
   neighbouring cells, so that risk varies gradually across the map
   instead of jumping randomly from postcode to postcode.
3. **Shrink towards the overall average using credibility theory**: the
   less data a cell has, the more its estimate gets pulled towards the
   portfolio-wide average, so sparse areas default to a safe, sensible
   number instead of an extreme, unreliable one.

This package implements exactly that three-step pipeline.

## Why H3 (hexagons) specifically?

H3 is a hierarchical hexagonal grid system open-sourced by Uber
(see the [linked blog post](https://www.uber.com/us/en/blog/h3/)).
Compared to just rounding lat/lon to a grid of squares:

- **Every hexagon's 6 neighbours are the same distance from its centre.**
  With squares, diagonal neighbours are further away than edge
  neighbours, which distorts "smooth with your neighbours" logic.
- **Multiple resolutions that nest cleanly.** You can zoom from
  country-sized cells down to street-sized cells, and every finer cell
  belongs to exactly one coarser cell — useful if you ever want to "zoom
  out" in areas where even neighbour-pooling isn't enough data (see
  `hexgrid.parent_cell`).
- **It's just a library call.** `h3.latlng_to_cell(lat, lon, resolution)`
  turns a coordinate into a cell id; `h3.grid_disk(cell, k)` finds
  everything within `k` hexagon-hops. No GIS server, no shapefiles.

## Where does "residual modelling" fit in?

This package deliberately does **not** try to model claims cost by
itself — that would duplicate work your main rating model (a GLM, GBM,
etc.) already does with driver age, vehicle group, NCD, mileage, and so
on. Instead, the recommended workflow is:

```
                 ┌─────────────────────────┐
  policy data →  │  Your main rating model  │  → expected claims cost
                 │  (GLM / GBM, no location) │     per policy
                 └─────────────────────────┘
                              │
                              ▼
      residual = actual claims cost / expected claims cost
      (a ratio around 1.0 — "did this policy cost more or
       less than the other rating factors predicted?")
                              │
                              ▼
                 ┌─────────────────────────┐
                 │   postcode_smoothing     │  → smoothed geographic
                 │  (this package)          │     relativity per postcode
                 └─────────────────────────┘
                              │
                              ▼
        final premium = base premium (from main model)
                         × smoothed geographic relativity
```

Feeding *residuals* (rather than raw claims cost) into the smoother means
the geographic factor only has to explain the part of risk your other
rating factors could **not** already explain — e.g. genuine local effects
like flood exposure, theft rates, traffic density, or road quality —
rather than re-discovering "young drivers cost more", which your main
model already knows and which is not geographic.

If you don't have a residual yet and just want to smooth a raw metric
(e.g. claim frequency directly) while you build up to a full model, that
works too — just pass that column as `value_col`. The smoothing maths
doesn't care what the number represents.

## The method, step by step

This mirrors the four modules in `postcode_smoothing/`:

1. **`hexgrid.add_h3_cell`** — tag every policy/postcode row with the H3
   hexagon its coordinates fall in, at a resolution you choose (see
   `RESOLUTION_GUIDE` in `hexgrid.py` for a rough size guide, e.g.
   resolution 8 ≈ postcode-sector-sized).

2. **`aggregate.aggregate_by_hex`** — collapse rows down to one row per
   hexagon: how many records, how much total exposure, and the
   exposure-weighted average of your value column (`raw_mean`). This
   alone already turns "thousands of near-empty postcodes" into
   "hundreds of hexagons with real sample sizes".

3. **`credibility.smooth_hex_values`** — the core smoothing step, in two
   parts:
   - **Spatial pooling**: each hexagon's estimate is blended with its
     `k_ring` neighbours (further rings count for less, via
     `distance_decay`), producing `neighborhood_mean`.
   - **Credibility blending**: `neighborhood_mean` is blended with the
     overall portfolio average, weighted by how much exposure backs the
     hexagon (`credibility_k` controls how much exposure is needed to be
     "trusted"), producing the final `smoothed_value`.

4. **`smoother.smooth_postcode_risk` / `smoother.PostcodeSmoother`** —
   convenience layer that runs steps 1–3 for you and maps the result back
   onto your original rows (or, for `PostcodeSmoother`, lets you `.fit()`
   once on historical data and `.transform()` new quotes later, including
   ones at postcodes never seen during fitting).

Every function above has a detailed docstring — read `credibility.py`
first if you want the full maths, it's the most important file.

## The tuning knobs

| Parameter | What it controls | Start with |
|---|---|---|
| `resolution` | Hexagon size (0=huge, 15=tiny). See `RESOLUTION_GUIDE`. | `7` or `8` |
| `k_ring` | How many rings of neighbours to pool with. `0` = no spatial pooling, just credibility shrinkage. | `1` |
| `credibility_k` | Exposure needed for a hexagon to be "50% credible" (same units as your `weight_col`). Bigger = more shrinkage towards the national average. | try a few values and look at the map/variance |
| `distance_decay` | How much less each extra ring of distance counts, `decay ** distance`. `1.0` = no decay. | `0.5` |

There's no universally "correct" setting — start with the defaults, look
at how noisy vs. how smooth the resulting map looks (e.g. plot
`smoothed_value` by hexagon), and adjust. Coarser resolution / bigger
`k_ring` / bigger `credibility_k` all push towards *more* smoothing
(safer, but blurrier); the opposite pushes towards *less* smoothing
(more locally accurate, but noisier).

## Getting UK postcode coordinates

This package only needs a latitude/longitude (WGS84 decimal degrees) per
row — it doesn't do postcode lookup itself, to keep it lightweight. The
UK's official [ONS Postcode Directory / NSPL](https://geoportal.statistics.gov.uk/)
publishes `lat`/`long` columns for every live postcode already in this
format, so in most insurance workflows no coordinate conversion is
needed. If you only have British National Grid easting/northing, convert
with `pyproj` first.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

The test suite checks the H3 wrapper functions, the weighted-average
aggregation, the credibility maths (including hand-calculated expected
values), and end-to-end behaviour of `smooth_postcode_risk` /
`PostcodeSmoother` on synthetic data.
