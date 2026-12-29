# How the cutaways were made

Open [index.html](index.html) directly. All data and stills are local. The page
uses WebGL 2 and the browser’s gzip decoder when both are available.

From the repository root, run `python -m scripts.export_demo` to rebuild
[fields.js](fields.js) on CPU. The committed run used Python 3.13, PyTorch
2.14.1+cpu, NumPy 2.5.5 and SciPy 1.18.1 with the optional C++ kernels. Numerical
results can vary across builds. The stills and README figure are captures of
the initial centre cuts, with automatic rotation paused.

The first case comes from [the exact bridge test](../tests/test_gap_witness.py).
The other two are the plate pair at seed 1000 and the sphere pair at seed 1002
in the [development comparison](../results/codecs/zfp.csv), both at index 0.
The demo refits all three methods on each shape. Only the rule for answering
distance queries and its metadata count towards 64 KiB. The display samples
are extra working data.

Each fit uses seed 0. The sine network is the repository’s two-hidden-layer
baseline. Adam starts at 0.0003 and follows a cosine decay over 10,000 batches
of 512 uniform points. For each method, a separate generator at seed 1 supplies
the same 65,536 points in the full cube for RMS error.

For the first global polynomial the exporter verifies the exact negative path.
For the adaptive fits it starts with 16 cells per axis and allows 150,000 cells.
For the other global fits and all three networks it checks six-neighbour
connectivity between the samples nearest the centres of the two bodies.
That last test describes only the grid. The cutaway labels now show
[exact results for all six polynomial fits](../docs/clearance.md), including
the [narrow bridge](../docs/repair.md) missed by the grid. The original
`fields.js` retains the inconclusive adaptive verdict.

## The bridge the grid missed

The [close-ups](index.html#repair) compare a trilinear interpolation of the
stored eight-bit display grid with direct queries of the original and
repaired adaptive fields. All use world x = 0.25121, y from 0.201 to 0.289
and z from 0.111 down to 0.045. The exporter checks the signs under the
orange strip and green band before colouring them.

Run `python -m scripts.export_clearance` to rebuild the [proof inputs and
close-ups](proofs) for the narrow plates and spheres. It checks all four
original display textures byte for byte. The `.f32` files are 25³
little-endian global coefficients in C order. The `.ngac` files are
[adaptive payloads](../docs/adaptive-format.md). The comparison counts
21 bytes of metadata in addition to each adaptive payload. The original
fits stay in the four-way view. The proof files are only needed for Python
verification, so opening the page does not load them.

## How much does the display change?

The shader samples an 8-bit texture with trilinear filtering. The first and last
texel centres lie on the faces of the display box. One byte represents a distance
of `(byte - 128) × 0.018 / 127`. The exporter checks every lattice sign after
rounding. No mesh is extracted.

For a separate off-grid check, we drew 4,096 local points per fit with
`numpy.random.default_rng(790).uniform(-1, 1, (4096, 3)) * half`, restarting the
generator each time. Here `half` is the vector of half-extents in the data file.
We transformed them to world coordinates as in the exporter for the Python
queries. We also uploaded the local coordinates as a float texture and ran
the same GLSL `field` function in headless Chromium with SwiftShader. We read
back the distances rounded to the nearest millionth of a unit.

| Development shape | Global sign differences | Adaptive sign differences | Network sign differences |
| --- | ---: | ---: | ---: |
| Two plates | 5 | 5 | 1 |
| Narrow gap | 3 | 11 | 2 |
| Two spheres | 0 | 0 | 1 |

Across 36,864 comparisons, 28 signs differed. The largest absolute difference
after clipping Python distances to the display band was 0.002822 units. These
checks measure texture sampling. Ray steps and screen resolution can also hide
small features, so the page reports the connectivity tests separately.

## Follow the path

[The side cuts](index.html#crossing) show the plane through the centres of the
first two plates and the bend used in the [exact test](../tests/test_gap_witness.py).
The path belongs to the global polynomial. The green band shows the independent
[separation proof](../docs/clearance.md) for the first adaptive fit. Run
`python -m scripts.verify_clearance` after any export. The plane and witness
coordinates in [clearance.js](clearance.js) are tied to those stored fields.
The network has a grid check only.

Run `python -m scripts.export_bridge` to rebuild both cuts and
[the path data](bridge-data.js). The exporter checks the two display grids
byte for byte before writing. Use the build above to reproduce them. The data
includes the original float32 polynomial coefficients and the adaptive file
so that verification does not depend on getting the same fit on another machine.

Run `python -m pytest -q tests/test_demo_bridge.py` to check the stored data.
The test repeats the exact Bernstein bound on both world-space segments and
checks their projection onto the side cuts. With Node installed it also runs
the browser’s drawing function at all 1,025 slider positions for each fit.
Every stroke must follow the segments in order, including the bend.

The readout uses samples spaced at 1/512 of each segment. The adaptive marker
stops at the last negative sample before the first nonnegative one. This locates
an exit along one route to within a sample step. The separate slab proof checks the whole cube.
