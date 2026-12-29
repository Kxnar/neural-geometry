# What survives compression?

This project compares grids, meshes, polynomials and neural networks on the same points under a fixed byte limit. A signed distance field is negative inside a solid and positive outside. Its zero set is the surface. A continuous path of strictly negative values between two plates shows that the field has joined them.

All three fits in the [plate example](../README.md) fit in 64 KiB each. The global polynomial closed the gap despite a root-mean-square (RMS) error of just 0.0033 on 65,536 uniform samples. An [exact arithmetic test](../tests/test_gap_witness.py) verifies a path through the solid between the two plates. It treats the stored polynomial coefficients and the path vertices as exact binary fractions, then bounds the polynomial on each segment with Bernstein coefficients. This proves closure for this development example (seed 1002, index 2, width 0.05).

The [network](../demo/README.md) had an RMS error of 0.0015 on the same points.
Neighbouring grid samples formed a bridge, but that check only describes the sampled
grid and can miss a thin connection. For the first gap an [exact check](clearance.md) proves that the
widest empty band in the adaptive fit is between 0.037003 and 0.037004 units. On the narrower plates the 150,000-cell test returned `undecided` and the
grid missed a bridge. A [solid-tube proof and repair](repair.md) resolved the
case and recovered 55% of the original width at a cost of 83 bytes. The original
[demo data](../demo/fields.js) retain the earlier numerical verdicts.

## Why RMS is not enough

An earlier search over nine methods picked a 25³ Chebyshev interpolant as the most accurate field below 64 KiB. All 240 of its held-out attempts passed the RMS limit of 0.05. A gap of width `w` fills a volume of order `w`, though, so closing it hardly changes the RMS.

The connectivity test asks whether the two sides of the feature are still separate (or, for a rod, still connected) in the stored field. It covers space with cubes and computes a lower and an upper bound of the field on each.

A chain of cubes that are surely inside proves a connection. If no chain of possibly inside cubes links the two sides, they are proven apart. Otherwise the cubes on the doubtful chains are divided. The result is `survived`, `lost` or `undecided`. The last outcome includes exhausted cell budgets and invalid numerical bounds.

The graph argument requires valid bounds on every closed cube. The floating-point [Chebyshev bounds](../neural_geometry/thin_features.py) use an empirical roundoff allowance. They have no general forward-error proof. The exact path test above is independent of that allowance.

[Randomised checks](../tests/test_connectivity_oracle.py) compare both searches with exact answers on narrow features at grid faces and on quadratic saddles with known merge levels. For example, a grid with three cells per axis used to leave a tiny gap at the edge of the domain. A connection on that face could be missed. The bounds now include the full closed cell even when its width cannot be represented exactly.

## The adaptive format

An octree splits space where splitting pays for its bytes. Each node stores a polynomial as the quantised difference to its parent, and an integer entropy coder (rANS) packs the result. One Lagrange multiplier sets splits and step sizes until the file just fits the limit. Damaged or hostile files raise an error. The [byte layout](adaptive-format.md) is specified, and a test reads files with a second decoder written from that page. The code is in [`adaptive_chebyshev.py`](../neural_geometry/adaptive_chebyshev.py).

It builds on known ideas, above all [hierarchical hp-adaptive signed distance fields](https://animation.rwth-aachen.de/publication/052/) (Koschier, Deul and Bender, 2016). This implementation adds a byte-exact coder, a search over how to spend the bytes, and connectivity tests.

What each part contributes, on development shapes at 64 KiB. Each entry is the RMS of the 25³ interpolant divided by the RMS of that row’s method, aggregated as a geometric mean over two shapes per family. Values above one favour the row’s method.

| Method | Labels read (median) | Exact distances | Other implicit shapes | Shapes with a feature of 0.08 |
|---|---:|---:|---:|---:|
| 25³ interpolant, float32 | 15,625 | 1 | 1 | 1 |
| One global polynomial, entropy coded | 117,649 | 3.1 | 5.0 | 3.0 |
| Uniform cells, entropy coded | 1.7 million | 8.1 | 17 | 8.0 |
| Octree, float32 | 0.13 million | 3.7 | 10 | 3.0 |
| **Octree, entropy coded** | 1 to 6 million | **24** | **94** | **17** |
| Same, at most 125,000 labels | 124,146 | 3.7 | 7.1 | 3.0 |
| Same, at most 15,625 labels | 14,647 | 0.45 | 0.35 | 0.52 |

The adaptive format spends more labels and fitting time to reduce error per stored byte. With a cap of 15,625 labels, the adaptive fit had about 2.2×, 2.9× and 1.9× the interpolant’s RMS error in the three groups, respectively.

The [protocol for unseen shapes](../results/survival/PROTOCOL.md) is a draft. The settings have not been frozen and the confirmation has not run.

## Grid compressors and real scans

**SZ3 had lower whole-volume RMS error in 8 of 12 shape families** at 64 KiB, comparing arithmetic means over five development seeds per family. It also had lower near-surface RMS on shells, plate gaps and spherical walls. Adaptive Chebyshev had the lower geometric mean across all 60 shapes, helped by a large advantage on periodic fields.

| Method | Whole-volume RMS | Near-surface RMS |
|---|---:|---:|
| Chebyshev 25³ | 6.19e-4 | 1.75e-3 |
| ZFP | 3.96e-4 | 7.01e-4 |
| 3D block DCT + zstd | 1.19e-4 | 2.57e-4 |
| SZ3 | 5.87e-5 | 1.21e-4 |
| Adaptive Chebyshev | 2.61e-5 | 2.73e-5 |

These are geometric means over 60 [development cases](real-data.md). Each grid codec used the tested configuration with the lowest whole-volume RMS on the same 50,000 points used for scoring. Near-surface error uses the subset with `|f| < 0.05`. The search gave the grid methods access to evaluation labels and did not optimize for surface error. Rerunning ZFP across all listed resolutions left both overall means unchanged at the precision shown. The [60 winning configurations and errors](../results/codecs/zfp.csv) are available for inspection.

On the Stanford Bunny, Armadillo and Dragon at 16, 64 and 256 KiB, SZ3 had 1.5–1.9 times lower whole-volume RMS than adaptive Chebyshev. Adaptive had the lowest near-surface RMS and two-sided mean and 95th-percentile surface distances in all nine comparisons. The reference was a tricubic interpolant of a 257³ signed-distance grid from the processed meshes. [Scan preparation and results](real-data.md#2-real-scanned-meshes).

![Stanford Armadillo at 64 KiB, sphere traced offline from the four fields: reference 257³ interpolated SDF, global Chebyshev, SZ3, and adaptive Chebyshev.](images/real-scan.png)

Faint octree leaf-face seams are visible on the adaptive render because each leaf stores an independent polynomial.

## Query speed

**About 3× faster than an optimised NumPy tensor contraction with the AVX2 kernel, and about 17× with the optional block table**, for 1,024 warm torus queries on one thread.

| Evaluator | 1,024 points | 65,536 points |
|---|---:|---:|
| NumPy tensor contraction | 0.97 / 1.03 ms | 53.3 / 58.4 ms |
| C++ kernel, AVX2 and FMA | 0.298 / 0.299 ms | 19.1 / 19.0 ms |
| C++ kernel with block table | **0.057 / 0.059 ms** | **3.01 / 2.97 ms** |
| Original `numpy.polynomial.chebyshev.chebval3d` | 32.6 / 32.5 ms | – |

Each cell gives the medians of two runs with 25 interleaved repeats. The machine was a Ryzen 7 5700U with Linux, GCC 16.2.1, 25³ float32 coefficients and warm caches, at a one-minute load of about 1.2 on 16 logical CPUs. At 65,536 points the gains were about 3× and 18× to 20×. Without AVX2 the C++ kernel is no faster than NumPy. These ratios depend on the CPU, batch size and cache state. The table took 16 to 17 ms to build and uses 7.6 MiB of working memory. Neither cost is in the ratios.

Raw timings: [first run](../results/query-speed/ryzen-5700u-1.json), [second run](../results/query-speed/ryzen-5700u-2.json). Run `python -m scripts.benchmark_chebyshev --warm` to repeat the measurement. An earlier version with a larger table measured 4.2× and 12.4× on an Intel i9-10900K with MSVC.

The table targets `5e-7` for discarded terms. Total error includes floating-point operations too. On eight development fields, 118 of 2,955,200 probes exceeded that absolute error against float64, with a maximum of `6.32e-7`. See the [boundary check](chebyshev-table.md#boundary-check).

## Earlier held-out results at 64 KiB

Two searches chose the 25³ interpolant (62,538 bytes) before 80 unseen shapes were evaluated:

| Held-out group | Mean RMS error | 95% bootstrap interval |
|---|---:|---:|
| New signed-distance shapes | 0.001412 | 0.001256–0.001575 |
| Spherical shells | 0.002511 | 0.002338–0.002679 |
| New implicit shapes | 0.000959 | 0.000724–0.001219 |
| Periodic implicit fields | 2.297 × 10⁻⁷ | 9.297 × 10⁻⁸–3.900 × 10⁻⁷ |

Implicit fields use formula-specific units, so their errors are not distances. The networks in that campaign were trained for only 100 steps. A sine network (SIREN) of the same size trained for 20,000 steps achieved lower error on development examples. The earlier ranking depends on the training budget. Of 19,440 development attempts, 8,913 missed the threshold or produced no usable field.

[Campaign report](../results/campaign/REPORT.md) · [Summary data](../results/campaign/overview.json) · [Frozen selections](../results/campaign/confirmation-lock.json) · [Signed-distance explorer](../results/campaign/search-exact_sdf-42-2/index.html) · [Implicit-field explorer](../results/campaign/search-implicit-42-2/index.html)
