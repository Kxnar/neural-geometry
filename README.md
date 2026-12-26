# neural-geometry

How much 3D geometry fits in 64 KiB, and does a small average error mean that the shape is right?

This project stores signed distance fields under a fixed byte limit and compares grids, meshes, polynomials and neural networks on the same points. It contains three tools of its own:

- a **compressed adaptive Chebyshev format** with a real byte layout,
- a **connectivity test** for thin gaps, walls and rods, based on bounds over cubes,
- a **fast evaluator** for Chebyshev fields in C++ (AVX2) with a NumPy fallback.

![Two plates 0.05 apart. The global polynomial joins them although its RMS error is 0.0033. The adaptive format keeps them apart.](docs/images/thin-gap.png)

Both reconstructions fit in 64 KiB. The middle one closed the gap despite a root-mean-square (RMS) error of just 0.0033 on 65,536 uniform samples. An [exact arithmetic test](tests/test_gap_witness.py) verifies a path through the solid between the two plates. It treats the stored polynomial coefficients and the path vertices as exact binary fractions, then bounds the polynomial on each segment with Bernstein coefficients. This proves closure for this development example (seed 1002, index 2, width 0.05).

## Why RMS is not enough

An earlier search over nine methods picked a 25³ Chebyshev interpolant as the most accurate field below 64 KiB. All 240 of its held-out attempts passed the RMS limit of 0.05. A gap of width `w` fills a volume of order `w`, though, so closing it hardly changes the RMS.

The connectivity test asks whether the two sides of the feature are still separate (or, for a rod, still connected) in the stored field. It covers space with cubes and computes a lower and an upper bound of the field on each. A chain of cubes that are surely inside proves a connection. If no chain of possibly inside cubes links the two sides, they are proven apart. Otherwise the cubes on the doubtful chains are divided. The result is `survived`, `lost` or, at a limit on the number of cubes, `undecided`. The graph argument requires valid bounds on every closed cube. The floating-point [Chebyshev bounds](neural_geometry/thin_features.py) use an empirical roundoff allowance. They have no general forward-error proof. The exact path test above is independent of that allowance.

[Randomised checks](tests/test_connectivity_oracle.py) compare both searches with exact answers on narrow features at grid faces and on quadratic saddles with known merge levels. For example, a grid with three cells per axis used to leave a tiny gap at the edge of the domain. A connection on that face could be missed. The bounds now include the full closed cell even when its width cannot be represented exactly.

## The adaptive format

An octree splits space where splitting pays for its bytes. Each node stores a polynomial as the quantised difference to its parent, and an integer entropy coder (rANS) packs the result. One Lagrange multiplier sets splits and step sizes until the file just fits the limit. Damaged or hostile files raise an error. The [byte layout](docs/adaptive-format.md) is specified, and a test reads files with a second decoder written from that page. The code is in [`adaptive_chebyshev.py`](neural_geometry/adaptive_chebyshev.py).

It builds on known ideas, above all [hierarchical hp-adaptive signed distance fields](https://diglib.eg.org/items/4eedbcec-2b31-4fb0-a1b6-50b43a15bd57/full) (Koschier, Deul and Bender, 2016). The additions here are the byte-exact coder, the search for the best use of the bytes, and the connectivity tests.

What each part contributes, on development shapes at 64 KiB. Entries say how many times lower the RMS error is than that of the 25³ interpolant (geometric means, two shapes per family):

| Method | Labels read (median) | Exact distances | Other implicit shapes | Shapes with a feature of 0.08 |
|---|---:|---:|---:|---:|
| 25³ interpolant, float32 | 15,625 | 1 | 1 | 1 |
| One global polynomial, entropy coded | 117,649 | 3.1 | 5.0 | 3.0 |
| Uniform cells, entropy coded | 1.7 million | 8.1 | 17 | 8.0 |
| Octree, float32 | 0.13 million | 3.7 | 10 | 3.0 |
| **Octree, entropy coded** | 1 to 6 million | **24** | **94** | **17** |
| Same, at most 125,000 labels | 124,146 | 3.7 | 7.1 | 3.0 |
| Same, at most 15,625 labels | 14,647 | 0.45 | 0.35 | 0.52 |

The adaptive format spends more labels and fitting time to reduce error per stored byte. With the interpolant's own 15,625 labels the adaptive format is about two times *worse*.

The [protocol for unseen shapes](results/survival/PROTOCOL.md) is a draft. The settings have not been frozen and the confirmation has not run.

## Grid compressors and real scans

**SZ3 had lower whole-volume RMS error in 8 of 12 shape families** at 64 KiB, comparing arithmetic means over five development seeds per family. It also had lower near-surface RMS on shells, plate gaps and spherical walls. Adaptive Chebyshev had the lower geometric mean across all 60 shapes, helped by a large advantage on periodic fields.

| Method | Whole-volume RMS | Near-surface RMS |
|---|---:|---:|
| Chebyshev 25³ | 6.19e-4 | 1.75e-3 |
| ZFP | 3.96e-4 | 7.01e-4 |
| Block DCT + zstd | 1.19e-4 | 2.57e-4 |
| SZ3 | 5.87e-5 | 1.21e-4 |
| Adaptive Chebyshev | 2.61e-5 | 2.73e-5 |

These are geometric means over 60 [development cases](docs/real-data.md). Each grid codec used the tested configuration with the lowest whole-volume RMS on the same 50,000 points used for scoring. Near-surface error uses the subset with `|f| < 0.05`. The search gave the grid methods access to evaluation labels and did not optimize for surface error. Rerunning ZFP across all listed resolutions left both overall means unchanged at the precision shown. The [60 winning configurations and errors](results/codecs/zfp.csv) are available for inspection.

On the Stanford Bunny, Armadillo and Dragon at 16, 64 and 256 KiB, SZ3 had 1.5–1.9 times lower whole-volume RMS than adaptive Chebyshev. Adaptive had the lowest near-surface RMS and two-sided mean and 95th-percentile surface distances in all nine comparisons. The reference was a tricubic interpolant of a 257³ signed-distance grid from the processed meshes. [Scan preparation and results](docs/real-data.md#2-real-scanned-meshes).

![Stanford Armadillo at 64 KiB, sphere traced offline from the four fields: reference 257³ interpolated SDF, global Chebyshev, SZ3, and adaptive Chebyshev.](docs/images/real-scan.png)

Faint octree leaf-face seams are visible on the adaptive render because each leaf stores an independent polynomial.

## Query speed

**About 4× to 12× faster than an optimised NumPy tensor contraction** for 1,024 warm queries in the historical torus benchmark. The AVX2 kernel alone gave 4.2× and the optional block table gave 12.4×. Against the original `chebval3d` call, the same runs gave about 147× and 432× respectively. The larger ratios include the change in algorithm.

| Evaluator | 1,024 points | 65,536 points |
|---|---:|---:|
| NumPy tensor contraction | 1.48 ms | 86.9 ms |
| C++ kernel, AVX2 and FMA | 0.349 ms | 20.8 ms |
| C++ kernel with block table | **0.119 ms** | **3.49 ms** |
| Original `numpy.polynomial.chebyshev.chebval3d` | 51.4 ms | – |

These ratios depend on the CPU, batch size and cache state. The measurements used an Intel i9-10900K with MSVC, one thread, 25³ float32 coefficients and warm caches. Each entry is the median of 25 interleaved runs. The table needs extra working memory and its build time is excluded. These measurements predate the [smaller table](docs/chebyshev-table.md). Run `python -m scripts.benchmark_chebyshev --warm` to measure the current implementation.

The table targets `5e-7` for discarded terms. Total error includes floating-point operations too. On eight development fields, 118 of 2,955,200 probes exceeded that absolute error against float64, with a maximum of `6.32e-7`. See the [boundary check](docs/chebyshev-table.md#boundary-check).

## Earlier held-out results at 64 KiB

Two searches chose the 25³ interpolant (62,538 bytes) before 80 unseen shapes were evaluated:

| Held-out group | Mean RMS error | 95% bootstrap interval |
|---|---:|---:|
| New signed-distance shapes | 0.001412 | 0.001256–0.001575 |
| Spherical shells | 0.002511 | 0.002338–0.002679 |
| New implicit shapes | 0.000959 | 0.000724–0.001219 |
| Periodic implicit fields | 2.297 × 10⁻⁷ | 9.297 × 10⁻⁸–3.900 × 10⁻⁷ |

Implicit fields use formula-specific units, so their errors are not distances. The networks in that campaign were trained for only 100 steps. A sine network (SIREN) of the same size trained for 20,000 steps achieved lower error on development examples. The earlier ranking depends on the training budget. Of 19,440 development attempts, 8,913 missed the threshold or produced no usable field.

[Campaign report](results/campaign/REPORT.md) · [Summary data](results/campaign/overview.json) · [Frozen selections](results/campaign/confirmation-lock.json) · [Signed-distance explorer](results/campaign/search-exact_sdf-42-2/index.html) · [Implicit-field explorer](results/campaign/search-implicit-42-2/index.html)

## Try it

```bash
pip install -e ".[dev]"
```

Python 3.10 or newer. Installation compiles the C++ kernel if it finds a compiler and otherwise falls back to NumPy.

```python
from neural_geometry import survival
from neural_geometry import thin_features as tf
from neural_geometry.baselines import fit

shape = tf.thin_case(seed=1002, family="gap_plates", index=2, width=0.05)
for method in ("chebyshev", "adaptive"):
    field = fit(method, survival.Source(shape), budget=65536, seed=0)
    bounds, cells = survival.BOUNDS[method](field)
    print(method, field.storage()["total_bytes"], tf.survival(bounds, cells, shape, max_cells=400_000)["verdict"])
```

```text
chebyshev 62538 lost
adaptive 65087 survived
```

The adaptive byte count can vary with the numerical libraries. Both fields must fit in 65,536 bytes.

Files in the adaptive format can be read without Python. [`cpp/adaptive_field.hpp`](cpp/adaptive_field.hpp) is a single C++17 header with no dependencies, and [`cpp/sample.cpp`](cpp/sample.cpp) shows its use:

```bash
c++ -std=c++17 -O2 cpp/sample.cpp -o sample
./sample shape.ngac slice.pgm    # shape.ngac: the bytes returned by adaptive_chebyshev.compress
```

Pack and unpack a triangle mesh:

```bash
python -m neural_geometry.pack mesh.ply out.ngf --bytes 65536
python -m neural_geometry.unpack out.ngf mesh.obj --resolution 257
```

Draw the figure above with `python -m scripts.plot_thin_gap gap.png`, and run the tests with `pytest`.

## More

- [The adaptive format, byte by byte](docs/adaptive-format.md)
- [Off-the-shelf grid compressors and real scans](docs/real-data.md): ZFP, SZ3, 3D DCT and Stanford Bunny, Armadillo and Dragon results
- [Running the experiments](docs/experiments.md): comparisons, convergence sweeps, the procedural benchmark and budgeted search
- [Chebyshev block table](docs/chebyshev-table.md): how the fast point queries work, what helped and what did not
- [Compact SIREN decoder](docs/compact-siren.md): row-wise int16 weights, 47% smaller than float32, with an [offline mesh viewer](docs/compact-siren.md#interactive-offline-demo--v4-results)
- [Research history](docs/history.md): earlier stages with their negative results
- [AGENTS.md](AGENTS.md): rules for contributors and coding agents

| Path | Contents |
|---|---|
| `neural_geometry/` | Package: formats, evaluators, certifier, baselines, training and statistics |
| `cpp/` | Reader for the adaptive format without Python, with an example |
| `scripts/` | Benchmarks, figures and export tools |
| `tests/` | Unit and integration tests, also run under address and undefined-behaviour sanitizers |
| `results/` | Reports and small result files of finished studies |
| `docs/` | Longer documentation |
