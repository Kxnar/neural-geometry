# neural-geometry

How much 3D geometry fits in 64 KiB, and does a small average error mean that the shape is right?

This project stores signed distance fields under a fixed byte limit and compares grids, meshes, polynomials and neural networks on the same points. It contains three tools of its own:

- a **compressed adaptive Chebyshev format** with a real byte layout,
- a **certifier** that proves whether a thin gap, wall or rod survived in the stored field,
- a **fast evaluator** for Chebyshev fields in C++ (AVX2) with a NumPy fallback.

![Two plates 0.05 apart. The global polynomial joins them although its RMS error is 0.0033. The adaptive format keeps them apart.](docs/images/thin-gap.png)

Both reconstructions fit in 64 KiB and both have a low root-mean-square (RMS) error. The one in the middle closed the gap.

## Why RMS is not enough

An earlier search over nine methods picked a 25³ Chebyshev interpolant as the most accurate field below 64 KiB. All 240 of its held-out attempts passed the RMS limit of 0.05. A gap of width `w` fills a volume of order `w`, though, so closing it hardly changes the RMS.

The certifier asks whether the two sides of the feature are still separate (or, for a rod, still connected) in the stored field. It covers space with cubes and computes a lower and an upper bound of the field on each. A chain of cubes that are surely inside proves a connection. If no chain of possibly inside cubes links the two sides, they are proven apart. Otherwise the cubes on the doubtful chains are divided. The result is `survived`, `lost` or, at a limit on the number of cubes, `undecided`. A maximum error below `w/2` guarantees survival. No RMS value does. See [`thin_features.py`](neural_geometry/thin_features.py).

## The adaptive format

An octree splits space where splitting pays for its bytes. Each node stores a polynomial as the quantised difference to its parent, and an integer entropy coder (rANS) packs the result. One Lagrange multiplier sets splits and step sizes until the file just fits the limit. Damaged or hostile files raise an error. The [byte layout](docs/adaptive-format.md) is specified, and a test reads files with a second decoder written from that page. The code is in [`adaptive_chebyshev.py`](neural_geometry/adaptive_chebyshev.py).

It builds on known ideas, above all [hierarchical hp-adaptive signed distance fields](https://diglib.eg.org/items/4eedbcec-2b31-4fb0-a1b6-50b43a15bd57/full) (Koschier, Deul and Bender, 2016). The additions here are the byte-exact coder, the search for the best use of the bytes, and the proofs.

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

The gain is a gain per stored byte, and it is paid for with labels and fitting time: seconds instead of milliseconds. With the interpolant's own 15,625 labels the adaptive format is about two times *worse*.

A test on unseen shapes is registered in [the protocol](results/survival/PROTOCOL.md) and has not been run yet.

## Grid compressors and real scans

Two checks outside the synthetic polynomial baselines (details and commands in [real-data.md](docs/real-data.md)):

- **Off-the-shelf 3D grid compressors at 64 KiB**: ZFP (`zfpy`), SZ3 (`pysz`) and 3D block DCT (`zstd`/`zlib`) were compared on 60 development shapes (8 benchmark + 4 thin families, seeds 1000–1004), giving each grid codec its best grid size (`17` to `257`), mode, tolerance and trilinear/tricubic interpolation per shape by RMS error. Across all 60 shapes, geometric mean RMS / near-surface RMS is `6.19e-4 / 1.75e-3` (global Chebyshev), `3.96e-4 / 7.01e-4` (ZFP), `1.19e-4 / 2.57e-4` (3D DCT+zstd), `5.87e-5 / 1.21e-4` (SZ3), and `2.61e-5 / 2.73e-5` (adaptive). Oracle-tuned SZ3 beats the adaptive format on full-volume RMS on 8 of 12 families and on both RMS and near-surface RMS on wide thin sheets (`gap_plates`, `wall_sphere`, `shell`), while adaptive wins by 6x to 2,170x on smooth/implicit fields, by 2x to 4x on near-surface RMS for localized shapes, and by ~12x on 50k-point query time (1.4 ms vs 17.4 ms trilinear).
- **Real 3D scans**: On the Stanford Bunny, Armadillo and Dragon (Stanford Computer Graphics Laboratory, scaled into `[-0.9, 0.9]^3`, exact 257³ SDF reference verified on 10,000 random points) at 16, 64 and 256 KiB, adaptive beats global Chebyshev, trilinear grids and oracle-tuned SZ3 on near-surface RMS and two-sided mean and 95% surface distance in all 9 cases, while SZ3 stays 1.5x to 1.9x lower on full-volume RMS and faster to encode.

![Stanford Armadillo at 64 KiB, sphere traced offline from the four fields: reference 257³ exact SDF, global Chebyshev, SZ3, and adaptive Chebyshev.](docs/images/real-scan.png)

Faint octree leaf-face seams are visible on the adaptive render because each leaf stores an independent polynomial.

## Query speed

One thread, float32, 25³ coefficients, median of 25 interleaved runs with a warm cache:

| Evaluator | 1,024 points | 65,536 points |
|---|---:|---:|
| `numpy.polynomial.chebyshev.chebval3d` (float64) | 51.4 ms | – |
| NumPy tensor contraction | 1.48 ms | 86.9 ms |
| C++ kernel, AVX2 and FMA | 0.349 ms | 20.8 ms |
| C++ kernel with block table | **0.119 ms** | **3.49 ms** |

The fair comparison is the plain NumPy contraction: the kernel is 12 to 25 times faster than that. The factor of 433 over `chebval3d` mostly shows how slow the original call was. The block table is optional. It takes about 25 ms to build and 3 to 15 MiB of memory while the field is in use. Its error against float64 stayed below 4.4 × 10⁻⁷, relative to the largest value where that exceeds 1. The query times above predate the current table, which was 4 to 8 % faster in one quiet comparison ([notes](docs/chebyshev-table.md)). Reproduce the table with `python -m scripts.benchmark_chebyshev --warm`.

## Earlier held-out results at 64 KiB

Two searches chose the 25³ interpolant (62,538 bytes) before 80 unseen shapes were evaluated:

| Held-out group | Mean RMS error | 95% bootstrap interval |
|---|---:|---:|
| New signed-distance shapes | 0.001412 | 0.001256–0.001575 |
| Spherical shells | 0.002511 | 0.002338–0.002679 |
| New implicit shapes | 0.000959 | 0.000724–0.001219 |
| Periodic implicit fields | 2.297 × 10⁻⁷ | 9.297 × 10⁻⁸–3.900 × 10⁻⁷ |

Implicit fields use formula-specific units, so their errors are not distances. The networks in that campaign were trained for only 100 steps. A sine network (SIREN) of the same size trained for 20,000 steps on a GPU beats the 25³ interpolant, so these results do not show that polynomials beat neural networks. Of 19,440 development attempts, 8,913 missed the threshold or produced no usable field.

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
adaptive 65240 survived
```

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
