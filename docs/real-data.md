# Off-the-shelf grid compressors and real scans

Back to the [README](../README.md).

This page documents two questions about the adaptive Chebyshev format (with its settings held fixed):

1. Does an off-the-shelf lossy compressor for 3D float grids do as well at 64 KiB?
2. Does the format work on real 3D scans rather than only on analytic formulas?

## 1. Off-the-shelf 3D grid compressors at 64 KiB

Script: [`scripts/compare_codecs.py`](../scripts/compare_codecs.py). Optional packages (`zfpy 1.0.1.post0`, `pysz 1.1.1` for SZ3, `zstandard 0.26.0`) were installed in an isolated virtual environment outside the repository; the script skips any codec whose package is absent.

For each shape and a byte ceiling of 65,536 bytes:

- Sample a uniform `n^3` float32 grid (`n` from 17 to 257).
- Search the codec tolerance or quantisation step so the compressed stream plus all headers needed to decode (5 bytes for ZFP on top of its self-describing header, 8 bytes for SZ3 storing grid size/dtype/interpolation, 16 bytes for 3D block DCT) fits in 65,536 bytes.
- Decode from the byte stream and evaluate both trilinear (`order=1`) and tricubic B-spline (`order=3`) interpolation.
- Pick the tested `(n, mode, tolerance, interpolation)` combination with the lowest whole-volume RMS error on the 50,000 evaluation points for each shape. The same points select and score the winner. This gives grid codecs extra labels, and selects for whole-volume error even when reporting near-surface metrics. Each search tries a finite list of resolutions and brackets one parameter per mode. It can miss a better configuration. Only stored bytes are matched. Label counts for grid winners count the selected grid alone, excluding discarded trials and selection labels.

Modes tested:

- **ZFP (`zfpy`)**: fixed-accuracy (`tolerance`), fixed-precision (`1..32`), and fixed-rate (search restricted to at least 1 bit/value).
- **SZ3 (`pysz`)**: `INTERP` and `INTERP_LORENZO` with absolute error bound (`ABS`, single-threaded `openmp=False`).
- **3D block DCT (`dct3d`)**: `8^3` and `16^3` orthonormal DCT-II blocks, uniform quantisation, frequency-shell ordering with trailing zero-shell trimming, ZigZag byte-plane shuffle, and `zstd` (level 3; falls back to `zlib` when `zstandard` is not installed).

Shapes: all 8 benchmark families and the 4 development thin-feature families, seeds 1000 to 1004 (60 shapes, 50,000 uniform evaluation points per shape).

```bash
python -m scripts.compare_codecs run runs/codecs --budget 65536 --seeds 1000 1001 1002 1003 1004 --points 50000
python -m scripts.compare_codecs report runs/codecs
```

Use a fresh output directory for each budget and point count. The reporter requires the same shapes for all methods. Older rows lack point counts and can be reported separately.

### Overall summary (60 shapes, 64 KiB)

The ZFP row and family means come from a fresh search on all 60 cases. The remaining methods use the original results reported at `ae39469`. The corrected ZFP search tries all 12 grid sizes, even if a smaller grid failed to fit or there are more blocks than bytes. It charges tricubic spline setup to decoding only. Shared grid caching and the previous timing convention make the search and query times unsuitable for comparison.

ZFP selected 64³ grids on 59 shapes and 48³ on one. The geometric means and median byte count match the previous table to the precision shown. Only the displayed shell mean changed, from `4.82e-4` to `4.81e-4`. Repeating the old search on the same machine gave identical settings, byte counts and errors on all five shells. The change in the last digit therefore cannot be attributed to the wider search.

The [per-shape CSV](../results/codecs/zfp.csv) records the winning settings, error metrics and SHA-256 of each complete ZFP stream, including its five-byte wrapper. Re-encoding and decoding all 60 winners reproduced their stored sizes and all four sampled errors. The rerun used the search code at `160e603`, Linux x86-64, CPython 3.12.16, CPU PyTorch 2.16.0, NumPy 2.5.5, SciPy 1.18.1 and zfpy 1.0.1.post0. The digests identify this build's streams. Run only ZFP with

```bash
python -m scripts.compare_codecs run runs/zfp --methods zfp --budget 65536 --points 50000 --seeds 1000 1001 1002 1003 1004
python -m scripts.compare_codecs report runs/zfp
```

Geometric means of RMS, near-surface RMS (`|f| < 0.05`) and maximum sampled error across all 60 shapes, with median stored bytes.

| Method | GeoRMS | GeoNear | GeoMax | MedBytes |
|---|---:|---:|---:|---:|
| `chebyshev` (25³ float32) | 6.19e-4 | 1.75e-3 | 1.28e-2 | 62,538 |
| `zfp` | 3.96e-4 | 7.01e-4 | 8.57e-3 | 61,849 |
| `dct3d` (B=8/16 + zstd) | 1.19e-4 | 2.57e-4 | 3.01e-3 | 65,069 |
| `sz3` (INTERP / INTERP_LORENZO) | 5.87e-5 | 1.21e-4 | 1.80e-3 | 65,071 |
| `adaptive` | 2.61e-5 | 2.73e-5 | 6.14e-4 | 65,270 |

### Per-family mean RMS and near-surface RMS (5 seeds each)

| Family | `chebyshev` RMS | `zfp` RMS | `dct3d` RMS | `sz3` RMS | `adaptive` RMS | `sz3` NearRMS | `adaptive` NearRMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `torus` | 1.44e-3 | 3.69e-4 | 1.01e-4 | **2.97e-5** | 3.14e-5 | 1.47e-4 | **5.86e-5** |
| `plate` | 1.88e-3 | 4.29e-4 | 8.16e-5 | **5.10e-5** | 7.21e-5 | 1.96e-4 | **1.44e-4** |
| `shell` | 2.54e-3 | 4.81e-4 | 2.29e-4 | **9.92e-5** | 1.31e-4 | **1.40e-4** | 2.24e-4 |
| `multiscale` | 1.23e-3 | 4.02e-4 | 1.43e-4 | **7.16e-5** | 8.53e-5 | 7.40e-5 | **1.88e-5** |
| `ellipsoid` | 5.00e-4 | 3.63e-4 | 7.36e-5 | 2.23e-5 | **1.76e-6** | 5.61e-5 | **1.42e-6** |
| `csg` | 1.84e-3 | 4.24e-4 | 1.64e-4 | **6.74e-5** | 7.51e-5 | 1.43e-4 | **1.23e-4** |
| `periodic` | 1.84e-7 | 3.84e-4 | 3.54e-5 | 1.19e-4 | **5.47e-8** | 1.13e-4 | **4.93e-8** |
| `smooth` | 3.63e-4 | 2.47e-4 | 5.89e-5 | 1.51e-5 | **2.46e-6** | 2.41e-5 | **1.30e-6** |
| `gap_balls` | 1.68e-3 | 4.19e-4 | 1.67e-4 | **1.07e-4** | 1.32e-4 | 1.39e-4 | **5.79e-5** |
| `gap_plates` | 2.84e-3 | 5.10e-4 | 2.96e-4 | **1.90e-4** | 3.48e-4 | **4.09e-4** | 5.10e-4 |
| `wall_sphere` | 3.09e-3 | 5.56e-4 | 3.16e-4 | **1.72e-4** | 3.40e-4 | **3.85e-4** | 6.80e-4 |
| `rod_straight` | 7.12e-4 | 2.89e-4 | 8.32e-5 | 1.92e-5 | **1.87e-5** | 1.75e-4 | **4.70e-5** |

**SZ3 had lower whole-volume RMS error in 8 of 12 shape families.** These are arithmetic means over five seeds. Adaptive Chebyshev had lower means on ellipsoid, periodic, smooth and straight rods. The periodic family alone gave it a roughly 2,170-fold advantage over SZ3, which helps explain the geometric mean across shapes. SZ3 also had lower near-surface RMS on shells, plate gaps and spherical walls.

## 2. Real scanned meshes

Script: [`scripts/compare_meshes.py`](../scripts/compare_meshes.py), mesh and BVH utilities in [`neural_geometry/mesh_sdf.py`](../neural_geometry/mesh_sdf.py) and [`neural_geometry/_mesh_bvh.cpp`](../neural_geometry/_mesh_bvh.cpp).

The default input directory is `~/.cache/neural-geometry/meshes`. Use `--mesh-dir` to point to a different location, with one subdirectory per scan.

### Sources, terms, SHA-256 and watertightness

All three scans come from the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/) (Stanford Computer Graphics Laboratory): free for research and scholarly use with credit, non-commercial; respectful renderings only for the Dragon. Files were kept outside the repository in separate data-only folders.

| Scan | File & archive SHA-256 | Raw topology | Repair & final topology | 257³ exact check (10k random pts) |
|---|---|---|---|---|
| Bunny | `bun_zipper.ply` (`b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe`), `bunny.tar.gz` (`a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84`) | 35,947 v, 69,451 f, 223 boundary edges (5 base holes) | Capped 5 holes (+223 f) → 69,674 f, 1 component, watertight | `node_max=5.96e-8`, tricubic RMS `7.78e-5`, near `7.53e-5`, sign err `0.02%` |
| Armadillo | `Armadillo.ply` (`483563fca686b66168e1e45339c50e71a5dc8a526a04a545a16b9237d5eaa023`), `Armadillo.ply.gz` (`8b9b56cc36e66d54429b1e1e75bd89e833645bfe0dc7c1afd1205877f7e4c32`) | 172,974 v, 345,944 f, 0 boundary/non-manifold edges | Watertight as downloaded (no repair) | `node_max=5.96e-8`, tricubic RMS `9.74e-5`, near `1.71e-4`, sign err `0.01%` |
| Dragon | `dragon_vrip.ply` (`fea87ff48f2aba22fb53e7b67c3ff3f7b8c2a3b3a0653af62c48bba67c6d5744`), `dragon_recon.tar.gz` (`74ac1d90989c9b1732edee82d57e9ce71452144cf4355f108d8c9c616d28d02f`) | 437,645 v, 871,414 f, 4,270 boundary edges (407 holes), 151 components (`dragon_vrip_res2.ply` had 2,534 non-manifold edges so was rejected) | Capped 407 holes and kept largest component (dropped 150 tiny VRIP specks, 1,298 f) → 874,386 f, watertight | `node_max=1.19e-7`, tricubic RMS `9.10e-5`, near `1.61e-4`, sign err `0.01%` |

Each mesh is centered and uniformly scaled into `[-0.9, 0.9]^3`. The reference signed distance field is tricubic B-spline interpolation of the exact 257³ mesh SDF grid, computed once with an AABB BVH (unsigned distances) and exact `+X` scanline ray parity (signs), verified against `TriangleField` on 2,000 random grid nodes and 10,000 random points.

### Results at 16, 64 and 256 KiB

```bash
python -m scripts.compare_meshes run runs/meshes --budgets 16384 65536 262144 --points 50000 --surface-n 193
python -m scripts.compare_meshes report runs/meshes
```

SZ3 used the same whole-volume selection rule as above for each scan and budget. Errors compare to the interpolated grid, which itself differs from direct queries on the processed triangles. Build times are historical measurements for one selected configuration and exclude the search. All methods store fields in normalized coordinates.

Surface metrics (`SurfMean`, `SurfP95`) are two-sided point-to-triangle distances between marching-cubes surfaces extracted at 193³ (100,000 area-uniform samples per surface, exact triangle BVH distance).

| Mesh | KiB | Method | RMS | NearRMS | MaxErr | SurfMean | SurfP95 | Bytes | Build | SZ3 choice |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| bunny | 16 | `trilinear` | 1.01e-2 | 1.47e-2 | 7.26e-2 | 1.34e-2 | 4.28e-2 | 13,538 | 0.00s | |
| bunny | 16 | `chebyshev` | 1.03e-2 | 1.44e-2 | 7.17e-2 | 1.17e-2 | 3.56e-2 | 13,538 | 0.00s | |
| bunny | 16 | `sz3` | **1.76e-3** | 2.09e-3 | **1.47e-2** | 1.57e-3 | 3.76e-3 | 16,250 | 0.07s | 65 INTERP tri1 |
| bunny | 16 | `adaptive` | 2.71e-3 | **1.73e-3** | 2.03e-2 | **1.17e-3** | **3.06e-3** | 16,246 | 1.93s | |
| bunny | 64 | `trilinear` | 4.46e-3 | 6.49e-3 | 4.25e-2 | 5.13e-3 | 1.54e-2 | 62,538 | 0.00s | |
| bunny | 64 | `chebyshev` | 4.46e-3 | 6.05e-3 | 3.92e-2 | 4.71e-3 | 1.32e-2 | 62,538 | 0.01s | |
| bunny | 64 | `sz3` | **7.21e-4** | 7.85e-4 | **5.68e-3** | 5.61e-4 | 1.31e-3 | 65,056 | 0.23s | 97 INTERP tri3 |
| bunny | 64 | `adaptive` | 1.17e-3 | **6.93e-4** | 1.02e-2 | **4.15e-4** | **1.10e-3** | 65,275 | 6.71s | |
| bunny | 256 | `trilinear` | 2.11e-3 | 2.99e-3 | 2.06e-2 | 2.12e-3 | 6.12e-3 | 256,038 | 0.02s | |
| bunny | 256 | `chebyshev` | 2.26e-3 | 3.07e-3 | 2.25e-2 | 2.23e-3 | 6.53e-3 | 256,038 | 0.02s | |
| bunny | 256 | `sz3` | **2.93e-4** | 3.21e-4 | **3.87e-3** | 1.87e-4 | 4.59e-4 | 260,555 | 0.52s | 129 INTERP tri3 |
| bunny | 256 | `adaptive` | 5.01e-4 | **2.81e-4** | 5.73e-3 | **1.49e-4** | **3.95e-4** | 261,468 | 18.95s | |
| armadillo | 16 | `trilinear` | 1.11e-2 | 1.86e-2 | 7.67e-2 | 2.05e-2 | 5.69e-2 | 13,538 | 0.00s | |
| armadillo | 16 | `chebyshev` | 1.11e-2 | 1.66e-2 | 7.08e-2 | 1.47e-2 | 4.10e-2 | 13,538 | 0.00s | |
| armadillo | 16 | `sz3` | **2.03e-3** | 2.69e-3 | **1.43e-2** | 2.19e-3 | 5.50e-3 | 16,158 | 0.07s | 65 INTERP tri1 |
| armadillo | 16 | `adaptive` | 2.97e-3 | **2.26e-3** | 2.33e-2 | **1.68e-3** | **4.35e-3** | 16,275 | 2.03s | |
| armadillo | 64 | `trilinear` | 4.90e-3 | 8.52e-3 | 4.09e-2 | 8.24e-3 | 2.51e-2 | 62,538 | 0.01s | |
| armadillo | 64 | `chebyshev` | 5.45e-3 | 8.75e-3 | 4.56e-2 | 7.30e-3 | 1.96e-2 | 62,538 | 0.01s | |
| armadillo | 64 | `sz3` | **8.36e-4** | 1.43e-3 | **1.01e-2** | 1.08e-3 | 3.09e-3 | 65,330 | 0.08s | 65 INTERP tri3 |
| armadillo | 64 | `adaptive` | 1.37e-3 | **1.06e-3** | 2.34e-2 | **6.62e-4** | **1.71e-3** | 65,346 | 4.95s | |
| armadillo | 256 | `trilinear` | 2.38e-3 | 4.07e-3 | 2.68e-2 | 3.78e-3 | 1.10e-2 | 256,038 | 0.02s | |
| armadillo | 256 | `chebyshev` | 2.69e-3 | 4.61e-3 | 2.65e-2 | 3.95e-3 | 1.13e-2 | 256,038 | 0.03s | |
| armadillo | 256 | `sz3` | **3.41e-4** | 5.01e-4 | **4.71e-3** | 2.71e-4 | 7.21e-4 | 261,947 | 0.53s | 129 INTERP tri3 |
| armadillo | 256 | `adaptive` | 6.26e-4 | **4.64e-4** | 6.84e-3 | **2.34e-4** | **6.31e-4** | 261,356 | 12.97s | |
| dragon | 16 | `trilinear` | 9.96e-3 | 1.96e-2 | 8.29e-2 | 2.22e-2 | 7.36e-2 | 13,538 | 0.00s | |
| dragon | 16 | `chebyshev` | 1.21e-2 | 2.46e-2 | 1.27e-1 | 2.37e-2 | 6.56e-2 | 13,538 | 0.00s | |
| dragon | 16 | `sz3` | **1.82e-3** | 2.73e-3 | **1.35e-2** | 2.22e-3 | 6.40e-3 | 16,213 | 0.07s | 65 INTERP tri1 |
| dragon | 16 | `adaptive` | 2.74e-3 | **2.34e-3** | 2.82e-2 | **1.72e-3** | **4.72e-3** | 16,265 | 2.06s | |
| dragon | 64 | `trilinear` | 4.64e-3 | 9.93e-3 | 4.61e-2 | 9.81e-3 | 3.32e-2 | 62,538 | 0.01s | |
| dragon | 64 | `chebyshev` | 5.66e-3 | 1.27e-2 | 6.98e-2 | 1.17e-2 | 3.84e-2 | 62,538 | 0.01s | |
| dragon | 64 | `sz3` | **7.28e-4** | 1.04e-3 | **6.59e-3** | 6.79e-4 | 1.67e-3 | 64,972 | 0.23s | 97 INTERP tri3 |
| dragon | 64 | `adaptive` | 1.19e-3 | **9.78e-4** | 1.01e-2 | **6.06e-4** | **1.58e-3** | 65,317 | 4.62s | |
| dragon | 256 | `trilinear` | 2.26e-3 | 5.01e-3 | 2.61e-2 | 4.49e-3 | 1.52e-2 | 256,038 | 0.02s | |
| dragon | 256 | `chebyshev` | 2.77e-3 | 6.36e-3 | 4.00e-2 | 5.29e-3 | 1.66e-2 | 256,038 | 0.03s | |
| dragon | 256 | `sz3` | **2.80e-4** | 4.73e-4 | **3.99e-3** | 2.09e-4 | 5.97e-4 | 259,209 | 0.54s | 129 INTERP tri3 |
| dragon | 256 | `adaptive` | 5.28e-4 | **4.13e-4** | 6.16e-3 | **2.06e-4** | **5.70e-4** | 261,349 | 13.57s | |

### Where the adaptive format loses on real scans

- **Full-volume RMS and maximum error**: SZ3 beats `adaptive` by 1.5x to 1.9x on full-volume RMS and 1.4x to 2.3x on maximum sampled error across all nine `(mesh, budget)` pairs. SZ3 applies its absolute error bound at grid nodes. Interpolation adds error between nodes.
- **Encoding time**: Fitting `adaptive` takes 2 to 19 s vs 0.07 to 0.54 s for SZ3 once `(n, tol)` is known.
- **Discontinuous leaf seams**: Because each octree leaf carries an independent polynomial, faint seams appear across leaf faces under direct sphere-traced normal shading (visible in [`docs/images/real-scan.png`](images/real-scan.png)).

### Where the adaptive format wins on real scans

- **Surface accuracy**: Across all 9 `(mesh, budget)` cases, `adaptive` achieves the lowest near-surface RMS, lowest two-sided mean surface distance, and lowest 95% surface distance. The largest p95 ratio against SZ3 is about 1.8 on Armadillo at 64 KiB.

## 3. Figure and CLI

Render the 64 KiB Armadillo comparison offline by sphere tracing directly from the four fields:

```bash
python -m scripts.plot_scan docs/images/real-scan.png --data-dir runs/meshes --mesh armadillo
```

Pack a watertight `.ply` or `.obj` mesh into an `.ngf` file (24-byte CRC-checked `NGF1` transform header plus the `0xAC` adaptive Chebyshev stream) and unpack back to `.obj`:

```bash
python -m neural_geometry.pack mesh.ply out.ngf --bytes 65536
python -m neural_geometry.unpack out.ngf mesh.obj --resolution 257
```
