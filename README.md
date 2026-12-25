# neural-geometry

How much 3D geometry can you store in 64 KiB? This project compares neural networks, grids, meshes and polynomial approximations on the same 3D points. It measures distance error, storage, query time and how often a representation fails.

## Results at 64 KiB

Under a 64 KiB storage limit, both primary searches selected **Chebyshev interpolation**. Neither search imposed a latency limit. Its coefficients and metadata took **62,538 bytes**. We froze the two selections before evaluating 80 unseen geometries, including two entire shape families excluded from development.

| Held-out group | Mean RMS error | 95% bootstrap interval |
|---|---:|---:|
| New signed-distance shapes | 0.001412 | 0.001256–0.001575 |
| Spherical shells | 0.002511 | 0.002338–0.002679 |
| New implicit shapes | 0.000959 | 0.000724–0.001219 |
| Periodic implicit fields | 2.297 × 10⁻⁷ | 9.297 × 10⁻⁸–3.900 × 10⁻⁷ |

All 240 held-out attempts met the RMS threshold of 0.05. Chebyshev is deterministic, so the three seeds per geometry repeat the same prediction. Only the selected configurations saw the holdout. Implicit fields use formula-specific units, so their errors cannot be compared directly with distances. Low RMS alone does not establish that narrow gaps survived reconstruction.

The development benchmark covered nine methods, three storage budgets and 240 geometries. Of 19,440 attempts, 8,913 missed the threshold or failed to produce a usable field, including 138 infeasible mesh fits. The separate convergence study flagged 126 of 240 fitted curves as weakly identified.

[Campaign report](results/campaign/REPORT.md) · [Summary data](results/campaign/overview.json) · [Frozen selections](results/campaign/confirmation-lock.json)

Download and open the [signed-distance explorer](results/campaign/search-exact_sdf-42-2/index.html) or [implicit-field explorer](results/campaign/search-implicit-42-2/index.html) to filter the validation results by storage, latency and error.

## Compact SIREN decoder

The GPU experiments ask a separate question. Once a neural field is trained, how much storage can we save while keeping queries fast? In the four-shape CUDA run, V4 saved **47.1%** versus native float32. It beat the plain native implementation on each shape, while the fastest native variant was quicker on all four.

### Earlier V4 decoder benchmark

- **2.39× faster warm GPU queries than V3**: **6.194 → 2.595 ms** per 65,536 `float32` points on an RTX 2080 Super (median of 60 isolated per-field processes), within **6.1%** of the fastest of four native `float32` controls (`native` at **2.446 ms**).
- **71,304 bytes deployed per field**: 70,148-byte raw little-endian payload + 1,156-byte canonical JSON metadata — **47.1% smaller** than the 134,811-byte native `float32` SIREN (134,660-byte payload + 151-byte header).
- **47/60 incumbent persistent successes preserved**: verified across 12 fresh analytic shapes (three families) × 5 paired seeds at both **26k/30k updates** and **192³/384³** marching-cubes grids (**30/30** easier controls, **17/30** narrow features).

> **Scope & limits:** The **13 narrow-feature failures** remain unsolved and stay in the denominators. The 2.39× speedup measures warm GPU inference on the recorded RTX 2080 Super / CUDA 12.6 workload, not full training-to-mesh pipeline runtime. The five seeds per shape are repeated training runs, not 60 independent shapes. See [results/v4/limitations.html](results/v4/limitations.html) for full boundaries.

## How the V4 Decoder Works

Only the two 128×128 hidden matrices of a width-128, depth-3 SIREN are quantized, using per-output-row symmetric `int16` weights and `float32` scales; input/output layers, biases, and sine activations remain `float32`. For each hidden layer and each chunk of up to 32,768 points, [`CompactSiren`](neural_geometry/compact_field.py) transiently decodes the full 128×128 weight matrix into `float32` (64 KiB scratch), runs a single full-width GEMM, and immediately releases it — keeping zero `float32` hidden-weight shadow between calls. Replacing V3's 16-row tiled streaming loop with transient full-matrix decode cuts a 65,536-point forward pass from 36 → 8 linear calls and **217 → 41 CUDA kernel launches** ([mechanism-profile.json](results/v4/mechanism-profile.json)).

| Arm | Warm median (ms / 65,536 pts) | Across-field SD (ms) | Deployed field bytes |
|---|---:|---:|---:|
| `native` | 2.446 | 0.085 | 134,811 |
| `native_inplace` | 2.492 | 0.086 | 134,811 |
| `native_inplace_streamed` | 2.543 | 0.075 | 134,811 |
| `native_streamed` | 2.549 | 0.082 | 134,811 |
| `v4_imported` | **2.595** | 0.086 | **71,304** |
| `v3` | 6.194 | 0.542 | 71,423 |

## Interactive Offline Demo & V4 Results

Launch the local mesh viewer with the bundled helper (add `--open` to open a browser tab automatically):

```bash
python -m scripts.serve_demo
```

Or with Python's standard HTTP server:

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory results/v4
```

Then open `http://127.0.0.1:8765/dist/`. The viewer compares saved reference and V4 meshes across three shape families offline; it runs no live field inference or label queries.

**V4 evidence & reports:**

- [V4 review & protocol summary](results/v4/review.md) — full evaluation tables, process-isolation provenance, and mechanism diagnostics
- [Complete raw metrics & cost accounting](results/v4/report.json) — machine-readable per-endpoint results, timings, and audit hashes
- [Results & limitations](results/v4/limitations.html) — denominators, retained V1 failure record, and scope boundaries
- [Cost measurement scope](results/v4/cost-scope.html) — storage, scratch, and per-point-chunk accounting boundaries
- [Allocation supplement](results/v4/allocation-supplement.html) — post-release exposed allocation diagnostic (original route-A gates unchanged)
- [Replay proof](results/v4/package-replay-proof.html) — extracted prepared-core replay verification and scope
- [Archival reproduction record](results/v4/REPRODUCE.txt) — preserved verbatim from the pre-cleanup campaign (references pruned campaign scripts); use [scripts/export_compact.py](scripts/export_compact.py) and [scripts/benchmark_v4.py](scripts/benchmark_v4.py) for current export, verification, and benchmarking

## Quickstart

### Install

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.10. Installation also compiles an optional C++ kernel for Chebyshev queries ([`_chebyshev.cpp`](neural_geometry/_chebyshev.cpp)). Without a C++ compiler the build prints a warning and the package uses NumPy instead. In a source checkout, `python setup.py build_ext --inplace` rebuilds the kernel.

For matched GPU timings against the recorded Windows CUDA 12.6 environment (`torch==2.7.1+cu126`, Python 3.11), install the pinned lockfile:

```bash
pip install -r requirements-windows-cu126.txt
```

### Train and evaluate a field

Train a width-128, depth-3 SIREN on an analytic SDF (`sphere`, `torus`, `thin_box`, or `double_sphere`):

```bash
python -m neural_geometry.run --model siren --shape torus --width 128 --depth 3 --steps 1000 --out runs/torus-siren
```

Re-evaluate a saved checkpoint at higher grid resolution without retraining (pass `--device cpu` if running without CUDA):

```bash
python -m neural_geometry.evaluation --checkpoint runs/torus-siren/checkpoint.pt --out runs/torus-eval --resolution 192 --device cuda
```

### Export and verify a V4 compact field

Quantize a width-128, depth-3 SIREN checkpoint into the 71,304-byte V4 wire format and independently verify every byte, SHA-256 checksum, and decoded forward pass (`--out` is a filename stem without a `.` extension; it writes `<stem>.bin` and `<stem>.json` via `Path.with_suffix` and refuses to overwrite existing files):

```bash
python -m scripts.export_compact --checkpoint runs/torus-siren/checkpoint.pt --out runs/torus-v4 --verify
```

### Benchmark V4 vs. native controls

Measure forward latency, max absolute diff against the native `float32` reference, persistent tensor bytes, and peak CUDA memory across V4 and all four native controls (`native`, `native_streamed`, `native_inplace`, `native_inplace_streamed`):

```bash
python -m scripts.benchmark_v4 --device auto
```

Pass `--checkpoint runs/torus-siren/checkpoint.pt` to benchmark a trained model instead of a deterministic synthetic initialization.

### Benchmark Chebyshev queries

Time `chebval3d`, the NumPy contraction and the compiled kernels on one CPU thread, with errors against `float64`:

```bash
python -m scripts.benchmark_chebyshev --grids 129
```

### Run the test suite

```bash
pytest
```

`pytest` includes automated repository-hygiene checks ([`tests/test_repo_hygiene.py`](tests/test_repo_hygiene.py)). Contributors and coding agents can enable the local pre-commit hook with `git config core.hooksPath .githooks`; see [AGENTS.md](AGENTS.md) for the repo rules.

## Repository Layout

```text
.
├── neural_geometry/
│   ├── compact_field.py         # V4 row-int16 CompactSiren (CompactSirenV4) encoder, loader & decoder
│   ├── streamed_native_field.py # 32,768-point streamed float32 native control
│   ├── models.py                # SIREN and Fourier-feature ReLU fields
│   ├── local_encoding.py        # Multiresolution hash-grid + MLP baseline
│   ├── geometry.py              # Analytic SDFs, surface sampling, and feature probes
│   ├── adaptive.py              # Error-prioritized replay sampler
│   ├── metrics.py               # Marching cubes, component count, and sampled Chamfer
│   ├── run.py                   # Single-field training & export CLI
│   ├── evaluation.py            # Checkpoint re-evaluation CLI
│   ├── chebyshev.py             # Chebyshev point, gradient and lattice queries
│   ├── _chebyshev.cpp           # Optional compiled kernels for chebyshev.py
│   ├── compare.py               # Matched field comparisons and timing
│   ├── convergence.py           # One-factor sweeps and rate estimates
│   ├── benchmark.py             # Geometry splits and procedural experiments
│   ├── statistics.py            # Paired inference and failure prediction
│   ├── allocation.py            # Budgeted search, explorer and confirmation
│   ├── sweep.py                 # Manifest-driven sweep runner
│   └── provenance.py            # Source-file content hashing
├── scripts/
│   ├── export_compact.py        # Export a SIREN checkpoint to V4 .bin/.json and audit parity
│   ├── benchmark_v4.py          # Benchmark V4 against the four native controls
│   ├── benchmark_chebyshev.py   # Benchmark the Chebyshev evaluators
│   └── serve_demo.py            # Local HTTP server for the saved-mesh offline viewer
├── tests/                       # Unit and integration tests for compact fields, pipeline, encoding & CLIs
├── results/
│   ├── campaign/                # Development and held-out results
│   ├── v4/                      # Current V4 review, metrics, HTML supplements & offline mesh demo
│   └── history/                 # Retained outcome reports and figures from prior research stages
├── pyproject.toml
├── setup.py                     # Builds the optional compiled kernel
└── requirements-windows-cu126.txt
```

## Research History & Negative Results

Heavy training checkpoints, raw run directories, and superseded prototype scripts were pruned to keep this repository lightweight. Raw-artifact links inside the preserved `results/history/` reports (CSVs, JSON ledgers, checkpoints) were intentionally pruned as well, while every markdown summary, key figure, and negative result remains intact below.

| Stage | Scope | Outcome & Key Numbers | Report |
|---|---|---|---|
| Gap controls | Parallel plates (gap 0.02), duration (10k), width (64→128), and weighted/sign-margin losses | **Negative:** 0/3 structural passes across all arms; doubling extraction grid 192→384 did not resolve failures | [gap-controls/report.md](results/history/gap-controls/report.md) |
| LR continuations | 10k→20k constant vs. cosine Adam + 4,096-point fixed-data diagnostic | **Negative:** Cosine improved gap signs in 6/6 pairs (+5.18 pp), but 0/12 passed the structural gate; 5/6 fit fixed training data while failing independent geometry (0/6) | [gap-lr-continuations/report.md](results/history/gap-lr-continuations/report.md) |
| Density sweep | Nested fixed pools (4k / 16k / 65k points), 20k→30k updates, ordinary MSE | **Finding:** Persistent recovery rose **0/6 → 2/6 → 6/6** with coverage; independent gap RMSE dropped 0.00290 → 0.00108 | [gap-density-sweep/report.md](results/history/gap-density-sweep/report.md) |
| Sampling efficiency | Balanced subset cycling (4k / 8k / 16k) through the 65,536-point pool | **Finding:** 16k cycling retained **6/6** persistent recovery with 75% fewer presentations and 61.4% less recovery training time; 4k and 8k slipped to 5/6 | [gap-sampling/report.md](results/history/gap-sampling/report.md) |
| Gap confirmation | Rotated parallel plates (0.012/17° and 0.03/37°, 3 seeds) | **Mixed / negative:** Cycling 3/6 vs. dense 2/6 (−26.5% attributed pipeline time), matching random (3/6; balancing superiority unsupported); 0/3 on 0.012/17°; static 0/6 | [gap-confirmation/report.md](results/history/gap-confirmation/report.md) |
| Thin-feature campaign | 54 trajectories across 6 held-out shapes in 3 families | **Mixed:** Cycling cut full fixed-trajectory pipeline time **26.00%** (59.71 vs. 80.69 min) and preserved all 12/18 dense successes; all arms failed **0/6** on narrow stacks | [thin-feature-campaign/report.md](results/history/thin-feature-campaign/report.md) |
| Three-direction benchmark | 45 trajectories comparing hash-grid encoding, estimated sampling, topology loss, and combined arm | **Negative:** Combined target missed (baseline 7/9 persistent; estimated 5/9 passed error guards; topology 4/9; hash-grid 0/9; combined 0/9) | [three-directions/report.md](results/history/three-directions/report.md) |
| V3 compact storage | Row-int16 hidden weights + 16-row tiled streaming decoder (12 fresh shapes × 5 seeds) | **Positive storage, slower inference:** **−47.02%** deployed bytes (134,811 → 71,423) preserving all **47/60** persistent successes, but slower warm queries (~6.19 ms matched) | [successor-compact/review.md](results/history/successor-compact/review.md) |
| **V4 fast GPU decoder** *(current)* | Transient full-matrix decode per 32,768-point chunk (12 fresh shapes × 5 seeds) | **Positive:** **2.39× faster** warm GPU queries than V3 (6.194 → 2.595 ms), **71,304 bytes** (−47.1%), all **47/60** persistent successes preserved | [v4/review.md](results/v4/review.md) |
| Thin-feature reliability (Oct 2026) | Bounded 3-intervention search (near-zero weighting, replacement & append-only coverage) on exposed V2 cases | **Negative:** All 3 rejected; replacement coverage reached 21/30 narrow (< 23/30 target), lost 1 incumbent success, and breached accuracy guards | [thin-reliability-20261021/report.md](results/history/thin-reliability-20261021/report.md) |
| Orientation reliability (Oct 2026) | Bounded screen estimating a scene frame from training surface points and folding it into layer 0 | **Negative:** Screen failed (1/4 candidate persistent vs. 2/4 matched baseline; 0/2 repairs, 1 lost incumbent) | [orientation-reliability-20261022/report.md](results/history/orientation-reliability-20261022/report.md) |

## CPU comparison baselines

Run a small pipeline check from an installed checkout with a fresh output path.

```bash
CUDA_VISIBLE_DEVICES="" python -m neural_geometry.compare \
  --out runs/smoke.jsonl --shapes sphere double_sphere --features 0.08 \
  --seeds 0 1 --budgets 4096 --steps 2 --batch 16 --resolution 9 \
  --eval-points 32 --surface-samples 64 --repeats 3
```

Omit `--budgets` for all eleven powers of two from 4 KiB through 4 MiB.
Values are byte ceilings. Use `--methods` to select a subset. The
[fit interface](neural_geometry/baselines.py) returns a field with
`query(points)` and `storage()`. Inputs are CPU float32 tensors of shape
(N, 3) in [-1, 1]³. Outputs are (N, 1), negative inside.

- **analytic_program** gives `oracle` the shape and feature at inference.
  It is the direct evaluation reference.
- **point_sdf** allows chosen coordinate labels during fitting only.
  `nearest` and `trilinear` use uniform grids. `octree` refines cells whose
  center distance is within the half diagonal and interpolates leaf corners.
  `chebyshev` uses tensor interpolation at Chebyshev roots. `rbf` solves a
  linear radial kernel system with up to 512 uniform centers.
  `mesh` extracts a closed surface by marching cubes on descending odd grids
  up to 129³, then uses a triangle BVH and +X ray parity.
  `siren`, `fourier` and `hash_grid` train with Adam at 0.001 on the same
  seeded uniform batches, minimizing squared SDF error.

Each JSONL row identifies shape, feature, seed, method and budget. Keep
`infeasible` rows in denominators. They report failure under the implemented
sizing policy, which reserves 128 bytes for ordinary headers and can leave
capacity unused. Unexpected recorded errors give a nonzero CLI exit.
`storage.total_bytes` includes raw inference arrays (including buffers,
indices and BVH) and canonical JSON metadata. Shared decoder code, file
containers, optimizer state and scratch are excluded. `fit_labels` counts
all requested points including duplicates and mesh retries.

The independent `--eval-seed` fixes uniform, surface and near-surface
samples across fits. Rows include the uniform point digest, source hashes,
environment, point errors, occupancy, feature probes, sampled Chamfer and
resolution-dependent component diagnostics. A missing crossing remains
visible. Component counts alone cannot establish topology.

Build time includes labeling and initialization. Query timings are raw warm
batch nanoseconds after one warmup, using one PyTorch CPU thread.
`break_even_queries` rounds build time divided by median per-point savings
over direct oracle evaluation up to whole points, or is null without savings.
It assumes linear amortization at the measured batch size and ignores quality.
RSS snapshots on Linux include allocator caches. Peak RSS on Linux/macOS is
cumulative for the process. Unsupported memory readings are null. Use a fresh
process per configuration for independent memory measurements. Small smoke
runs establish execution only. Full training and large evaluations belong
on KenarAlienware.

### One-factor convergence sweeps

Run a small CPU check with a fresh output path. Reserve full campaigns for KenarAlienware.

```bash
python -m neural_geometry.convergence --out runs/convergence.jsonl \
  --shape thin_box --samples 32 16 64 128 --width 8 16 --steps 2 4 \
  --precision 32 64 --feature .08 .04 --seeds 0 1 --eval-points 128 \
  --grid 5 9 --eikonal .01 --bootstrap 10
```

The first value of each list defines the shared anchor. Each subsequent
value changes one factor. Width controls both hidden layers of a SIREN.
Feature means half-thickness for the box, tube radius for the torus and
gap for the sphere pair. A single sphere has no feature sweep.

Each seed fixes initialization and nested uniform training samples. Full-batch
Adam (0.001) reuses the same labels every step, so changing sample count
changes work per step. Both precisions start from the same float32 weights
and cast float64 coordinates and targets to the selected training and query
dtype. Positive `--eikonal` repeats the design with the specified weight on
mean squared gradient-norm deviation from one, added to distance MSE.

Keep the JSONL manifest with its rows. It records arguments, environment,
source hashes and the shared independent uniform test set digest
(`--eval-seed`). Run rows report mean absolute error, RMS, observed maximum
and absolute error percentiles against float64 targets. Gradient diagnostics
and the penalty skip neighborhoods of analytic singularities with a 1e-4
margin. Rows count exclusions. The maximum sampled gradient norm is an
empirical Lipschitz diagnostic. Neither sampled maximum certifies a global bound.

For sample count, width and steps, fit rows use unweighted least squares on
seed means for each error metric. Models are A(x/x_min)^(-p) with or without
an additive floor, all parameters nonnegative. Precision and feature are
comparisons only. Fits need at least three levels (four with a floor).
Inspect increases, residuals, R², RMSE and Jacobian conditioning before
interpreting decay. Near-boundary or ill-conditioned fits are flagged.
95% percentile intervals resample entire seed curves and condition on the
test set. They are null with one seed or fewer than two successful draws.
The example has too few seeds and draws for scientific conclusions.

Trilinear reference rows use the anchor feature. For an exact 1-Lipschitz
SDF on a grid of spacing h, trilinear interpolation averages corner values
with mean squared corner distance at most 3h²/4. Jensen's inequality gives
a pointwise error bound of √3 h/2 in exact arithmetic. Floating-point
roundoff and neural approximation lie outside this guarantee.

### Procedural benchmark and paired inference

Register the design in a fresh directory before fitting. This small CPU example
checks the pipeline only.

```bash
CUDA_VISIBLE_DEVICES="" python -m neural_geometry.benchmark register runs/pilot \
  --methods nearest trilinear --budgets 4096 8192 --seeds 0 1 \
  --size 2 --points 1024 --seed 42 --threshold 0.05 --draws 4999 \
  --holdout shell periodic
CUDA_VISIBLE_DEVICES="" python -m neural_geometry.benchmark run runs/pilot
```

Keep the SHA-256 from `manifest.json` with the preregistration. The runner
regenerates the design and checks package source hashes, then creates outputs
exclusively. This detects drift, but someone could replace the entire manifest.
Freeze the family list and seed across development. Each unit of `--size`
adds two training geometries, one calibration, one validation and one sealed
instance per development family, plus one sealed case per held-out family.
Only parameters are registered for sealed cases. Neither final split runs here.

Tori, box plates, spherical shells and disjoint multiscale spheres have exact
SDFs. Ellipsoids, CSG differences, periodic sine fields and smooth unions use
implicit values. Their magnitudes depend on the formula. Interpret RMS in
field units, including when a mesh predicts distance to a recovered surface.

- `attempts.jsonl` joins to the manifest by digest. Each geometry, method,
  byte budget and fit seed has one row. Use `storage.total_bytes`, `build_ns`,
  three warmed `query_batch_ns` samples for `eval_points`, `fit_labels`,
  uniform error metrics and `sign_error` for budget analysis. All fits share
  points within a geometry. Timings vary. Errors and infeasible budgets keep
  their rows and may lack metrics. Either status or RMS above the registered
  threshold counts as failure.
- `summary.json` reports validation contrasts by label kind and budget.
  Candidate minus first method uses complete paired seed panels for RMS,
  with excluded counts and an all-attempt failure-rate difference. Average
  seeds within geometry before computing wins, paired Cohen's dz, percentile
  bootstrap intervals and two-sided sign flips (exact through 15 geometries,
  otherwise Monte Carlo with add-one correction). Holm covers all planned
  contrasts. Intervals are marginal. Inference assumes independent geometries
  and sign symmetry under the null. Few geometries give coarse estimates.
- The balanced random-intercept model fits seed-level paired differences by
  REML with a fixed mean, geometry variance and within-geometry residual.
  It needs two geometries and two seeds. The ridge logistic failure model uses
  method, family, budget and shape parameters. Platt calibration uses separate
  geometries. Validation reports Brier score, ten-bin reliability and expected
  calibration error. Single-class training or calibration returns
  `insufficient_data`. Validation is development evidence only.

### Resource allocation and confirmation

Use a fresh procedural registration and run from the same source tree as
the selector. Earlier manifests lack attempt times and RSS. Choose the
strategy, seed, limits and label kind before looking at validation results.

```bash
CUDA_VISIBLE_DEVICES="" python -m neural_geometry.allocation search runs/pilot runs/pick \
  --kind exact_sdf --strategy bayes --seed 42 --seconds 1 \
  --storage-bytes 8192 --build-ns 100000000 --latency-ns 10000000 \
  --peak-bytes 2147483648 --rms 0.1 --risk 0.5
```

Open `runs/pick/index.html` offline to vary limits and filter the exhaustive
validation table. The table and its Pareto flags use all configurations,
including those outside the search cap. They cannot change the frozen choice.
`allocation.json` includes validation attempts, traces, intermediate scores
per configuration at termination, and the designated policy's winner.
The command prints the canonical JSON SHA-256. Store it independently.

- Each candidate is a registered method and byte budget. Steps, batch size
  and evaluation points stay fixed. Only the requested validation stratum
  enters replay (`exact_sdf` with point SDF access or `implicit` with point
  implicit access). All policies use the same shuffled geometry order.
  A block includes every fit seed for one geometry. Only complete candidates
  can win. Minimize mean per-fit RMS, keeping the first tie. All six upper
  limits are optional and inclusive. Risk is the empirical fraction failed
  under the registered threshold. Any runtime error or infeasible fit rules
  out a candidate because RMS is incomplete. No feasible winner means no
  confirmation.
- Storage, build time, warmed batch latency and process peak RSS use maxima
  across attempts and timing repeats. RSS is the process lifetime high-water
  mark including libraries and previous fits. It can overstate an individual
  fit's requirement. Missing RSS fails a requested memory constraint. These
  filters do not enforce OS resource quotas. Pareto dominance minimizes all
  six measures available across complete candidates. Marginal 95% percentile
  intervals for risk and RMS resample geometries with their seeds together.
  They do not account for selection or guarantee future risk.
- `grid` follows method order then increasing budget. `random` shuffles
  without replacement. `latin` and `sobol` map Latin hypercube and scrambled
  Sobol points to nearest unused cells on normalized ordinal axes. `bayes`
  starts randomly and minimizes a Gaussian process lower confidence bound
  (mean minus one standard deviation), with log2-budget RBF and categorical
  method kernel, scaled arctangent RMS and penalty 2 for infeasibility.
  `halving` doubles geometry fidelity while retaining half the candidates.
  `hyperband` runs multiple such brackets from aggressive pruning to full
  fidelity, reusing paid blocks. Depth is bounded by panel and grid sizes.
- Every policy gets the same wall-time ceiling. Costs combine recorded CPU
  `attempt_ns` (truth, fit, warmup, queries and metrics, excluding shared
  point generation and file I/O) with live scheduler time including proposal
  and scoring. Stop at the first unaffordable block. The trace admits only
  decisions within the cap. Measured overhead includes any termination
  overrun, reported separately from charged overhead. Input checks, exhaustive
  diagnostics, bootstrap and export are outside search. These are replay
  comparisons. Timing noise can change the choice even with a fixed seed.

**Final evaluation only.** After locking the plan and digest externally,
the separate command below fits only the frozen choice on matching sealed
cases and reports instance and family splits separately. Never use it to
tune or retry selection. The hash detects change against a trusted digest.
It cannot prevent a new freeze or repeated evaluation in another directory.

```bash
CUDA_VISIBLE_DEVICES="" python -m neural_geometry.allocation confirm runs/pilot runs/final \
  --freeze runs/pick/allocation.json --sha256 "$LOCKED_DIGEST"
```

The examples above use small settings to check execution. The [campaign report](results/campaign/REPORT.md) covers 126 policy replays, two live timing checks and isolated process measurements. Process peaks include libraries. The recorded experiments used commit `ebbc64f`. Later source changes invalidate its manifest hashes, so register a fresh design when running the current code.
