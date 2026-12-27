# Running the experiments

Back to the [README](../README.md).

## Thin-feature survival

[`survival.py`](../neural_geometry/survival.py) fits methods to shapes with one gap, wall or rod of known width and asks whether the feature is still there. The definitions are in the [protocol](../results/survival/PROTOCOL.md). A small development study:

```bash
python -m neural_geometry.survival register runs/thin --methods chebyshev adaptive \
  --seed 1015 --shapes 2 --max-cells 1000000
python -m neural_geometry.survival run runs/thin --processes 2
python -m scripts.plot_survival runs/thin runs/thin/survival.png
```

`register` draws one random width per shape unless `--widths` is given, and writes the shapes with a hash. `run` appends one JSON line per attempt to `attempts.jsonl` and continues where it stopped. Set `OPENBLAS_NUM_THREADS=1` before starting many processes, otherwise each one reserves over 1 GB of memory for unused thread buffers. If a GPU is present, `python -m neural_geometry.trained_siren runs/thin` trains a SIREN of the same size for every registered shape. Its verdicts come from a lattice of samples and are not proofs.

### Preparing the comparison

The [protocol](../results/survival/PROTOCOL.md) separates development work from the unseen comparison. Neither preparation command below freezes a method or registers unseen shapes. Use a fresh output directory, the compiled CPU extensions and one thread per numerical library. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1 before starting Python.

Run the CPU rehearsal from the repository root.

```bash
python -m neural_geometry.confirmation rehearse runs/rehearsal --processes 1 --reserve-mb 4352
```

This uses the four development families at widths 0.01, 0.05 and 0.16 (seed 1014, one distinct index per width) and one instance of each earlier benchmark family (seed 1015). The 60 fits use the study budget, evaluation count, three-million-cell cap and independent checks. The report splits the four development families into two groups to exercise the paired analysis. There is no confirmation claim. The memory option waits before starting a fit and does not cap its peak usage.

On the verified GPU host only, extract the `roster` object from the [development selection evidence](../results/survival/siren-selection.json) into `runs/development-roster.json`. The [protocol](../results/survival/PROTOCOL.md#development-roster-recovered-on-27-december-2026) records how the original external inputs were reconciled. Keep both arrays in their recorded order.

- `cases` contains all 48 development descriptors in the recorded order. Each has `family`, `seed` (1000–1019), `index` and `width`. Use `null` for a width originally drawn from the seed. Compare the resulting IDs and widths against the original manifest.
- `candidates` contains all 22 distinct settings. Each has `variant` (`int16-depth2`, `int16-depth3` or `float32-depth2` in this roster), `steps`, `lr`, `near` and `frequency`. The program can validate structure and required entries but cannot infer a missing historical candidate.

```bash
python -m neural_geometry.select_siren runs/development-roster.json runs/development-selection
```

This [selector](../neural_geometry/select_siren.py) repeats the comparison, writes candidate rows and `selection.json`, then rehearses both CPU and GPU panels with the winning configuration on the same development fixtures. Completed training groups can be reused on restart if their membership, settings, sources and runtime still match. Preserve any partial CPU rehearsal and use a new directory if it crashed. Inspect `rehearsal.json`, account for every failed or inconclusive case and record the winning settings and reason in the protocol before any separate freeze decision.

Only after review, [confirmation.py](../neural_geometry/confirmation.py) requires the complete selection directory via `freeze FILE --selection DIR`. Registration requires the committed digest. Production CPU and sampled network runs are separate, and reporting requires all four panels. The production run is one-shot and must follow the crash rules in the protocol.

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
[fit interface](../neural_geometry/baselines.py) returns a field with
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

The examples above use small settings to check execution. The [campaign report](../results/campaign/REPORT.md) covers 126 policy replays, two live timing checks and isolated process measurements. Process peaks include libraries. The recorded experiments used commit `ebbc64f`. Later source changes invalidate its manifest hashes, so register a fresh design when running the current code.

### Benchmark Chebyshev queries

Time `chebval3d`, the NumPy contraction and the compiled kernels on one CPU thread, with errors against `float64`:

```bash
python -m scripts.benchmark_chebyshev --grids 129
```

### Compare the adaptive format with the global polynomial

Every action below reads development geometries only (seeds 1000 to 1019), appends one JSON line per fit and skips finished ones when restarted:

```bash
export OPENBLAS_NUM_THREADS=1   # keeps a process below 1 GB of committed memory
python -m scripts.compare_adaptive accuracy runs/adaptive --geometries 5
python -m scripts.compare_adaptive ablation runs/adaptive --geometries 2 --points 20000
python -m scripts.compare_adaptive timing runs/adaptive
python -m scripts.compare_adaptive report runs/adaptive
```

`accuracy` compares errors, bytes, labels and the jumps between cells. `ablation` separates the ingredients: a coded global polynomial, equal cells, an adaptive tree with plain `float32` coefficients, and the full format with at most 15,625 or 125,000 labels. For the first three, the report keeps the best of several sizes, which favours them. `--shard i/n` splits the work over processes. Certified survival has its own command, `python -m neural_geometry.survival`.
