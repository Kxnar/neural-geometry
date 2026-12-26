# Compact SIREN decoder

Back to the [README](../README.md).

The GPU experiments ask a separate question. Once a neural field is trained, how much storage can we save while keeping queries fast? In the four-shape CUDA run, V4 saved **47.1%** versus native float32. It beat the plain native implementation on each shape, while the fastest native variant was quicker on all four.

### Earlier V4 decoder benchmark

- **2.39× faster warm GPU queries than V3**: **6.194 → 2.595 ms** per 65,536 `float32` points on an RTX 2080 Super (median of 60 isolated per-field processes), within **6.1%** of the fastest of four native `float32` controls (`native` at **2.446 ms**).
- **71,304 bytes deployed per field**: 70,148-byte raw little-endian payload + 1,156-byte canonical JSON metadata — **47.1% smaller** than the 134,811-byte native `float32` SIREN (134,660-byte payload + 151-byte header).
- **47/60 incumbent persistent successes preserved**: verified across 12 fresh analytic shapes (three families) × 5 paired seeds at both **26k/30k updates** and **192³/384³** marching-cubes grids (**30/30** easier controls, **17/30** narrow features).

> **Scope & limits:** The **13 narrow-feature failures** remain unsolved and stay in the denominators. The 2.39× speedup measures warm GPU inference on the recorded RTX 2080 Super / CUDA 12.6 workload, not full training-to-mesh pipeline runtime. The five seeds per shape are repeated training runs, not 60 independent shapes. See [results/v4/limitations.html](../results/v4/limitations.html) for full boundaries.

## How the V4 Decoder Works

Only the two 128×128 hidden matrices of a width-128, depth-3 SIREN are quantized, using per-output-row symmetric `int16` weights and `float32` scales; input/output layers, biases, and sine activations remain `float32`. For each hidden layer and each chunk of up to 32,768 points, [`CompactSiren`](../neural_geometry/compact_field.py) transiently decodes the full 128×128 weight matrix into `float32` (64 KiB scratch), runs a single full-width GEMM, and immediately releases it — keeping zero `float32` hidden-weight shadow between calls. Replacing V3's 16-row tiled streaming loop with transient full-matrix decode cuts a 65,536-point forward pass from 36 → 8 linear calls and **217 → 41 CUDA kernel launches** ([mechanism-profile.json](../results/v4/mechanism-profile.json)).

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

- [V4 review & protocol summary](../results/v4/review.md) — full evaluation tables, process-isolation provenance, and mechanism diagnostics
- [Complete raw metrics & cost accounting](../results/v4/report.json) — machine-readable per-endpoint results, timings, and audit hashes
- [Results & limitations](../results/v4/limitations.html) — denominators, retained V1 failure record, and scope boundaries
- [Cost measurement scope](../results/v4/cost-scope.html) — storage, scratch, and per-point-chunk accounting boundaries
- [Allocation supplement](../results/v4/allocation-supplement.html) — post-release exposed allocation diagnostic (original route-A gates unchanged)
- [Replay proof](../results/v4/package-replay-proof.html) — extracted prepared-core replay verification and scope
- [Archival reproduction record](../results/v4/REPRODUCE.txt) — [public copy](archive.md) with aliases for historical paths and references to pruned campaign scripts; use [scripts/export_compact.py](../scripts/export_compact.py) and [scripts/benchmark_v4.py](../scripts/benchmark_v4.py) for current export, verification, and benchmarking

## Train and evaluate a field

Train a width-128, depth-3 SIREN on an analytic SDF (`sphere`, `torus`, `thin_box`, or `double_sphere`):

```bash
python -m neural_geometry.run --model siren --shape torus --width 128 --depth 3 --steps 1000 --out runs/torus-siren
```

Re-evaluate a saved checkpoint at higher grid resolution without retraining (pass `--device cpu` if running without CUDA):

```bash
python -m neural_geometry.evaluation --checkpoint runs/torus-siren/checkpoint.pt --out runs/torus-eval --resolution 192 --device cuda
```

## Export and verify a V4 compact field

Quantize a width-128, depth-3 SIREN checkpoint into the 71,304-byte V4 wire format and independently verify every byte, SHA-256 checksum, and decoded forward pass (`--out` is a filename stem without a `.` extension; it writes `<stem>.bin` and `<stem>.json` via `Path.with_suffix` and refuses to overwrite existing files):

```bash
python -m scripts.export_compact --checkpoint runs/torus-siren/checkpoint.pt --out runs/torus-v4 --verify
```

## Benchmark V4 vs. native controls

Measure forward latency, max absolute diff against the native `float32` reference, persistent tensor bytes, and peak CUDA memory across V4 and all four native controls (`native`, `native_streamed`, `native_inplace`, `native_inplace_streamed`):

```bash
python -m scripts.benchmark_v4 --device auto
```

Pass `--checkpoint runs/torus-siren/checkpoint.pt` to benchmark a trained model instead of a deterministic synthetic initialization.
