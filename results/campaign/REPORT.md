# Approximation under a storage budget

The experiment ran on 20 December 2026 with Python 3.11.16, PyTorch 2.7.1+cu126 and an RTX 2080 Super. The CPU comparisons used one thread. The [source revision](https://github.com/Kxnar/neural-geometry/tree/ebbc64f4cccd7ffa740b0525a12051d5bfe6b840) predates a Windows HTML encoding fix.

## Evidence

- [Preregistration](prereg.txt), [geometry manifest](procedural/manifest.json), [development measurements](procedural/attempts.csv) and [statistical tests](procedural/summary.json). Join measurements by geometry ID. Query times cover batches of 1,024 points.
- [Frozen selections](confirmation-lock.json), [signed-distance results](final-exact_sdf/summary.json) and [implicit results](final-implicit/summary.json). The allocation files preserve the original JSON objects. Their digests use the sorted JSON representation from `benchmark.fingerprint`.
- [Overview](overview.json) covers search replays, live timings, process peaks and CUDA measurements. Files prefixed with `curve-` and `compare-` contain per-shape results. Each `gpu-` directory contains the decoder timings.

The public files use relative paths, compact allocation JSON and a column subset for development attempts. The original archive and its 237 checksums were verified separately. [Public checksums](sha256.txt) cover these published files.

## Findings

Both primary Bayes searches selected Chebyshev at the 65,536-byte ceiling. Actual storage was 62,538 bytes. The choice was on both validation Pareto frontiers (9 exact SDF and 12 implicit candidates). There was no query latency constraint. Maximum warmed batch times for the selected field were 152 and 155 ms on validation for 1,024 points. Search used 2 times the respective validation cost, seed 42, risk at most 0.5, per-attempt failure above 0.05 RMS or unsuccessful status.

| Labels | Split | Geometries | Mean RMS | Marginal 95% geometry bootstrap interval |
|---|---|---:|---:|---:|
| Exact SDF | New instances | 30 | 0.001412 | 0.001256 to 0.001575 |
| Exact SDF | Shell | 10 | 0.002511 | 0.002338 to 0.002679 |
| Implicit | New instances | 30 | 0.000959 | 0.000724 to 0.001219 |
| Implicit | Periodic | 10 | 2.297e-7 | 9.297e-8 to 3.900e-7 |

No failures in 240 sealed attempts. The three seeds per geometry repeat a deterministic procedure for this winner. Observed zero failures gives a degenerate empirical bootstrap interval and does not establish zero population risk. Each held-out family covers ten geometries from one generator. Implicit value errors have different units from distance errors.

The development panel retained 19,440 attempts including 138 infeasible mesh fits and 8,913 total failures. Of 48 paired validation contrasts against nearest, 44 had Holm-adjusted p below .05. See procedural/summary.json for directions and exclusions. Both comparison and procedural fits used batches of 128. All 720 built-in comparisons succeeded. Chebyshev had the lowest average uniform MAE among non-oracles through 256 KiB and trilinear at 1 and 4 MiB. The 20 pilot rows are separate.

All 530 convergence runs completed, with 200 bootstrap draws requested per curve. The Eikonal weight of .01 lowered mean anchor RMS on every shape. 126 of 240 rate fits were weakly identified. Sphere has no feature sweep because its radius is fixed.

All four CUDA pipelines completed at one training seed. Each compact export saved 47.11%. Each trained model preserved the expected component count in the native evaluation at resolution 192. Verification used a separate compact forward test. V4 was faster than plain native on each 65,536-point median and slower than the fastest native variant on each shape. The desktop was shared with other applications and single-thread CPU work. These are warm query timings and timing ranks may vary.

## Audit notes

Windows cp1252 failed writing the check mark in the two primary HTML reports after saving both allocation JSON files. The HTML was regenerated in UTF-8 from the original template and unchanged JSON. Both digests were saved before either confirmation. No primary search or confirmation was repeated.

Windows RSS was unavailable in the built-in metrics. Pareto flags omit memory. Eighteen separate processes measured Windows peak working set including libraries on the first validation geometry per kind with seed 0 at 65,536 bytes. These samples are not panel maxima. The live cost checks use two validation geometries per kind, all three fit seeds and nine methods at that budget with the Bayes scheduler. They exclude interpreter startup and are separate from the 126 replay comparisons. See overview.json for the replay records, live costs, raw frontiers and uncertainty, and sha256.txt for public file hashes.
