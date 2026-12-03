# Compact neural fields: independently verified deployment efficiency

The frozen compact deployment reduced serialized field storage, including metadata, by **47.02%** against the current cached-cycling float32 SIREN. It preserved all **47 of 60 baseline persistent reconstruction successes**, with zero lost successful endpoints or grids. Every paired surface-error guard passed. Conservative supporting counts give **37.69%** after adding the enumerated model/codec source files and **31.69%** after also charging the compact decoded-weight tile; these are defined source-file boundaries, not complete executable footprints.

This is a deployment-storage improvement beyond the project's retained 26% pipeline saving. The conservative compact full-pipeline bound was 5.52% higher. Independent warm standalone forwards averaged 8.107 ms versus 2.636 ms for native in three retained repeats. These are measured trade-offs; no new speed or narrow-feature reliability improvement is claimed. Remaining failed reconstructions stay in the denominator.

## Intervention and topology diagnosis

The initial hypothesis was that the training graph could misrepresent the intended geometry even for its analytic reference. The retained analytic audit found disagreement in all 24 reference graphs. The bounded diagnostic independently recounted a saved stack as 250 components versus its target of three and a mixed case as 21 versus two. Predeclared denser stack constructions reached 42 and 18 components, still not three. The diagnostic used 1,033,223 analytic QA queries, zero training labels, and 1.243844 seconds of measured computation. Graph H0 also cannot enforce the Euler checks. This evidence discouraged using that surrogate to guide training; it does not prove the cause of every reconstruction failure.

The replacement encodes the two 128×128 hidden SIREN matrices using per-row symmetric int16 values and float32 scales. Input/output weights, biases and arithmetic remain float32. The inference decoder reconstructs at most 16 weight rows at a time, reuses preallocated hidden outputs and streams at most 32,768 input points into one order-preserving scalar result. It retains no decoded float32 weight shadow, encoding table, calibration set or fitted correction. Quantization and streaming can change floating-point values; the retained parity and reconstruction tests, rather than a bitwise equivalence claim, establish acceptable behavior.

## Frozen confirmation and comparator

The exact baseline is the latest amended, corrected-label cached-cycling SIREN: width 128, depth three, a 20k-update common prefix followed by 10k updates cycling 16,384-point blocks through a 65,536-point oracle pool. This is the current applicable baseline for deployment storage. Exposed continuity replay reproduced model, optimizer and sample-RNG states at initialization/20k/26k/30k exactly before fresh generation.

Protocol sealed at `2026-10-14T00:21:22.121762+00:00`. Protocol SHA256 `5894e593aadd22891d38520a08a794b122e5304837ec8743ec0225374063555f`; manifest SHA256 `8d89c8e09ed439e1c64bc2348ba18dffa479d90667bf9d5fe96abd9620a63783`. Source/configuration/runtime hashes, prefreeze absence inventory, generator, baseline and all criteria were sealed before the recorded first confirmation access. Independent inventory audit confirms 12 distinct parameter instances absent from the frozen historical signatures: six narrow and six controls, two of each per family, with five new paired seeds 271–275. These are new shapes within the three exposed analytic families, not new geometry families or a broad population sample.

There are **60 shared training trajectories, 120 paired checkpoints and 480 original native/compact mesh evaluations**. The deterministic post-training intervention pairs both deployments from each exact source checkpoint; it does not require two separately trained models. Each completed trajectory uses exactly **41,041,920 observed training SDF callbacks** and **204,800,000 point presentations**. Failed attempts, if any, retain external costs and available access records separately; partial access without persisted final counters remains unknown. Compact encoding adds zero labels or calibration queries. Evaluation QA queries are separate from training access.

Persistent success requires independent probe signs, expected components/Euler characteristic, closed edges and a resolved analytic reference at **both 26k/30k checkpoints and both 192³/384³ grids**. All individual gap-RMSE (≤1.10×), full-gap sign (degradation ≤0.005) and Chamfer (≤1.05× on each grid) guards remain active, as do complete-set aggregate guards at each checkpoint. Missing, unresolved, nonfinite, failed or incomplete records cannot pass. No case, seed, criterion or implementation was replaced after confirmation outcomes.

## Reconstruction and accuracy outcomes

| Fresh group | Pairs | Native persistent | Compact persistent | Native successes lost |
| --- | --- | --- | --- | --- |
| fresh_narrow | 30 | 17 | 17 | 0 |
| fresh_control | 30 | 30 | 30 | 0 |

| Family | Split | Pairs | Native persistent | Compact persistent | Lost |
| --- | --- | --- | --- | --- | --- |
| parallel_plates | fresh_narrow | 10 | 6 | 6 | 0 |
| parallel_plates | fresh_control | 10 | 10 | 10 | 0 |
| mixed_thickness | fresh_narrow | 10 | 10 | 10 | 0 |
| mixed_thickness | fresh_control | 10 | 10 | 10 | 0 |
| multiscale_plate_stack | fresh_narrow | 10 | 1 | 1 | 0 |
| multiscale_plate_stack | fresh_control | 10 | 10 | 10 | 0 |

| Seed | Native persistent / 12 | Compact persistent / 12 | Lost |
| --- | --- | --- | --- |
| 271 | 10 | 10 | 0 |
| 272 | 9 | 9 | 0 |
| 273 | 9 | 9 | 0 |
| 274 | 9 | 9 | 0 |
| 275 | 10 | 10 | 0 |

The native and compact deployments pass 99 and 99 of 120 primary endpoint gates, and 199 and 199 of 240 grid-structure checks. Lost native successful endpoints: **0**; lost native successful grids: **0**. The report retains nonpersistent trajectories in these counts, so persistent totals cannot conceal a lost isolated endpoint.

Across all 120 paired endpoints:

| Compact relative to native | Mean ± sample SD; median; min–max | Required individual bound |
| --- | --- | --- |
| gap_rmse_ratio | 1.0000027 ± 0.0000687; median 0.9999969; 0.9997489–1.0002888 | ≤ 1.10 |
| sign_delta | -0.0000020 ± 0.0000129; median 0.0000000; -0.0000458–0.0000305 | ≥ −0.005 |
| chamfer_192_ratio | 0.9999335 ± 0.0011614; median 0.9998286; 0.9964045–1.0033288 | ≤ 1.05 |
| chamfer_384_ratio | 1.0001615 ± 0.0024263; median 1.0002234; 0.9937934–1.0062969 | ≤ 1.05 |

Undefined ratios, if a baseline error is zero, are counted explicitly; raw direct inequalities still decide every guard. Raw native and compact errors remain in the endpoint CSV. A valid zero-versus-zero comparison is not assigned an invented ratio or silently removed from the benchmark denominator.

Complete-set aggregate guards:

| Checkpoint | Gap RMSE ratio | Full-gap sign delta | 192³ Chamfer ratio | 384³ Chamfer ratio | Pass |
| --- | --- | --- | --- | --- | --- |
| 26000 | 1.0000046 | -0.0000023 | 0.9999248 | 1.0001913 | True |
| 30000 | 0.9999985 | -0.0000017 | 0.9999853 | 1.0001173 | True |

All raw per-case, seed, checkpoint, grid and failure records remain in [`review-endpoints.csv`](review-endpoints.csv), [`review-analysis.json`](review-analysis.json) and the retained `runs/successor-compact/confirmation/` directories. Seeds are repeated trials within 12 geometry instances; these counts are not 60 independent geometry draws.

## Storage and inference-buffer accounting

| Accounting boundary | Native bytes | Compact bytes | Minimum saving |
| --- | --- | --- | --- |
| Serialized tensors + canonical metadata | 134811 | 71423 | 47.02% |
| Field + enumerated model/codec source files | 136608 | 85122 | 37.69% |
| Above + maximum live decoded-weight scratch | 136608 | 93314 | 31.69% |

These byte counts are measured from every exported artifact and the frozen source-file lists, not projected architecture sizes. The compact tensor payload is 70,148 bytes with 1,275 metadata bytes. Native tensors are 134,660 bytes with 151 metadata bytes. Reduction is constant across the 120 artifacts. The supporting source count includes native `models.py` (1,797 bytes) and all three compact codec modules (13,699 bytes); compact therefore bears its encoder/loader/validation source costs, while native raw-format I/O and common campaign/replay harness code are outside the count. This conservative asymmetry understates native support code and must not be called complete executable closure. The common inert package initializer and shared interpreter, NumPy, PyTorch and CUDA runtimes are also excluded. Source bytes are not loaded code-object or process-RSS bytes. The 8,192-byte decoded-weight tile is only one temporary and is not total inference memory; its scale multiplication is in place.

Separate cold and warm fresh-process measurements include resident tensors, input/output, hidden and row-block activations and backend allocations for the same external 65,536×3 contiguous float32 request on RTX 2080 Super:

| Standalone inference arm | Cold allocated peak B | Warm allocated peak B |
| --- | --- | --- |
| Current native | 135139328 | 135139328 |
| Streamed native control | 85069824 | 85069824 |
| Compact v3 | 71382016 | 71382016 |

| Standalone arm | Cold forward ms (one sample) | Warm forward ms (three repeats): mean ± sample SD; median; min–max |
| --- | --- | --- |
| Current native | 50.089 | 2.636 ± 0.032; 2.631; 2.607–2.670 |
| Compact v3 | 57.194 | 8.107 ± 0.230; 8.187; 7.847–8.286 |

Compact v3 reduces allocated peak by **47.18%** against the current native execution and **16.09%** against streamed native. Native streaming alone saves 37.05%. The total is a combined quantization/buffer/streaming gain, not a quantization-only gain. Independent resource replay matches writer peaks exactly. This exposed workload measurement is not an aggregate measurement over fresh shapes, allocator-reserved memory, process RSS, total VRAM or full-pipeline peak. All those boundaries remain distinct.

Every measured arm runs in inference mode and deletes its output before the next repeat. Warm records retain the same additional 33,554,432-byte backend allocation in all three modes; the records do not identify its allocator stack. Forward timings above come from the independent attempt-2 measurements, cover the synchronized forward only, and exclude loading, input preparation, finite-output validation and saved outputs. Writer QA timings are separate retained repeat sets, not pooled with these three samples.

## Full costs and variability

The externally charged paired campaign used **14379.654 seconds (3.994 hours)** against its frozen 21,600-second cap, with 0 failed closed attempts and 0 open attempts. Per successful paired trajectory: 239.661 ± 10.894; median 241.880; 220.749–256.480 seconds.

Conservative full pipeline attribution includes all preparation, training, exports, reload, evaluation, meshes, metric JSON, source copies, file hashes, process startup and durable exit. Both arms receive the common external wall residual in full; only the other arm's measured exclusive deployment/evaluation stages are removed. Failed attempts are charged in full to both arms. The shared actual campaign is counted once, rather than summing these logical arm bounds.

Native bound: 12243.290 seconds total; successful-run distribution 204.055 ± 7.119; median 204.162; 191.330–216.988. Compact bound: 12918.697 seconds total; distribution 215.312 ± 7.025; median 215.469; 202.906–228.320. Primary native evaluation uses the in-memory trained model after export, whereas compact is saved and reloaded; independent replay separately validates native raw reload. Timings include compact reload overhead without a corresponding native raw-reload charge, a conservative compact overhead rather than a symmetric cold-start deployment comparison. This storage result does not establish a pipeline speedup. Internal stage attribution alone excludes startup/bookkeeping/I/O closure and is not called full pipeline time.

| Measured stage / trajectory | Seconds: mean ± sample SD; median; min–max |
| --- | --- |
| data_preparation_seconds | 6.949 ± 0.149; median 6.965; 6.588–7.221 |
| evaluation_data_preparation_seconds | 0.144 ± 0.013; median 0.145; 0.120–0.173 |
| training_seconds | 163.551 ± 3.810; median 163.064; 157.298–172.469 |
| checkpoint_save_seconds | 0.033 ± 0.002; median 0.033; 0.029–0.036 |
| native_export_seconds | 0.004 ± 0.000; median 0.004; 0.003–0.004 |
| native_evaluation_seconds | 24.346 ± 4.157; median 26.327; 17.840–29.522 |
| compact_encode_save_reload_seconds | 0.071 ± 0.006; median 0.069; 0.059–0.092 |
| compact_evaluation_seconds | 35.535 ± 4.075; median 37.614; 29.096–40.859 |

Additional independent verification cost 4141.800 seconds through durable process exit (2 attempts; 0.000 seconds in failed attempts). All-60 field/metric replay: 3949.479 seconds; preselected full-training replay: 192.321 seconds. Every failed/partial attempt is retained in [`independent-verification-costs.json`](independent-verification-costs.json). These costs are additional to the paired training campaign; visual export, plot and review-package costs are separately recorded in their artifact audits.

The final saved-mesh viewer export, plot attempts, report generation and package operations have external launch-through-output-checksum receipts in [`delivery-costs/`](delivery-costs/), with their full plans/logs retained. These are additional delivery costs, not part of either scientific pipeline comparison. The original figure rendering and the corrected layout are both retained. Package/archive creation receipts remain outside the immutable bundle to avoid a circular checksum manifest. Original timestamp-bound development evidence is carried in that manifest; archive extraction restores this recorded metadata only after verifying the packaged bytes, without treating restored timestamps as fresh measurements.

## All development comparisons and retained failures

1. Analytic topology feasibility: saved graph mismatch reproduced; two denser variants still failed the hard stack. No surrogate training was launched.
2. V1 codec: three exposed trajectories/six endpoints passed paired accuracy; two native successes preserved and the hard failure retained. Expanded batch 2 preserved 19/19 persistent trajectories and 38/38 endpoints, costing 976.750 seconds through durable exit. Same-workload forward peak was worse: 168,629,248 versus 135,139,328 bytes. Smaller saved tensors alone were insufficient.
3. V2 preallocated hidden outputs: focused exact parity passed; 20.9916% peak reduction failed its predeclared 25% resource gate. The negative batch cost 442.777 seconds and launched zero of 38 endpoint evaluations. Sources, memory traces and sealed negative status remain retained.
4. V3 internal point streaming: preserved 19/19 exposed trajectories and 38/38 endpoints; independent byte audit, preselected numerical replay and resource replay passed. Screen cost 1,168.571 seconds; anchor through final independent durable evidence 1,299.212 seconds within the 1,800-second cap. A failed path-recording memory-driver attempt (~16 seconds) and its sealed amendment/retry remain retained. A parity-harness noncontiguity correction is also preserved.
5. Exposed baseline continuity: first startup attempt failed before updates because a local name shadowed an imported function (14.641 seconds); corrected successful replay cost about 235.65 seconds and reproduced all states and label access. Both attempts are preserved.
6. Frozen fresh confirmation and independent reproduction: complete 60-pair inventory; no selected subset, omitted family, removed seed or tuned confirmation result. All individual, aggregate, storage, cost and preservation gates pass.

The initial small screen retains 82.922 seconds of endpoint timers. Its post hoc observed window from the sealed protocol to the independent audit artifact is 540.605 seconds against the declared 900-second allowance, including preparation/idle time after that seal. It lacks a dedicated launch-through-closure process ledger; filesystem timestamps are metadata, and this window is not presented as a throughput or full-pipeline timer. [`batch1-cost-reconciliation.json`](batch1-cost-reconciliation.json) records that boundary and all six hashes/timers. Detailed hypothesis plans, comparison outcomes, attempt logs and source versions remain in [`research-log.md`](research-log.md), the exposed batch directories and [`methodological-review.md`](methodological-review.md). The original training implementations and 26% result are preserved.

## Independent reproduction and working artifacts

The independent implementation parses the deployed payload directly, separately recounts saved mesh components/Euler/edge closure, and replays **native and compact fields for all 60 pairs at both endpoints and grids**. All four qualifying numerical measures per endpoint (gap RMSE, full-gap sign accuracy and Chamfer on each grid) agree within the frozen 1e-7 comparison tolerance; reproduced probe flags, mesh structures and primary gates agree. This is distinct code for the byte format and decoder; it shares the frozen historical metric definitions to preserve the existing benchmark.

The prespecified task `case0-seed271` was also trained again independently. Model, Adam and sample-RNG states match exactly at initialization/20k/26k/30k; bank, pool and prefix sample hashes and actual label/presentation counts agree. It is one complete independent training reproduction plus all 60 deployment/evaluation reproductions, not independent retraining of all 60 trajectories.

Working decoder: `neural_geometry/compact_field_v3.py` with its retained v1/v2 dependencies. Benchmark: `scripts/compact_field_campaign.py`. Independent evidence: [`independent-confirmation-audit.json`](independent-confirmation-audit.json), [`independent-training-replay.json`](independent-training-replay.json), [`independent-batch4-memory-attempt2.json`](independent-batch4-memory-attempt2.json) and all per-pair records. Reproduction wrapper/package checksums accompany the review bundle. Exact numerical replay is scoped to the recorded Python/CUDA/library/hardware environment; portable execution on a different device may require a separately identified comparison, never silent edits to the frozen evidence.

[`demo.html`](demo.html) displays the actual retained native, compact and analytic meshes for every case/seed/checkpoint/grid, with shared rotation and zoom. It makes no field or analytic-label queries. [`summary.png`](summary.png) and [`summary.svg`](summary.svg) show the complete result. Finite mesh/probe checks establish this benchmark's structural preservation, not a proof of continuous topology or resolution-independent safety.

## CV bullet

Engineered a streamed int16 neural SDF decoder cutting deployed field storage by 47%, preserving all 47 baseline reconstruction successes across 12 new analytic shapes × 5 paired seeds, independently verified at two checkpoints and 192³/384³ mesh grids.
