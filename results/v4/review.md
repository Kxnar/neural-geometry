# Faster compact neural geometry

For each hidden layer and each point chunk of at most 32,768 points, decode the unchanged row-int16 matrix once, execute a full-width GEMM, then release it; no decoded float32 matrix is retained between calls. A 65,536-point request uses two point chunks.

Fresh confirmation passed route A: V4 warm inference is 2.387× faster than V3 (6.1939 → 2.5946 ms per 65,536 float32 points). It is 1.0606× the latency of the fastest of four applicable native controls. These are synchronized inference timings.

The deployed field remains 71,304 bytes versus 134,811 native bytes (47.11% less field data). Source, viewer assets, scratch and allocator peaks are separate costs.

## Fresh evaluation

12 fresh analytic shapes, three families, six narrow features and six easier controls; five paired seeds per shape produce 60 shared training trajectories. All three fields are evaluated at 26,000 and 30,000 updates on grids 192 and 384. Seeds are repeated training runs, not additional independent shapes.

| Scope | Native persistent | V3 persistent | V4 persistent | Incumbent successes preserved |
|---|---:|---:|---:|---:|
| All | 47/60 | 47/60 | 47/60 | 47/47 |
| Narrow | 17/30 | 17/30 | 17/30 | 17/17 |
| Controls | 30/30 | 30/30 | 30/30 | 30/30 |

Every native and V3 endpoint, grid and persistent success is preserved, alongside the frozen individual and aggregate accuracy guards, independent signs, resolved references, closed edges, components and Euler characteristic. Failures remain in the denominators.

## Retained failure and process isolation

An earlier V1 campaign remains failed: 12 trajectories completed, one failed with a native 0xC0000005 access violation in c10_cuda.dll, and 47 never started. It was not retried or extended. All twelve V1 manifest shapes, including unstarted reservations, were treated as exposed and excluded from this fresh V2 inventory.

V2 trains all 30,000 updates in one process without field/mesh evaluation; after it exits, a new process evaluates both checkpoints. All sixty task phase receipts verify this order and zero evaluation-to-training crossover. An exposed exact 26k restore/recovery diagnostic compared three same-process and three split-process continuations and a retained successful control. It does not reconstruct original allocator history or saved gradients and does not establish that the original native crash cause was fixed. The original cause remains unresolved.

The failure journal, full archive seal, original failed budget/log/checkpoint receipts and diagnostic immutable receipts are retained in frozen V2 inputs and included in the optional evidence package. The complete older V1 archive remains separately retained and sealed unless every old raw file is present in V2 inputs; the receipt subset is not presented as the full older archive. Raw WER/event records are not added to the package.

An initial exposed diagnostic batch also stopped before any GPU worker launched because its atomic ledger replacement failed. Its 9.8338 seconds of CPU/I/O work, failed journal, sealed manifest, execution ledger and completed CPU-test log remain in frozen inputs. A later version uses bounded file-commit handling; this is separate from the unresolved native CUDA failure.

## Matched inference and variation

Primary: median of 60 equally weighted, isolated per-field process medians. Each process contains nine blocks of ten warm forwards after warmup. SD and range below describe the 60 field medians; repeat diagnostics on three prespecified fields are retained separately.

| Arm | Median ms | SD ms across fields | Min–max ms |
|---|---:|---:|---:|
| native | 2.4463 | 0.0853 | 2.2984–2.5124 |
| native_streamed | 2.5491 | 0.0819 | 2.3468–2.5656 |
| native_inplace | 2.4916 | 0.0856 | 2.2866–2.5101 |
| native_inplace_streamed | 2.5435 | 0.0745 | 2.3353–2.5561 |
| v3 | 6.1939 | 0.5419 | 5.7450–8.5907 |
| v4_imported | 2.5946 | 0.0857 | 2.3755–2.6104 |

An independent direct-payload V4 decoder repeats nine fresh processes on three prespecified fields: median 2.5244 ms, 2.396× faster than related V3 processes. Raw output hashes agree. Every paired cold and warm allocated peak separately meets the 1.10× V3 limit.

## Independent reproduction

For all 60 shared training trajectories at both 26,000/30,000 updates, native and V4 independently regenerate probes, regions and full geometry grids at 192 and 384. V3 independently replays raw-payload probes, regions and full-gap field metrics; topology and Chamfer are independently recomputed for every saved predicted/reference V3 mesh. V3 dense grid fields are not regenerated. One full training replay reproduces model, Adam and sampling RNG states exactly at initialization, 20k, 26k and 30k, plus the bank, pool and label-access counters.

## Costs

All 60 trajectories share 2,462,515,200 observed training SDF queries and 12,288,000,000 point presentations. The sealed campaign used 20486.5/21600 seconds from manifest materialization through the durable completion record.

[report.json](report.json) separates payload, metadata, source, retained tensors, scratch, cold/warm allocated and reserved peaks, startup/compilation, training, encode/reload, inference, evaluation and checkpoint/tensor/mesh/JSON I/O. It links every raw resource audit receipt. [REPRODUCE.txt](REPRODUCE.txt) records commands and package layout.

## Limitations

- Warm inference result on the recorded GPU and float32 65,536-point request; no full-pipeline speedup claim.
- Twelve independent analytic shapes across three related families; five paired seeds per shape are repeated training runs, not independent shapes.
- Native and V4 grids are fully independently regenerated; V3 fields are replayed for all probes/regions and its every saved mesh is independently audited, with V3 dense grid fields not regenerated.
- Finite 192/384 grids and probe signs do not certify continuous topology or arbitrary real-world meshes.
- Storage is payload plus metadata. Viewer assets, source, shared runtimes, scratch and allocated/reserved inference peaks are reported separately.
- Every failing reconstruction remains in the denominator; the three demo examples illustrate successful paths.
- Earlier confirmation V1 stopped with 12 completed trajectories, one native CUDA access-violation failure and 47 unstarted. It remains failed with no retry; all twelve V1 manifest shapes were exposed and excluded from V2.
- V2 finishes training in one process, then evaluates in another after training exits. An exact exposed 26k recovery diagnostic supports this isolation choice; the original V1 native crash root cause remains unresolved.
- Confirmation has a sealed six-hour allowance. Future reproduction uses new outputs and a new bounded execution; it does not reopen or extend the original campaign.

[Open the 30-second saved-mesh demonstration](dist/index.html). The demo performs no inference or label queries.

## Mechanism diagnostic

An exposed 65,536-point profiler forward records linear calls 36→8, copies 66→6, cast copies 32→4, and CUDA launches 217→41; sine calls remain 6. This explains the reduced small-operation overhead. It is an exposed diagnostic with profiler overhead excluded from the fresh primary timings. [Profiler attribution and raw-source hashes](mechanism-profile.json).

[Cost measurement scope and the per-point-chunk mechanism](cost-scope.html). The frozen report.json bytes are unchanged; counters, bundled timings and allocator proxies are qualified there.

[Later exposed allocation diagnostic: scope, partial/unsupported results and raw evidence](allocation-supplement.html). Original scientific report bytes and route-A gates are unchanged.

Extracted prepared-core replay proof and scope: package-replay-proof.html. This reuses the recorded installed runtime and does not claim the final post-proof ZIP bytes were replayed.
