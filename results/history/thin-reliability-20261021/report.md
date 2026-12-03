# Thin-feature reliability: bounded negative result

No reliability improvement passed the prescribed gates. The completed V4 compact-decoder result is retained, and no new reliability CV wording is supported.

All three permitted mechanisms failed their frozen development gates. Near-zero weighting repaired 0/4 screened failures and failed accuracy guards. Replacement coverage completed all 60 exposed trials with 21/30 narrow and 30/30 control persistent successes, below the required 23/30 narrow; it lost one baseline narrow success and breached individual accuracy/preservation gates. The final append-only screen repaired 1/4 failures, retained only 3/4 incumbents, lost a required earlier repair and breached accuracy/preservation gates. Independent evaluation and the prespecified training replays verified these negative outcomes. The bounded search stops here: no full third expansion, fresh confirmation, fourth intervention, relaxed criterion or new reliability CV claim. The completed V4 release and all historical evidence remain retained.

## Scope and decisions

Development used exposed historical confirmation-v2 cases only. Historical names containing `fresh` identify their original campaign split; they do not make these shapes held out in this investigation. The complete exposed inventory contains 12 shapes across three families, five seeds per shape: 30 narrow trials and 30 controls.

Development promotion required at least 23/30 narrow persistent successes, retention of all 17 existing narrow successes and all 30 controls, and every unchanged accuracy guard. A persistent success must pass at both 26k/30k endpoints and both 192³/384³ grids, with correct independent central probe signs, expected connected components and Euler characteristic, closed edges and resolved analytic references. Independent-gap RMSE must be at most 1.10× baseline; full-gap sign accuracy may fall by at most 0.005; mesh Chamfer must be at most 1.05× baseline on each grid. Endpoint/grid/probe successes must also be preserved.

| Intervention and terminal scope | Measured narrow: baseline → candidate | Measured controls: baseline → candidate | New / lost narrow successes | Unstarted narrow / controls | Decision |
|---|---:|---:|---:|---:|---|
| 1: screen | 2/6 → 2/6 | 0/0 → 0/0 | 0 / 0 | 24 / 30 | rejected |
| 2: all_exposed | 17/30 → 21/30 | 30/30 → 30/30 | 5 / 1 | 0 / 0 | rejected |
| 3: screen | 4/8 → 4/8 | 0/0 → 0/0 | 1 / 1 | 22 / 30 | rejected |

The table keeps planned, measured and unstarted denominators separate. Unstarted trials are not measured failures. A screen has zero controls. A complete development inventory has 30 narrow trials and 30 controls; the screen is a subset of those 60, not an additional set of observations.

### Intervention 1

Reduce near-zero field errors that create bridges, handles and islands

The prespecified screen contained 6 narrow trials: case0-seed471, case0-seed475, case4-seed473, case5-seed473, case0-seed474, case2-seed471. Its frozen repair threshold was 2/4 selected baseline failures, while retaining 2 selected persistent successes and every accuracy/preservation guard. Required individual repairs: none. The complete plan and primary screen result are retained in report.json.

New narrow persistent successes among measured trials: none. Lost narrow successes: none. Lost controls: none.

Failed paired accuracy guards: case0-seed471, case0-seed474, case0-seed475, case2-seed471, case4-seed473, case5-seed473. Failed endpoint/grid/probe preservation: case5-seed473. Every remaining persistence failure and every measured endpoint/grid reason is retained in the CSV files and primary receipts.

### Intervention 2

Restore full-component signed coverage while retaining near surfaces, all gaps and facing interiors

The prespecified screen contained 6 narrow trials: case0-seed471, case0-seed475, case4-seed473, case5-seed473, case0-seed474, case2-seed471. Its frozen repair threshold was 2/4 selected baseline failures, while retaining 2 selected persistent successes and every accuracy/preservation guard. Required individual repairs: none. The complete plan and primary screen result are retained in report.json.

New narrow persistent successes among measured trials: case0-seed475, case1-seed472, case5-seed471, case5-seed473, case5-seed475. Lost narrow successes: case2-seed474. Lost controls: none.

Failed paired accuracy guards: case1-seed475, case4-seed474, case10-seed472. Failed endpoint/grid/probe preservation: case2-seed474, case4-seed474. Every remaining persistence failure and every measured endpoint/grid reason is retained in the CSV files and primary receipts.

### Intervention 3

The mechanism is specified in its retained plan.

The prespecified screen contained 8 narrow trials: case0-seed471, case0-seed475, case4-seed473, case5-seed473, case0-seed474, case2-seed471, case1-seed475, case2-seed474. Its frozen repair threshold was 2/4 selected baseline failures, while retaining 4 selected persistent successes and every accuracy/preservation guard. Required individual repairs: case0-seed475, case5-seed473. The complete plan and primary screen result are retained in report.json.

New narrow persistent successes among measured trials: case5-seed473. Lost narrow successes: case0-seed474. Lost controls: none.

Failed paired accuracy guards: case2-seed474, case4-seed473. Failed endpoint/grid/probe preservation: case0-seed474, case0-seed475. Every remaining persistence failure and every measured endpoint/grid reason is retained in the CSV files and primary receipts.

## Analytic audit and diagnosis

The independent audit reproduced 17/30 narrow and 30/30 control persistent successes, recounted 240 saved predicted meshes and 240 saved analytic meshes, and resolved all 24 independently generated analytic shape/grid references. It found zero structural/probe/persistence mismatches and zero vertex-only-contact cases in these saved meshes. A separate NumPy analytic implementation matched all 15,728,640 stored labels across 180 datasets.

All 13 original narrow failures remain listed. Overlapping trajectory-level diagnoses were handles/tunnels in eight, merge or missing material in seven, and extra components in five. Central probes were nevertheless correct at 24/26 failed-trajectory endpoints; five endpoints passed individually. Local probe correctness therefore did not establish global mesh topology. Components use the historical vertex-connectivity contract; an explicit two-tetrahedra point-contact self-check distinguishes that contract from edge-connected face components, without changing the frozen evaluator.

Astra's spatial diagnosis identified false exterior islands and interior cavities in exposed stack cases, with no retained training-pool point within radius 0.03 of selected defects. The intervention plans, decision records and detailed failure taxonomy preserve the evidence behind each mechanism and each stopping decision.

Replacement coverage repaired some previously unsampled defects but removed 75% of the original global-uniform recovery slots. A new case2-seed474 exterior island lay at analytic SDF +0.120 to +0.165, beyond the 0.08 exterior shell; its five closest original points had all been discarded. Case1-seed475 retained persistent topology and improved gap sign counts while gap RMSE ratios 1.13758/1.17511 failed the unchanged 1.10 guard. Case4-seed474 also lost a previously passing endpoint. These three exposed diagnostics show why better signs or some persistence repairs do not establish distance fidelity or preservation. The complete scoped analysis and 25 input hashes are retained in coverage2-regression-diagnosis-v1.json. If intervention 3 was executed, its append-only plan retains all original constraints and reuses the same coverage points; its scientific result is reported independently above.

The final append-only screen removed case2-seed474's replacement-coverage exterior island and corrected case1-seed475's RMSE regression, supporting the local coverage diagnosis. It still failed: case2-seed474's 26k RMSE ratio was 1.108965; case0-seed474 lost persistent success through merging; required repair case0-seed475 merged; and case4-seed473's 26k sign delta was approximately −0.005318. Local mechanism evidence did not establish a sufficient reliability repair. The hash-bound final Astra assessment and every associated receipt are retained in intervention3-terminal-assessment-v1.json and its companion Markdown.

## Independent evaluation and training replay

Every terminal measured candidate and retained V4 baseline was replayed through a separate raw-int16 parser and SIREN forward implementation on CPU. It independently recomputed uniform/probe and all independent/full-gap metrics, recounted saved predicted/reference topology, and resampled 20,000-point mesh Chamfer with independently implemented analytic surface sampling and the fixed RNG contract. Dense neural 192³/384³ fields were not regenerated by this CPU replay. Exact scientific statuses must agree; numerical replay tolerances are disclosed separately and do not relax scientific thresholds.

Prespecified independent training replays reran 10,000 recovery updates from the retained 20k model/Adam/RNG state. Model, Adam and RNG matched exactly at 26k and 30k for every completed replay, with zero mismatching leaves. These verify recovery suffixes, not second full 30k trajectories. The independently written model, schedule and loop still share PyTorch Adam and linear/sine kernels. Every executed replay receipt, source/input/artifact hash and prespecification is retained in report.json.

## Costs and performance scope

Conservative development GPU-workload charge was 5253.594 s (87.560 min) of the 10,800 s cap. Each batch had a ceiling of 1,800 s. The charge covers complete supervised workload wall intervals, including startup, preparation, training, evaluation, I/O, failed attempts and cleanup; it is not measured CUDA kernel time. GPU workloads ran serially. Budgets were not extended.

| Bounded batch | Charged seconds | Status |
|---|---:|---|
| intervention1-screen | 410.738 | complete |
| intervention1-training-replay | 45.040 | complete |
| intervention2-full-01 | 615.143 | complete |
| intervention2-full-02 | 601.600 | complete |
| intervention2-full-03 | 635.170 | complete |
| intervention2-full-04 | 631.226 | complete |
| intervention2-full-05 | 567.085 | complete |
| intervention2-full-06 | 686.668 | complete |
| intervention2-screen | 429.709 | complete |
| intervention3-screen | 593.156 | complete |
| intervention3-training-replay | 38.060 | complete |

Initial independent saved-mesh/probe loops: 141.011 s; independent analytic-reference loops: 138.291 s; target-label audit: 6.212 s. These measured loop/worker wall intervals are separate from GPU batch charges. Overlapping CPU work is not summed as elapsed campaign time. Source authoring and uninstrumented tool gaps are not inferred as measured compute.

| Intervention | Terminal independent CPU replay seconds | Earlier screen replay seconds | Demo export seconds | New SDF labels | Candidate deployed bytes with metadata |
|---|---:|---:|---:|---:|---|
| 1 | 55.191 | not separately applicable | 43.489 | 0 | 71304 |
| 2 | 493.129 | 51.898 | 37.339 | 737280 | 71304 |
| 3 | 59.927 | not separately applicable | 44.038 | 0 | 71304 |

| Independent training replay | Prepare seconds | Training seconds | Checkpoint I/O seconds | Compare seconds | Worker seconds | Presentations | New labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| intervention 1 case0-seed471 | 3.389 | 37.586 | 0.016 | 0.048 | 41.041 | 163,840,000 | 0 |
| intervention 3 case0-seed471 | 2.135 | 32.793 | 0.016 | 0.030 | 34.975 | 194,560,000 | 0 |

Training-replay intervals are inside their charged GPU batches and must not be added again. A retained prespecification without an executed receipt is a plan, never completed training evidence.

The separate CPU-only full historical preservation recheck took 129.887 s, read 8,748,827,067 bytes and hashed 8,978 unique files (8,984 verification requests). Its retained receipt is `results/thin-reliability-20261021/historical-preservation-recheck-v1.json` with SHA-256 `12c60c573354280ddb262c25c8c78a42b87cb1026116e605eb2c033775ee4488`. It verifies all 7,918 old campaign file hashes, 1,051 release file hashes, the exact 1,052-entry SHA256SUMS catalog, all seven initial critical files and the entire original archive; precise roots and every comparison are retained in report.json.

| Intervention | Completed training / eval receipts | Declared newly queried training labels | Observed new training queries / calls | Additional algorithm coverage labels / cached labels reused |
|---|---:|---:|---:|---:|
| 1 | 6 / 6 | 0 | unavailable (0/6 counters) / unavailable (0/6 counters) | 0 / 0 |
| 2 | 60 / 60 | 737,280 | 737,280 / 60 | 737,280 / 0 |
| 3 | 8 / 8 | 0 | unavailable (0/8 counters) / unavailable (0/8 counters) | 98,304 / 98,304 |

| Intervention | Executed recovery presentations | Reused prefix presentations | Logical full presentations | Logical full training labels |
|---|---:|---:|---:|---:|
| 1 | 983,040,000 | 245,760,000 | 1,228,800,000 | 246,251,520 |
| 2 | 9,830,400,000 | 2,457,600,000 | 12,288,000,000 | 2,463,252,480 |
| 3 | 1,556,480,000 | 327,680,000 | 1,884,160,000 | 328,433,664 |

Logical full counts combine the historical 20k prefix with the candidate recovery suffix. They are not newly executed from-scratch counts. Intervention 2, when executed, queries replacement labels; intervention 3, if present, reuses those accepted labels and adds no new training queries. Declared zero new labels and unavailable observed call counters are distinguished. Absent observed counters remain null in report.json and receipt-accounting.csv.

| Intervention | Reused independent / full-gap evaluation labels | Observed new evaluation SDF queries / calls |
|---|---:|---:|
| 1 | 393,216 / 786,432 | unavailable (0/6 counters) / unavailable (0/6 counters) |
| 2 | 3,932,160 / 7,864,320 | 7,652,096,000 / 69,680 |
| 3 | 524,288 / 1,048,576 | 1,020,278,784 / 9,288 |

Each cached independent/full-gap dataset is counted once per trajectory, not once per endpoint. Intervention 1 dataset sizes come from saved metric sample counts and are marked as derived dataset reuse; it did not instrument new evaluation SDF queries/calls, so those observed costs remain unavailable. Instrumented evaluation SDF queries include analytic reference/metric work and do not represent newly queried training labels. Exact raw training, evaluation, historical source and reused-dataset paths/hashes accompany every accounting row.

Additional CPU audit `results/thin-reliability-20261021/independent/append-screen-pool-audit.json`: 0.392 s; its scope, label denominator, pass/failure and source hashes are retained with the receipt. This is separate from GPU workload charges.

CPU job `candidate2-full-independent-replay` external process wall time including startup/imports and durable result: 497.224 s, return code 0, 1 attempt. Its internal loop time is nested within this interval and is not an additional cost.

CPU job `coverage-full-pool-audit` external process wall time including startup/imports and durable result: 6.741 s, return code 0, 1 attempt. Its internal loop time is nested within this interval and is not an additional cost.

CPU job `candidate3-screen-independent-replay` external process wall time including startup/imports and durable result: 63.383 s, return code 0, 1 attempt. Its internal loop time is nested within this interval and is not an additional cost.

CPU job `append-screen-pool-audit` external process wall time including startup/imports and durable result: 3.508 s, return code 0, 1 attempt. Its internal loop time is nested within this interval and is not an additional cost.

Additional CPU audit `results/thin-reliability-20261021/independent/coverage-full-pool-audit.json`: 3.307 s; its scope, label denominator, pass/failure and source hashes are retained with the receipt. This is separate from GPU workload charges.

Additional CPU audit `results/thin-reliability-20261021/independent/coverage-screen-pool-audit.json`: 0.224 s; its scope, label denominator, pass/failure and source hashes are retained with the receipt. This is separate from GPU workload charges.


The final intervention's decision cited the pre-intervention3 operational budget digest. Root preserved those exact bytes before GPU execution as `results/thin-reliability-20261021/intervention3-decision-budget-snapshot-v1.json`, SHA-256 `1b6165a9d5bf3d44bb56a5762e644a2175974e74906d2140b66dc949879259d9`, and retained `intervention3-decision-evidence-addendum-v1.json`. The frozen decision/manifest remain unchanged. This digest identifies a timestamped historical budget snapshot; later authorized charges update the separate operational ledger. All three proof artifacts and immutable decision inputs are bound in the closure evidence map.


CPU preparation and engineering failures are listed separately below. A setup/monitor parse failure is not a scientific replay attempt. Every row retains its raw receipt and SHA-256 in cpu-costs.json; recorded intervals can overlap or be nested, so they are not added together. Costs absent from receipts remain unavailable. Earlier unfrozen code hashes describe their historical preparation revision.

| CPU preparation/failure receipt | Recorded status | Explicit intervals | Scientific attempts started |
|---|---|---|---|
| results/thin-reliability-20261021/budget-tests/append-accounting-audit-v1.json | True | tests.pytest_reported_seconds=8.050000 s; tests.tool_process_wall_seconds=9.336248 s | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/attempt01-setup-failure.json | setup_failure | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/audit.json | pass | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/demo23-asset-qa-v1-failure-receipt.json | not recorded | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/demo23-asset-qa-v2-external-receipt.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/demo23-qa-preflight-failure-v1.json | not recorded | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/screen3-followup-monitor-v1-failure.json | stopped_no_retry | external_tool_wall_seconds=0.393013 s | False |
| results/thin-reliability-20261021/budget-tests/series2-audit-v1.json | True | tests.pytest_reported_seconds=4.750000 s; tests.tool_process_wall_seconds=5.948757 s | not explicitly recorded |
| results/thin-reliability-20261021/budget-tests/series2-pool-audit-gate-v1.json | True | tests.pytest_reported_seconds=6.180000 s; tests.tool_process_wall_seconds=7.660941 s | not explicitly recorded |
| results/thin-reliability-20261021/independent/replay-v2-preflight.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/report-v2-accounting-closure-preflight.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/report-v2-accounting-preflight/attempt1-failure.json | not recorded | unavailable | False |
| results/thin-reliability-20261021/independent/report-v2-accounting-preflight/receipt.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/report-v2-decision-snapshot-preflight.json | True | unavailable | False |
| results/thin-reliability-20261021/independent/report-v2-final-mandatory-proof-preflight.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/report-v2-final-preflight.json | True | unavailable | False |
| results/thin-reliability-20261021/independent/report-v2-guard-preflight.json | True | unavailable | False |
| results/thin-reliability-20261021/independent/report-v2-guard-preflight2.json | True | unavailable | False |
| results/thin-reliability-20261021/independent/report-v2-mandatory-third-proof-preflight.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/report-v2-preparation-preflight.json | True | unavailable | False |
| results/thin-reliability-20261021/independent/report-v2-render-preflight.json | True | unavailable | False |
| results/thin-reliability-20261021/independent/report-v3-command-preflight/receipt-powershell.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/report-v3-command-preflight/receipt-python.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/screen-helper-v3-preflight/receipt.json | True | unavailable | not explicitly recorded |
| results/thin-reliability-20261021/independent/screen-helper-v3-preflight/required-wins-receipt.json | True | unavailable | False |

Training-worker and evaluation-worker intervals are retained separately in report.json. Deployment payload/metadata, checkpoint and optimizer state, training labels and point presentations, decoded scratch, viewer assets and deployment latency are distinct quantities. Candidate training resumes an exposed 20k prefix for 10,000 updates; timing this suffix does not measure full-pipeline time.

The completed V4 campaign's 17/30 narrow, 30/30 controls, 71,304 deployed bytes and 2.59455 ms warm inference on its recorded RTX 2080 Super workload are historical context. This investigation replays retained baseline quality artifacts. It does not present those historical timing numbers as a freshly measured matched performance comparator. No new warm-inference or full-pipeline benchmark was run after development rejection, and the 110% performance gates were not evaluated.

## Fresh confirmation and conclusion

Fresh confirmation was conditional on full development promotion. It would have used 12 previously unseen analytic shapes across the same three families, six narrow and six controls, five paired seeds each, candidate versus a matched V4 baseline. The primary requirement was at least six additional narrow persistent successes out of 30, no lost baseline success, 30/30 candidate controls, both endpoints and both grids, unchanged accuracy guards, and metadata-inclusive bytes, warm inference and full-pipeline time each at most 110% of matched V4. Exact procedures and all sources would need freezing before those cases were generated.

No fresh cases were generated, no fresh confirmation trials ran, and confirmation charge is 0/21,600 s. Prepared conditional helpers, if present, are unused source artifacts. Development rejection is the supported terminal result. No reliability improvement or new CV wording is claimed, and no further goal or indefinite search starts automatically.

## Reproduction and retained artifacts

REPRODUCE.txt gives read-only verification and exclusive-output CPU replay commands. exposed-baseline.csv lists all 60 retained baseline trials; trial-accounting.csv lists all 60 planned cases per intervention with measured/unstarted states; endpoints.csv lists every measured arm/endpoint/grid and failure reason; historical-failures.csv lists all 13 original failures at all endpoints/grids; receipt-accounting.csv records declared/observed/reused/logical labels and presentations with raw receipt hashes; gpu-attempts.csv retains every bounded attempt including failures; cpu-costs.json records separate measured intervals.

Each saved-mesh demo includes every pair in that intervention's prespecified screen, both endpoints and both grids, with actual gate labels and an analytic reference. Full-inventory results remain in the report/CSV; the demo is the prespecified screen subset. Demos execute no model, SDF or marching-cubes queries. Asset and browser QA receipts disclose their scope, including any unavailable screenshot or deferred browser check.

Historical files, frozen batch sources/inputs and completed candidate/training receipts are rechecked against their recorded digests. New source snapshots and artifact inventories are retained. The separate CPU preservation receipt freshly verifies the entire original 4,374,613,904-byte V4 release archive against SHA-256 98629c51e99039d102d1b663010eff7713b9577972f4bad2318bbdd7ede1a8aa. The archive is referenced rather than copied. Live preview logs, the transient root GPU lease, Python caches and self-referential manifest/verification outputs are excluded from the new inventory.
