# Estimated-frame reliability: bounded negative result

The single estimated-frame mechanism was rejected: `screen_failed`. The campaign is closed. The screen did not establish a reliability improvement or lead to a fresh confirmation.

The candidate estimated one normal from all 16,384 existing training surface coordinates, trained from update zero on x @ Q with unchanged world labels, schedule and loss, then folded Q into the first matrix before ordinary V4 quantization. It used no oracle scene angle, new labels, whitening or input translation.

## Measured scope

|Inventory|Planned pairs|Completed pairs|Matched V4 successes|Candidate successes|
|---|---:|---:|---:|---:|
|Exposed narrow|30|4|2|1|
|Exposed controls|30|0|0|0|

Total: 4/60 complete paired trajectories; 0 incomplete and 56 unstarted. Unstarted pairs are not measured failures. 32/480 planned arm/checkpoint/grid records were measured. Both 26k/30k checkpoints and 192³/384³ grids apply to every completed pair. Seeds are not independent shapes.

The fixed screen recorded 1/4 candidate persistent successes versus 2/4 matched baseline. Repairs: 0/2 exposed failures; retained incumbents: 1/2. No controls occur in this screen.

Checkpoint primary successes among measured arms were baseline: 26k 2/4, 30k 2/4; candidate: 26k 1/4, 30k 3/4. A correct 30k mesh alone does not satisfy frozen persistence: the same trial must also pass at 26k, on both grids and all probes. Later checkpoint recovery cannot erase a 26k failure or justify an improvement claim.

Paired wins: none. Lost matched-baseline successes: case0-seed474.
Individual accuracy failures: none. Preservation failures: case0-seed474. Historical-baseline state audit failures: none.

Full promotion required 23/30 narrow successes, retention of every historical 17 narrow success and every matched-baseline success, 30/30 controls, and all individual and aggregate guards. No failed guard was relaxed. Accuracy guards remain gap RMSE≤1.10×, full-gap sign delta≥−0.005 and Chamfer≤1.05× at both checkpoints and grids.

## Independent verification

The separate CPU implementation parses raw V4 bytes and regenerates uniform, probe, independent-region and full-gap metrics. It independently checks analytic labels, SVD frame reconstruction, world-coordinate affine folding, quantized tensors, paired data/initial states and baseline model/Adam/RNG equality to historical states at 0/20k/26k/30k. Saved dense meshes are recounted and Chamfer is independently resampled; dense neural grids are not regenerated. Raw receipts retain every comparison and failure.

Independent replay: 4/4 complete pairs; agreement pass=True.

The prescribed training replay restores candidate case0-seed471 at 20k and independently runs the 10,000-update suffix. It is not a replay of the first 20,000 updates. Shared PyTorch Adam, matrix and sine kernels remain explicit. Executed proof: pass=True, 163,840,000 recovery presentations, 0 new labels, exact 20k/26k/30k states.

## Costs and limits

Conservatively charged development GPU-workload wall: 1767.231290s /10,800s. Screen charge: 1767.231290s /2,700s. Budget audit passed: True. One workload ran at a time; batch maximums and any failures are retained in gpu-costs.json. Batch charges include process start, imports, failures, I/O and cleanup. Any executed suffix replay is charged inside these totals.

Per-arm training and evaluation label queries/calls, presentations and stage intervals are retained separately in training-accounting.csv and raw receipts. Each completed candidate arm also performs 16,384 extra model-point evaluations for fold parity (two forwards ×4,096 points ×two checkpoints), with zero new analytic labels. This is a declared frozen-code count, separate from observed SDF counters; its time is already included in checkpoint_reload_fold_seconds. CPU preparation, independent evaluation, report export and verification intervals are distinct in cpu-costs.json. Overlapping CPU intervals are not summed into a false elapsed total. Uninstrumented preparation time remains unavailable.

No matched warm inference or full-pipeline performance gate was measured. Deployment bytes are retained in evaluation receipts, but unchanged format or a saved-file byte count does not establish a resource-qualified reliability improvement. No new held-out shapes were generated and no fresh paired confirmation ran.

Historical completed V4 context remains 17/30 narrow, 30/30 controls, 71,304 deployed bytes and 2.59455ms warm RTX 2080 Super inference on its recorded workload. These historical performance values are not fresh comparator measurements. The previous three-intervention campaign and releases remain read-only and separate. The final preservation receipt is hash-bound in the closure; its exact archive/file scope remains explicit.

## Reproduction and evidence

Use REPRODUCE.txt for quoted PowerShell commands. The CSVs retain all planned and measured denominators; failure-grids.csv retains every measured structural/endpoint failure. Artifact receipts and source/batch manifests bind inputs and implementation. The package manifest seals this report; the separate campaign manifest seals all retained raw data, scientific logs and failures plus referenced frozen inputs. The campaign ended without a further mechanism or budget extension.
