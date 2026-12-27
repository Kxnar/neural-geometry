# Protocol: do thin features survive at 64 KiB?

Written before any fit on the confirmation shapes. Later changes are listed at the end with their reasons.

## Why

The earlier campaign ranked representations by root-mean-square error over uniform points and called an attempt a failure above 0.05. A narrow gap occupies little volume, so closing it barely changes the RMS. The [exact development witness](../../tests/test_gap_witness.py) shows a bridge between plates 0.05 apart at sampled RMS 0.0033. This establishes one example. The study below asks about comparative survival rates.

## What is measured

Each shape has an exact signed distance and one feature of known width: a **gap** between two bodies, a **wall** around a cavity, or a **rod** joining two ends. [`thin_features.py`](../../neural_geometry/thin_features.py) defines the *merge level* `m`, the smallest value that the largest field value can take along a path between the two parts. The exact field has `m = w/2` for gaps and walls (after changing the sign for walls) and `m = -w/2` for rods. The feature **survives** when `m` keeps its sign and both parts are still present at their anchor points.

### Meaning of a decision

The primary result is conditional on the numerical bounds enclosing the intended field on every closed cube and on complete face adjacency and correct anchor membership. The solver uses mixed-size cells, at most 3,000,000 cells and eight refinements. A chain with strictly negative upper bounds proves contact under those assumptions. Separation requires that even the cells whose lower bounds permit contact fail to connect the anchors. A proven missing part counts as lost. The search refines uncertain chains and applies the same 0.000002 decision margin to both methods.

The floating-point bounds include allowances for rounding, coordinate shifts and, where applicable, coefficient conversion and estimated table truncation. The global polynomial allowance is empirical. It is not a general forward-error bound. A nonfinite enclosure, unresolved anchor presence needed for survival, or an unresolved search at the limit leaves the decision `undecided`. No lattice estimate promotes a CPU result. The mathematical inequality `|m(f) - m(g)| <= max |f - g|` explains why uniform approximation matters. A sampled maximum cannot supply a uniform bound.

### Independent checks

For each decisive CPU fit, [recheck.py](../../neural_geometry/recheck.py) tries a separate enclosure of the mathematical field defined by the stored numbers. It uses binary64 interval operations rounded outwards with `nextafter`, assuming IEEE arithmetic with gradual underflow. For polynomials, enclose each Chebyshev basis function in 64 bins, each subdivided into 128 subintervals. Intersect recurrence bounds with [-1,1]. Contract interval terms on a 64³ grid, including each touching adaptive leaf at seams. For trilinear fields, bisect the original grid twice along each axis and bound each cell by its vertices.

A chain of strictly interior cells sharing faces corroborates a path. A cut requires disconnection even when possibly interior cells can meet at corners. An excluded anchor can independently establish loss. If the grid is inconclusive for a global polynomial, also try the straight segment between the first pair of anchors using [exact rational Bernstein coefficients](../../neural_geometry/witness.py) with at most ten subdivisions in depth. A successful segment proves contact. Failure to find a path this way says nothing about other routes.

Report the number attempted, corroborated by type (path, cut or anchor), inconclusive, and never attempted, by method. A conditional decision with an inconclusive secondary check stays explicitly conditional. No independent check upgrades an undecided case. A contradiction marks the attempt undecided, blocks the standard report and requires an invalidity review under rule 3. Preserve both outcomes. Independent checks concern the stored mathematical representation, not every floating-point evaluator.

## Shapes

- **Development:** families `gap_balls`, `gap_plates`, `wall_sphere`, `rod_straight`, seeds 1000 to 1019. All design choices, tuning and debugging happen here. Seeds 1, 5, 6 and 777 were also used in early probes and tests.
- **Confirmation, new instances:** the same four families with seed 9001, indices 0 to 39 (160 shapes).
- **Confirmation, new families:** `gap_links`, `wall_capsule`, `rod_arc` with seed 9001, indices 0 to 39 (120 shapes). No method is fitted to these families before the confirmation. Unit tests check only their exact distance functions.
- **RMS check on the earlier families:** the eight families of `benchmark.py` with seed 9002, indices 0 to 19 (160 shapes). The 80 held-out shapes of the earlier campaign are not used.

Widths are drawn log-uniformly from 0.01 to 0.16. Position, rotation and proportions are random.

## Methods and freeze

The ceiling is 65,536 bytes including metadata. Compare the global 25³ Chebyshev interpolant against the adaptive encoder merged in PR #1, including its original sign audits and degree-5/degree-8 probe. Exclude the later experimental gap repair and face-cut search. Both methods see point labels only. Trilinear interpolation and a trained SIREN are descriptive references.

### Selected network

Use the int16 depth-two SIREN with 60,000 steps, initial learning rate 0.00025, near share 0.5 and first-layer frequency 30. It used 65,483 bytes and kept 32 of 48 development features by the sampled test. Candidate 17 also kept 32. Both had zero failures. Candidate 20 won because its arithmetic mean uniform RMS was 20.2% lower. The earlier 20,000-step reference kept 26.

The earlier campaign trained networks for only 100 steps. We repeated the development search with the corrected lattice before freezing, under the following rule.

Choose the most sampled survivals. Break ties by fewer failed fits, then lower arithmetic mean uniform RMS among successful fits, then the provisional preference, then roster order. The provisional preference was candidate 20. Network results are sampled estimates only. The unfinished SIREN bounds and certification work are excluded. The lattice has `ceil(2√3 / w)` cells per axis, tests face connectivity and checks the anchors separately. It can miss subcell contacts or cuts.

#### Development roster recovered on 27 December 2026

The original `dev-siren/manifest.json` has internal digest `2b689b7d67f09707c0241d19f5afff87ea0d88b9bd35938a511ca745eb88615e`. In order, use gap_balls, gap_plates, wall_sphere and rod_straight. Within each family use indices 0, 1 and 2 with seed 1000 plus the index. Within each index use widths 0.01, 0.02, 0.04 and 0.08 in that order. All 48 ordered geometry ID and width pairs matched the original manifest.

The external drivers `gpu_select.py`, `gpu_tune.py` and `gpu_tune2.py` declared 6, 11 and 7 settings in that order. We retained the first occurrence of each setting. The int16 depth-two baseline with no near-surface sampling and the int16 depth-three setting at 0.0005 each appeared twice. Of the 22 distinct settings, 14 had all 48 historical rows, one had nine rows, one was launched without saved rows and six were never launched. We ran all 22 from scratch.

We set the failure rule before the repeat. A per-fit numerical error reported by the selector is a failed fit and a lost feature. Keep the row and exclude it from the mean RMS. A resource interruption, a watchdog stop or a program crash leaves the whole unfinished group pending. Preserve the diagnostic and retry the group unchanged. An unresolved technical failure blocks selection. Do not rank incomplete panels.

#### Development scores

These are sampled outcomes on the same 48 cases per setting. Each ID is the zero-based position in the recovered roster. All 1,056 fits completed. Mean RMS is the arithmetic mean across cases, rounded here to nine decimal places. The [selection evidence](siren-selection.json) includes unrounded scores, per-panel digests, the input roster and SHA-256 hashes of the original manifest, drivers, logs and historical row files.

| ID | Variant | Steps | Initial LR | Near | Frequency | Kept / 48 | Failed | Mean RMS |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 | int16-depth2 | 20,000 | 0.001 | 0.5 | 30 | 26 | 0 | 0.001792282 |
| 1 | int16-depth3 | 20,000 | 0.001 | 0.5 | 30 | 20 | 0 | 0.004321226 |
| 2 | float32-depth2 | 20,000 | 0.001 | 0.5 | 30 | 27 | 0 | 0.001338928 |
| 3 | int16-depth2 | 20,000 | 0.001 | 0 | 30 | 22 | 0 | 0.000604281 |
| 4 | int16-depth3 | 20,000 | 0.001 | 0 | 30 | 20 | 0 | 0.012428036 |
| 5 | float32-depth2 | 20,000 | 0.001 | 0 | 30 | 21 | 0 | 0.000677302 |
| 6 | int16-depth2 | 20,000 | 0.003 | 0.5 | 30 | 2 | 0 | 0.242470148 |
| 7 | int16-depth2 | 20,000 | 0.0005 | 0.5 | 30 | 31 | 0 | 0.000889045 |
| 8 | int16-depth2 | 20,000 | 0.001 | 0.5 | 15 | 28 | 0 | 0.001866046 |
| 9 | int16-depth2 | 20,000 | 0.001 | 0.5 | 60 | 26 | 0 | 0.001594896 |
| 10 | int16-depth2 | 20,000 | 0.001 | 0.25 | 30 | 25 | 0 | 0.001464393 |
| 11 | int16-depth2 | 20,000 | 0.001 | 0.8 | 30 | 28 | 0 | 0.002636409 |
| 12 | int16-depth2 | 60,000 | 0.001 | 0.5 | 30 | 24 | 0 | 0.003227808 |
| 13 | int16-depth2 | 20,000 | 0.003 | 0.5 | 60 | 8 | 0 | 0.180019716 |
| 14 | int16-depth2 | 20,000 | 0.003 | 0.5 | 15 | 0 | 0 | 0.248255278 |
| 15 | int16-depth3 | 20,000 | 0.0005 | 0.5 | 30 | 29 | 0 | 0.000991694 |
| 16 | int16-depth2 | 20,000 | 0.00025 | 0.5 | 30 | 30 | 0 | 0.000827429 |
| 17 | int16-depth2 | 60,000 | 0.0005 | 0.5 | 30 | 32 | 0 | 0.000692618 |
| 18 | int16-depth2 | 20,000 | 0.0005 | 0.25 | 30 | 30 | 0 | 0.000695232 |
| 19 | int16-depth2 | 20,000 | 0.0005 | 0.8 | 30 | 30 | 0 | 0.001371982 |
| 20 | int16-depth2 | 60,000 | 0.00025 | 0.5 | 30 | 32 | 0 | 0.000552834 |
| 21 | int16-depth2 | 20,000 | 0.0005 | 0 | 30 | 22 | 0 | 0.000576117 |

The selected network kept 2 of 12 features at width 0.01, 6 of 12 at 0.02 and all 12 at each of 0.04 and 0.08. This is a tuning result on four widths and three geometries per family. It does not estimate performance on unseen shapes.

#### Development rehearsal

All 60 CPU fits and 20 network fits succeeded. The 12 thin cases used seed 1014 and the eight earlier families used seed 1015. On the thin cases, the network kept 9 of 12 sampled features. Its three losses were the plate gap, spherical wall and straight rod at width 0.01.

Of 36 CPU decisions, one was undecided. The adaptive fit on `gap_plates` at width 0.01 reached 3,000,000 cells. It received no independent check and counts as lost under the conservative rule. Of the 35 checks attempted, 19 corroborated the decision and 16 were inconclusive. None contradicted it. The table lists every inconclusive check by width. Those primary decisions remain conditional.

| Method | Corroborated | gap_balls | gap_plates | wall_sphere | rod_straight |
|:---|:---|:---|:---|:---|:---|
| Chebyshev | 5 exact paths | 0.05, 0.16 | 0.05, 0.16 | 0.16 | 0.01, 0.05 |
| Adaptive | 1 path, 2 cuts | 0.01, 0.05 | 0.05 | 0.01, 0.05, 0.16 | 0.01, 0.05 |
| Trilinear | 6 paths, 3 cuts, 2 missing anchors | 0.05 | — | — | — |

After selection, the CPU rehearsal waited for its 2 GiB reserve before writing any rows. We preserved the empty attempt, released the training process and started a fresh rehearsal after at least five minutes with 2 GiB available. We used a 1 GiB scheduling reserve between CPU fits under a separate memory watchdog. This changed only when a fit could start. The selector validated the completed CPU panels, ran the two network groups and reconstructed the selection and rehearsal from the saved rows.

Selection and rehearsal used the package at `6c98d0f`. PR #6 (`6991f27`) later changed NaN lookup in `adaptive_chebyshev.py` and made `chebyshev.py` own a copy of its coefficients. We built both revisions with MSVC 14.44.35207 and compared Chebyshev and adaptive fits on all 12 thin development rehearsal cases. For all 24 fits, the encoded bytes and the field values at all 65,536 evaluation points per case were bit-identical. The study will use the recorded package to preserve the selection receipt, so its source hashes intentionally differ from those on main.

### Reproducibility

[Development instructions](../../docs/experiments.md#preparing-the-comparison) include the required roster and the rehearsal. Use 65,536 CPU uniform evaluation points per shape in generator order, seeded by each case's evaluation seed modulo 2⁶³. Use double-precision references, the same float32 coordinates across methods and the near subset `|f| < 0.05`. The neural reference uses Adam with cosine decay, batches of 4,096 from a million-point pool and seed 0. Train consecutive groups of 12 in manifest order, including the final smaller group. The same initial seed is used per group. Group membership affects sampling and initialisation. Retry a resource failure as a whole group and never regroup unfinished rows.

Before registration, commit the frozen file and a line of the form `Freeze SHA-256: <hex digest>` below. Bind the source commit, package and header hashes, native binaries, compiler metadata, runtime, package versions, thread and CUDA settings, both adaptive configurations, the selection receipt and network parameters. All stages must use those settings. Retain both manifests, group hashes, outcomes, scores, logs and failed attempts. Check complete paired panels before reporting. Exactly 840 thin and 480 RMS CPU rows, plus 280 thin and 160 RMS sampled network rows, must match the planned cases, methods and budgets once each. Reject a missing panel, duplicate, digest mismatch or invalid row.

## Analysis

**Primary endpoint.** Survival, paired by shape, new representation against `chebyshev`. Undecided verdicts count against the new representation: as lost for the new one and as survived for `chebyshev`. Two exact two-sided McNemar tests, one for new instances and one for new families, with Holm correction at 0.05. The claim "keeps more thin features" requires more adaptive-only than global-only successes and adjusted p < 0.05 in both groups. No discordant pairs gives p = 1. A mixed result or a lack of significance does not imply equivalence.

The analysis code is [`confirmation.py`](../../neural_geometry/confirmation.py).

**Secondary, reported without a claim of significance.**
- survival by family and by width third, with Wilson 95% intervals
- geometric mean of the paired ratio of uniform RMS and of near-surface RMS (`|distance| < 0.05`), with 95% intervals from resampling shapes, per family
- share of attempts with RMS at most 0.05 whose feature was lost
- new representation against the trained SIREN: paired error ratios and the number of shapes on which only one of them keeps the feature. The verdicts for the network come from a lattice. It can miss a contact or a cut narrower than a cube, so for gaps and walls it errs in the network's favour, and for rods it can err either way.
- stored bytes, number of labels read, build time and query time

The new representation reads far more labels than `chebyshev` (millions against 15,625) and takes seconds to fit. The comparison is at equal bytes, not at equal labels or fitting time, and every report of the result has to say so. On development shapes with at most 15,625 labels, the new representation is about 2 times worse in RMS than `chebyshev`.

For paired geometric means use only positive, finite, paired errors. Count exclusions, including exact zeros and missing near subsets. With fewer than two pairs the ratio and interval are unavailable. Use 10,000 paired shape resamples with seed 0. Report raw undecided and failure counts separately from conservative scoring.

Infeasible or failed fits stay in the denominators as lost. An attempt that stops because the machine is out of memory is repeated, because that says nothing about the method.

## Rules for running it

1. The confirmation runs once, after the freeze is committed.
2. If it crashes, only the crash may be fixed. The complete confirmation is then run again and both runs are described here.
3. The new representation, its settings, the certifier limits and this analysis are not changed after seeing confirmation results. If a defect is found that makes the results invalid, they are still reported, and a new confirmation needs a new seed.
4. A negative or mixed result is published in the same place and with the same prominence.

## Freeze

Not frozen yet.

## Changes

- 25 December 2026, before the freeze and before any fit on confirmation shapes: added the trained SIREN as a reference. Development runs showed that it beats the 25³ Chebyshev interpolant on RMS when trained for 20,000 steps.
- 26 December 2026, before the freeze and before any fit on confirmation shapes: the verdict is now settled by the sign alone instead of a bracket around the merge level. On development shapes the bracket ran into its cell limit and left thin gaps undecided. A part counts as missing only if the bounds prove it. The width at which half of the features survive is no longer reported, because survival by width third says the same with fewer assumptions. Labels, the memory rule and the cell limit were added.
- 26 December 2026, before the freeze and before any fit on confirmation shapes: the lattice estimate had 160 cells per axis for the network and 96 for undecided rows, whatever the width. That is too coarse for the thinnest features: with 160 cells it called 2 of 3 *exact* gaps of width 0.01 between plates lost, which is unfair to the network. The lattice now follows the width.
- 26 December 2026, before the freeze. Retained the merged encoder, made the numerical assumptions and independent checks explicit, and excluded unfinished experimental work. The fixed-width network selection is superseded by a development repeat with width-dependent sampling. The 60,000-step preference remains provisional. Added complete-panel, group, runtime and rehearsal requirements to prevent partial or mismatched comparisons.
- 27 December 2026, before the freeze. Selected candidate 20 from the [22 development scores](#development-scores). Its 32 sampled survivals and zero failures tied candidate 17. Mean uniform RMS broke the tie, 0.000552834 against 0.000692618. The earlier 20,000-step, 0.001 reference kept six fewer features. An initial memory stop occurred before the first group completed. The repeat used unchanged groups of 12 and the corrected lattice throughout. No historical rows were reused.
