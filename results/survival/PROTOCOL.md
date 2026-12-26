# Protocol: do thin features survive at 64 KiB?

Written before any fit on the confirmation shapes. Later changes are listed at the end with their reasons.

## Why

The earlier campaign ranked representations by root-mean-square error over uniform points and called an attempt a failure above 0.05. A gap, wall or rod of width `w` occupies a volume of order `w`, so closing it barely moves the RMS. Development probes show that the campaign's winner, a 25³ Chebyshev interpolant, meets the RMS threshold by a factor of ten while two plates 0.08 apart are joined in the fitted field.

## What is measured

Each shape has an exact signed distance and one feature of known width: a **gap** between two bodies, a **wall** around a cavity, or a **rod** joining two ends. [`thin_features.py`](../../neural_geometry/thin_features.py) defines the *merge level* `m`, the smallest value that the largest field value can take along a path between the two parts. The exact field has `m = w/2` for gaps and walls (after changing the sign for walls) and `m = -w/2` for rods. The feature **survives** when `m` keeps its sign and both parts are still present at their anchor points.

Only the sign of `m` is needed. The cube is covered with closed cells of mixed sizes, each with a lower and an upper bound of the fitted field. If a chain of cells that are certainly inside links the two parts, they are joined. If no chain of cells that may be inside links them, they are apart. Otherwise the cells on the cheapest doubtful chains are divided, up to 3 million cells. The verdict is `survived` or `lost` only when it is settled this way, and `undecided` otherwise. Nothing is estimated from a mesh. Bounds are analytic with added allowances for float32 rounding. They are not computed in interval arithmetic with directed rounding.

Since `|m(f) - m(g)| <= max |f - g|`, a maximum error below `w/2` guarantees survival. No bound on the RMS does.

## Shapes

- **Development:** families `gap_balls`, `gap_plates`, `wall_sphere`, `rod_straight`, seeds 1000 to 1019. All design choices, tuning and debugging happen here. Seeds 1, 5, 6 and 777 were also used in early probes and tests.
- **Confirmation, new instances:** the same four families with seed 9001, indices 0 to 39 (160 shapes).
- **Confirmation, new families:** `gap_links`, `wall_capsule`, `rod_arc` with seed 9001, indices 0 to 39 (120 shapes). No method is fitted to these families before the confirmation. Unit tests check only their exact distance functions.
- **RMS check on the earlier families:** the eight families of `benchmark.py` with seed 9002, indices 0 to 19 (160 shapes). The 80 held-out shapes of the earlier campaign are not used.

Widths are drawn log-uniformly from 0.01 to 0.16. Position, rotation and proportions are random.

## Methods and freeze

The byte ceiling is 65,536 including metadata. The comparison is between the published winner (`chebyshev`) and one new representation with one fixed configuration, chosen on development shapes. `trilinear` is a reference without a test.

The earlier campaign trained its networks for 100 steps. That is far too few to judge them, so the confirmation adds a second reference without a test: a SIREN of at most 65,536 bytes trained on the GPU for 20,000 steps with the settings fixed in the freeze. Its verdicts come from a lattice estimate unless a certified bound decides them, and the two are reported separately. The lattice has cubes of side `w/√3`, the coarsest size at which every exact field passes. Before the confirmation, `results/survival/freeze.json` records the method, its configuration, the package source hashes and the Git commit, and its SHA-256 is written below. The new representation sees only point labels, never the family, the width or the anchors.

## Analysis

**Primary endpoint.** Survival, paired by shape, new representation against `chebyshev`. Undecided verdicts count against the new representation: as lost for the new one and as survived for `chebyshev`. Two exact two-sided McNemar tests, one for new instances and one for new families, with Holm correction at 0.05. The claim "keeps more thin features" needs both.

The registered code is [`confirmation.py`](../../neural_geometry/confirmation.py).

**Secondary, reported without a claim of significance.**
- survival by family and by width third, with Wilson 95% intervals
- geometric mean of the paired ratio of uniform RMS and of near-surface RMS (`|distance| < 0.05`), with 95% intervals from resampling shapes, per family
- share of attempts with RMS at most 0.05 whose feature was lost
- new representation against the trained SIREN: paired error ratios and the number of shapes on which only one of them keeps the feature. The verdicts for the network come from a lattice. It can miss a contact or a cut narrower than a cube, so for gaps and walls it errs in the network's favour, and for rods it can err either way.
- stored bytes, number of labels read, build time and query time

The new representation reads far more labels than `chebyshev` (millions against 15,625) and takes seconds to fit. The comparison is at equal bytes, not at equal labels or fitting time, and every report of the result has to say so. On development shapes with at most 15,625 labels, the new representation is about 2 times worse in RMS than `chebyshev`.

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
