# Repair with a prescribed clearance

The [original repair](repair.md) needed a hand-picked leaf, point and lift.
Given the plate centres and a band to clear, the [new routine](../neural_geometry/repair.py)
chose 21 of 5,279 leaves and proved a gap at least **0.009 units wide**.
That recovers 60% of the source gap. The file grew from 65,270 to 65,522
bytes. Shifting only constants at finer precision used seven more bytes and
changed the field **18.36 times as much** in whole-volume RMS.

On two much coarser fits, [solving the constraints together at the original
precision](#when-the-edits-do-not-fit) cut the increase in sampled error
by about half.

## Replay on CPU

From the repository root with the [CPU install](../README.md), run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.compare_repairs
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.compare_repairs --compare-budget
python -m pytest -q tests/test_repair.py
```

The [comparison](../scripts/compare_repairs.py) uses the three public
[adaptive fits](clearance.md) and builds two small stress tests. It checks
the entire closed band for strict positivity after re-encoding and requires
negative centres on opposite sides. The proof applies to the polynomial
with decoded binary32 coefficients and binary64 anchors. Rounded field
queries can differ. Reported widths are **lower bounds** from integer planes.
They do not depend on the [original repair's support points](repair.md#how-wide-is-the-repaired-gap). Measurements used Python 3.13.13,
NumPy 2.5.5, PyTorch 2.14.1 CPU and the native decoder. Rebuilt small fits
and sampled errors can vary with floating-point arithmetic.

## Inputs and scoring

* At 64 KiB request 0.040 and 0.009 for the two plate pairs and the full
  source gap for the spheres. Each exceeds the corresponding original
  upper bound. Only the narrow plates start with a proven bridge.
* At 8 KiB fit `gap_plates` at development seeds 1001 and 1002, index 0,
  width 0.010. Cap the degree-five encoder at depth three with no sign audit
  and 7,680 payload bytes. Request 0.006 for both.
* Use the direction between centres, rounding the unit vector times 10⁹
  to integers. Centre the band on the source gap and round both planes
  outward. **The target geometry is supplied.** No distance labels,
  correction points or leaf indices go into the repair.
* Charge actual encoded bytes plus 21 bytes of inference metadata. Compare
  passing edits by [exact integrated squared change](repair.md#the-cost-of-opening-the-same-band)
  from their respective inputs. Report its square root. Separately measure
  RMS distance error on 65,536 uniform points (PyTorch seed 1, float32 queries,
  float64 reference). The edit never sees these scores.

## Five development fits

All four original strategies certified the same requested widths within their caps.
The ratio divides whole-volume RMS change from refined constant shifts by
the change from adaptive projections. The last column measures the increase
in sampled distance error for adaptive projections.

| Input | Width ≥ | Edited leaves | Final bytes | Refined constant change | Projected change | Ratio | Sampled error increase |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plates | 0.040 | 8 / 5,664 | 65,236 | 1.056e-5 | 1.942e-6 | 5.44× | 0.00077% |
| Narrow | 0.009 | 21 / 5,279 | 65,522 | 2.457e-4 | 1.338e-5 | 18.36× | 0.105% |
| Spheres | 0.1190017977 | 1 / 4,341 | 65,401 | 5.704e-7 | 3.967e-8 | 14.38× | 0% |
| Small 1001 | 0.006 | 22 / 281 | 8,159 | 4.179e-3 | 1.359e-3 | 3.08× | 35.4% |
| Small 1002 | 0.006 | 24 / 267 | 8,174 | 4.061e-3 | 1.224e-3 | 3.32× | 40.8% |

Only 3, 139, 0, 2,869 and 3,153 sampled queries changed, respectively.
The sphere edit missed the sample entirely. The volume integral still
detects it. On the coarse fits even successful repairs incur large errors.

For the two small fits, the initial straight tube of side 0.001 was
**unproved** on seed 1001 and proved on 1002. As a follow-up, offset the
segment sideways on a 9 × 9 grid and connect both ends back to their
centres. Pick the path with the lowest peak over 33 samples per leg.
The [exact tube check](../neural_geometry/separation.py) proved both bent
paths at the same thickness. Together with the archived narrow tube, this
gives three proven bridges before repair. The wider plates and spheres
already had gaps.

## What the extra bits buy

| Narrow plates | Bytes | RMS change | Sampled RMS error | Increase |
|---|---:|---:|---:|---:|
| Input | 65,270 | — | 0.000336058 | — |
| Constant | 65,289 | 0.000248173 | 0.000413521 | 23.05% |
| Refined constant | 65,529 | 0.000245682 | 0.000411982 | 22.59% |
| Project at finest precision | 65,530 | 0.000014060 | 0.000336389 | 0.0985% |
| Project with adaptive precision | 65,522 | 0.000013382 | 0.000336411 | 0.1052% |

1. `constant` finds the first passing constant lift per incident leaf by
   doubling and bisection, up to 4,096 original steps. `refine` can spend
   spare bytes on smaller shifts at the finest precision.
2. `project_fine` also tries shaped corrections. Clip an 11 × 11 grid of
   lines along each axis to the local band, retaining both ends and the
   midpoint. At the lowest sample, apply the [minimum mean-square point
   correction](repair.md#repairing-the-field) to reach one positive step.
   Repeat up to 16 times, quantise and try constant steps for residual
   misses. Successive projections can undo previous ones.
3. On the small fits, always using the finest precision raised sampled
   error by 141% and 169%. This motivated `project`. Rounding N Chebyshev
   coefficients to step q contributes at most Nq/2 pointwise before
   decoder rounding, since each basis function has magnitude at most one.
   Choose the coarsest available precision keeping this bound within 1/8
   of the original constant lift, or the finest if necessary.
4. Rank upgrades by estimated reduction in integrated squared change,
   weighted by leaf volume. Try prefixes by bisection and measure each
   encoding. Entropy-coded size need not be monotone. This heuristic can
   miss a better allocation. Return bytes only after a fresh exact proof.

These are development examples used to improve the method. The comparison
doesn't test automatic feature discovery or preservation of other features.

## When the edits do not fit

The 8 KiB repairs had a budgeting problem. Encoding all the proposed
`project` upgrades would take 8,380 and 8,545 bytes. To fit, the method
used constant shifts on five leaves in the first case and seven in the
second. Those shifts raised whole cells to clear a small part of each one.
They accounted for **49.94% and 55.77%** of the integrated squared change.

A development check kept the 16 successive projections, fixed the step
to the original one and omitted fine constant upgrades. Both proofs passed
at 7,755 and 7,741 bytes. Whole-volume RMS change fell to 0.001008 and
0.0008942 before changing the solver. This diagnostic did not measure
error against the true distance.

The opt-in `repair_slab(..., strategy="project_budget")` keeps the original
`project` result if all upgrades fit. Otherwise it also tries a second
allocation with no increase in precision. Both allocations use the same
constant fallback, byte counter and proof limits. Try the smaller exact
integrated change first, then the other if the proof fails. No sampled
distance errors enter the choice.

For the second allocation, solve the sampled constraints together on each
leaf. In units of the existing step, let `A` evaluate the basis at the
same clipped probes, `c` be the decoded coefficients and `G` the uniform
Gram matrix. Seek a change `d` minimising `dᵀ G d / 2` subject to
`A d ≥ 1 − A c`. Scale each row `a` and its target by dividing by
`sqrt(a G⁻¹ aᵀ)`. At each of up to 128 steps, update the nonnegative dual
weight giving the largest increase in the dual objective. This can undo
part of an earlier lift if another correction made it redundant. Round
the proposal, then try constant steps for any remaining misses. Neither the
bounded solve nor rounding guarantees an optimum or a gap. The proof checks
the entire closed band again on the final decoded bytes.

### Paired replay

The criteria set before scoring were lower whole-volume RMS change and
lower sampled RMS error on **both** small fits, no loss of accuracy on
the three archived fits, and five successful proofs with the original
anchors, bands and caps.
The `--compare-budget` command compares the policies on identical inputs.

Both policies proved the full requested band on all five inputs. The three
64 KiB outputs matched **byte for byte**, so the first three rows of the
[original table](#five-development-fits) apply to both. Each small fit
retained a certified width of at least 0.006. Both methods edited 22 leaves
and changed 2,869 sampled queries on seed 1001, and 24 leaves and 3,153
queries on seed 1002.

| Seed | Policy | Bytes | Whole-volume RMS change | Sampled RMS error | Increase vs input | Final proof boxes |
|---|---|---:|---:|---:|---:|---:|
| 1001 | Input | 7,685 | — | 0.001467373 | — | — |
| 1001 | `project` | 8,159 | 0.001359096 | 0.001986972 | 35.41% | 11,237 |
| 1001 | `project_budget` | 7,734 | 0.000919406 | 0.001716716 | 16.99% | 20,477 |
| 1002 | Input | 7,691 | — | 0.001231596 | — | — |
| 1002 | `project` | 8,174 | 0.001223808 | 0.001734362 | 40.82% | 14,551 |
| 1002 | `project_budget` | 7,732 | 0.000855715 | 0.001496140 | 21.48% | 33,759 |

All edited leaves on the small fits now have shaped corrections. Whole-volume
RMS change fell by 32.4% and 30.1% versus `project`. Sampled RMS error fell
by 13.6% and 13.7%, but **both repairs still cost accuracy** versus their
inputs. The second allocation takes extra work and the final proofs examined
1.82 and 2.32 times as many boxes. These are development cases. A smaller
change to a stored field need not mean lower error against the true distance.
