# A bridge the display grid missed

The narrow plates start **0.014994656 units apart**. After compression the
101 × 89 × 97 grid shows them as separate. A second test with a
150,000-cell budget returned `undecided`. In the stored adaptive field a cube
of side **0.0024** can travel between the centres entirely inside the solid.

Changing 13 of 5,279 leaves reopened a straight gap. The widest empty band
measures **0.008248 to 0.008249 units**, or 55.01% of the original width.
The change cost 83 bytes within the same 64 KiB limit. This is a targeted repair of one public development fit
(plate pair, seed 1000, index 0).

A [follow-up on five fits](automatic-repair.md) chooses the edits automatically
for a specified band. On these plates it proves at least **0.009 units** of
clearance for 252 extra bytes. The images below show the original targeted edit.

| Display grid | Stored adaptive field | After repair |
|---|---|---|
| ![Apparent gap on the grid](../demo/proofs/grid.png) | ![Orange strip inside the bridge](../demo/proofs/stored.png) | ![Green band in the gap](../demo/proofs/repaired.png) |

All three cuts have world x = 0.25121. The orange strip is the central leg of
the proof path, shown at its certified thickness. The green band continues
through the full cube. [See the cutaways](https://kxnar.github.io/neural-geometry/demo/#repair).

## Replay

With the [CPU installation](../README.md), run from the repository root.

```sh
python -m scripts.verify_clearance
python -m pytest -q tests/test_repair.py tests/test_demo_bridge.py
```

The [verifier](../scripts/verify_clearance.py) checks the six polynomial
fits in the demo, builds both repairs from the [original](../demo/proofs/narrow.ngac)
and compares the targeted one byte for byte with the
[saved repair](../demo/proofs/narrow-repaired.ngac). The inputs are public
development examples. No training or refit is needed for replay.

The first plate pair already had archived coefficients. For the narrow
plates and spheres, [the exporter](../scripts/export_clearance.py) regenerated
the four polynomial fits from the public recipes and matched all four
display grids byte for byte. A texture alone cannot uniquely identify a
polynomial. The proofs refer to the [saved coefficients](../demo/proofs).

## The cost of opening the same band

| Adaptive fit | Bytes with metadata | Sampled RMS error | Increase | Whole-volume RMS change from original fit |
|---|---:|---:|---:|---:|
| Original | 65,270 | 0.000336058 | — | — |
| Constant changes only | 65,285 | 0.000413152 | 22.94% | 0.000247876 |
| Targeted correction | 65,353 | 0.000336608 | 0.164% | 0.0000155843 |

Both repairs change the same 13 leaves. Both prove the same empty band.
The constant changes use 68 fewer bytes. They also perturb the stored field
**15.9 times as much** in whole-volume RMS.

The last two measurements answer different questions.

* **Error against the true distance** uses the demo's 65,536 uniform points
  (PyTorch seed 1), with float32 queries and a float64 reference. Only 132 of
  these queries changed. This is a development measurement, sensitive to the
  sample and decoder arithmetic.
* **Change from the original fit** integrates the squared difference of the
  two decoded polynomials over the entire cube. On each changed leaf use
  `2 T_i T_j = T_(i+j) + T_|i-j|`. Under the uniform probability measure,
  `E[T_n]` is zero for odd n and `1/(1-n²)` for even n. Multiply across
  axes, then weight the leaf by `8^(-depth)`. The calculation uses rational
  arithmetic up to the displayed square root. An independent Gauss–Legendre
  quadrature check is in [the tests](../tests/test_repair.py).

## Proving the bridge

The [stored global polynomial](../demo/proofs/narrow.f32) is at most
−0.004852573433 on the straight segment between the two centres. The adaptive
fit needs a different path. From the first centre go to
`(0.25121, 0.25121, 0.094)`, then `(0.25121, 0.25121, 0.060)`, then the
other centre. The verifier reads vertices as binary64 and the moving cube's
half-side as exactly 3/2500.

A swept axis-aligned cube touches a box precisely when its centre line
intersects that box expanded by the half-side in all directions.
[Clip each segment](../neural_geometry/separation.py) using rational bounds
on its line parameter. Include closed faces on both sides, since two leaf
polynomials can disagree there. Convert each incident polynomial to a tensor
Bernstein basis. A negative maximum coefficient proves the entire box is
inside. Otherwise bisect, discard children that miss the tube and repeat.
The calculation covers 30 leaves, 298 boxes and 216 splits. Throughout the
swept volume the field is below −0.000032. This bounds the field value. Geometric thickness
comes from the swept cube.

## Repairing the field

The plate orientation gives a target slab. In world coordinates it is

```text
-45732516 <= -420436179 x + 493392533 y - 761444172 z <= -37732515
```

The [repair routine](../neural_geometry/repair.py) keeps the tree fixed.
It tests each intersecting leaf and, on failure, tries lifting its constant
term by up to 64 quantisation steps in this comparison. Doubling and
bisection find the first passing step.
Raising a whole coarse cell to fix one corner is expensive in squared error.

The targeted version first adjusts the coarse leaf containing the middle
leg of the bridge. At world `(1/4, 1/4, 5/64)`, request a lift of 0.006.
These coordinates, the height and the target band were chosen on this example.
The correction uses no new distance labels.

To minimise mean square for that one point constraint, use an orthonormal
Legendre basis on the leaf, up to total degree five. Let v contain all basis
values at the point. The shortest coefficient vector with dot product 0.006
against v is `0.006 v / (v · v)`. Convert it back to Chebyshev coefficients,
increase the leaf's precision code from 1 to 5, round the residuals, then
apply the same constant-term procedure to the remaining failures. The
minimum applies before quantisation and only to the single point constraint.

Finally re-encode, count the actual bytes and decode again. The
[slab proof](clearance.md) checks both centres are inside and proves strict
positivity on the entire clipped band. For the targeted repair this took
35,787 box checks and 17,467 splits across 1,393 incident leaves. A failed
proof or an oversized file returns no repair.

## How wide is the repaired gap?

The green band in the picture is the target above, just over 0.008 units.
A separate search tilted the band slightly to find a wider one for the
targeted repair. The proof checks all 1,401 incident leaves in 36,800 boxes
with 17,981 splits. This band alone proves the lower bound of 0.008248.

To bound every orientation from above, use [two support points per plate](clearance.md#upper-bound-for-every-orientation).
A straight chain of samples from the centre to each support failed here.
Some samples near the supports were outside. Instead, take 64 equal steps
to a point about 0.0079 units inward along the plate normal, then one step
to the support. The verifier checks strict negativity at all stops, includes
the last hop in the distance bound, and uses exact rational convex weights.
The resulting upper bound is less than 0.008249 units. All these checks
apply to the same repaired bytes.

Keep the four support coordinates in binary64. Each lies just inside a
leaf, with field value about −10⁻¹⁰. Rounding the coordinates to binary32
switches leaves at all four points. Even exact evaluation then gives
positive values (0.00327 to 0.00531), so those rounded points cannot prove
the upper bound.

The check makes no claim about other features or an optimal edit.
Exact signs refer to the polynomials with decoded binary32 coefficients.
Rounded queries and texture interpolation can differ. The original display
and measurements are still available.
