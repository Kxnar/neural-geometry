# How much of a gap survives?

Two plates start 0.05 units apart. One polynomial joins them. At the same 64 KiB
limit, the adaptive fit leaves a straight gap **between 0.037003 and 0.037004
units wide**. That's about 74% of the original width. This is one development
case, the first pair in the [cutaway](../demo/index.html#crossing).

Exact checks now cover both polynomial methods on each public cutaway.
Intervals below bound the widest straight separating band, in any orientation.
A bridge links the two centres through strictly negative values.

| Development example | Original gap | Global polynomial | Adaptive polynomial |
|---|---:|---|---|
| First plates | 0.05 | Two-segment bridge | (0.037003, 0.037004) |
| Narrow plates | 0.014995 | Straight bridge | Solid tube, side 0.0024 |
| Spheres | 0.119002 | (0.118571, 0.118572) | (0.118789, 0.118790) |

The table uses the original fits. The [narrow plate repair](repair.md)
bounds the widest band between 0.008248 and 0.008249 after editing the adaptive field.

Run the proof from the repository root with the [CPU install](../README.md).

```sh
python -m scripts.verify_clearance
python -m pytest -q tests/test_separation.py tests/test_demo_bridge.py tests/test_repair.py
```

The [verifier](../scripts/verify_clearance.py) reads the [first pair](../demo/bridge-data.js),
its [witnesses](../demo/clearance.js) and [the other fits](../demo/proofs). It needs
neither a refit nor a GPU. The sign tests use exact arithmetic on the decoded
binary coefficients. A rounded field query or the picture can differ close to zero.

## What counts as a gap?

Take any two parallel planes, in any orientation, with the two plate centres on
opposite sides of the band between them. The whole band inside the domain
must be empty. In field terms, every point in it must have strictly positive
value. Take the supremum of the widths of such bands.

This is a straight clearance. A curved passage might be wider. The bound says
nothing about global distance accuracy or the topology of other features.
A solid path between the centres rules out a separating band because its
projection onto the plane normal would have to cross the band.

## Lower bound from an empty band

For the adaptive field use the slab

```text
523264 <= 678154 x - 1391871 y + 9879415 z <= 893301
```

Its width is 370037 divided by the length of the normal, about 0.03700369.
The endpoints of the [global bridge](../tests/test_gap_witness.py) are both
strictly inside the adaptive solid and lie on opposite sides of this slab.
That includes the field at the endpoints themselves, checked with rational
Chebyshev evaluation and the decoder's half-open leaf convention.

1. Of 5,664 octree leaves, 1,569 touch the slab. We include both sides of
   every shared face. Independent leaf polynomials can disagree there.
2. Express each local polynomial and the linear projection in the same tensor
   Bernstein basis. At each point the pair (projection, value) is a weighted
   average of the control pairs, with nonnegative weights summing to one.
3. A positive control net suffices. Otherwise, some negative values may lie
   outside the slab. Look for a line through either end of the projection
   interval at height zero, nonnegative across the interval, with all
   control pairs strictly above it. Compare candidate slopes by integer
   cross multiplication. If such a line exists, the whole clipped box passes.
4. If necessary, bisect the box by de Casteljau subdivision and repeat.
   The proof takes 435 splits and 2,361 box checks. Running out of boxes or
   depth returns no proof. It cannot turn uncertainty into a pass.

## Upper bound for every orientation

A single empty band gives no upper bound. Four negative points close to the
gap provide one, without assuming the best orientation.

For each plate, take two of these points and join each to the plate centre
with 14 equal steps. Check the sign at each stop exactly. All are negative,
and the longest step is shorter than 0.034. A wider empty band cannot pass
between consecutive stops, so the two points have to be on their centre's
side. This argument does **not** require the connecting segments to be solid.

A half-space is convex. On each side take a weighted average of its two
points, using the stored rational weights. Those averages have to be on
opposite sides too. Their distance is less than 0.037004, so the band cannot
be any wider. The code compares squared distances to avoid rounding a square
root. It also includes the longest step in case that gives the weaker bound.

The candidate points came from searching within individual leaves near the
gap, then solving a small linear program for a separating direction. Those
floating-point searches can change without affecting the proof. Only the
saved candidates have to pass the [integer and rational checks](../neural_geometry/separation.py).

## Two spheres

For the sphere pair (seed 1002, index 0), the global polynomial has all
25³ coefficients, including mixed terms of total degree up to 72. The same
slab proof uses a dense degree-24 tensor along each axis and starts with the
entire domain as a single box. It takes 527 box checks and 277 splits. Two
strictly negative line segments connect the centres to one support point
each. Their support points' distance gives the upper bound.

The adaptive proof covers 3,645 of 4,341 leaves with 3,814 box checks and
85 splits. One support per side suffices here too, linked by three steps as
in the plate argument above. Both sphere intervals use exact comparisons
of squared widths. The sphere and plate results concern these stored
development fits only. All three sine networks still have grid checks only.
