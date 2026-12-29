# How much of a gap survives?

Two plates start 0.05 units apart. One polynomial joins them. At the same 64 KiB
limit, the adaptive fit leaves a straight gap **between 0.037003 and 0.037004
units wide**. That's about 74% of the original width. This is one development
case, the first pair in the [cutaway](../demo/index.html#crossing).

Run the proof from the repository root with the [CPU install](../README.md).

```sh
python -m scripts.verify_clearance
python -m pytest -q tests/test_separation.py tests/test_demo_bridge.py
```

The [verifier](../scripts/verify_clearance.py) reads the [two saved
fits](../demo/bridge-data.js) and [witnesses](../demo/clearance.js). It needs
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

The sine network in the same demo still has a sampled connectivity test.
Neither proof applies to that network.
