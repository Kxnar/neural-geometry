# Notes on the Chebyshev block table

Back to the [README](../README.md). The code is in [`_chebyshev.cpp`](../neural_geometry/_chebyshev.cpp); `ChebyshevField.build_table` builds the table.

All timings: one thread, Intel i9-10900K (32 KB L1, 256 KB L2, 20 MB L3), MSVC, 25³ coefficients, torus, versions interleaved, median of 31 runs for up to 65,536 points and of 9 for 524,288. Speed ratios are medians of the ratios of paired runs.

## What changed

1. **Smaller rows.** A row holds the z terms of one pair of x and y degrees (a, b). On the four highest diagonals a + b it now keeps 4 terms instead of 8. The estimated contribution of omitted terms counts towards targets of 5 × 10⁻⁷ for values and 10⁻⁴ for gradients.
2. **Faster build.** Rows that are far below the tolerance are bounded once for all z blocks and then skipped. The bound on each axis sums over the other two axes first, which needed at most one more term in the seven fields tested.
3. **Visiting order.** Large batches walk the blocks in order of kernel shape. Each point is looked up once instead of twice, and a block is fetched once per run of points.

| | Before | After | Speed ratio |
|---|---:|---:|---:|
| Build, values | 55.2 ms | 21.6 ms | |
| Build, values and gradients | 55.5 ms | 25.4 ms | |
| Table, values | 10.04 MiB | 7.64 MiB | |
| Table, values and gradients | 12.48 MiB | 10.25 MiB | |
| 64 points | 87.5 ns/point | 85.9 ns/point | 1.02 |
| 1,024 points | 53.9 ns/point | 52.1 ns/point | 1.04 |
| 65,536 points | 51.5 ns/point | 47.2 ns/point | 1.08 |
| 524,288 points | 53.8 ns/point | 48.5 ns/point | 1.12 |
| 64 points with gradients | 157.8 ns/point | 162.5 ns/point | 0.97 |
| 1,024 points with gradients | 111.0 ns/point | 112.9 ns/point | 0.99 |
| 65,536 points with gradients | 102.4 ns/point | 90.8 ns/point | 1.12 |

"Before" is commit `8ad009a`; the table code did not change between it and `a850910`. A second comparison, directly against `a850910`, ran while the machine was busy and every time was two to four times longer. It gave 1.08 at 1,024 points and 0.98 at 65,536, with quartiles far wider than the difference, so it neither confirms nor refutes the gain at 65,536. Builds were still about twice as fast (103.5 to 49.4 ms).

Over eight shape families at 25³ the table shrank by 12 to 39 % for values and by 6 to 38 % with gradients, and now takes 3.0 to 14.4 MiB. The largest error against float64, relative to max(1, largest value), was 4.3 × 10⁻⁷ at 20,000 random points. It came from the periodic field and was the same before the change.

## Is 53 ns per point the memory limit?

No. With all points in one block, so that everything is in the L1 cache, the contraction takes about 14 ns per point. The rest was a second block lookup, sorting points into kernels, and fetching the same cache lines again for every point of a block. Visiting points block by block is worth it. At 1,024 random points hardly any two share a block, and moving 1 to 2 KB per point from the outer caches costs more than the arithmetic.

## What did not work

- **A half-size table with packed rows** (4.60 instead of 10.04 MiB). The bounds held, but unpacking cost too much: 0.37 times the speed at 1,024 points, 0.36 times with gradients, and a build of 68.8 instead of 50.8 ms. Dropped.
- **Removing the prefetch.** Faster when many points share a block, slower at 64 and 1,024 random points. It now runs only when the block changes.
- **Groups of 64 points instead of 128.** About 2 % faster than the version kept, too little to justify a change.
- **The new order without the smaller rows.** 1.07 times the speed at 65,536 points but 0.97 at 1,024.

## Generated code

- The first version of the smaller rows was *slower*, 0.94 times at both 1,024 and 65,536 points in a noisy run. MSVC evaluated a `constexpr` function at run time, two loops per point, because its result was passed as an ordinary argument. Storing it in a `constexpr` variable removed the loops.
- MSVC evaluates the eight sums of the contraction one after another although the source interleaves them. This causes no spills in the value kernel. The gradient kernel does spill to the stack.

## Not done

Scaling over 1, 2, 4 and 8 threads has not been measured. The kernel was compiled only with MSVC here; the sanitizer builds with g++ and clang++ run in CI.

## Boundary check

The targets cover discarded terms. The change of basis, coordinate mapping, storage and evaluation also introduce rounding error. The reported truncation estimate does not account for all those operations.

On the eight benchmark families (seed 777, index 0, 25³ float32 coefficients, value-only table, AVX2 on Linux), the maximum absolute error was `6.3209232e-7` against the polynomial evaluated in float64. Of 2,955,200 evaluations, 118 exceeded `5e-7`. This check used the smaller table, separate from the historical query timings. These counts depend on the build.

For each field the check used the same 65,536 uniform points, 238,328 vertex probes and 65,536 face probes. The vertex set was the Cartesian cube of the 21 cosine edges rounded to float32, their immediate float32 neighbors clipped to the domain and zero, with duplicates removed. The face probes cycle through axes, replacing one uniform coordinate by a random member of that set. NumPy's `default_rng(310520)` generated the uniform batch, the second batch and the replacement coordinates in that order.

One reproducible discrepancy on the ellipsoid was at `(-0.9876883029937744, 0.9876883029937744, 0.9999999403953552)`. The table returned `2.3376474380493164`. Float64 Clenshaw evaluation gave `2.3376468059569953`.
