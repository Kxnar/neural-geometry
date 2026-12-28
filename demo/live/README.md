# Live training

From the repository root, run `python -m http.server --bind 127.0.0.1 8000 --directory demo` and open [the live page](http://127.0.0.1:8000/live/). The worker needs HTTP or HTTPS. The checked-in files are ready to serve.

The page draws with WebGL 2 and trains on the CPU using WebAssembly SIMD. For development, append `?gpu=1` to opt in to experimental WebGPU training. Hardware validation is pending. If the device is lost, the CPU resumes from the last displayed weights with fresh Adam moments. Both paths evaluate the weights with the same CPU kernel. To rebuild that kernel with Clang and wasm-ld, run `sh demo/live/build.sh`.

## Save and open a field

Click **Save** below the gold shape. The file contains the adaptive fit. Drop it onto the page or choose it with the file button to view it without training. [Read the same file in Python or C++](../../docs/quickstart.md#save-a-shape-in-the-browser).

The viewer accepts raw `.ngac` files up to 65,536 bytes. It checks the header, checksum, model and stream lengths, symbol ranges, coefficient density and final decoder states before displaying a field. A valid field can have no visible surface on the 128³ grid.

**Export STL** writes the gold fit from that grid. Where a surface crosses the edge of the cube, the viewer caps the cut at the cube boundary. Details smaller than the sample spacing can disappear. The STL can be much larger than the field and can exceed the viewer’s 4 MiB input limit. Text meshes also have a 20,000-triangle limit.

**Original size and position** restores the uploaded mesh’s scale and offset. The page remembers that transform in memory for byte-identical fields reopened in the same tab. If two uploads give identical files, the latest transform applies. Reloading clears the transforms. **Standard size** uses the cube from −1 to 1 for built-ins and standalone files. The file format carries no source coordinates.

## Check a run

Use the Python environment from the [project setup](../../README.md#run-it-locally). The checks require a C++17 compiler (`c++`, or set `CXX`). Install Playwright with `python -m pip install playwright` and `python -m playwright install chromium`. Then run this command from the repository root.

```sh
python -m tests.check_live
```

It starts a loopback server and a fresh headless Chromium. The WebGPU check requires a software adapter and fails if unavailable. It uses SwiftShader so no physical GPU is needed.

- Download all five built-in fits and a dropped tetrahedron. Re-encode each set of integer coefficients with the Python writer and require identical bytes. Compare browser queries against both repository readers at 4,096 random points and 729 grid points, including cell faces. The maximum absolute tolerance is 0.000002 field units. Check that each example gets a different leaf count. Reopen the downloads and require identical 128³ grids and triangles. Also open a degree-eight field written in Python and reject 11 damaged or oversized files.
- Check that each STL edge occurs twice in opposite directions, including for a plane cut by the cube. Check the six bounds of an off-center box within one grid interval. Verify that renaming its saved field keeps the transform and that an unrelated file with the same name uses standard size. Reimport the exported knot and test the 43³ preview on a thin sheet.
- Compare all 16,121 CPU gradients for one batch of 128 points with [PyTorch](../../neural_geometry/models.py). Maximum absolute difference allowed is 0.000002.
- Start CPU and WebGPU from the same weights and compare after each of four Adam steps on the same batches. The largest absolute differences must stay below 0.00005 for weights and 0.0001 for predictions on 256 points. This short test makes no claim that longer runs stay identical. A separate run destroys the software device after step 384 and checks that training finishes on the CPU.
- Read both models from a 768-step browser run. Check the complete encoded lengths against 65,536 bytes. Recompute the knot distances in Python and check each reported RMS error to 0.000001 on the same 4,096 uniform points. Check the percentage labels, exact byte counts and underlying errors in **How it works**.
- Refit all 2,647 leaves of the saved knot with [the Python fitter](../../neural_geometry/adaptive_chebyshev.py). Compare all coefficients within half a quantization step plus floating-point roundoff. Scrub between preview and final grids, check the error colours against the original vertex count and exercise the keyboard controls, mesh inputs and original cutaways.
- Check the shading normals on a smooth tilted tube against its analytic normals. The maximum angle away from the ends must stay below 0.5°.

## CPU examples

The network gets 768 training steps and uses 64,492 bytes for each shape. The browser fits the gold model directly to the shape. The two methods share the 65,536-byte limit and the same 4,096 held-out points. RMS is in field units. The percentages divide it by the longest side of the original bounding box.

| Shape | Network RMS | Adaptive RMS | Network error | Adaptive error | Adaptive bytes | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Trefoil knot | 0.00519645 | 0.00050228 | 0.32% | 0.03% | 65,269 | 2,647 |
| Links | 0.00440486 | 0.00044338 | 0.29% | 0.03% | 65,342 | 2,878 |
| Spring | 0.00643527 | 0.00064505 | 0.42% | 0.04% | 65,106 | 2,990 |
| Bloom | 0.01395498 | 0.00020909 | 0.95% | 0.01% | 65,083 | 4,012 |
| Drilled block | 0.00601831 | 0.00067028 | 0.52% | 0.06% | 65,064 | 2,409 |
| Uploaded tetrahedron | 0.00539349 | 0.00027750 | 0.37% | 0.02% | 65,196 | 3,305 |

The tetrahedron comes from the [file checks](../../tests/check_ngac.py). The [README recording](training.gif) shows the trefoil run at about 1.4× speed, then the error map and the saved field. It skips the wait for the final 128³ surfaces and for the file to reopen. The [project benchmarks](../../docs/field-results.md) use a different fitting procedure.

## Reading the display

The error labels divide each RMS field error by the longest side of the original’s axis-aligned bounding box. This is a scale for the error across the cube. It does not measure the fraction of the surface that is wrong. The dimensions come from the defining primitives, including the sampled path and tube radius for the knot and spring. The bloom’s width is estimated along 2,048 rays in its equatorial plane. A local mesh is scaled to a longest side of 1.46 units. Neither rotation nor the changing network prediction affects this denominator.

The map colours both fits on the original surface, using absolute field error at each vertex divided by that same length. Red starts at 2%. The displayed sizes round to the nearest KiB. **How it works** gives the underlying scores, step and exact byte counts.

## What the byte limit covers

Both models answer queries in the cube from −1 to 1 on each axis. The target is a signed field. Some formulas combine primitives, so their magnitudes need not equal exact Euclidean distance everywhere. The test stream starts at 167, independent of training at 7654. The adaptive solver uses quadrature points. The fits share the storage limit and test points, with different sample counts and fitting times.

The network has the project's two layers of 124 sine units at frequency 30 and a linear output. It starts from the same rough sphere for every shape. Adam uses a cosine schedule from 0.00024 to 0.000024. The file has an eight-byte header and 16,121 float32 parameters. The elapsed time includes sampling, updates and surface evaluation, excluding setup, pauses and the final high-resolution pass.

The project’s C++ implementation reads adaptive fields. The worker ports the Python fitter’s degree-five Chebyshev basis, seven Gauss points per axis, weighted projection, border checks and near-surface emphasis. It splits the highest weighted error first after two mandatory levels. The split score integrates squared projection error over the cell, with extra weight near zero. Quadrature nodes and border probes are deterministic. Neither scoring points nor training samples enter the split or precision choices.

The adaptive worker packs the projections in the [repository format](../../docs/adaptive-format.md). It rewrites each parent polynomial in the child’s coordinates and quantizes the residual with zero growth and a base step of 2⁻¹². Larger cells and cells near the surface can use finer steps. The worker measures the actual stream, estimates how many more splits fit, and bisects if it overshoots. It keeps the largest valid tree it tried. To bound computation, it stops within 0.8% of the byte limit, after nine encodes, at depth eight or after 640 splits. The page decodes those bytes before drawing or measuring the fit.

Both predictions use the same 42³ preview grid during training. If the original is invisible, both predictions use 43³ to sample the center planes. The original can fall back to 128³ if both previews miss it. Workers resample all three fields on 128³ grids for the last frame. They switch both predictions together, including on replay. Surface nets join zero crossings. The error map uses full predictions at the original mesh vertices. Each replay frame keeps its colours, surface and weights. The display data is separate from the models.
