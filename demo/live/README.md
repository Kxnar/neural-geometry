# Live training

From the repository root, run `python -m http.server --bind 127.0.0.1 8000 --directory demo` and open [the live page](http://127.0.0.1:8000/live/). The worker needs HTTP or HTTPS. The checked-in files are ready to serve.

The page draws with WebGL 2 and trains on the CPU using WebAssembly SIMD. For development, append `?gpu=1` to opt in to experimental WebGPU training. Hardware validation is pending. If the device is lost, the CPU resumes from the last displayed weights with fresh Adam moments. Both paths evaluate the weights with the same CPU kernel. To rebuild that kernel with Clang and wasm-ld, run `sh demo/live/build.sh`.

## Check a run

Use the Python environment from the [project setup](../../README.md#run-it-locally). Install Playwright with `python -m pip install playwright` and `python -m playwright install chromium`. Then run this command from the repository root.

```sh
python -m tests.check_live
```

It starts a loopback server and a fresh headless Chromium. The WebGPU check requires a software adapter and fails if unavailable. It uses SwiftShader so no physical GPU is needed.

- Compare all 16,121 CPU gradients for one batch of 128 points with [PyTorch](../../neural_geometry/models.py). Maximum absolute difference allowed is 0.000002.
- Start CPU and WebGPU from the same weights and compare after each of four Adam steps on the same batches. The largest absolute differences must stay below 0.00005 for weights and 0.0001 for predictions on 256 points. This short test makes no claim that longer runs stay identical. A separate run destroys the software device after step 384 and checks that training finishes on the CPU.
- Read both models from a 768-step browser run. Check the complete encoded lengths against 65,536 bytes. Recompute the knot distances in Python and check each reported RMS error to 0.000001 on the same 4,096 uniform points. Check the percentage labels, exact byte counts and underlying errors in **How it works**.
- Refit every encoded leaf with [the Python fitter](../../neural_geometry/adaptive_chebyshev.py). Compare all coefficients within half a quantization step plus floating-point roundoff. The check also exercises the controls, shape changes, mesh inputs and the original cutaways.
- Check the shading normals on a smooth tilted tube against its analytic normals. The maximum angle away from the ends must stay below 0.5°.

## Reading the display

The error labels divide each RMS field error by the longest side of the original’s axis-aligned bounding box. This is a scale for the error across the cube. It does not measure the fraction of the surface that is wrong. The dimensions come from the defining primitives, including the sampled path and tube radius for the knot and spring. The bloom’s width is estimated along 2,048 rays in its equatorial plane. A local mesh is scaled to a longest side of 1.46 units. Neither rotation nor the changing network prediction affects this denominator.

The map colours both fits on the original surface, using absolute field error at each vertex divided by that same length. Red starts at 2%. The displayed sizes round to the nearest KiB. **How it works** gives the underlying scores, step and exact byte counts.

## What the byte limit covers

Both models answer queries in the cube from −1 to 1 on each axis. The target is a signed field. Some formulas combine primitives, so their magnitudes need not equal exact Euclidean distance everywhere. The test stream starts at 167, independent of training at 7654. The adaptive solver uses quadrature points. The fits share the storage limit and test points, with different sample counts and fitting times.

The network has the project's two layers of 124 sine units at frequency 30 and a linear output. It starts from the same rough sphere for every shape. Adam uses a cosine schedule from 0.00024 to 0.000024. The file has an eight-byte header and 16,121 float32 parameters. The elapsed time includes sampling, updates and surface evaluation, excluding setup and pauses.

The project’s C++ implementation reads adaptive fields. The worker ports the Python fitter’s degree-five Chebyshev basis, seven Gauss points per axis, weighted projection, border checks and near-surface emphasis. It splits the highest weighted error first after two mandatory levels. The browser uses a fixed cost per split in place of the offline compressor’s rate search, entropy coding and sign audits. Its separate format stores an eight-byte header and a depth-first tree. A branch takes one byte. A leaf takes a flag, a float32 scale and 56 signed 16-bit coefficients. The decoder reads these bytes before evaluation.

The worker samples the three fields on identical 42³ grids. Surface nets join zero crossings. Colours in the error view use full predictions at the original mesh vertices. The replay keeps those colours, the surface and the model from each displayed training step. None of this display data is needed to query a model.
