# Neural Geometry

Can you fit two plates in 64 KiB and keep the gap between them?

The plates start 0.05 units apart. One polynomial got the average error down to
0.0033 and **joined the plates together**. A small neural network got the error
down to 0.0015. Its sampled shape also has a bridge.

[Try it in your browser](https://kxnar.github.io/neural-geometry/demo/). Drag to rotate
all four shapes. Move the cut through the plates to see where they touch.

![A cut through the original plates and three 64 KiB fits. Orange marks material in the gap. The global polynomial and the network join the plates. The adaptive fit keeps them apart.](demo/plates.png)

## Run it locally

Open [demo/index.html](demo/index.html) from a copy of the repository. It works
offline and needs no build. To check the bridge in Python, follow the steps below.

Use Python 3.10 or newer in a virtual environment. From the repository root, install CPU-only PyTorch first. On Linux x86-64 with Python 3.14, the PyTorch 2.16 CPU download alone is about 223 MB. The C++ kernels are optional. Without a compiler, queries fall back to NumPy.

```bash
python -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_gap_witness.py
python -m scripts.plot_thin_gap runs/gap.png
```

[Compare the fields in Python, use the C++ reader or convert a mesh](docs/quickstart.md).

Run `python -m scripts.export_demo` to [rebuild the display grids](scripts/export_demo.py)
on CPU. [How closely does the display match the stored fields?](demo/README.md)

## How can the error be so small?

A signed distance field tells you how far a point is from a surface. Negative means
inside. Positive means outside. The root mean square (RMS) error measures how far
the stored answers are from the original distances. We used 65,536 uniformly
sampled points. Few of them land in the gap.

The global fit uses one Chebyshev polynomial for the whole cube. An
[exact arithmetic test](tests/test_gap_witness.py) proves that a path from one plate to
the other lies entirely inside the reconstructed solid, even between samples.

The adaptive fit stores smaller polynomials in different parts of the cube. Its
numerical test found the first gap open under the same storage limit. The test
can return `undecided`, as it did for the narrower gap in the demo. Its
floating-point bounds have no general error proof. The network result comes from
checking neighbouring grid samples. A grid can miss a thin connection.

These are development examples. When we made this comparison, the
[study on unseen shapes](results/survival/PROTOCOL.md) had yet to run and its
settings were still open.

## What does the same storage limit cost?

The adaptive fit asks for millions of distances while it learns the shape. When
we limited it to the same 15,625 distances as the global polynomial, its RMS error was
[1.9 to 2.9 times as high](docs/field-results.md#the-adaptive-format) across the three groups.

[On grids and real scans](docs/real-data.md), the grid compressor SZ3 had lower
RMS error across the whole volume in 8 of 12 development families. Close to the
surface, the adaptive polynomial had the lowest RMS error in all nine scan comparisons.

[On one CPU thread](docs/field-results.md#query-speed), the AVX2 code evaluated
the global polynomial about 3 times as fast as optimised NumPy for 1,024 torus
queries with warm caches on a Ryzen 7 5700U. A lookup table brought that to
17 times as fast. The table took 7.6 MiB and 16–17 ms to build. That build time
is excluded from the comparison.

[How the proof works](docs/field-results.md) · [File format](docs/adaptive-format.md) · [Experiments](docs/experiments.md) · [Research history](docs/history.md)
