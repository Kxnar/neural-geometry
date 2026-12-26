# neural-geometry

**A small average error can hide a closed gap.** When we compressed a 3D shape to fit in 64 KiB, a Chebyshev polynomial joined two plates that should be 0.05 units apart. Its root-mean-square error was just 0.0033 on 65,536 uniform samples.

![Cross-sections of the original plates, the global polynomial with a bridge, and the adaptive field with the gap open](docs/images/thin-gap.png)

[An exact arithmetic test](tests/test_gap_witness.py) proves the bridge exists in the stored polynomial. It bounds the field along an entire path between the plates, including the stretches between sample points.

The adaptive field on the right keeps this gap open under the same storage limit. Its numerical connectivity test can return `undecided`, and its floating-point bounds have no general error proof. This is a development example. The [study on unseen shapes](results/survival/PROTOCOL.md) has yet to run, and its settings are still open.

## Try it

From the repository root, use Python 3.10 or newer in a virtual environment. The C++ kernels are optional. Without a compiler, queries fall back to NumPy.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_gap_witness.py
python -m scripts.plot_thin_gap runs/gap.png
```

[Compare the fields in Python, use the C++ reader or convert a mesh](docs/quickstart.md).

## Results

- [Accuracy and fitting cost](docs/field-results.md#the-adaptive-format) · The adaptive format uses millions of labels. With the global interpolant’s 15,625 labels, its RMS error was about twice as high.
- [Grid compressors and real scans](docs/real-data.md) · SZ3 had lower whole-volume RMS error in 8 of 12 development families. Adaptive Chebyshev had the lowest near-surface RMS in all nine scan comparisons.
- [Query speed](docs/field-results.md#query-speed) · On 1,024 warm torus queries, AVX2 was about 4× faster than optimised NumPy, or 12× with an optional block table. Those measurements predate the smaller table.

[How the proof works](docs/field-results.md) · [File format](docs/adaptive-format.md) · [Experiments](docs/experiments.md) · [Research history](docs/history.md)
