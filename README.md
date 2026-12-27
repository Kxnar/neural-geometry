# Neural Geometry

Can you fit two plates in 64 KiB and keep the gap between them?

Compare a global polynomial, an adaptive fit and a small neural network.
In the first example, **the adaptive fit kept the 0.05-unit gap open** in the numerical check.

[Try it in your browser](https://kxnar.github.io/neural-geometry/demo/). Drag to rotate
all four shapes. Move the cut through the plates to see where they touch.

![A cut through the original plates and three 64 KiB fits. Orange marks material in the gap. The global polynomial and the network join the plates. The adaptive fit keeps them apart.](demo/plates.png)

## Run it locally

Open [demo/index.html](demo/index.html) from a copy of the repository. It works
offline and needs no build. To check the bridge in Python, follow the steps below.

Use Python 3.10 or newer in a virtual environment. From the repository root, install CPU-only PyTorch first. The C++ kernels are optional. Without a compiler, queries fall back to NumPy.

```bash
python -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_gap_witness.py
python -m scripts.plot_thin_gap runs/gap.png
```

[Compare the fields in Python, use the C++ reader or convert a mesh](docs/quickstart.md).

Run `python -m scripts.export_demo` to [rebuild the display grids](scripts/export_demo.py)
on CPU. [How closely does the display match the stored fields?](demo/README.md)

[Accuracy, fitting costs and query speed](docs/field-results.md) · [File format](docs/adaptive-format.md) · [Experiments](docs/experiments.md) · [Research history](docs/history.md)
