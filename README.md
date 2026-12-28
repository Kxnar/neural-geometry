# Neural Geometry

Neural networks and polynomial fits for 3D signed distance fields under a 64 KiB limit.

[Live training](https://kxnar.github.io/neural-geometry/demo/live/) · [Field cutaways](https://kxnar.github.io/neural-geometry/demo/) · [Bridge proof](https://kxnar.github.io/neural-geometry/demo/#crossing)

[![Trefoil knot, network training checkpoints and adaptive fit, followed by the error map and reopened field.](demo/live/training.gif)](https://kxnar.github.io/neural-geometry/demo/live/)

Selected checkpoints from 768 CPU training steps. [Browser setup and checks](demo/live/README.md).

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
