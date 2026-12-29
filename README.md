# Neural Geometry

Neural networks and polynomial fits for 3D signed distance fields under a 64 KiB limit.

[Live training](https://kxnar.github.io/neural-geometry/demo/live/) · [Field cutaways](https://kxnar.github.io/neural-geometry/demo/) · [Bridge proof](https://kxnar.github.io/neural-geometry/demo/#crossing)

[![Trefoil knot, network training checkpoints and adaptive fit, followed by the error map and reopened field.](demo/live/training.gif)](https://kxnar.github.io/neural-geometry/demo/live/)

Selected checkpoints from 768 CPU training steps. [Browser setup and checks](demo/live/README.md).

## Does a narrow gap survive?

The display grid missed a solid bridge between two plates. An exact check
found it. Editing 13 of 5,279 octree leaves recovered **55% of the gap**
for 83 extra bytes, still within 64 KiB. Sampled RMS error rose by 0.164%.
[See the repair](https://kxnar.github.io/neural-geometry/demo/#repair) · [Replay it](docs/repair.md)

[Automatic edits for a specified gap](docs/automatic-repair.md) recovered at
least **60%** on the same plates. They cost 252 extra bytes and raised
sampled RMS error by 0.105%. On two 8 KiB stress tests, a
[second edit policy](docs/automatic-repair.md#when-the-edits-do-not-fit)
cut the error increases from 35.4% and 40.8% to 17.0% and 21.5%.

In the wider example, a single polynomial joined two plates that started 0.05 units apart.
The adaptive fit kept **74% of the gap**. An exact check bounds the widest
empty band between the plates to within 0.000001 units on this example.
[All six polynomial checks](docs/clearance.md) · [See the cutaway](https://kxnar.github.io/neural-geometry/demo/#crossing)

## Run it locally

Open [demo/index.html](demo/index.html) from a copy of the repository. It works
offline and needs no build. To check the proofs in Python, follow the steps below.

Use Python 3.10 or newer in a virtual environment. From the repository root, install CPU-only PyTorch first. The C++ kernels are optional. Without a compiler, queries fall back to NumPy.

```bash
python -m pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m scripts.verify_clearance
python -m scripts.compare_repairs
python -m scripts.compare_repairs --compare-budget
python -m pytest -q tests/test_gap_witness.py tests/test_separation.py tests/test_repair.py
python -m scripts.plot_thin_gap runs/gap.png
```

[Compare the fields in Python, use the C++ reader or convert a mesh](docs/quickstart.md).

Run `python -m scripts.export_demo` to [rebuild the display grids](scripts/export_demo.py)
on CPU. [How closely does the display match the stored fields?](demo/README.md)

[Accuracy, fitting costs and query speed](docs/field-results.md) · [File format](docs/adaptive-format.md) · [Experiments](docs/experiments.md) · [Research history](docs/history.md)
