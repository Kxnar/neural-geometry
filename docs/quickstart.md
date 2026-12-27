# Running the plate example

Start in the repository root after the [installation step](../README.md#run-it-locally). Run the Python blocks in the same session. The example uses development shapes only.

On Linux x86-64 with Python 3.14, the PyTorch 2.16 CPU download alone is about 223 MB.

## Save a shape in the browser

[Open the live demo locally](../demo/live/README.md). Choose a shape or drop in a closed OBJ or STL. Click **Save** under the gold adaptive fit. The network can keep training. The download is a raw [adaptive field](adaptive-format.md) of at most 64 KiB.

For the knot, save the download as `runs/knot.ngac`. In Python, query the field at the origin.

```python
from pathlib import Path
import torch
from neural_geometry.adaptive_chebyshev import AdaptiveField

field = AdaptiveField(Path("runs/knot.ngac").read_bytes())
print(field(torch.zeros(1, 3)).item())
```

The C++17 reader can query the same point. The first number is the field value.

```bash
c++ -std=c++17 -O2 cpp/sample.cpp -o runs/sample
./runs/sample runs/knot.ngac 0 0 0
```

Drop the file back on the page to view it without training. **Export STL** saves the displayed triangles in the field’s normalized coordinates. The original mesh and its units are absent from the file.

## Compare the two fields

```python
from neural_geometry import survival
from neural_geometry import thin_features as tf
from neural_geometry.baselines import fit

shape = tf.thin_case(seed=1002, family="gap_plates", index=2, width=0.05)
for method in ("chebyshev", "adaptive"):
    field = fit(method, survival.Source(shape), budget=65536, seed=0)
    bounds, cells = survival.BOUNDS[method](field)
    print(method, field.storage()["total_bytes"], tf.survival(bounds, cells, shape, max_cells=400_000)["verdict"])
```

```text
chebyshev 62538 lost
adaptive 65087 survived
```

The adaptive byte count can vary with the numerical libraries. Both fields must fit in 65,536 bytes.

The [exact witness](../tests/test_gap_witness.py) checks the global polynomial independently. The adaptive verdict depends on the cell bounds described in [the results](field-results.md#why-rms-is-not-enough).

## Read the adaptive field in C++

The [single C++17 header](../cpp/adaptive_field.hpp) needs only the standard library. Save the raw adaptive stream first. The encoder reserves 128 bytes for metadata, as in the comparison above.

```python
from pathlib import Path
from neural_geometry.adaptive_chebyshev import compress

Path("runs").mkdir(exist_ok=True)
blob = compress(survival.Source(shape), 65536 - 128)
Path("runs/plates.ngac").write_bytes(blob)
```

Build the [example reader](../cpp/sample.cpp) and render a slice without Python.

```bash
c++ -std=c++17 -O2 cpp/sample.cpp -o runs/sample
./runs/sample runs/plates.ngac runs/slice.pgm
```

## Convert a mesh

Extract a small example mesh from the raw field, pack it with its coordinate transform, then extract the result on a 257³ grid. Packing fits a new field, so the round trip is lossy.

```bash
python -m neural_geometry.unpack runs/plates.ngac runs/plates.obj --resolution 65
python -m neural_geometry.pack runs/plates.obj runs/out.ngf --bytes 65536 --grid 65
python -m neural_geometry.unpack runs/out.ngf runs/mesh.obj --resolution 257
```

## Further reading

- [The adaptive format, byte by byte](adaptive-format.md)
- [Off-the-shelf grid compressors and real scans](real-data.md)
- [Running the experiments](experiments.md): comparisons, convergence sweeps, the procedural benchmark and budgeted search
- [Chebyshev block table](chebyshev-table.md): how the fast point queries work, what helped and what did not
- [Compact SIREN decoder](compact-siren.md): row-wise int16 weights, 47% smaller than float32, with an [offline mesh viewer](compact-siren.md#interactive-offline-demo--v4-results)
- [Research history](history.md): earlier stages with their negative results
- [AGENTS.md](../AGENTS.md): rules for contributors and coding agents

| Path | Contents |
|---|---|
| `neural_geometry/` | Package: formats, evaluators, certifier, baselines, training and statistics |
| `cpp/` | Reader for the adaptive format without Python, with an example |
| `scripts/` | Benchmarks, figures and export tools |
| `tests/` | Unit and integration tests, also run under address and undefined-behaviour sanitizers |
| `results/` | Reports and small result files of finished studies |
| `docs/` | Longer documentation |
