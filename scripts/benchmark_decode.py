"""Time the C++ reader against the Python decoder on files in the adaptive format.

python -m scripts.benchmark_decode a.ngac b.ngac c.ngac
"""

import argparse
import os
import time
from pathlib import Path
from unittest import mock

os.environ.update(dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1"))

import numpy as np

from neural_geometry import adaptive_chebyshev as ac


def without_kernel(blob):
    with mock.patch.object(ac, "_native", None):
        ac.expand(blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    ways = {
        "NumPy": without_kernel,
        "NumPy, compiled symbol loop": ac.expand,
        "C++": ac._native.decode,
        "C++, with AdaptiveField": ac.AdaptiveField,
    }
    print("| File | Bytes | Decoder | Median ms | 25-75% | Minimum |\n|---|---:|---|---:|---:|---:|")
    for path in args.files:
        blob, times = path.read_bytes(), {name: [] for name in ways}
        for _ in range(args.repeats + 1):  # interleaved; the first round warms up
            for name, decode in ways.items():
                start = time.perf_counter()
                decode(blob)
                times[name].append(time.perf_counter() - start)
        for name, t in times.items():
            low, middle, high = np.percentile(np.array(t[1:]) * 1e3, (25, 50, 75))
            least = min(t[1:]) * 1e3
            row = f"{middle:.2f} | {low:.2f}-{high:.2f} | {least:.2f} |"
            print(f"| {path.stem} | {len(blob):,} | {name} | {row}")
