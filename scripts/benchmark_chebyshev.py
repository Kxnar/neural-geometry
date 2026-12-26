"""Time the Chebyshev evaluators against each other on one CPU thread.

All variants run in one process and take turns, so drift in clock speed or load hits
them alike. Taking turns also means that each variant finds the caches filled by the
others; --warm repeats a call untimed just before timing it, which is what a loop over
many batches sees. Machine-wide serialisation of timing runs is the caller's business.
"""

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import platform
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from neural_geometry.baselines import fit, polynomial
from neural_geometry.benchmark import FAMILIES, Source, case
from neural_geometry.chebyshev import (
    ChebyshevField,
    evaluate_reference_f64,
    extension_available,
    extension_info,
)
from neural_geometry.geometry import xy_plane
from neural_geometry.provenance import git_revision, source_hashes


def summary(raw):
    low, middle, high = np.percentile(raw, [25, 50, 75]) / 1e6
    return {
        "median_ms": middle,
        "quartiles_ms": [low, high],
        "min_ms": min(raw) / 1e6,
        "raw_ns": raw,
    }


def interleave(variants, repeats, warm=False):
    raw = {name: [] for name in variants}
    for call in variants.values():
        call()
    for _ in range(repeats):
        for name, call in variants.items():
            if warm:
                call()
            start = perf_counter_ns()
            call()
            raw[name].append(perf_counter_ns() - start)
    return {name: summary(times) for name, times in raw.items()}


def coefficients(family, args):
    source = Source(case(args.seed, family, args.index))
    return fit("chebyshev", source, args.budget, 0).query.coeff


def fields(coeff):
    """Evaluators by name, and the time each table took to build."""
    made = {"numpy": ChebyshevField(coeff, backend="numpy")}
    built = {}
    if extension_available():
        made["cpp_scalar"] = ChebyshevField(coeff, backend="cpp_scalar")
        made["cpp"] = ChebyshevField(coeff, backend="cpp")
        for name, gradient in (("table", False), ("table_gradient", True)):
            field = ChebyshevField(coeff, backend="cpp")
            start = perf_counter_ns()
            if field.build_table(gradient=gradient):
                built[name] = dict(field.table_info, build_ms=(perf_counter_ns() - start) / 1e6)
                made[name] = field
    return made, built


def bench_points(family, sizes, args, slow=True):
    coeff = coefficients(family, args)
    made, built = fields(coeff)
    rng = np.random.default_rng(args.seed)
    rows = []
    for size in sizes:
        points = torch.from_numpy(rng.uniform(-1, 1, (size, 3)).astype(np.float32))
        truth = evaluate_reference_f64(coeff, points)
        calls = {}
        if slow and size <= args.reference_max:
            calls["reference"] = lambda: polynomial(coeff, points)
        for name, field in made.items():
            if name != "table_gradient" and (slow or name in ("cpp", "table")):
                calls[name] = lambda field=field: field(points)
        errors = {
            name: float(np.abs(call().numpy()[:, 0] - truth).max()) for name, call in calls.items()
        }
        for name in ("numpy", "cpp", "table_gradient"):
            if name in made and (slow or name != "numpy"):
                calls[f"{name}+gradient" if name != "table_gradient" else "table+gradient"] = (
                    lambda field=made[name]: field.value_and_gradient(points)
                )
        for name, row in interleave(calls, args.repeats, args.warm).items():
            row.update(family=family, points=size, variant=name)
            row["ns_per_point"] = row["median_ms"] * 1e6 / size
            row["max_error_vs_float64"] = errors.get(name)
            rows.append(row)
            error = "" if name not in errors else f"  max error {errors[name]:.1e}"
            low, high = row["quartiles_ms"]
            print(
                f"{family:10s} N={size:<6d} {name:15s} {row['median_ms']:9.4f} ms "
                f"[{low:.4f}-{high:.4f}] min {row['min_ms']:.4f}  "
                f"{row['ns_per_point']:8.0f} ns/point{error}",
                flush=True,
            )
    for name, info in built.items():
        print(
            f"{family:10s} {name}: built in {info['build_ms']:.0f} ms, "
            f"{info['bytes'] / 2**20:.1f} MiB, estimated truncation {info['value_bound']:.1e}"
        )
    return rows, {family: built}


def bench_grid(size, args):
    field = ChebyshevField(coefficients("torus", args))
    axis = torch.linspace(-1, 1, size)
    planes = xy_plane(axis)

    def by_points():
        out = []
        for z in axis:
            planes[:, 2] = z
            out.append(field(planes).reshape(size, size).numpy())
        return np.stack(out, 2)

    def by_grid():
        return field.evaluate_grid(*[axis.numpy()] * 3)

    difference = float(np.abs(by_points() - by_grid()).max())
    result = {"size": size, "max_difference": difference, "output_bytes": 4 * size**3}
    for name, call, repeats in (("points", by_points, 3), ("grid", by_grid, args.repeats)):
        result[name] = interleave({name: call}, repeats)[name]
        tracemalloc.start()
        call()
        result[name]["peak_bytes"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(
            f"grid {size}^3 {name:7s} median {result[name]['median_ms']:9.1f} ms over {repeats}, "
            f"peak {result[name]['peak_bytes'] / 2**20:.1f} MiB "
            f"(output {4 * size**3 / 2**20:.1f} MiB)",
            flush=True,
        )
    print(f"grid {size}^3 largest difference {difference:.1e}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="*", default=[1, 64, 1024, 65536])
    parser.add_argument("--family", choices=FAMILIES, default="torus")
    parser.add_argument("--families", action="store_true", help="also compare all families at 65,536 points")
    parser.add_argument("--grids", type=int, nargs="*", default=[], help="lattice sizes, for example 129 257")
    parser.add_argument("--budget", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--warm", action="store_true", help="precede each timed call by an untimed one")
    parser.add_argument("--reference-max", type=int, default=1024, help="largest batch for chebval3d")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or min([*args.sizes, *args.grids, 1]) < 1:
        parser.error("sizes and repeats must be positive")
    torch.set_num_threads(1)
    rows, tables = bench_points(args.family, args.sizes, args)
    if args.families:
        for family in FAMILIES:
            more, built = bench_points(family, [65536], args, slow=False)
            rows += more
            tables[family] = built[family]
    grids = [bench_grid(size, args) for size in args.grids]
    if args.json:
        report = {
            "machine": {
                "system": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "extension": extension_info(),
                "threads": 1,
            },
            "source": git_revision(),
            "source_hashes": source_hashes(),
            "config": {k: v for k, v in vars(args).items() if k != "json"},
            "points": rows,
            "tables": tables,
            "grids": grids,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
