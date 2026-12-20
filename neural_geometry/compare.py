"""Matched CPU field comparison, one self-contained JSON line per attempt."""

import argparse
import hashlib
import itertools
import json
import math
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import skimage
import torch

from .baselines import BUDGETS, TIERS, Infeasible, Labels, fit
from .evaluation import evaluate, geometry_metrics
from .geometry import SHAPES, sample
from .provenance import git_revision, source_hashes


def resident_bytes():
    """Linux RSS snapshot. Includes native allocations and the allocator cache."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def process_peak():
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1024 if sys.platform == "linux" else 1
    )


@torch.no_grad()
def measure(query, points, repeats):
    if not torch.isfinite(query(points)).all():
        raise FloatingPointError("nonfinite warmup prediction")
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        query(points)
        times.append(perf_counter_ns() - start)
    return times


def break_even(build_ns, baseline_ns, candidate_ns, batch_size):
    if baseline_ns <= candidate_ns:
        return None
    return math.ceil(build_ns * batch_size / (baseline_ns - candidate_ns))


def records(args):
    provenance = {
        "git": git_revision(),
        "sources": source_hashes(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "skimage": skimage.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "threads": torch.get_num_threads(),
    }
    for shape, feature, seed in itertools.product(
        args.shapes, args.features, args.seeds
    ):
        config = argparse.Namespace(**vars(args), shape=shape, feature=feature)
        points, _ = sample(
            args.eval_points,
            shape,
            feature,
            "uniform",
            torch.Generator().manual_seed(args.eval_seed),
            "cpu",
        )
        oracle = fit("oracle", Labels(shape, feature), 4096, seed)
        reference = measure(oracle.query, points, args.repeats)
        for budget, method in itertools.product(args.budgets, args.methods):
            labels = Labels(shape, feature)
            row = {
                "schema": "neural-geometry-comparison-1",
                "shape": shape,
                "feature": feature,
                "seed": seed,
                "method": method,
                "access_tier": TIERS[method],
                "budget_bytes": budget,
                "provenance": provenance,
                "eval_seed": args.eval_seed,
                "eval_points": args.eval_points,
                "resolution": args.resolution,
                "surface_samples": args.surface_samples,
                "steps": args.steps,
                "batch": args.batch,
                "oracle_batch_ns": reference,
                "uniform_sha256": hashlib.sha256(points.numpy().tobytes()).hexdigest(),
            }
            field = None
            row["rss_before_fit_bytes"] = resident_bytes()
            start = perf_counter_ns()
            try:
                try:
                    field = fit(method, labels, budget, seed, args.steps, args.batch)
                finally:
                    row.update(
                        build_ns=perf_counter_ns() - start, fit_labels=labels.count
                    )
                row["rss_after_fit_bytes"] = resident_bytes()
                row.update(storage=field.storage(), metadata=field.metadata)
                times = (
                    reference
                    if method == "oracle"
                    else measure(field.query, points, args.repeats)
                )
                row["rss_after_query_bytes"] = resident_bytes()
                median = statistics.median(times)
                row.update(
                    query_batch_ns=times,
                    query_ns_per_point=median / len(points),
                    break_even_queries=break_even(
                        row["build_ns"],
                        statistics.median(reference),
                        median,
                        len(points),
                    ),
                )
                metrics = evaluate(field.query, config, "cpu")
                metrics.update(
                    geometry_metrics(field.query, config, "cpu", write_artifacts=False)
                )
                if metrics["mesh_status"] == "exported":
                    metrics["mesh_status"] = "extracted"
                json.dumps(metrics, allow_nan=False)
                row.update(status="ok", metrics=metrics)
            except Infeasible as exc:
                row.update(status="infeasible", reason=str(exc))
            except (ValueError, RuntimeError, FloatingPointError, MemoryError) as exc:
                row.update(status="error", reason=f"{type(exc).__name__}: {exc}")
            row["process_peak_rss_bytes"] = process_peak()
            yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--methods", nargs="+", choices=list(TIERS), default=list(TIERS)
    )
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=["sphere"])
    parser.add_argument("--features", nargs="+", type=float, default=[0.08])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--budgets", nargs="+", type=int, default=BUDGETS, help="byte ceilings"
    )
    for name, default in [
        ("eval-seed", 1000003),
        ("eval-points", 1024),
        ("steps", 100),
        ("batch", 512),
        ("resolution", 17),
        ("surface-samples", 1024),
        ("repeats", 5),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args(argv)
    if (
        min(
            args.steps,
            args.batch,
            args.eval_points,
            args.surface_samples,
            args.repeats,
            *args.budgets,
        )
        < 1
        or args.resolution < 2
        or any(not 0.005 <= f <= 0.25 for f in args.features)
        or any(not 0 <= s < 2**32 for s in [*args.seeds, args.eval_seed])
        or args.eval_seed in args.seeds
    ):
        parser.error(
            "invalid dimensions, feature or seeds (use independent uint32 evaluation seed)"
        )
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    with args.out.open("x", encoding="utf8") as stream:
        for row in records(args):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            failed |= row["status"] == "error"
    if failed:
        raise SystemExit("comparison errors recorded in output")


if __name__ == "__main__":
    main()
