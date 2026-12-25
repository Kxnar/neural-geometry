"""Compare adaptive and global Chebyshev fields on development geometries.

    python -m scripts.compare_adaptive accuracy runs/adaptive
    python -m scripts.compare_adaptive survival runs/adaptive
    python -m scripts.compare_adaptive timing runs/adaptive
    python -m scripts.compare_adaptive report runs/adaptive

Long runs split by geometry with --shard i/n; every shard appends JSON lines to its
own file and skips what that file already holds. Only seeds 1000-1019 and the
development families are allowed here.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from neural_geometry import benchmark, thin_features
from neural_geometry.adaptive_chebyshev import AdaptiveBounds, AdaptiveField
from neural_geometry.baselines import fit

METHODS = ("chebyshev", "adaptive")
WIDTHS = (0.01, 0.014, 0.02, 0.028, 0.04, 0.057, 0.08, 0.113, 0.16)
SEEDS = range(1000, 1020)


class Source:
    """Counting labels, evaluated in double precision and rounded to float32."""

    def __init__(self, g):
        self.g, self.count = g, 0

    def __call__(self, p):
        self.count += len(p)
        thin = self.g["family"] in thin_features.FAMILIES
        exact = thin_features.thin_sdf if thin else benchmark.field
        return exact(p.double(), self.g).float()


def geometry(seed, family, index=0, width=None):
    if seed not in SEEDS:
        raise ValueError("development seeds only")
    if family in thin_features.DEVELOPMENT_FAMILIES:
        return thin_features.thin_case(seed, family, index, width)
    if family in benchmark.FAMILIES:
        return benchmark.case(seed, family, index)
    raise ValueError("development families only")


def seam_jump(field, count=20000):
    """Largest and RMS jump of the field across sampled leaf faces."""
    if not isinstance(field, AdaptiveField):
        return [0.0, 0.0]
    rng = np.random.default_rng(0)
    leaf = rng.choice(np.flatnonzero(field.link < 0), count)
    side = 2.0 ** (1 - field.depth[leaf].astype(float))
    p = (field.cell[leaf] + rng.random((count, 3))) * side[:, None] - 1
    axis = rng.integers(0, 3, count)
    rows = np.arange(count)
    face = (field.cell[leaf, axis] + 1) * side - 1
    pair = []
    for step in (-1e-6, 1e-6):
        p[rows, axis] = face + step
        pair.append(field(torch.from_numpy(p[face < 1])).numpy())
    jump = np.abs(pair[0] - pair[1])
    return [float(jump.max()), float(np.sqrt((jump**2).mean()))]


def accuracy(args):
    families = benchmark.FAMILIES + thin_features.DEVELOPMENT_FAMILIES
    for seed in SEEDS[: args.geometries]:
        for family in families:
            g = geometry(seed, family)
            generator = torch.Generator().manual_seed(g["eval_seed"])
            p = torch.rand(args.points, 3, generator=generator) * 2 - 1
            truth = Source(g)(p)
            near = truth.abs()[:, 0] < 0.05
            for method in METHODS:

                def job(g=g, p=p, truth=truth, near=near, method=method):
                    labels = Source(g)
                    start = perf_counter()
                    model = fit(method, labels, args.budget, 0)
                    build = perf_counter() - start
                    error = (model.query(p) - truth).abs()[:, 0].double()
                    jump = seam_jump(model.query)
                    return {
                        "rms": error.square().mean().sqrt().item(),
                        "near_rms": error[near].square().mean().sqrt().item(),
                        "near_max": error[near].max().item(),
                        "max": error.max().item(),
                        "seam_max": jump[0],
                        "seam_rms": jump[1],
                        "resident_bytes": getattr(
                            model.query, "resident_bytes", model.payload_bytes
                        ),
                        "leaves": getattr(model.query, "leaves", 1),
                        "build_seconds": build,
                        "fit_labels": labels.count,
                        **model.storage(),
                    }

                yield [seed, family, method, args.budget], job


def survival(args):
    for seed in SEEDS[: args.geometries]:
        for width in sorted(args.widths, reverse=True):
            for family in thin_features.DEVELOPMENT_FAMILIES:
                for method in args.methods:

                    def job(seed=seed, width=width, family=family, method=method):
                        g = geometry(seed, family, 0, width)
                        model = fit(method, Source(g), args.budget, 0)
                        if method == "adaptive":
                            bounds = AdaptiveBounds(model.query)
                        else:
                            bounds = thin_features.ChebyshevBounds(model.query.args[0])
                        start = perf_counter()
                        # Stop at a certain sign: the exact level is not needed.
                        found = thin_features.survival(
                            bounds, 32, g, np.inf, max_cells=args.max_cells
                        )
                        return dict(found, seconds=perf_counter() - start)

                    yield [seed, family, width, method, args.budget], job


def timing(args):
    """Interleaved query times on one thread, in microseconds per point."""
    torch.set_num_threads(1)
    g = geometry(1000, "torus")
    models = {m: fit(m, Source(g), args.budget, 0).query for m in METHODS}

    def job():
        out = {}
        for batch in (1, 1024, 65536):
            p = torch.rand(batch, 3, generator=torch.Generator().manual_seed(batch)) * 2 - 1
            times = {m: [] for m in METHODS}
            for _ in range(args.repeats):
                for method, query in models.items():
                    start = perf_counter()
                    query(p)
                    times[method].append((perf_counter() - start) / batch * 1e6)
            for method, t in times.items():
                quarter = np.percentile(t, [25, 50, 75])
                out[f"{method}_{batch}"] = [float(v) for v in (*quarter, min(t))]
        return out

    yield ["torus", args.budget, args.repeats], job


def load(directory, action):
    return [
        json.loads(line)
        for path in sorted(directory.glob(f"{action}-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def bootstrap(log_ratio, draws=10000):
    """Geometric mean ratio with a 95% percentile interval over geometries."""
    x = np.asarray(log_ratio)
    pick = np.random.default_rng(0).integers(0, len(x), (draws, len(x)))
    low, high = np.percentile(x[pick].mean(1), [2.5, 97.5])
    return [float(np.exp(v)) for v in (x.mean(), low, high)]


def report(directory):
    rows = {}
    for r in load(directory, "accuracy"):
        seed, family, method, budget = r["key"]
        rows.setdefault((budget, family), {}).setdefault(seed, {})[method] = r
    print("Ratios adaptive / chebyshev: geometric mean [95% bootstrap over geometries]")
    for (budget, family), seeds in sorted(rows.items()):
        pairs = [s for s in seeds.values() if len(s) == 2]
        cells = []
        for metric in ("rms", "near_rms", "near_max", "max"):
            ratio = [np.log(s["adaptive"][metric] / s["chebyshev"][metric]) for s in pairs]
            cells.append("{:.4f} [{:.4f}, {:.4f}]".format(*bootstrap(ratio)))
        mean = [np.mean([s[m]["rms"] for s in pairs]) for m in METHODS]
        print(f"{budget} {family:13s} n={len(pairs)} rms {mean[0]:.2e} -> {mean[1]:.2e} |", " | ".join(cells))
    table = {}
    for r in load(directory, "survival"):
        seed, family, width, method, budget = r["key"]
        table.setdefault((budget, family, method), {}).setdefault(width, []).append(r["verdict"])
    print("Certified verdicts per width: survived/undecided/lost")
    for key, widths in sorted(table.items()):
        cells = [
            f"{w}: " + "/".join(str(v.count(k)) for k in ("survived", "undecided", "lost"))
            for w, v in sorted(widths.items())
        ]
        print(*key, "|", "  ".join(cells))
    for r in load(directory, "timing"):
        print("timing, us per point, 25/50/75% and minimum:", json.dumps(r))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["accuracy", "survival", "timing", "report"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget", type=int, default=65536)
    parser.add_argument("--geometries", type=int, default=5)
    parser.add_argument("--points", type=int, default=50000)
    parser.add_argument("--widths", type=float, nargs="+", default=WIDTHS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--max-cells", type=int, default=1_500_000)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args(argv)
    if args.action == "report":
        return report(args.directory)
    torch.set_num_threads(1)
    args.directory.mkdir(parents=True, exist_ok=True)
    part, parts = map(int, args.shard.split("/"))
    done = {json.dumps(r["key"]) for r in load(args.directory, args.action)}
    path = args.directory / f"{args.action}-{part}of{parts}.jsonl"
    with torch.no_grad(), path.open("a") as stream:
        jobs = {"accuracy": accuracy, "survival": survival, "timing": timing}[args.action]
        for i, (key, job) in enumerate(jobs(args)):
            if i // 2 % parts == part and json.dumps(key) not in done:
                print(json.dumps(dict(key=key, **job())), file=stream, flush=True)


if __name__ == "__main__":
    main()
