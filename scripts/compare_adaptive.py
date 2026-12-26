"""Compare adaptive and global Chebyshev fields on development geometries.

    python -m scripts.compare_adaptive accuracy runs/adaptive
    python -m scripts.compare_adaptive ablation runs/adaptive
    python -m scripts.compare_adaptive survival runs/adaptive
    python -m scripts.compare_adaptive timing runs/adaptive
    python -m scripts.compare_adaptive report runs/adaptive

Long runs split by geometry with --shard i/n; every shard appends JSON lines to its
own file and skips what that file already holds. Only seeds 1000-1019 and the
development families are allowed here.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.fft import dctn

from neural_geometry import adaptive_chebyshev as codec
from neural_geometry import benchmark, thin_features
from neural_geometry.adaptive_chebyshev import AdaptiveBounds, AdaptiveField
from neural_geometry.baselines import fit, lattice
from neural_geometry.chebyshev import ChebyshevField

METHODS = ("chebyshev", "adaptive")
# What each ingredient contributes. All but the first two are for study only.
ABLATIONS = METHODS + (
    "global_coded",  # one polynomial, quantised and entropy coded
    "uniform_coded",  # equal cells with the full coder
    "tree_float32",  # adaptive cells with plain float32 coefficients
    "labels_15625",  # adaptive, limited to the labels of the 25^3 interpolant
    "labels_125000",
)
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


def global_coded(labels, available, n):
    """Interpolant with n^3 coefficients, one step, coded by degree shell."""
    nodes = torch.cos(torch.pi * (torch.arange(n) + 0.5) / n)
    values = labels(lattice(nodes)).reshape(n, n, n).double().numpy()
    coeff = dctn(values, type=2) / n**3
    coeff[0] /= 2
    coeff[:, 0] /= 2
    coeff[:, :, 0] /= 2
    index = np.indices(coeff.shape).reshape(3, -1)
    # A unit step in every coefficient then costs the same mean squared error.
    scale = 2 ** (0.5 * (index > 0).sum(0))
    context = np.minimum(np.linalg.norm(index, axis=0).astype(int), 60)
    low, high, best = -26.0, 0.0, None
    for _ in range(14):
        step = 2 ** ((low + high) / 2) * scale
        size = np.abs(coeff.ravel()) / step
        value = (np.sign(coeff.ravel()) * np.floor(size + 0.4)).astype(np.int64)
        symbol = np.clip(value, -codec.LIMIT, codec.LIMIT)
        escaped = np.abs(value[np.abs(symbol) == codec.LIMIT]) - codec.LIMIT
        extra = sum(len(codec.varint_bytes(int(v))) for v in escaped)
        count = np.zeros((61, 2 * codec.LIMIT + 1), np.int64)
        np.add.at(count, (context, symbol + codec.LIMIT), 1)
        freq = np.stack([codec.frequencies(codec.fit_model(c)) for c in count])
        data = codec.rans_encode([(context, symbol + codec.LIMIT)], freq, 64)
        total = len(data) + extra + 3 * len(freq) + 12
        if total <= available:
            high = (low + high) / 2
            best = (value * step).reshape(coeff.shape).astype(np.float32), total
        else:
            low = (low + high) / 2
    return ChebyshevField(best[0]), best[1]


def uniform_coded(labels, available, depth):
    """Every cell split down to one depth, with the coder of the full method."""
    s = codec.Settings()
    tree = codec.Tree(labels, s)
    restrict = codec.restriction(s.degree)
    low, high, best = -26.0, 0.0, None
    for _ in range(14):
        step = 2 ** ((low + high) / 2)
        index, base, levels = np.zeros(1, np.int64), 0.0, []
        for d in range(depth + 1):
            store = tree.levels[d]
            fine = store["fine"][index]
            scale = (step * 2 ** (s.growth * d) * 0.5**fine)[:, None]
            offset = (store["exact"][index] - base) / scale
            size = np.floor(np.abs(offset) + s.rounding)
            values = (np.sign(offset) * size).astype(np.int64)
            levels.append((values, np.full(len(index), d < depth), fine))
            if d < depth:
                built = base + values * scale
                base = np.einsum("ni,kij->nkj", built, restrict)
                base = base.reshape(-1, built.shape[1])
                index = (tree.children(d, index)[:, None] + np.arange(8)).ravel()
        blob = codec.encode(levels, s.degree, step, s.growth)
        if len(blob) <= available:
            high, best = (low + high) / 2, blob
        else:
            low = (low + high) / 2
    return None if best is None else (AdaptiveField(best), len(best))


def tree_float32(labels, available, degree):
    """Best-first splits; a leaf stores float32 coefficients, a node one flag bit."""
    s = codec.Settings(degree=degree, samples=degree + 2)
    tree = codec.Tree(labels, s)
    width = tree.design.shape[1]

    def error(depth, index):
        store = tree.levels[depth]
        miss = store["label"][index] - store["exact"][index] @ tree.design.T
        return 0.125**depth * (miss**2 * store["weight"][index]).sum(1)

    leaves = {(0, 0): error(0, np.zeros(1, np.int64))[0]}
    size = lambda n: 4 * width * n + (8 * n // 7 + 7) // 8
    while size(len(leaves) + 7) <= available:
        depth, i = max((k for k in leaves if k[0] < s.max_depth), key=leaves.get)
        del leaves[depth, i]
        first = tree.children(depth, np.array([i]))[0]
        inside = np.arange(first, first + 8)
        leaves.update(zip([(depth + 1, j) for j in inside], error(depth + 1, inside)))
    table = {}
    for depth, i in leaves:
        cell = tuple(tree.levels[depth]["cells"][i])
        table[depth, cell] = tree.levels[depth]["exact"][i].astype(np.float32)

    def query(x):
        unit = (x.numpy().astype(float) + 1) / 2
        out = np.zeros(len(x), np.float32)
        for depth in {d for d, _ in table}:
            cells = np.clip((unit * 2**depth).astype(int), 0, 2**depth - 1)
            keys, where = np.unique(cells, axis=0, return_inverse=True)
            rows = [table.get((depth, tuple(k))) for k in keys]
            held = np.array([r is not None for r in rows])
            stack = np.stack([np.zeros(width, np.float32) if r is None else r for r in rows])
            where = where.reshape(-1)
            chosen = np.flatnonzero(held[where])
            local = 2 * (unit[chosen] * 2**depth - cells[chosen]) - 1
            basis = codec.design(local, degree)
            out[chosen] = (basis * stack[where[chosen]]).sum(1)
        return torch.from_numpy(out)[:, None]

    return query, size(len(leaves))


def capped(labels, available, limit):
    """Adaptive fit with a label limit. Few labels favour small stencils."""
    settings = {
        15625: codec.Settings(degree=3, samples=5, border=0, min_depth=1, max_labels=15625),
        125000: codec.Settings(degree=4, samples=6, max_labels=125000),
    }[limit]
    blob = codec.compress(labels, available, settings)
    return AdaptiveField(blob), len(blob)


# Sizes tried for the ablations; the report keeps the one with the lowest RMS,
# which favours the ablation over the full method.
CHOICES = {
    "global_coded": (global_coded, (33, 49, 65, 81, 97)),
    "uniform_coded": (uniform_coded, (3, 4)),
    "tree_float32": (tree_float32, (3, 5)),
    "labels_15625": (capped, (15625,)),
    "labels_125000": (capped, (125000,)),
}


def variants(method, labels, budget):
    """Yields (name, query, bytes, labels used) for one method."""
    if method in METHODS:
        model = fit(method, labels, budget, 0)
        yield method, model.query, model.storage()["total_bytes"], labels.count
        return
    build, options = CHOICES[method]
    for option in options:
        labels.count = 0
        found = build(labels, budget - 128, option)
        if found:
            yield f"{method}:{option}", found[0], found[1] + 21, labels.count


def ablation(args):
    families = benchmark.FAMILIES + thin_features.DEVELOPMENT_FAMILIES
    for seed in SEEDS[: args.geometries]:
        for family in families:
            for method in args.methods or ABLATIONS:

                def job(seed=seed, family=family, method=method):
                    g = geometry(seed, family, 0, args.thin_width)
                    generator = torch.Generator().manual_seed(g["eval_seed"])
                    p = torch.rand(args.points, 3, generator=generator) * 2 - 1
                    truth = Source(g)(p)
                    near = truth.abs()[:, 0] < 0.05
                    rows = []
                    for name, query, size, used in variants(method, Source(g), args.budget):
                        error = (query(p) - truth).abs()[:, 0].double()
                        rows.append(
                            {
                                "name": name,
                                "rms": error.square().mean().sqrt().item(),
                                "near_rms": error[near].square().mean().sqrt().item(),
                                "near_max": error[near].max().item(),
                                "max": error.max().item(),
                                "bytes": size,
                                "fit_labels": used,
                            }
                        )
                    return {"rows": rows}

                yield [seed, family, method, args.budget], job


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
                for method in args.methods or METHODS:

                    def job(seed=seed, width=width, family=family, method=method):
                        g = geometry(seed, family, 0, width)
                        model = fit(method, Source(g), args.budget, 0)
                        if method == "adaptive":
                            bounds = AdaptiveBounds(model.query)
                        else:
                            bounds = thin_features.ChebyshevBounds(model.query.coeff)
                        start = perf_counter()
                        # Stop at a certain sign: the exact level is not needed.
                        found = thin_features.survival(
                            bounds, 32, g, np.inf, max_cells=args.max_cells
                        )
                        return dict(found, seconds=perf_counter() - start)

                    yield [seed, family, width, method, args.budget], job


def timing(args):
    """Interleaved query times in ns per point and decoding times in ms, one thread."""
    torch.set_num_threads(1)

    def spread(times, scale):
        low, middle, high = np.percentile(times, [25, 50, 75]) * scale
        return [round(float(v), 3) for v in (low, middle, high, min(times) * scale)]

    def clock(calls, unit):
        times = {name: [] for name in calls}
        for _ in range(args.repeats):
            for name, call in calls.items():
                start = perf_counter()
                call()
                times[name].append(perf_counter() - start)
        return {name: spread(t, unit) for name, t in times.items()}

    def plain(blob):
        """Decode, and later evaluate, without the compiled kernel."""
        native, codec._native = codec._native, None
        try:
            return AdaptiveField(blob)
        finally:
            codec._native = native

    # The torus uses cells of degree 5, the periodic field cells of degree 8.
    for family in ("torus", "periodic"):

        def job(family=family):
            g = geometry(1000, family)
            blob = codec.compress(Source(g), args.budget - 128)
            fields = {
                "chebyshev": fit("chebyshev", Source(g), args.budget, 0).query,
                "adaptive": AdaptiveField(blob),
                "adaptive_numpy": plain(blob),
            }
            out = {"kernel": codec._native is not None, "resident_bytes": {}}
            for name in ("adaptive", "adaptive_numpy"):
                out["resident_bytes"][name] = fields[name].resident_bytes
            for batch in (1, 1024, 65536):
                generator = torch.Generator().manual_seed(batch)
                p = torch.rand(batch, 3, generator=generator) * 2 - 1
                calls = {name: partial(query, p) for name, query in fields.items()}
                out[f"query_ns_{batch}"] = clock(calls, 1e9 / batch)
            out["decode_ms"] = clock(
                {"adaptive": partial(AdaptiveField, blob), "adaptive_numpy": partial(plain, blob)},
                1e3,
            )
            return out

        yield [family, args.budget, args.repeats], job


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
    best = {}
    for r in load(directory, "ablation"):
        seed, family, method, budget = r["key"]
        if r["rows"]:
            row = min(r["rows"], key=lambda v: v["rms"])
            best.setdefault((budget, family), {}).setdefault(method, []).append(row)
    if best:
        print("Ablation: mean RMS / largest error / median bytes / median labels")
    for (budget, family), methods in sorted(best.items()):
        for method in (m for m in ABLATIONS if m in methods):
            v = methods[method]
            middle = [int(np.median([x[k] for x in v])) for k in ("bytes", "fit_labels")]
            print(
                f"{budget} {family:13s} {method:14s} n={len(v)}",
                f"{np.mean([x['rms'] for x in v]):.2e} {max(x['max'] for x in v):.2e}",
                *middle,
                sorted({x["name"].partition(":")[2] for x in v}),
            )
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
        print("timing, 25/50/75% and minimum:", json.dumps(r))


ACTIONS = {
    "accuracy": accuracy,
    "ablation": ablation,
    "survival": survival,
    "timing": timing,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=[*ACTIONS, "report"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget", type=int, default=65536)
    parser.add_argument("--geometries", type=int, default=5)
    parser.add_argument("--points", type=int, default=50000)
    parser.add_argument("--widths", type=float, nargs="+", default=WIDTHS)
    parser.add_argument("--methods", nargs="+", choices=ABLATIONS)
    parser.add_argument("--thin-width", type=float, default=0.08)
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
        for i, (key, job) in enumerate(ACTIONS[args.action](args)):
            if i % parts == part and json.dumps(key) not in done:
                print(json.dumps(dict(key=key, **job())), file=stream, flush=True)


if __name__ == "__main__":
    main()
