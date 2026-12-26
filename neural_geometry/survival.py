"""Register, run and report a study of thin features in byte-budgeted fits.

register writes the design and source hashes, run fits every method and keeps every
row, and report summarises. Confirmation shapes need a frozen method: see
results/survival/PROTOCOL.md.
"""

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import minimize
from scipy.stats import spearmanr

from . import bounds as bnd
from . import thin_features as tf
from .adaptive_chebyshev import AdaptiveBounds
from .baselines import TIERS, Infeasible, fit
from .benchmark import fingerprint
from .provenance import git_revision, source_hashes

DEVELOPMENT_SEEDS = range(1000, 1020)
NEAR = 0.05


class Source:
    """Counted point labels. Fits never see the family, the width or the anchors."""

    def __init__(self, g):
        self.g, self.count = g, 0

    def __call__(self, points):
        self.count += len(points)
        return tf.thin_sdf(points.double(), self.g).float()


def _octree(f):
    bounds = bnd.OctreeBounds(*(x.numpy() for x in f.query.args))
    return bounds, 2 ** int(np.clip(bounds.depth.max(), 2, 5))


# method -> (cell bounds, cells per axis of the first level). Later levels halve the
# cells, so a first level aligned with the method's own grid keeps each in one patch.
BOUNDS = {
    "adaptive": lambda f: (AdaptiveBounds(f.query), 32),
    "chebyshev": lambda f: (tf.ChebyshevBounds(f.query.coeff), 32),
    "nearest": lambda f: (bnd.NearestBounds(f.query.args[0]), 2 * (f.metadata["resolution"] - 1)),
    "trilinear": lambda f: (bnd.TrilinearBounds(f.query.args[0]), f.metadata["resolution"] - 1),
    "octree": _octree,
    "mesh": lambda f: (bnd.mesh_bounds(f.query), 16),
    "rbf": lambda f: (bnd.RBFBounds(*(x.numpy() for x in f.query.args)), 16),
    "siren": lambda f: (bnd.siren_bounds(f.query), 32),
    "fourier": lambda f: (bnd.fourier_bounds(f.query), 32),
    "hash_grid": lambda f: (bnd.hash_grid_bounds(f.query), int(f.query.resolutions.max())),
}


def sampled_level(query, g, cells=96):
    """Merge level of cell-center samples. An estimate without any guarantee.

    The same number as tf.merge_level on point samples, found by bisecting the
    sorted samples and labelling the grid, which is much faster on a full grid.
    """
    axis = (2 * torch.arange(cells, dtype=torch.float64) + 1) / cells - 1
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    sheet = torch.stack((torch.zeros_like(y), y, z), -1).reshape(-1, 3)
    shift = torch.tensor([1.0, 0, 0], dtype=torch.float64)
    rows = max(1, 262_144 // cells**2)
    parts = [
        query(torch.cat([sheet + x * shift for x in part]).float())[:, 0]
        for part in axis.split(rows)
    ]
    value = torch.cat(parts).numpy().astype(float).reshape((cells,) * 3)
    if g["kind"] == "wall":
        value = -value
    ends = [
        tuple(np.clip(((p + 1) * cells / 2).astype(int), 0, cells - 1).T) for p in tf.anchors(g)
    ]
    levels = np.sort(value, axis=None)
    # Both ends must be in the set, and at the largest sample everything is joined.
    low = np.searchsorted(levels, max(value[e].min() for e in ends))
    high = len(levels) - 1
    while low < high:
        middle = (low + high) // 2
        label, _ = ndimage.label(value <= levels[middle])
        a, b = (set(label[e]) - {0} for e in ends)
        if a & b:
            high = middle
        else:
            low = middle + 1
    return float(levels[low]) - tf.SLACK


def sampled_verdict(query, g, cells=96):
    """What samples suggest: relative level and survived or lost, without proof."""
    ends = torch.from_numpy(np.concatenate(tf.anchors(g))).float()
    side = -1 if g["kind"] == "wall" else 1
    present = (side * query(ends) < 0).all().item()
    level = sampled_level(query, g, cells) / tf.true_level(g)
    return {
        "sampled_level": level,
        "estimate": "survived" if level > 0 and present else "lost",
    }


def cases(config):
    for family, index, width in itertools.product(
        config["families"], range(config["shapes"]), config["widths"] or [None]
    ):
        seed = config["seed"] + (index % len(DEVELOPMENT_SEEDS) if config["spread"] else 0)
        yield tf.thin_case(seed, family, index, width)


def register(config, frozen=None):
    development = set(config["families"]) <= set(tf.DEVELOPMENT_FAMILIES) and (
        config["seed"] in DEVELOPMENT_SEEDS
    )
    if config["spread"] and config["seed"] != DEVELOPMENT_SEEDS.start:
        raise ValueError("spread uses the whole development seed range")
    if not development and frozen is None:
        raise ValueError("confirmation shapes need a frozen method (--freeze and --sha256)")
    plan = {
        "schema": "thin-survival-1",
        "config": config,
        "frozen": frozen,
        "cases": list(cases(config)),
        "sources": source_hashes(),
    }
    return dict(plan, sha256=fingerprint(plan))


def free_bytes():
    """Physical memory available now, or None where it cannot be read."""
    if platform.system() == "Windows":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in ("total", "free", "a", "b", "c", "d", "e")
            ]

        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.free
    try:
        text = Path("/proc/meminfo").read_text()
        return int(text.split("MemAvailable:")[1].split()[0]) * 1024
    except (OSError, IndexError):
        return None


def out_of_memory(exc):
    return isinstance(exc, MemoryError) or "not enough memory" in str(exc)


def patient(work, tries=60, pause=20):
    """Repeat work while the machine is out of memory. That says nothing about a method."""
    for left in reversed(range(tries)):
        try:
            return work()
        except (MemoryError, RuntimeError) as exc:
            if not left or not out_of_memory(exc):
                raise
        sleep(pause)


def guarded(job, reserve):
    """Hold the next attempt until reserve bytes are free."""
    while reserve and (free_bytes() or reserve) < reserve:
        sleep(5)
    return patient(partial(attempt, job))


def attempt(job):
    g, method, budget, seed, config, digest = job
    torch.set_num_threads(1)
    points = torch.rand(
        config["points"], 3, generator=torch.Generator().manual_seed(g["eval_seed"] % 2**63)
    )
    points = points * 2 - 1
    row = {
        **{k: g[k] for k in ("geometry_id", "family", "kind", "width")},
        "manifest": digest,
        "method": method,
        "budget_bytes": budget,
        "seed": seed,
        "status": "error",
        "verdict": "lost",
        "certified": method in BOUNDS,
    }
    labels = Source(g)
    try:
        start = perf_counter_ns()
        try:
            field = fit(method, labels, budget, seed, config["steps"], config["batch"])
        finally:
            row.update(build_ns=perf_counter_ns() - start, fit_labels=labels.count)
        with torch.no_grad():
            truth = Source(g)(points)
            field.query(points[:1024])
            start = perf_counter_ns()
            field.query(points[:1024])
            row["query_1024_ns"] = perf_counter_ns() - start
            parts = [field.query(p) for p in points.split(8192)]
            error = torch.cat(parts) - truth
            near = truth.abs() < NEAR
            row.update(
                storage=field.storage()["total_bytes"],
                rms=error.square().mean().sqrt().item(),
                near_rms=error[near].square().mean().sqrt().item() if near.any() else None,
                max_error=error.abs().max().item(),
                sign_error=((error + truth < 0) != (truth < 0)).float().mean().item(),
            )
            if not math.isfinite(row["rms"]):
                raise FloatingPointError("nonfinite prediction")
            start = perf_counter_ns()
            if method in BOUNDS:
                bounds, base = BOUNDS[method](field)
                row.update(tf.survival(bounds, base, g, max_cells=config["max_cells"]))
                if row["verdict"] == "undecided":
                    row.update(sampled_verdict(field.query, g))
            else:
                row["verdict"] = "undecided"
                row.update(sampled_verdict(field.query, g))
            row["certify_ns"] = perf_counter_ns() - start
        row["status"] = "ok"
    except Infeasible as exc:
        row.update(status="infeasible", error=str(exc))
    except Exception as exc:  # noqa: BLE001 - every failed attempt stays in the record
        if out_of_memory(exc):
            raise
        row.update(error=f"{type(exc).__name__}: {exc}", verdict="lost")
    return row


def key(row):
    return row["geometry_id"], row["method"], row["budget_bytes"], row["seed"], row["width"]


def run(plan, out, processes, reserve=0):
    config = plan["config"]
    done = set()
    if out.exists():
        done = {key(json.loads(line)) for line in out.read_text().splitlines()}
    jobs = [
        (g, method, budget, seed, config, plan["sha256"])
        for g in plan["cases"]
        for method, budget, seed in itertools.product(
            config["methods"], config["budgets"], config["seeds"]
        )
        if (g["geometry_id"], method, budget, seed, g["width"]) not in done
    ]
    work = partial(guarded, reserve=reserve)
    with out.open("a", encoding="utf8") as stream:

        def save(rows):
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        if processes == 1:
            # In this process: a pool would hold a second copy of the libraries.
            save(map(work, jobs))
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(processes, maxtasksperchild=64) as pool:
                save(pool.imap_unordered(work, jobs))


def wilson(k, n, z=1.959964):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    middle = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, middle - half), min(1.0, middle + half)]


def half_width(widths, survived):
    """Width with 50% survival under a logistic curve in log width, or None."""
    x, y = np.log(np.asarray(widths, float)), np.asarray(survived, float)
    if y.min() == y.max():
        return None
    shift, scale = x.mean(), x.std()
    t = (x - shift) / scale

    def loss(p):
        s = p[0] + p[1] * t
        # A weak ridge keeps perfectly separated samples finite.
        return np.logaddexp(0, np.where(y > 0, -s, s)).sum() + 0.005 * p[1] ** 2

    a, b = minimize(loss, [0.0, 1.0]).x
    if b <= 0.05:
        return None
    middle = math.exp(shift - scale * a / b)
    # Outside the tested widths the curve would be an extrapolation.
    return middle if math.exp(x.min()) <= middle <= math.exp(x.max()) else None


def _safe_spearman(xs, ys):
    if len(xs) <= 2:
        return None
    stat = float(spearmanr(xs, ys).statistic)
    return stat if math.isfinite(stat) else None


def report(plan, rows, draws=1000):
    threshold = plan["config"]["threshold"]
    rng = np.random.default_rng(0)
    out = {
        "manifest": plan["sha256"],
        "threshold": threshold,
        "rows": len(rows),
        "groups": [],
    }
    order = lambda r: (r["budget_bytes"], r["method"])
    for (budget, method), group in itertools.groupby(sorted(rows, key=order), order):
        group = list(group)
        kept = np.array([r["verdict"] == "survived" for r in group])
        width = np.array([r["width"] for r in group])
        ok = [r for r in group if r["status"] == "ok"]
        passed = [r for r in ok if r["rms"] <= threshold]
        passed_lost = sum(r["verdict"] == "lost" for r in passed)
        near_vals = [r["near_rms"] for r in ok if r.get("near_rms") is not None]
        max_vals = [r["max_error"] for r in ok if r.get("max_error") is not None]
        shapes = sorted({r["geometry_id"] for r in group})
        members = [np.flatnonzero([r["geometry_id"] == s for r in group]) for s in shapes]
        curves = []
        for _ in range(draws if 0 < kept.sum() < len(kept) else 0):
            pick = np.concatenate([members[i] for i in rng.integers(0, len(shapes), len(shapes))])
            curves.append(half_width(width[pick], kept[pick]))
        found = [c for c in curves if c is not None]

        def cell(rs):
            ok_rs = [r for r in rs if r["status"] == "ok"]
            near_rs = [r["near_rms"] for r in ok_rs if r.get("near_rms") is not None]
            max_rs = [r["max_error"] for r in ok_rs if r.get("max_error") is not None]
            return {
                "n": len(rs),
                **{v: sum(r["verdict"] == v for r in rs) for v in ("survived", "lost", "undecided")},
                "survival_ci95": wilson(sum(r["verdict"] == "survived" for r in rs), len(rs)),
                "mean_rms": float(np.mean([r["rms"] for r in ok_rs])) if ok_rs else None,
                "mean_near_rms": float(np.mean(near_rs)) if near_rs else None,
                "mean_max_error": float(np.mean(max_rs)) if max_rs else None,
            }

        out["groups"].append(
            {
                "method": method,
                "budget_bytes": budget,
                "certified": group[0]["certified"],
                "status": {s: sum(r["status"] == s for r in group) for s in ("ok", "infeasible", "error")},
                **cell(group),
                "median_near_rms": float(np.median(near_vals)) if near_vals else None,
                "worst_max_error": float(np.max(max_vals)) if max_vals else None,
                "passed_rms": len(passed),
                "passed_rms_but_lost": passed_lost,
                "passed_rms_lost_share": (passed_lost / len(passed)) if passed else None,
                "half_width": half_width(width, kept) if len(group) > 1 else None,
                "half_width_ci95": np.percentile(found, [2.5, 97.5]).tolist()
                if draws and len(found) >= 0.95 * draws
                else None,
                "by_family": {
                    f: cell([r for r in group if r["family"] == f])
                    for f in sorted({r["family"] for r in group})
                },
                "by_width": {
                    f"{w:g}": cell([r for r in group if r["width"] == w])
                    for w in sorted(set(width.tolist()))
                }
                if plan["config"]["widths"]
                else None,
            }
        )
    certified = [g for g in out["groups"] if g["certified"] and g["mean_rms"] is not None]
    if len(certified) > 2:
        rate = [g["survived"] / g["n"] for g in certified]
        out["rms_survival_spearman"] = _safe_spearman([g["mean_rms"] for g in certified], rate)
        near_g = [g for g in certified if g["mean_near_rms"] is not None]
        out["near_rms_survival_spearman"] = _safe_spearman(
            [g["mean_near_rms"] for g in near_g], [g["survived"] / g["n"] for g in near_g]
        )
        max_g = [g for g in certified if g["mean_max_error"] is not None]
        out["max_error_survival_spearman"] = _safe_spearman(
            [g["mean_max_error"] for g in max_g], [g["survived"] / g["n"] for g in max_g]
        )
    return out


def plot_report(summary, output, budget=None, threshold=None):
    """Save a plain two-panel matplotlib figure of survival vs width and vs RMS."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = summary.get("groups", [])
    if not groups:
        raise ValueError("summary has no groups to plot")
    budgets = sorted({g["budget_bytes"] for g in groups})
    chosen_budget = budgets[-1] if budget is None else int(budget)
    selected = [g for g in groups if g["budget_bytes"] == chosen_budget]
    if not selected:
        raise ValueError(f"no groups found for budget {chosen_budget}")
    selected.sort(key=lambda g: (-(g["survived"] / g["n"]) if g["n"] else 0.0, g["method"]))

    thresh = summary.get("threshold", 0.05) if threshold is None else float(threshold)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    has_grid = any(g.get("by_width") for g in selected)
    if has_grid:
        for g in selected:
            by_w = g.get("by_width") or {}
            if not by_w:
                continue
            items = sorted((float(k), v) for k, v in by_w.items() if v["n"] > 0)
            if not items:
                continue
            ws = np.array([w for w, _ in items], dtype=float)
            rates = np.array([v["survived"] / v["n"] for _, v in items], dtype=float)
            lo = np.array([v["survival_ci95"][0] for _, v in items], dtype=float)
            hi = np.array([v["survival_ci95"][1] for _, v in items], dtype=float)
            yerr = np.vstack((np.maximum(0.0, rates - lo), np.maximum(0.0, hi - rates)))
            ax_left.errorbar(
                ws, rates, yerr=yerr, marker="o", markersize=4, capsize=2, linewidth=1.2,
                label=g["method"],
            )
        ax_left.set_xscale("log")
        ax_left.axhline(0.5, color="0.5", linestyle="--", linewidth=0.8)
        ax_left.set_xlabel("Feature width (log scale)")
        ax_left.set_ylabel("Certified survival rate")
        ax_left.set_ylim(-0.05, 1.05)
        ax_left.set_title(f"Survival vs width ({chosen_budget:,} B)")
        ax_left.grid(True, linestyle=":", alpha=0.5)
        ax_left.legend(fontsize=7, loc="best", frameon=False)
    else:
        ys = np.arange(len(selected))
        rates = np.array([g["survived"] / g["n"] if g["n"] else 0.0 for g in selected])
        lo = np.array([g["survival_ci95"][0] if g["survival_ci95"] else 0.0 for g in selected])
        hi = np.array([g["survival_ci95"][1] if g["survival_ci95"] else 0.0 for g in selected])
        xerr = np.vstack((np.maximum(0.0, rates - lo), np.maximum(0.0, hi - rates)))
        ax_left.errorbar(rates, ys, xerr=xerr, fmt="o", capsize=3, color="C0")
        ax_left.set_yticks(ys)
        ax_left.set_yticklabels([g["method"] for g in selected])
        ax_left.invert_yaxis()
        ax_left.set_xlim(-0.05, 1.05)
        ax_left.set_xlabel("Certified survival rate (Wilson 95% CI)")
        ax_left.set_title(f"Overall survival ({chosen_budget:,} B)")
        ax_left.grid(True, axis="x", linestyle=":", alpha=0.5)

    valid_rms = [
        g for g in selected if g.get("mean_rms") is not None and g["mean_rms"] > 0 and g["n"] > 0
    ]
    if valid_rms:
        xs = np.array([g["mean_rms"] for g in valid_rms], dtype=float)
        ys = np.array([g["survived"] / g["n"] for g in valid_rms], dtype=float)
        ax_right.scatter(xs, ys, s=36, color="C0")
        for g, x, y in zip(valid_rms, xs, ys):
            ax_right.annotate(
                g["method"], (x, y), xytext=(4, 2), textcoords="offset points", fontsize=8
            )
        ax_right.set_xscale("log")
        ax_right.axvline(thresh, color="0.4", linestyle="--", linewidth=0.9, label=f"RMS = {thresh:g}")
        ax_right.legend(fontsize=8, frameon=False, loc="best")
    rho = summary.get("rms_survival_spearman")
    rho_text = f" (Spearman r = {rho:.2f})" if rho is not None else ""
    ax_right.set_xlabel("Mean uniform RMS (log scale)")
    ax_right.set_ylabel("Certified survival rate")
    ax_right.set_ylim(-0.05, 1.05)
    ax_right.set_title(f"RMS vs certified survival{rho_text}")
    ax_right.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    reg = commands.add_parser("register")
    reg.add_argument("--families", nargs="+", choices=tf.FAMILIES, default=list(tf.DEVELOPMENT_FAMILIES))
    reg.add_argument("--methods", nargs="+", choices=sorted(set(TIERS) - {"oracle"}), default=sorted(BOUNDS))
    reg.add_argument("--widths", nargs="*", type=float, default=[], help="empty draws one width per shape")
    reg.add_argument("--budgets", nargs="+", type=int, default=[65536])
    reg.add_argument("--seeds", nargs="+", type=int, default=[0], help="fit seeds")
    reg.add_argument("--seed", type=int, default=1000, help="shape seed")
    reg.add_argument("--spread", action="store_true", help="cycle through seeds 1000 to 1019")
    reg.add_argument("--threshold", type=float, default=0.05)
    reg.add_argument("--freeze", type=Path)
    reg.add_argument("--sha256")
    for name, default in {"shapes": 5, "points": 16384, "steps": 100, "batch": 128, "max-cells": 1_500_000}.items():
        reg.add_argument("--" + name, type=int, default=default)
    go = commands.add_parser("run")
    go.add_argument("--processes", type=int, default=2)
    go.add_argument("--reserve-mb", type=int, default=0, help="wait while less memory is free")
    rep = commands.add_parser("report")
    rep.add_argument("--figure", type=Path, default=None, help="optional figure path (defaults to directory/survival.png)")
    rep.add_argument("--no-figure", action="store_true", help="skip writing the matplotlib figure")
    for sub in (reg, go, rep):
        sub.add_argument("directory", type=Path)
    args = vars(parser.parse_args(argv))
    root, action = args.pop("directory"), args.pop("action")
    path = root / "manifest.json"
    if action == "register":
        freeze, digest = args.pop("freeze"), args.pop("sha256")
        frozen = None
        if freeze:
            raw = freeze.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                parser.error("freeze does not match --sha256")
            frozen = json.loads(raw)
            if frozen["sources"] != source_hashes():
                parser.error("package sources differ from the freeze")
            if not set(args["methods"]) <= set(frozen["methods"]):
                parser.error("method is not part of the freeze")
        plan = register(args, frozen)
        root.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as stream:
            json.dump(plan, stream, allow_nan=False, indent=1)
        print(plan["sha256"], len(plan["cases"]), "shapes")
        return
    plan = json.loads(path.read_text(encoding="utf8"))
    if action == "run":
        if plan != register(plan["config"], plan["frozen"]):
            parser.error("manifest or source changed")
        run(plan, root / "attempts.jsonl", args["processes"], args["reserve_mb"] * 2**20)
    rows = [json.loads(x) for x in (root / "attempts.jsonl").read_text(encoding="utf8").splitlines()]
    summary = dict(
        report(plan, rows),
        git=git_revision(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False), encoding="utf8")
    if action == "report" and not args.get("no_figure") and summary["groups"]:
        fig_path = args.get("figure") or (root / "survival.png")
        plot_report(summary, fig_path)


if __name__ == "__main__":
    main()
