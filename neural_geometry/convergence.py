"""One-factor CPU convergence experiments for depth-two SIRENs."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.optimize import least_squares

from .baselines import Fitted, Labels, fit
from .geometry import SHAPES, sdf
from .models import Field
from .provenance import git_revision, source_hashes

AXES = {"samples": int, "width": int, "steps": int, "precision": int, "feature": float}
MARGIN = 1e-4


def errors(delta):
    absolute = delta.detach().double().abs().flatten()
    if not torch.isfinite(absolute).all():
        raise FloatingPointError("nonfinite field errors")
    return {
        "l1": absolute.mean().item(),
        "rms": absolute.square().mean().sqrt().item(),
        "observed_max": absolute.max().item(),
        "p95": absolute.quantile(0.95).item(),
        "p99": absolute.quantile(0.99).item(),
    }


def smooth(points, shape, feature, margin=MARGIN):
    """Conservatively omit neighborhoods of analytic medial sets and corners."""
    if shape == "sphere":
        return points.norm(dim=1) > margin
    if shape == "torus":
        radial = points[:, :2].norm(dim=1)
        return (radial > margin) & (
            (radial - 0.55).square() + points[:, 2].square() > margin**2
        )
    if shape == "double_sphere":
        folded = points.abs() - points.new_tensor([0.3 + feature / 2, 0, 0])
        return (points[:, 0].abs() > margin) & (folded.norm(dim=1) > margin)
    if shape != "thin_box":
        raise ValueError(shape)
    q = points.abs() - points.new_tensor([0.6, 0.6, feature])
    top, indices = q.topk(2, dim=1)
    unique = (top[:, 0] - top[:, 1] > 2 * margin) & (
        points.abs().gather(1, indices)[:, 0] > margin
    )
    return (top[:, 0] > margin) | unique


def gradient_norm(values, points, train=False):
    (grad,) = torch.autograd.grad(values.sum(), points, create_graph=train)
    return grad.norm(dim=1)


def diagnostics(query, points, shape, feature):
    x = points[smooth(points, shape, feature)].detach().requires_grad_()
    result = {"excluded": len(points) - len(x), "retained": len(x), "margin": MARGIN}
    if len(x):
        norms = gradient_norm(query(x), x)
        result.update(observed_lipschitz=norms.max().item(), eikonal=errors(norms - 1))
    return result


def solve(x, y, floor):
    # Normalize both axes for conditioning. Fit in absolute error units.
    scale = y.max()
    t = np.log(x / x[0])

    def residual(p):
        return p[0] * np.exp(-p[1] * t) + (p[2] if floor else 0) - y / scale

    result = least_squares(
        residual,
        [1.0, 1.0, 0.01] if floor else [1.0, 1.0],
        bounds=(0, np.inf),
        max_nfev=1000,
    )
    if not result.success:
        raise ValueError(result.message)
    p = result.x
    params = {"amplitude": p[0] * scale, "exponent": p[1]}
    if floor:
        params["floor"] = p[2] * scale
    residuals = result.fun * scale
    total = ((y - y.mean()) ** 2).sum()
    condition = np.linalg.cond(result.jac)
    return {
        "parameters": params,
        "residuals": residuals.tolist(),
        "rmse": np.sqrt(np.mean(residuals**2)),
        "r2": 1 - (residuals**2).sum() / total if total else None,
        "jacobian_condition": condition if np.isfinite(condition) else None,
        "weakly_identified": bool(condition > 1e8 or p.min() < 1e-6),
    }


def rate(levels, curves, floor, bootstrap, seed):
    """Rows are paired seed trajectories. Resample whole rows."""
    x = np.asarray(levels, dtype=float)
    data = np.asarray(curves, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != len(x)
        or not len(data)
        or not np.isfinite(data).all()
        or (data < 0).any()
        or not np.isfinite(x).all()
        or (x <= 0).any()
        or (np.diff(x) <= 0).any()
    ):
        raise ValueError("expected increasing positive levels and finite error curves")
    y = data.mean(axis=0)
    row = {
        "levels": x.tolist(),
        "means": y.tolist(),
        "seeds": len(data),
        "model": "floor" if floor else "power",
        "increases": int((np.diff(y) > 0).sum()),
        "ci95": None,
        "bootstrap_successes": 0,
    }
    if len(x) < 3 + int(floor):
        return dict(row, status="insufficient_levels")
    if np.ptp(y) == 0:
        return dict(row, status="constant")
    try:
        row.update(solve(x, y, floor))
    except (ValueError, np.linalg.LinAlgError):
        return dict(row, status="fit_failed")
    if len(data) > 1 and bootstrap:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(bootstrap):
            sample = data[rng.integers(len(data), size=len(data))].mean(axis=0)
            if not np.ptp(sample):
                continue
            try:
                draws.append(solve(x, sample, floor)["parameters"])
            except (ValueError, np.linalg.LinAlgError):
                continue
        row["bootstrap_successes"] = len(draws)
        if len(draws) >= 2:
            row["ci95"] = {
                k: np.percentile([d[k] for d in draws], [2.5, 97.5]).tolist()
                for k in draws[0]
            }
    return dict(row, status="ok")


def uniform(n, seed):
    return (
        2
        * torch.rand(
            n, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
        )
        - 1
    )


def digest(points):
    return hashlib.sha256(points.numpy().tobytes()).hexdigest()


def train(config, seed, shape, weight, test):
    dtype = {32: torch.float32, 64: torch.float64}[config["precision"]]
    feature = config["feature"]
    labels = Labels(shape, feature)
    points = uniform(config["samples"], seed)
    target = labels(points).to(dtype)
    mask = smooth(points, shape, feature)
    x = points.to(dtype).detach().requires_grad_(bool(weight))
    metadata = {"kind": "siren", "width": config["width"], "depth": 2}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Field(**metadata).to(dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(config["steps"]):
        optimizer.zero_grad(set_to_none=True)
        x.grad = None
        prediction = model(x)
        loss = (prediction - target).square().mean()
        if weight and mask.any():
            loss = (
                loss
                + weight
                * (gradient_norm(prediction, x, True)[mask] - 1).square().mean()
            )
        loss.backward()
        optimizer.step()
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    field = Fitted(
        model, dict(metadata, precision=config["precision"]), params * x.element_size()
    )
    with torch.no_grad():
        metrics = errors(
            field.query(test.to(dtype)).double() - sdf(test, shape, feature)
        )
    return {
        "config": config,
        "seed": seed,
        "eikonal_weight": weight,
        "fit_labels": labels.count,
        "point_presentations": labels.count * config["steps"],
        "train_sha256": digest(points),
        "penalty_points": int(mask.sum()) if weight else 0,
        "parameters": params,
        "storage": field.storage(),
        "metrics": metrics,
        "gradient": diagnostics(model, test.to(dtype), shape, feature),
    }


def grid_reference(n, shape, feature, test):
    labels = Labels(shape, feature)
    field = fit("trilinear", labels, 128 + 4 * (n**3 + 1), 0)
    actual = field.metadata["resolution"]
    # Independent corner rounding has E||X-x||² <= 3h²/4. Apply Jensen
    # and the analytic target's unit Lipschitz constant in exact arithmetic.
    return {
        "resolution": actual,
        "fit_labels": labels.count,
        "storage": field.storage(),
        "exact_arithmetic_bound": math.sqrt(3) / (actual - 1),
        "metrics": errors(
            field.query(test.float()).double() - sdf(test, shape, feature)
        ),
    }


def records(args):
    test = uniform(args.eval_points, args.eval_seed)
    base = {key: getattr(args, key)[0] for key in AXES}
    yield {
        "kind": "manifest",
        "schema": "neural-geometry-convergence-1",
        "args": vars(args) | {"out": str(args.out)},
        "git": git_revision(),
        "sources": source_hashes(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "eval_sha256": digest(test),
    }
    for n in args.grid:
        yield dict(
            kind="trilinear", **grid_reference(n, args.shape, base["feature"], test)
        )
    for weight in [0.0, args.eikonal] if args.eikonal else [0.0]:

        def run(config, weight=weight):
            return [train(config, s, args.shape, weight, test) for s in args.seeds]

        anchor = run(base)
        for row in anchor:
            yield dict(kind="run", axis="anchor", **row)
        for axis in AXES:
            levels = getattr(args, axis)
            if len(levels) == 1:
                continue
            groups = {levels[0]: anchor}
            for level in levels[1:]:
                groups[level] = run(base | {axis: level})
                for row in groups[level]:
                    yield dict(kind="run", axis=axis, **row)
            if axis in ("feature", "precision"):
                continue
            levels = sorted(levels)
            for metric in anchor[0]["metrics"]:
                curves = [
                    [groups[v][i]["metrics"][metric] for v in levels]
                    for i in range(len(anchor))
                ]
                for floor in (False, True):
                    yield dict(
                        kind="fit",
                        axis=axis,
                        metric=metric,
                        eikonal_weight=weight,
                        **rate(levels, curves, floor, args.bootstrap, args.eval_seed),
                    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shape", choices=SHAPES, default="thin_box")
    for key, default in zip(AXES, [256, 16, 10, 32, 0.08]):
        parser.add_argument(
            "--" + key,
            nargs="+",
            type=AXES[key],
            default=[default],
            help="first value anchors other sweeps",
        )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--eval-seed", type=int, default=1000003)
    parser.add_argument("--eval-points", type=int, default=512)
    parser.add_argument("--grid", nargs="+", type=int, default=[9])
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--eikonal", type=float, default=0.0)
    a = parser.parse_args(argv)
    if (
        any(
            len(set(v)) != len(v)
            for v in [a.seeds, a.grid, *[getattr(a, k) for k in AXES]]
        )
        or min(*a.samples, *a.steps, *a.width, a.eval_points) < 1
        or min(a.grid) < 2
        or set(a.precision) - {32, 64}
        or any(not 0.005 <= f <= 0.25 for f in a.feature)
        or (a.shape == "sphere" and len(a.feature) > 1)
        or a.eval_seed in a.seeds
        or any(not 0 <= s < 2**32 for s in [a.eval_seed, *a.seeds])
        or a.bootstrap < 0
        or not math.isfinite(a.eikonal)
        or a.eikonal < 0
    ):
        parser.error(
            "use unique levels, positive dimensions, grid >=2, precision 32/64, meaningful features in [.005,.25], distinct uint32 seeds and nonnegative bootstrap/penalty"
        )
    torch.set_num_threads(1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as stream:
        for row in records(a):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
