"""Register and run the procedural CPU benchmark. Final cases require a frozen allocation."""

import argparse
import hashlib
import itertools
import json
import math
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
import skimage
import torch

from .baselines import TIERS, Infeasible, fit
from .compare import measure, process_peak
from .convergence import digest, errors, uniform
from .provenance import git_revision, source_hashes
from .statistics import analyze

EXACT = ("torus", "plate", "shell", "multiscale")
FAMILIES = EXACT + ("ellipsoid", "csg", "periodic", "smooth")
DEVELOPMENT = ("train", "calibration", "validation")


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def case(seed, family, index):
    key = fingerprint([seed, family, index])
    rng = np.random.default_rng(int(key, 16))
    return {
        "geometry_id": key,
        "family": family,
        "label_kind": "exact_sdf" if family in EXACT else "implicit",
        "center": rng.uniform(-0.12, 0.12, 3).tolist(),
        "radius": rng.uniform(0.36, 0.48),
        "feature": rng.uniform(0.025, 0.135),
        "eval_seed": int(fingerprint([key, "points"])[:15], 16),
    }


def field(p, g):
    q = p - p.new_tensor(g["center"])
    r, f, family = g["radius"], g["feature"], g["family"]
    norm = lambda a: a.norm(dim=-1, keepdim=True)
    if family == "torus":
        return norm(torch.cat((norm(q[:, :2]) - r, q[:, 2:]), 1)) - f
    if family == "plate":
        d = q.abs() - q.new_tensor([r, 0.75 * r, f])
        return norm(d.relu()) + d.amax(1, keepdim=True).clamp_max(0)
    if family == "shell":
        return (norm(q) - r).abs() - f
    if family == "ellipsoid":
        return (norm(q / q.new_tensor([r, 0.7 * r, 0.15 + f])) - 1) * r
    if family == "periodic":
        k = math.pi / (0.2 + f)
        return ((q * k).sin().sum(1, keepdim=True) - r) / k
    a = norm(q) - r
    if family == "multiscale":
        # Disjoint closed balls, so the minimum is exact inside and out.
        return torch.minimum(a, norm(q - q.new_tensor([0.68, 0, 0])) - f)
    b = norm(q - q.new_tensor([0.33, 0, 0])) - (0.2 + f)
    if family == "csg":
        return torch.maximum(a, -b)
    if family == "smooth":
        return -f * torch.logaddexp(-a / f, -b / f)
    raise ValueError(family)


class Source:
    def __init__(self, g):
        self.g, self.count = g, 0

    def __call__(self, p):
        self.count += len(p)
        return field(p, self.g)


def register(config):
    if any(not 0 <= seed < 2**63 for seed in [config["seed"], *config["seeds"]]):
        raise ValueError("seeds must be nonnegative signed 64-bit integers")
    for k in ("methods", "budgets", "seeds", "holdout"):
        if len(config[k]) != len(set(config[k])):
            raise ValueError(f"duplicate {k}")
    if len(config["methods"]) < 2 or len(config["holdout"]) >= len(FAMILIES):
        raise ValueError("need a contrast and development families")
    if (
        min(
            *config["budgets"],
            *(config[k] for k in ("size", "points", "steps", "batch", "draws")),
        )
        < 1
        or not 0 < config["threshold"] < math.inf
    ):
        raise ValueError("positive settings required")
    cases = []
    for family in FAMILIES:
        splits = (
            ["final_family"]
            if family in config["holdout"]
            else ["train", "train", "calibration", "validation", "final_instance"]
        )
        for i, split in enumerate(splits * config["size"]):
            cases.append(dict(split=split, **case(config["seed"], family, i)))
    plan = {
        "schema": "procedural-1",
        "config": config,
        "cases": cases,
        "sources": source_hashes(),
        "endpoint": "validation mean paired RMS difference vs first method by label and budget; complete seed panels; Holm",
        "failure": "non-ok or RMS above threshold",
        "interval": "95% geometry percentile",
        "sealed": ["final_family", "final_instance"],
    }
    return dict(plan, sha256=fingerprint(plan))


def records(plan):
    c = plan["config"]
    cases = (g for g in plan["cases"] if g["split"] in DEVELOPMENT)
    yield from _records(
        plan, cases, list(itertools.product(c["budgets"], c["seeds"], c["methods"]))
    )


def _records(plan, cases, configurations):
    c = plan["config"]
    for g in cases:
        p = uniform(c["points"], g["eval_seed"]).float()
        sha = digest(p)
        for budget, seed, method in configurations:
            started = perf_counter_ns()
            row = dict(
                **g,
                manifest=plan["sha256"],
                budget_bytes=budget,
                seed=seed,
                method=method,
                uniform_sha256=sha,
                eval_points=len(p),
                failed=True,
                status="error",
                access_tier="point_sdf"
                if g["label_kind"] == "exact_sdf"
                else "point_implicit",
            )
            labels = Source(g)
            try:
                truth = field(p, g)
                start = perf_counter_ns()
                try:
                    model = fit(method, labels, budget, seed, c["steps"], c["batch"])
                finally:
                    row["build_ns"] = perf_counter_ns() - start
                row["storage"] = model.storage()
                row["metadata"] = model.metadata
                with torch.no_grad():
                    row["query_batch_ns"] = measure(model.query, p, 3)
                    pred = model.query(p)
                    if pred.shape != truth.shape:
                        raise ValueError("prediction shape mismatch")
                    row.update(errors(pred - truth))
                    row["sign_error"] = (
                        ((pred < 0) != (truth < 0)).float().mean().item()
                    )
                row.update(status="ok", failed=row["rms"] > c["threshold"])
            except Exception as exc:  # noqa: BLE001 - retain every failed attempt
                row.update(
                    status="infeasible" if isinstance(exc, Infeasible) else "error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            row["attempt_ns"] = perf_counter_ns() - started
            row["process_peak_rss_bytes"] = process_peak()
            yield dict(row, fit_labels=labels.count)


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    reg = commands.add_parser("register")
    reg.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(set(TIERS) - {"oracle"}),
        default=["nearest", "trilinear"],
    )
    reg.add_argument(
        "--holdout", nargs="+", choices=FAMILIES, default=["shell", "periodic"]
    )
    reg.add_argument("--budgets", nargs="+", type=int, default=[4096])
    reg.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    reg.add_argument("--threshold", type=float, default=0.05)
    for k, v in {
        "size": 2,
        "points": 1024,
        "steps": 100,
        "batch": 512,
        "draws": 4999,
        "seed": 42,
    }.items():
        reg.add_argument("--" + k, type=int, default=v)
    run = commands.add_parser("run")
    for sub in (reg, run):
        sub.add_argument("directory", type=Path)
    c = vars(parser.parse_args(argv))
    root = c.pop("directory")
    path = root / "manifest.json"
    if c.pop("action") == "register":
        plan = register(c)
        root.mkdir(parents=True, exist_ok=True)
        write(path, plan)
        return
    plan = json.loads(path.read_text())
    if plan != register(plan["config"]):
        parser.error("manifest or source changed")
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with (root / "attempts.jsonl").open("x") as stream:
            rows = []
            for row in records(plan):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                rows.append(row)
        write(
            root / "summary.json",
            dict(
                manifest=plan["sha256"],
                git=git_revision(),
                platform=platform.platform(),
                python=platform.python_version(),
                scipy=scipy.__version__,
                skimage=skimage.__version__,
                device="cpu",
                threads=torch.get_num_threads(),
                torch=str(torch.__version__),
                numpy=np.__version__,
                **analyze(rows, plan["config"]),
            ),
        )
    finally:
        torch.set_num_threads(old)


if __name__ == "__main__":
    main()
