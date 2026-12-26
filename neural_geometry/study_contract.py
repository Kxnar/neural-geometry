"""Shared contracts for the thin-feature study and its development rehearsal."""

import hashlib
import importlib.metadata
import importlib.util
import math
import os
import platform
import sys
from pathlib import Path

import torch

from .benchmark import fingerprint
from .chebyshev import extension_info
from .provenance import source_hashes

BUDGET = 65536
SIREN = dict(
    variant="int16-depth2",
    budget=BUDGET,
    steps=60000,
    near=0.5,
    lr=0.00025,
    frequency=30.0,
    together=12,
    batch=4096,
    pool=1_000_000,
    seed=0,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    root = Path(__file__).resolve().parents[1]
    return {**source_hashes(), "cpp/adaptive_field.hpp": digest(root / "cpp/adaptive_field.hpp")}


def runtime():
    native = {}
    for name in ("_chebyshev", "_adaptive"):
        spec = importlib.util.find_spec("neural_geometry." + name)
        native[name] = digest(spec.origin) if spec else None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "packages": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "torch", "scikit-image")},
        "native_sha256": native,
        "kernel": extension_info(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "torch_build": torch.__config__.show(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "threads": {
            k: os.getenv(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "cublas_workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
    }


def seal(data):
    return dict(data, sha256=fingerprint(data))


def verify(data):
    body = {k: v for k, v in data.items() if k != "sha256"}
    if data.get("sha256") != fingerprint(body):
        raise ValueError("wrong manifest digest")


def group_id(cases, spec):
    return fingerprint([spec, [[g["geometry_id"], g.get("width")] for g in cases]])


def groups(cases, spec):
    size = spec["together"]
    for start in range(0, len(cases), size):
        yield cases[start : start + size]


def valid_number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def validate(plan, rows, methods, *, network=None, prefix=None):
    """Require one correctly attributed outcome per planned fit. No last-row wins."""
    verify(plan)

    # In development, the same underlying geometry can be tried at several widths.
    def identity(g):
        return g.get("geometry_id"), g.get("width")

    cases = {identity(g): g for g in plan["cases"]}
    if len(cases) != len(plan["cases"]) or not cases:
        raise ValueError("empty or duplicate cases")
    if network:
        wanted_groups = {
            identity(g): group_id(batch, network) for batch in groups(plan["cases"], network) for g in batch
        }
    planned = plan["cases"][:prefix]
    pending = {(identity(g), m) for g in planned for m in methods}
    for row in rows:
        key = identity(row), row.get("method")
        if key not in pending:
            raise ValueError(f"duplicate or unexpected attempt {key}")
        pending.remove(key)
        g = cases[key[0]]
        expected = dict(
            manifest=plan["sha256"],
            family=g["family"],
            budget_bytes=network["budget"] if network else BUDGET,
            seed=network["seed"] if network else 0,
        )
        if any(row.get(k) != v for k, v in expected.items()) or any(
            row.get(k) != g.get(k) for k in ("width", "kind")
        ):
            raise ValueError(f"attempt does not match manifest: {key}")
        if network and (row.get("settings") != network or row.get("group") != wanted_groups[key[0]]):
            raise ValueError("network settings or training group changed")
        thin = "width" in g
        if (not thin and ("verdict" in row or "estimate" in row)) or (
            network and ("verdict" in row or row.get("evidence") != "sampled")
        ):
            raise ValueError("mislabelled connectivity evidence")
        if row.get("status") != "ok":
            if (
                row.get("status") not in ("error", "infeasible")
                or not row.get("error")
                or (thin and row.get("estimate" if network else "verdict") != "lost")
                or any(k in row for k in ("rms", "near_rms", "max_error"))
            ):
                raise ValueError(f"invalid failure: {key}")
            continue
        if type(row.get("storage")) is not int or not 0 < row["storage"] <= expected["budget_bytes"]:
            raise ValueError(f"invalid storage: {key}")
        if network and row.get("fit_labels") != network["pool"]:
            raise ValueError("network evidence or label count changed")
        if (
            thin
            and not network
            and (
                row.get("certified") is not False
                or not 0 < row.get("cells", 0) <= plan["config"]["max_cells"]
            )
        ):
            raise ValueError("missing cell count, invalid certification or cell budget exceeded")
        metrics = ["rms", "max_error", "fit_labels"]
        metrics += ["train_s"] if network else ["build_ns"]
        if thin and not network:
            metrics += ["query_1024_ns", "certify_ns", "sign_error"]
        if "near_rms" not in row or row["near_rms"] is not None:
            metrics.append("near_rms")
        if (
            row.get("error")
            or any(not valid_number(row.get(k)) for k in metrics)
            or row.get("sign_error", 0) > 1
        ):
            raise ValueError(f"invalid metric: {key}")
        if thin and network:
            if row.get("estimate") not in ("survived", "lost") or "verdict" in row:
                raise ValueError("expected a sampled network estimate")
        elif thin:
            if (
                row.get("verdict") not in ("survived", "lost", "undecided")
                or row.get("evidence") != "conditional"
            ):
                raise ValueError(f"invalid verdict: {key}")
            if row.get("recheck") == "conflict":
                raise ValueError("independent check contradicts numerical verdict")
            if row.get("recheck") in ("interval_path", "exact_path", "interval_cut", "interval_anchor"):
                connected = row["recheck"] in ("interval_path", "exact_path")
                survived = row["recheck"] != "interval_anchor" and connected == (g["kind"] == "rod")
                if survived != (row["verdict"] == "survived"):
                    raise ValueError("verdict contradicts the recheck")
            allowed = (
                ("not_decisive",)
                if row["verdict"] == "undecided"
                else ("interval_anchor", "interval_path", "interval_cut", "exact_path", "inconclusive")
            )
            if (row.get("recheck") == "exact_path" and row["method"] != "chebyshev") or row.get(
                "recheck"
            ) not in allowed:
                raise ValueError(f"missing or inconsistent recheck: {key}")
    if pending:
        raise ValueError(f"incomplete: {len(pending)} attempts missing")


def check_network(spec):
    if set(spec) != set(SIREN) or any(
        spec[k] != SIREN[k] for k in ("budget", "together", "batch", "pool", "seed")
    ):
        raise ValueError("invalid network batch, seed or budget")
    if (
        spec["variant"] not in {"int16-depth2", "int16-depth3", "float32-depth2", "float32-depth3"}
        or type(spec["steps"]) is not int
        or spec["steps"] <= 0
        or not all(valid_number(spec[k]) for k in ("lr", "frequency", "near"))
        or min(spec["lr"], spec["frequency"]) <= 0
        or spec["near"] > 1
    ):
        raise ValueError("invalid network specification")
