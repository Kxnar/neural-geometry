"""Freeze, run and analyse the confirmation described in results/survival/PROTOCOL.md.

    freeze FILE               write the frozen methods, settings and source hashes
    register DIR --freeze F --sha256 H    draw the unseen shapes
    run DIR                   fit and certify on the CPU, resumable
    report DIR                registered tests and secondary results

The trained network runs separately with neural_geometry.trained_siren on DIR/thin
and DIR/rms. Nothing here chooses a method: that happens before the freeze.
"""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.stats import binomtest

from . import benchmark, survival
from . import thin_features as tf
from .adaptive_chebyshev import Settings
from .baselines import Infeasible, fit
from .provenance import git_revision, source_hashes

NEW, OLD = "adaptive", "chebyshev"
METHODS = (OLD, NEW, "trilinear")
BUDGET = 65536
GROUPS = {"new instances": tf.DEVELOPMENT_FAMILIES, "new families": tf.HELDOUT_FAMILIES}
CONFIG = {
    "families": list(tf.FAMILIES),
    "methods": list(METHODS),
    "widths": [],
    "budgets": [BUDGET],
    "seeds": [0],
    "seed": 9001,
    "spread": False,
    "threshold": 0.05,
    "shapes": 40,
    "points": 65536,
    "steps": 100,
    "batch": 128,
    "max_cells": 3_000_000,
}
RMS_SEED, RMS_SHAPES = 9002, 20
SIREN = {"variant": "int16-depth2", "budget": BUDGET, "steps": 20000, "near": 0.5, "lr": 1e-3, "frequency": 30.0}


def frozen_methods():
    return {
        "schema": "survival-freeze-1",
        "methods": list(METHODS),
        "adaptive_settings": asdict(Settings()),
        "siren": SIREN,
        "config": CONFIG,
        "rms": {"seed": RMS_SEED, "shapes": RMS_SHAPES, "families": list(benchmark.FAMILIES)},
        "sources": source_hashes(),
        "git": git_revision(),
    }


def register(frozen):
    """Manifests of the two shape sets."""
    if frozen["sources"] != source_hashes():
        raise ValueError("package sources differ from the freeze")
    if json.loads(json.dumps(frozen_methods())) != {**frozen, "git": git_revision()}:
        raise ValueError("settings differ from the freeze")
    cases = [
        benchmark.case(RMS_SEED, f, i) for f in benchmark.FAMILIES for i in range(RMS_SHAPES)
    ]
    rms = {"schema": "rms-check-1", "frozen": frozen, "cases": cases}
    return survival.register(CONFIG, frozen), dict(rms, sha256=benchmark.fingerprint(rms))


def rms_row(g, method, digest):
    """Accuracy of one fit on a shape of the earlier benchmark families."""
    torch.set_num_threads(1)
    labels = benchmark.Source(g)
    row = {k: g[k] for k in ("geometry_id", "family")}
    row.update(manifest=digest, method=method, budget_bytes=BUDGET, status="error")
    try:
        start = perf_counter_ns()
        field = fit(method, labels, BUDGET, 0, CONFIG["steps"], CONFIG["batch"])
        row.update(build_ns=perf_counter_ns() - start, fit_labels=labels.count)
        row.update(accuracy(field, g, benchmark.field), status="ok")
    except Infeasible as exc:
        row.update(status="infeasible", error=str(exc))
    except Exception as exc:  # keep every attempt
        if survival.out_of_memory(exc):
            raise
        row.update(error=f"{type(exc).__name__}: {exc}")
    return row


@torch.no_grad()
def accuracy(field, g, exact, points=CONFIG["points"]):
    p = torch.rand(points, 3, generator=torch.Generator().manual_seed(g["eval_seed"] % 2**63)) * 2 - 1
    truth = exact(p.double(), g)
    error = torch.cat([field.query(c) for c in p.split(8192)]).double() - truth
    near = truth.abs() < survival.NEAR
    row = {
        "storage": field.storage()["total_bytes"],
        "rms": error.square().mean().sqrt().item(),
        "near_rms": error[near].square().mean().sqrt().item() if near.any() else None,
        "max_error": error.abs().max().item(),
    }
    if not math.isfinite(row["rms"]):
        raise FloatingPointError("nonfinite prediction")
    return row


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


# Analysis


def kept(row):
    """Whether the feature counts as kept. Doubt always counts against the new method."""
    if row["verdict"] == "undecided":
        return row["method"] != NEW
    return row["verdict"] == "survived"


def mcnemar(new, old):
    """Exact two-sided test on paired booleans."""
    gained = sum(a and not b for a, b in zip(new, old, strict=True))
    lost = sum(b and not a for a, b in zip(new, old, strict=True))
    p = binomtest(gained, gained + lost, 0.5).pvalue if gained + lost else 1.0
    return {
        "shapes": len(new), "new_kept": sum(new), "old_kept": sum(old),
        "only_new": gained, "only_old": lost, "p": float(p),
    }


def holm(p):
    order, out, floor = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        floor = max(floor, min(1.0, (len(p) - rank) * p[i]))
        out[i] = floor
    return out


def ratio(new, old, draws=10_000):
    """Geometric mean of new / old over paired shapes with a 95% bootstrap interval."""
    logs = np.log(np.asarray(new, float) / np.asarray(old, float))
    pick = np.random.default_rng(0).integers(0, len(logs), (draws, len(logs)))
    low, high = np.percentile(logs[pick].mean(1), [2.5, 97.5])
    return {"n": len(logs), "ratio": math.exp(logs.mean()), "ci95": [math.exp(low), math.exp(high)]}


def index(rows, methods, cases):
    """rows by (shape, method). Every registered attempt has to be there exactly once."""
    table = {(r["geometry_id"], r["method"]): r for r in rows}
    wanted = {(g["geometry_id"], m) for g in cases for m in methods}
    if len(table) != len(rows) or set(table) != wanted:
        raise ValueError(f"incomplete: {len(wanted - set(table))} attempts missing")
    return table


def ratios(table, cases, key):
    pairs = [(table[g["geometry_id"], NEW].get(key), table[g["geometry_id"], OLD].get(key)) for g in cases]
    pairs = [p for p in pairs if None not in p]
    return ratio(*zip(*pairs, strict=True)) if len(pairs) > 1 else None


def against_network(table, networks, cases):
    """Paired comparison of the new method with the trained network. Reported without a test."""
    pairs = [(table[g["geometry_id"], NEW], networks[g["geometry_id"]]) for g in cases]
    out = {}
    for key in ("rms", "near_rms"):
        both = [(a.get(key), b.get(key)) for a, b in pairs]
        both = [p for p in both if None not in p]
        out[key] = ratio(*zip(*both, strict=True)) if len(both) > 1 else None
    if all("estimate" in b for _, b in pairs):
        seen = [(kept(a), b["estimate"] == "survived") for a, b in pairs]
        out["only_new"], out["only_network"] = sum(a and not b for a, b in seen), sum(b and not a for a, b in seen)
    return out


def thirds(cases):
    edges = np.geomspace(tf.WIDTHS[0], tf.WIDTHS[1], 4)
    return {
        f"{a:.3f} to {b:.3f}": [g for g in cases if a <= g["width"] < b or b == edges[-1] == g["width"]]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    }


def analyse(thin_plan, thin_rows, rms_plan, rms_rows, siren_thin=(), siren_rms=()):
    cases = thin_plan["cases"]
    table = index(thin_rows, METHODS, cases)
    primary = {}
    for name, families in GROUPS.items():
        ids = [g["geometry_id"] for g in cases if g["family"] in families]
        primary[name] = mcnemar(*([kept(table[i, m]) for i in ids] for m in (NEW, OLD)))
    for test, p in zip(primary.values(), holm([t["p"] for t in primary.values()]), strict=True):
        test["p_holm"] = p
    networks = {r["geometry_id"]: r for r in siren_thin}

    def cell(group):
        out = {}
        for m in METHODS:
            rows = [table[g["geometry_id"], m] for g in group]
            n = {v: sum(r["verdict"] == v for r in rows) for v in ("survived", "lost", "undecided")}
            out[m] = {**n, "survival_ci95": survival.wilson(n["survived"], len(rows))}
        if networks:
            k = sum(networks[g["geometry_id"]]["estimate"] == "survived" for g in group)
            out["siren (sampled)"] = {
                "survived": k, "lost": len(group) - k, "survival_ci95": survival.wilson(k, len(group)),
            }
        return out

    by_family = {f: [g for g in cases if g["family"] == f] for f in tf.FAMILIES}
    result = {
        "manifests": {"thin": thin_plan["sha256"], "rms": rms_plan["sha256"]},
        "primary": primary,
        "claim_holds": all(t["p_holm"] < 0.05 and t["only_new"] > t["only_old"] for t in primary.values()),
        "survival": {
            "all": cell(cases),
            "by_family": {f: cell(g) for f, g in by_family.items()},
            "by_width": {w: cell(g) for w, g in thirds(cases).items()},
        },
        "passed_rms_but_lost": {
            m: {
                "passed": sum(r.get("rms", math.inf) <= CONFIG["threshold"] for r in rows),
                "of_these_lost": sum(
                    r["verdict"] == "lost" for r in rows if r.get("rms", math.inf) <= CONFIG["threshold"]
                ),
            }
            for m in METHODS
            for rows in [[table[g["geometry_id"], m] for g in cases]]
        },
        "thin_error_ratio": {
            key: {"all": ratios(table, cases, key), **{f: ratios(table, g, key) for f, g in by_family.items()}}
            for key in ("rms", "near_rms")
        },
    }
    earlier = index(rms_rows, METHODS, rms_plan["cases"])
    groups = {f: [g for g in rms_plan["cases"] if g["family"] == f] for f in benchmark.FAMILIES}
    result["earlier_families"] = {
        "error_ratio": {
            key: {"all": ratios(earlier, rms_plan["cases"], key),
                  **{f: ratios(earlier, g, key) for f, g in groups.items()}}
            for key in ("rms", "near_rms")
        },
    }

    def typical(rows):
        found = {}
        for key in ("rms", "near_rms", "max_error", "storage", "fit_labels", "build_ns", "query_1024_ns"):
            values = [r[key] for r in rows if r.get(key) is not None]
            if values:
                found[key] = float(np.median(values))
        return found

    result["medians"] = {
        "thin": {m: typical([r for r in thin_rows if r["method"] == m]) for m in METHODS},
        "earlier_families": {m: typical([r for r in rms_rows if r["method"] == m]) for m in METHODS},
    }
    result["against_siren"] = {}
    for name, rows, found, shapes in (
        ("thin", siren_thin, table, cases), ("earlier_families", siren_rms, earlier, rms_plan["cases"]),
    ):
        if rows:
            result["medians"][name]["siren"] = typical(rows)
            by_shape = {r["geometry_id"]: r for r in rows}
            result["against_siren"][name] = against_network(found, by_shape, shapes)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("freeze", "register", "run", "report"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--reserve-mb", type=int, default=0)
    args = parser.parse_args(argv)
    if args.action == "freeze":
        frozen = frozen_methods()
        if frozen["git"]["dirty"]:
            parser.error("commit everything before freezing")
        raw = (json.dumps(frozen, indent=1) + "\n").encode()
        with args.path.open("xb") as stream:
            stream.write(raw)
        print(hashlib.sha256(raw).hexdigest())
        return
    thin, rms = args.path / "thin", args.path / "rms"
    if args.action == "register":
        if not args.freeze or not args.sha256:
            parser.error("--freeze and --sha256 are required")
        raw = args.freeze.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.sha256:
            parser.error("freeze does not match --sha256")
        plans = register(json.loads(raw))
        for root, plan in zip((thin, rms), plans, strict=True):
            root.mkdir(parents=True)
            with (root / "manifest.json").open("x", encoding="utf8") as stream:
                json.dump(plan, stream, indent=1, allow_nan=False)
            print(root.name, plan["sha256"], len(plan["cases"]), "shapes")
        return
    plans = [json.loads((root / "manifest.json").read_text(encoding="utf8")) for root in (thin, rms)]
    if args.action == "run":
        if json.loads(json.dumps(register(plans[0]["frozen"]))) != plans:
            parser.error("manifest or source changed")
        out = rms / "attempts.jsonl"
        done = {(r["geometry_id"], r["method"]) for r in read(out)} if out.exists() else set()
        with out.open("a", encoding="utf8") as stream:
            for g in plans[1]["cases"]:
                for method in METHODS:
                    if (g["geometry_id"], method) not in done:
                        row = survival.patient(partial(rms_row, g, method, plans[1]["sha256"]))
                        print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        survival.run(plans[0], thin / "attempts.jsonl", args.processes, args.reserve_mb * 2**20)
        return
    networks = [[r for p in sorted(root.glob("siren-*.jsonl")) for r in read(p)] for root in (thin, rms)]
    result = analyse(plans[0], read(thin / "attempts.jsonl"), plans[1], read(rms / "attempts.jsonl"), *networks)
    (args.path / "confirmation.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
    print(json.dumps(result["primary"], indent=1), "\nclaim holds:", result["claim_holds"])


if __name__ == "__main__":
    main()
