"""Freeze, run and analyse the confirmation described in results/survival/PROTOCOL.md.

    rehearse DIR              CPU only, development shapes, no freeze
    freeze FILE --selection DIR               write the frozen methods, settings and source hashes
    register DIR --freeze F --sha256 H    draw the unseen shapes
    run DIR                   run the CPU panel once
    report DIR                registered tests and secondary results

The trained network runs separately with neural_geometry.trained_siren on DIR/thin
and DIR/rms. Nothing here chooses a method: that happens before the freeze.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.stats import binomtest

from . import benchmark, survival, recheck
from . import thin_features as tf
from .adaptive_chebyshev import KINKED, SMOOTH
from . import study_contract as contract
from .study_contract import BUDGET, SIREN
from .baselines import Infeasible, fit
from .provenance import git_revision

NEW, OLD = "adaptive", "chebyshev"
METHODS = (OLD, NEW, "trilinear")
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
    "recheck": True,
    "interval_grid": recheck.GRID,
}
RMS_SEED, RMS_SHAPES = 9002, 20


def frozen_methods(selection=None):
    return {
        "schema": "survival-freeze-2",
        "methods": list(METHODS),
        "adaptive_settings": {"kinked": asdict(KINKED), "smooth": asdict(SMOOTH)},
        "siren": selection["winner"] if selection else SIREN,
        "config": CONFIG,
        "selection": selection,
        "rms": {"seed": RMS_SEED, "shapes": RMS_SHAPES, "families": list(benchmark.FAMILIES)},
        "sources": contract.sources(),
        "runtime": contract.runtime(),
        "git": git_revision(),
        "sampling": {
            "evaluation": "torch CPU uniform xyz in manifest order",
            "near": survival.NEAR,
            "lattice": "ceil(2 sqrt(3) / width)",
            "depth": 8,
        },
    }


def register(frozen):
    """Validate all bindings before constructing either panel."""
    selection = frozen.get("selection")
    if selection:
        contract.verify(selection)
        contract.verify(selection["selection"])
        if selection["winner"] != selection["selection"]["winner"] or not selection["rehearsal"]:
            raise ValueError("missing rehearsal or inconsistent network selection")
        contract.check_network(selection["winner"])
    elif CONFIG["seed"] not in survival.DEVELOPMENT_SEEDS:
        raise ValueError("development selection is required")
    expected = frozen_methods(selection)
    if frozen.get("sources") != expected["sources"]:
        raise ValueError("package sources differ from the freeze")
    if expected != {**frozen, "git": expected["git"]}:
        raise ValueError("settings or runtime differ from the freeze")
    cases = [benchmark.case(RMS_SEED, f, i) for f in benchmark.FAMILIES for i in range(RMS_SHAPES)]
    rms = contract.seal({"schema": "rms-check-1", "frozen": frozen, "cases": cases})
    return survival.register(CONFIG, frozen), rms


def development(reference=None):
    """Distinct development instances. Never call the production registrar."""
    settings = dict(
        CONFIG, seed=1014, families=list(tf.DEVELOPMENT_FAMILIES), widths=[0.01, 0.05, 0.16], shapes=3
    )
    thin = [
        tf.thin_case(settings["seed"], family, i, w)
        for family in tf.DEVELOPMENT_FAMILIES
        for i, w in enumerate(settings["widths"])
    ]
    rms = [benchmark.case(1015, f, 0) for f in benchmark.FAMILIES]
    common = dict(
        schema="development-rehearsal-1",
        sources=contract.sources(),
        runtime=contract.runtime(),
        frozen=None,
        reference=reference,
    )
    return (
        contract.seal(dict(common, config=settings, cases=thin)),
        contract.seal(dict(common, cases=rms)),
    )


def rms_row(g, method, digest):
    """Accuracy of one fit on a shape of the earlier benchmark families."""
    torch.set_num_threads(1)
    labels = benchmark.Source(g)
    row = {k: g[k] for k in ("geometry_id", "family")}
    row.update(manifest=digest, method=method, budget_bytes=BUDGET, seed=0, status="error")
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
        "shapes": len(new),
        "new_kept": sum(new),
        "old_kept": sum(old),
        "only_new": gained,
        "only_old": lost,
        "p": float(p),
    }


def holm(p):
    order, out, floor = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        floor = max(floor, min(1.0, (len(p) - rank) * p[i]))
        out[i] = floor
    return out


def ratio(new, old, draws=10_000):
    """Geometric mean of new / old over paired shapes with a 95% bootstrap interval."""
    logs = np.log(np.asarray(new, float)) - np.log(np.asarray(old, float))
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


def paired_ratio(pairs):
    valid = [(a, b) for a, b in pairs if a is not None and b is not None and a > 0 and b > 0]
    if len(valid) < 2:
        return {"n": len(valid), "excluded": len(pairs) - len(valid), "ratio": None, "ci95": None}
    return dict(ratio(*zip(*valid, strict=True)), excluded=len(pairs) - len(valid))


def ratios(table, cases, key):
    pairs = [(table[g["geometry_id"], NEW].get(key), table[g["geometry_id"], OLD].get(key)) for g in cases]
    return paired_ratio(pairs)


def against_network(table, networks, cases):
    """Paired comparison of the new method with the trained network. Reported without a test."""
    pairs = [(table[g["geometry_id"], NEW], networks[g["geometry_id"]]) for g in cases]
    out = {}
    for key in ("rms", "near_rms"):
        both = [(a.get(key), b.get(key)) for a, b in pairs]
        out[key] = paired_ratio(both)
    if all("estimate" in b for _, b in pairs):
        seen = [(kept(a), b["estimate"] == "survived") for a, b in pairs]
        out["only_new"], out["only_network"] = (
            sum(a and not b for a, b in seen),
            sum(b and not a for a, b in seen),
        )
    return out


def thirds(cases):
    edges = np.geomspace(tf.WIDTHS[0], tf.WIDTHS[1], 4)
    return {
        f"{a:.3f} to {b:.3f}": [g for g in cases if a <= g["width"] < b or b == edges[-1] == g["width"]]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    }


def _summarise(thin_plan, thin_rows, rms_plan, rms_rows, siren_thin=(), siren_rms=(), *, rehearsal=False):
    cases = thin_plan["cases"]
    table = index(thin_rows, METHODS, cases)
    primary = {}
    groups = (
        {"dev A": tf.DEVELOPMENT_FAMILIES[:2], "dev B": tf.DEVELOPMENT_FAMILIES[2:]}
        if rehearsal
        else GROUPS
    )
    for name, families in groups.items():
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
                "survived": k,
                "lost": len(group) - k,
                "survival_ci95": survival.wilson(k, len(group)),
            }
        return out

    by_family = {f: [g for g in cases if g["family"] == f] for f in sorted({g["family"] for g in cases})}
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
            key: {
                "all": ratios(table, cases, key),
                **{f: ratios(table, g, key) for f, g in by_family.items()},
            }
            for key in ("rms", "near_rms")
        },
    }
    earlier = index(rms_rows, METHODS, rms_plan["cases"])
    groups = {f: [g for g in rms_plan["cases"] if g["family"] == f] for f in benchmark.FAMILIES}
    result["earlier_families"] = {
        "error_ratio": {
            key: {
                "all": ratios(earlier, rms_plan["cases"], key),
                **{f: ratios(earlier, g, key) for f, g in groups.items()},
            }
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
        ("thin", siren_thin, table, cases),
        ("earlier_families", siren_rms, earlier, rms_plan["cases"]),
    ):
        if rows:
            result["medians"][name]["siren"] = typical(rows)
            by_shape = {r["geometry_id"]: r for r in rows}
            result["against_siren"][name] = against_network(found, by_shape, shapes)
    if rehearsal:
        result.pop("claim_holds")
    return result


def analyse(thin_plan, thin_rows, rms_plan, rms_rows, siren_thin=(), siren_rms=(), *, rehearsal=False):
    if thin_plan.get("frozen") != rms_plan.get("frozen"):
        raise ValueError("panels belong to different studies")
    for plan, rows, networks in ((thin_plan, thin_rows, siren_thin), (rms_plan, rms_rows, siren_rms)):
        contract.validate(plan, rows, METHODS)
        if rehearsal:
            if plan["schema"] != "development-rehearsal-1" or plan.get("frozen"):
                raise ValueError("expected CPU development panels")
            if plan.get("reference") is not None or siren_thin or siren_rms:
                contract.validate(plan, networks, ["siren"], network=plan["reference"])
        else:
            if not plan.get("frozen"):
                raise ValueError("missing frozen settings")
            contract.check_network(plan["frozen"]["siren"])
            contract.validate(plan, networks, ["siren"], network=plan["frozen"]["siren"])
    if not rehearsal and (
        len(thin_plan["cases"]) != len(CONFIG["families"]) * CONFIG["shapes"]
        or len(rms_plan["cases"]) != len(benchmark.FAMILIES) * RMS_SHAPES
    ):
        raise ValueError("incomplete registered panels")
    result = _summarise(
        thin_plan, thin_rows, rms_plan, rms_rows, siren_thin, siren_rms, rehearsal=rehearsal
    )
    result["scope"] = "development rehearsal" if rehearsal else "conditional numerical confirmation"
    result["rechecks"] = {
        m: dict(Counter(row.get("recheck", "fit_failure") for row in thin_rows if row["method"] == m))
        for m in METHODS
    }
    result["independent_checks"] = {
        "attempted": sum(r.get("recheck") not in (None, "not_decisive") for r in thin_rows),
        "corroborated": sum(
            r.get("recheck") not in (None, "not_decisive", "inconclusive") for r in thin_rows
        ),
        "inconclusive": sum(r.get("recheck") == "inconclusive" for r in thin_rows),
    }
    result["failures"] = {
        name: dict(Counter(r["method"] for r in rows if r["status"] != "ok"))
        for name, rows in (("thin", [*thin_rows, *siren_thin]), ("rms", [*rms_rows, *siren_rms]))
    }
    return result


def write_plans(root, plans):
    for name, plan in zip(("thin", "rms"), plans, strict=True):
        folder = root / name
        folder.mkdir(parents=True)
        with (folder / "manifest.json").open("x", encoding="utf8") as stream:
            json.dump(plan, stream, indent=1, allow_nan=False)


def cpu(root, plans, processes, reserve):
    thin, rms = plans
    if (root / "thin/attempts.jsonl").exists():
        raise FileExistsError("use a fresh directory after a crash")
    with (root / "rms/attempts.jsonl").open("x", encoding="utf8") as stream:
        for g in rms["cases"]:
            for method in METHODS:
                survival.wait_for_memory(reserve)
                row = survival.patient(partial(rms_row, g, method, rms["sha256"]))
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    survival.run(thin, root / "thin/attempts.jsonl", processes, reserve)


def rehearse(root, processes, reserve):
    plans = development()
    write_plans(root, plans)
    cpu(root, plans, processes, reserve)
    thin, rms = (read(root / name / "attempts.jsonl") for name in ("thin", "rms"))
    result = analyse(plans[0], thin, plans[1], rms, rehearsal=True)
    (root / "rehearsal.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf8"
    )
    print(result["scope"], result["rechecks"])


def verify_pin(raw):
    protocol = Path(__file__).resolve().parents[1] / "results/survival/PROTOCOL.md"
    pin = "Freeze SHA-256: " + hashlib.sha256(raw).hexdigest()
    if pin not in protocol.read_text(encoding="utf8").splitlines() or git_revision()["dirty"] is not False:
        raise ValueError("requires a clean checkout and a committed protocol digest")


def checked_plans(root):
    raw = (root / "freeze.json").read_bytes()
    verify_pin(raw)
    expected = register(json.loads(raw))
    for name, plan in zip(("thin", "rms"), expected, strict=True):
        saved = json.loads((root / name / "manifest.json").read_text(encoding="utf8"))
        contract.verify(saved)
        if saved != plan:
            raise ValueError("manifest or source changed")
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("rehearse", "freeze", "register", "run", "report"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--reserve-mb", type=int, default=0)
    args = parser.parse_args(argv)
    if args.processes <= 0 or args.reserve_mb < 0:
        parser.error("invalid worker count or memory reserve")
    if args.action == "rehearse":
        rehearse(args.path, args.processes, args.reserve_mb * 2**20)
        return
    if args.action == "freeze":
        from .select_siren import receipt

        if not args.selection:
            parser.error("provide a completed development selection and rehearsal")
        frozen = frozen_methods(receipt(args.selection, require_rehearsal=True))
        if frozen["git"]["dirty"] is not False:
            parser.error("commit everything before freezing")
        raw = (json.dumps(frozen, indent=1) + "\n").encode()
        with args.path.open("xb") as stream:
            stream.write(raw)
        print(hashlib.sha256(raw).hexdigest())
        return
    if args.action == "register":
        if not args.freeze or not args.sha256:
            parser.error("--freeze and --sha256 are required")
        raw = args.freeze.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.sha256:
            parser.error("freeze does not match --sha256")
        # Store the exact bytes, so subsequent steps verify the pinned digest.
        verify_pin(raw)
        plans = register(json.loads(raw))
        args.path.mkdir(parents=True)
        (args.path / "freeze.json").write_bytes(raw)
        write_plans(args.path, plans)
        return
    plans = checked_plans(args.path)
    if args.action == "run":
        cpu(args.path, plans, args.processes, args.reserve_mb * 2**20)
        return
    thin, rms = args.path / "thin", args.path / "rms"
    networks = []
    for root in (thin, rms):
        expected = root / "siren-sampled.jsonl"
        if list(root.glob("siren-*.jsonl")) != [expected]:
            parser.error("each panel needs exactly one sampled network file")
        networks.append(read(expected))
    result = analyse(
        plans[0], read(thin / "attempts.jsonl"), plans[1], read(rms / "attempts.jsonl"), *networks
    )
    (args.path / "confirmation.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf8"
    )
    print(json.dumps(result["primary"], indent=1), "\nclaim holds:", result["claim_holds"])


if __name__ == "__main__":
    main()
