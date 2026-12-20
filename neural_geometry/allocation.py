"""Constrained validation replay and separately authorized frozen confirmation."""

import argparse
import itertools
import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy.stats import qmc

from . import benchmark as b

STRATEGIES = ("grid", "random", "latin", "sobol", "bayes", "halving", "hyperband")
TIERS = {"exact_sdf": "point_sdf", "implicit": "point_implicit"}
METRICS = ("rms", "risk", "storage_bytes", "latency_ns", "build_ns", "peak_bytes")


def read_plan(root):
    plan = json.loads((root / "manifest.json").read_text())
    c = plan["config"]
    if plan != b.register(c) or not set(c["methods"]) <= set(b.TIERS) - {"oracle"}:
        raise ValueError("invalid design or changed source")
    return plan


def panel(root, plan, kind):
    c = plan["config"]
    cases = {g["geometry_id"]: g for g in plan["cases"]}
    ids = [
        k
        for k, g in cases.items()
        if g["split"] == "validation" and g["label_kind"] == kind
    ]
    if not ids:
        raise ValueError("empty validation stratum")
    keys = list(itertools.product(c["methods"], sorted(c["budgets"])))
    rows, hashes = {}, {}
    with (root / "attempts.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            k = r["geometry_id"]
            g = cases[k]
            if (
                r["manifest"] != plan["sha256"]
                or g["split"] not in b.DEVELOPMENT
                or any(r[a] != v for a, v in g.items())
                or r["access_tier"] != TIERS[g["label_kind"]]
            ):
                raise ValueError("split, label, access tier or manifest mismatch")
            if k not in ids:
                continue
            key = ((r["method"], r["budget_bytes"]), k, r["seed"])
            if (
                key in rows
                or key[0] not in keys
                or key[2] not in c["seeds"]
                or r["eval_points"] != c["points"]
                or hashes.setdefault(k, r["uniform_sha256"]) != r["uniform_sha256"]
                or r["status"] not in ("ok", "error", "infeasible")
                or r["failed"] is not (r["status"] != "ok" or r["rms"] > c["threshold"])
            ):
                raise ValueError("invalid paired attempt")
            values = [r["attempt_ns"], r["build_ns"]]
            if r["status"] == "ok":
                values.extend(
                    [r["rms"], r["storage"]["total_bytes"], *r["query_batch_ns"]]
                )
                if (
                    len(r["query_batch_ns"]) != 3
                    or r["storage"]["total_bytes"] > key[0][1]
                ):
                    raise ValueError("invalid measurement")
            if r["process_peak_rss_bytes"] is not None:
                values.append(r["process_peak_rss_bytes"])
            if (
                not all(0 <= v < math.inf for v in values)
                or r["attempt_ns"] < r["build_ns"]
                or not r["attempt_ns"]
            ):
                raise ValueError("invalid cost")
            rows[key] = r
    if len(rows) != len(ids) * len(keys) * len(c["seeds"]):
        raise ValueError("incomplete validation panel")
    return {key: [[rows[key, k, s] for s in c["seeds"]] for k in ids] for key in keys}


def summarize(blocks):
    rows = list(itertools.chain.from_iterable(blocks))
    errors = sum(r["status"] != "ok" for r in rows)
    peaks = [r["process_peak_rss_bytes"] for r in rows]
    return {
        "geometries": len(blocks),
        "attempts": len(rows),
        "errors": errors,
        "risk": sum(r["failed"] for r in rows) / len(rows),
        "build_ns": max(r["build_ns"] for r in rows),
        "peak_bytes": None if None in peaks else max(peaks),
        "rms": None if errors else sum(r["rms"] for r in rows) / len(rows),
        "storage_bytes": None
        if errors
        else max(r["storage"]["total_bytes"] for r in rows),
        "latency_ns": None if errors else max(max(r["query_batch_ns"]) for r in rows),
    }


def intervals(blocks, draws, seed):
    """Resample geometries, keeping all seeds together."""
    if len(blocks) < 2 or draws < 2:
        return None
    stats = [summarize([block]) for block in blocks]
    result = {}
    for field in ("risk", "rms"):
        values = [s[field] for s in stats]
        if None not in values:
            rng = np.random.default_rng(seed)
            means = rng.choice(values, (draws, len(values))).mean(axis=1)
            result[field] = np.quantile(means, [0.025, 0.975]).tolist()
    return result


def score(s, limits):
    if s["errors"] or any(s[k] is None or s[k] > v for k, v in limits.items()):
        return math.inf
    return s["rms"]


def frontier(stats):
    fields = [
        k for k in METRICS if all(s[k] is not None for s in stats if not s["errors"])
    ]

    def dominates(a, b):
        return all(a[k] <= b[k] for k in fields) and any(a[k] < b[k] for k in fields)

    good = [s for s in stats if not s["errors"]]
    for s in stats:
        s["pareto"] = not s["errors"] and not any(dominates(t, s) for t in good)


def design(keys, name, rng):
    if name == "grid":
        return keys
    if name == "random":
        return [keys[i] for i in rng.permutation(len(keys))]
    n = len(keys)
    seed = int(rng.integers(2**32))
    points = (
        qmc.LatinHypercube(2, seed=seed).random(n)
        if name == "latin"
        else qmc.Sobol(2, seed=seed).random_base2((n - 1).bit_length())[:n]
    )
    # Project onto distinct registered cells, breaking distance ties in grid order.
    m = len({k[0] for k in keys})
    cells = (np.array(list(np.ndindex(m, n // m))) + 0.5) / [m, n // m]
    order = []
    for p in points:
        i = np.linalg.norm(cells - p, axis=1).argmin()
        order.append(keys[i])
        cells[i] = np.inf
    return order


def bayes(keys, observed, limits):
    """Fixed-kernel Gaussian process with lower confidence bound acquisition."""

    def kernel(a, d):
        return (1 if a[0] == d[0] else 0.1) * math.exp(
            -0.5 * math.log2(a[1] / d[1]) ** 2
        )

    def gram(left, right):
        return np.array([[kernel(a, d) for d in right] for a in left])

    remaining = [k for k in keys if k not in observed]
    loss = np.array([score(s, limits) for s in observed.values()])
    loss = np.where(np.isfinite(loss), np.arctan(loss) * 2 / math.pi, 2.0)
    cross = gram(remaining, observed)
    weights = np.linalg.solve(
        gram(observed, observed) + 1e-6 * np.eye(len(loss)), cross.T
    ).T
    mean = loss.mean() + weights @ (loss - loss.mean())
    std = np.sqrt(np.maximum(0, 1 - (weights * cross).sum(axis=1)))
    return remaining[np.argmin(mean - std)]


def schedule(name, keys, n, rng, limits, observed):
    if name == "bayes":
        yield keys[int(rng.integers(len(keys)))], n
        while len(observed) < len(keys):
            yield bayes(keys, observed, limits), n
    elif name in ("halving", "hyperband"):
        depth = int(math.log2(min(n, len(keys))))
        for s in range(depth, -1, -1) if name == "hyperband" else [depth]:
            count = (
                len(keys)
                if name == "halving"
                else math.ceil((depth + 1) * 2**s / (s + 1))
            )
            active = design(keys, "random", rng)[:count]
            for j in range(s, -1, -1):
                for key in active:
                    yield key, n // 2**j
                active.sort(key=lambda k: score(observed[k], limits))
                active = active[: max(1, len(active) // 2)]
    else:
        for k in design(keys, name, rng):
            yield k, n


def replay(data, name, cap, limits, seed):
    start = perf_counter_ns()
    rng = np.random.default_rng(seed)
    n = len(next(iter(data.values())))
    order = rng.permutation(n)
    observed, blocks, trace = {}, {}, []
    charged = 0
    winner = None
    best = math.inf
    for key, target in schedule(name, list(data), n, rng, limits, observed):
        seen = blocks.setdefault(key, [])
        while len(seen) < target:
            block = data[key][order[len(seen)]]
            cost = sum(r["attempt_ns"] for r in block)
            if charged + cost + perf_counter_ns() - start > cap:
                break
            summary = summarize(seen + [block])
            loss = score(summary, limits)
            candidate = len(seen) + 1 == n and loss < best
            elapsed = charged + cost + perf_counter_ns() - start
            if elapsed > cap:
                break
            seen.append(block)
            observed[key] = summary
            charged += cost
            if candidate:
                winner, best = key, loss
            trace.append(
                {
                    "config": key,
                    "geometry": block[0]["geometry_id"],
                    "cost_ns": cost,
                    "elapsed_ns": elapsed,
                    "incumbent": winner,
                }
            )
        if len(seen) < target:
            break
    measured = perf_counter_ns() - start
    # Termination can cross the deadline. No result past it is admitted.
    overhead = min(measured, cap - charged)
    return {
        "strategy": name,
        "cap_ns": cap,
        "replay_ns": charged,
        "overhead_ns": overhead,
        "measured_overhead_ns": measured,
        "overrun_ns": measured - overhead,
        "total_ns": charged + overhead,
        "trace": trace,
        "winner": winner,
        "evaluated": [
            dict(method=k[0], budget_bytes=k[1], **v) for k, v in observed.items()
        ],
    }


def search(args):
    plan = read_plan(args.root)
    limits = {k: getattr(args, k) for k in METRICS if getattr(args, k) is not None}
    if (
        not 0 < args.seconds < math.inf
        or args.seed < 0
        or any(not 0 <= v < math.inf for v in limits.values())
        or limits.get("risk", 1) > 1
    ):
        raise ValueError("invalid limits or seed")
    data = panel(args.root, plan, args.kind)
    runs = [
        replay(data, name, int(args.seconds * 1e9), limits, args.seed)
        for name in STRATEGIES
    ]
    # This exhaustive diagnostic is computed only after all policy decisions.
    stats = [
        dict(
            method=k[0],
            budget_bytes=k[1],
            **summarize(v),
            ci95=intervals(v, plan["config"]["draws"], args.seed),
        )
        for k, v in data.items()
    ]
    frontier(stats)
    selected = next(r["winner"] for r in runs if r["strategy"] == args.strategy)
    report = {
        "manifest": plan["sha256"],
        "kind": args.kind,
        "tier": TIERS[args.kind],
        "points": plan["config"]["points"],
        "threshold": plan["config"]["threshold"],
        "seed": args.seed,
        "limits": limits,
        "strategy": args.strategy,
        "selected": selected,
        "runs": runs,
        "validation": stats,
        "attempts": [r for v in data.values() for block in v for r in block],
    }
    digest = b.fingerprint(report)
    args.output.mkdir(parents=True, exist_ok=False)
    b.write(args.output / "allocation.json", report)
    payload = json.dumps({k: v for k, v in report.items() if k != "attempts"}).replace(
        "<", "\\u003c"
    )
    (args.output / "index.html").write_text(HTML.replace("PAYLOAD", payload), encoding="utf-8")
    print(digest)


def confirm(args):
    plan = read_plan(args.root)
    report = json.loads(args.freeze.read_text())
    if b.fingerprint(report) != args.sha256 or report["manifest"] != plan["sha256"]:
        raise ValueError("freeze or design mismatch")
    chosen = report["selected"]
    if not chosen:
        raise ValueError("no feasible selection")
    method, budget = chosen
    c = plan["config"]
    policy = next(r for r in report["runs"] if r["strategy"] == report["strategy"])
    if (
        chosen != policy["winner"]
        or method not in c["methods"]
        or budget not in c["budgets"]
        or report["tier"] != TIERS[report["kind"]]
    ):
        raise ValueError("invalid frozen policy")
    selected_stats = next(
        s for s in report["validation"] if [s["method"], s["budget_bytes"]] == chosen
    )
    if not math.isfinite(score(selected_stats, report["limits"])):
        raise ValueError("infeasible frozen policy")
    cases = [
        g
        for g in plan["cases"]
        if g["split"] in plan["sealed"] and g["label_kind"] == report["kind"]
    ]
    configs = [(budget, s, method) for s in c["seeds"]]
    old = torch.get_num_threads()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        torch.set_num_threads(1)
        results = {}
        with (args.output / "confirmation.jsonl").open("x") as stream:
            for split in plan["sealed"]:
                blocks = []
                for g in cases:
                    if g["split"] == split:
                        block = []
                        for row in b._records(plan, [g], configs):
                            print(
                                json.dumps(
                                    dict(row, freeze=args.sha256), allow_nan=False
                                ),
                                file=stream,
                                flush=True,
                            )
                            block.append(row)
                        blocks.append(block)
                if blocks:
                    stats = summarize(blocks)
                    results[split] = dict(
                        **stats,
                        ci95=intervals(blocks, c["draws"], report["seed"]),
                        feasible=math.isfinite(score(stats, report["limits"])),
                    )
        b.write(
            args.output / "summary.json",
            {"freeze": args.sha256, "selected": chosen, "results": results},
        )
    finally:
        torch.set_num_threads(old)


HTML = """<!doctype html><meta charset=utf-8><title>Validation explorer</title>
<style>body{font:16px system-ui;background:#101920;color:#ecf1ee;margin:4%}
input,select{display:block;width:145px;background:#203441;color:white;padding:7px;border:1px solid #53828a}
label{display:inline-block;margin:6px}td,th{text-align:right;padding:9px;border-bottom:1px solid #39505c}
strong,th{color:#78e1cd}small{color:#abbeca}table{font-variant-numeric:tabular-nums}</style>
<h1>Validation explorer</h1><p id=info></p>
<div id=controls></div><p id=summary></p><table id=grid></table>
<h2>Search comparison</h2><small>Original limits and cap · replayed attempts + measured scheduler time</small>
<table id=runs></table>
<script>
const d=PAYLOAD, fields=['rms','risk','storage_bytes','latency_ns','build_ns','peak_bytes'],
fmt=x=>x==null?'—':typeof x==='number'?Number(x.toPrecision(6)):x,
row=(xs,t='td')=>'<tr>'+xs.map(x=>'<'+t+'>'+fmt(x)+'</'+t+'>').join('')+'</tr>';
info.textContent=d.kind+' · '+d.tier+' · '+d.points+' points · failure threshold '+d.threshold+
' · frozen '+d.strategy+' choice '+(d.selected||'none');
controls.innerHTML=fields.map(k=>'<label>Max '+k+'<input type=number min=0 step=any value="'+(d.limits[k]??'')+'"></label>').join('')+
'<label>Show<select id=view><option>All</option><option>Feasible</option><option>Pareto</option></select></label>';
function render(){
let rows=d.validation.map(s=>({...s,ok:!s.errors&&[...controls.querySelectorAll('input')].every((e,i)=>
e.value===''||(s[fields[i]]!=null&&s[fields[i]]<=Number(e.value)))})).sort((a,b)=>Number(b.ok)-Number(a.ok)||a.rms-b.rms);
let best=rows.find(s=>s.ok);
summary.textContent='Exhaustive validation only · best feasible '+(best?best.method+' / '+best.budget_bytes:'none')+
' · intervals are marginal 95% · edits do not change the freeze';
grid.innerHTML=row(['Method','Budget','Fits limits','Pareto',...fields,'RMS CI','Risk CI','Errors'],'th')+
rows.filter(s=>view.value==='All'||(view.value==='Feasible'?s.ok:s.pareto)).map(s=>row([s.method,s.budget_bytes,s.ok?'✓':'×',s.pareto?'◆':'',
...fields.map(k=>s[k]),...['rms','risk'].map(k=>s.ci95?.[k]?.map(fmt).join(' – ')),s.errors])).join('')}
controls.oninput=render;render();
runs.innerHTML=row(['Policy','Cap ms','Replay ms','Overhead ms','Blocks','Winner'],'th')+
d.runs.map(r=>row([r.strategy,r.cap_ns/1e6,r.replay_ns/1e6,r.overhead_ns/1e6,r.trace.length,r.winner||'none'])).join('');
</script>"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for action in (search, confirm):
        sub = commands.add_parser(action.__name__)
        sub.set_defaults(action=action)
        sub.add_argument("root", type=Path)
        sub.add_argument("output", type=Path)
        if action == search:
            sub.add_argument("--kind", choices=TIERS, required=True)
            sub.add_argument("--strategy", choices=STRATEGIES, required=True)
            sub.add_argument("--seconds", type=float, required=True)
            sub.add_argument("--seed", type=int, default=42)
            for key in METRICS:
                sub.add_argument("--" + key.replace("_", "-"), type=float)
        else:
            sub.add_argument("--freeze", type=Path, required=True)
            sub.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
