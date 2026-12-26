"""Train many small SIRENs at once on a GPU: the neural reference at a byte budget.

The CPU benchmark gives each network 100 steps, which says little about what a
network of that size can store. Here every shape gets its own network and all of
them train together with stacked weights. Optionally the hidden matrices are
rounded to int16 per output row, which buys a wider network for the same bytes.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from . import benchmark, study_contract as contract
from . import thin_features as tf
from .baselines import Fitted
from .compact_field import canonical
from .confirmation import accuracy
from .models import Field
from .survival import NEAR, patient, sampled_verdict

OMEGA = 30.0
VARIANTS = {
    "float32-depth2": (2, False),
    "int16-depth2": (2, True),
    "int16-depth3": (3, True),
}


def metadata(width, depth, quantised):
    return {"kind": "siren", "width": width, "depth": depth, "hidden": "int16" if quantised else "float32"}


def stored_bytes(width, depth, quantised):
    hidden = (depth - 1) * width * (width * (2 if quantised else 4) + (4 if quantised else 0))
    floats = 3 * width + depth * width + width + 1
    return hidden + 4 * floats + len(canonical(metadata(width, depth, quantised)))


def widest(budget, depth, quantised):
    width = 1
    while stored_bytes(width + 1, depth, quantised) <= budget:
        width += 1
    return width


def forward(weights, biases, x):
    """x: (models, points, 3) -> (models, points)."""
    for w, b in zip(weights[:-1], biases[:-1], strict=True):
        x = torch.sin(OMEGA * torch.baddbmm(b, x, w))
    return torch.baddbmm(biases[-1], x, weights[-1])[..., 0]


def round_rows(w):
    """Symmetric int16 per output unit. Weights are (models, inputs, outputs)."""
    scale = w.abs().amax(1, keepdim=True).clamp_min(1e-30) / 32767
    return (w / scale).round().clamp(-32767, 32767) * scale


def train(
    labels,
    width,
    depth,
    quantised,
    steps=20000,
    batch=4096,
    pool=1_000_000,
    near=0.5,
    lr=1e-3,
    frequency=OMEGA,
    seed=0,
    device="cuda",
):
    """One network per label function. Returns stacked weights and biases.

    frequency scales the initial first layer, which sets the detail a SIREN starts with.
    """
    generator = torch.Generator(device).manual_seed(seed)
    points = torch.rand(pool, 3, generator=generator, device=device) * 2 - 1
    target = torch.stack([torch.cat([f(p)[:, 0] for p in points.split(250_000)]) for f in labels])
    # Row m lists the pool points close to surface m, cycled to a common length.
    close = [(t.abs() < NEAR).nonzero()[:, 0] for t in target]
    length = max(1, *(len(c) for c in close))
    close = torch.stack(
        [
            c[torch.arange(length, device=device) % len(c)]
            if len(c)
            else torch.arange(length, device=device)
            for c in close
        ]
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        models = [Field("siren", width, depth) for _ in labels]
    layers = [[m.net[i].linear for i in range(depth)] + [m.net[depth]] for m in models]
    weights = [torch.stack([m[i].weight.detach().T for m in layers]).to(device) for i in range(depth + 1)]
    weights = [w.requires_grad_() for w in (weights[0] * frequency / OMEGA, *weights[1:])]
    biases = [
        torch.stack([m[i].bias.detach()[None] for m in layers]).to(device).requires_grad_()
        for i in range(depth + 1)
    ]
    optimizer = torch.optim.Adam(weights + biases, lr=lr, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, lr / 100)
    many, extra = len(labels), int(near * batch)
    for _ in range(steps):
        index = torch.randint(pool, (many, batch), generator=generator, device=device)
        if extra:
            index[:, :extra] = close.gather(
                1, torch.randint(length, (many, extra), generator=generator, device=device)
            )
        optimizer.zero_grad(set_to_none=True)
        error = forward(weights, biases, points[index]) - target.gather(1, index)
        # Summed over networks: each one sees exactly its own mean squared error.
        error.square().mean(1).sum().backward()
        optimizer.step()
        schedule.step()
    weights = [w.detach() for w in weights]
    if quantised:
        weights[1:-1] = [round_rows(w) for w in weights[1:-1]]
    return weights, [b.detach() for b in biases]


def single(weights, biases, m, width, depth, quantised):
    """Network m as a field that takes and returns CPU tensors."""
    w, b = [x[m : m + 1] for x in weights], [x[m : m + 1] for x in biases]

    @torch.no_grad()
    def query(p):
        parts = [forward(w, b, c[None].to(w[0].device))[0] for c in p.split(262_144)]
        return torch.cat(parts).cpu()[:, None]

    details = metadata(width, depth, quantised)
    return Fitted(query, details, stored_bytes(width, depth, quantised) - len(canonical(details)))


def exact(p, g):
    return (tf.thin_sdf if g["family"] in tf.FAMILIES else benchmark.field)(p, g)


def measure(field, g):
    row = accuracy(field, g, exact)
    # The earlier families have no feature of known width.
    return {**row, **sampled_verdict(field.query, g)} if "width" in g else row


def train_group(group, spec, manifest, device="cuda"):
    """The complete ordered group is the unit of work, even after an OOM."""
    depth, quantised = VARIANTS[spec["variant"]]
    width = widest(spec["budget"], depth, quantised)
    labels = [lambda p, g=g: exact(p.double(), g).float() for g in group]
    options = {k: spec[k] for k in ("steps", "batch", "pool", "near", "lr", "frequency", "seed")}
    clock = perf_counter()
    stack = train(labels, width, depth, quantised, device=device, **options)
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = (perf_counter() - clock) / len(group)
    rows = []
    for m, g in enumerate(group):
        field = single(*stack, m, width, depth, quantised)
        row = {k: g[k] for k in ("geometry_id", "family", "kind", "width") if k in g}
        row.update(
            manifest=manifest,
            method="siren",
            budget_bytes=spec["budget"],
            train_s=seconds,
            seed=spec["seed"],
            settings=spec,
            group=contract.group_id(group, spec),
            fit_labels=spec["pool"],
            evidence="sampled",
        )
        try:
            row.update(measure(field, g), status="ok")
        except FloatingPointError as error:
            row.update(status="error", error=str(error))
            if "width" in g:
                row["estimate"] = "lost"
        rows.append(row)
    return rows


def run_groups(plan, spec, out, *, resume=False, device="cuda", limit=None):
    """Write checkpoints only after whole groups. Never regroup a partial run."""
    contract.verify(plan)
    cases = plan["cases"]
    rows = []
    if out.exists():
        if not resume:
            raise FileExistsError("a confirmation restart needs a new run directory")
        rows = [json.loads(line) for line in out.read_text().splitlines()]
    done = len(rows)
    if done > len(cases) or (done != len(cases) and done % spec["together"]):
        raise ValueError("incomplete training group")
    if rows:
        # A prefix still belongs to the original manifest.
        contract.validate(plan, rows, ["siren"], network=spec, prefix=done)
    for group in contract.groups(cases[done:], spec):
        if limit is not None and len(rows) >= limit:
            break
        rows.extend(patient(partial(train_group, group, spec, plan["sha256"], device)))
        contract.validate(plan, rows, ["siren"], network=spec, prefix=len(rows))
        tmp = out.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
        tmp.replace(out)
        print(f"{len(rows)}/{len(cases)} networks", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    for name in ("budget", "steps", "near", "lr", "frequency", "together", "batch", "pool", "seed"):
        parser.add_argument("--" + name, type=type(contract.SIREN[name]))
    parser.add_argument("--limit", type=int, help="development only, rounds up to whole groups")
    args = parser.parse_args(argv)
    plan = json.loads((args.study / "manifest.json").read_text(encoding="utf8"))
    contract.verify(plan)
    supplied = {k: vars(args)[k] for k in contract.SIREN if vars(args)[k] is not None}
    if plan["frozen"]:
        from .confirmation import checked_plans

        if plan not in checked_plans(args.study.parent):
            parser.error("unexpected manifest")
        spec = plan["frozen"]["siren"]
        if args.limit is not None or any(spec[k] != v for k, v in supplied.items()):
            parser.error("the freeze fixes the entire network panel")
        name = "siren-sampled"
    else:
        spec = {**contract.SIREN, "steps": 20000, "lr": 0.001, **supplied}
        if any(g["family"] not in tf.DEVELOPMENT_FAMILIES for g in plan["cases"]):
            parser.error("only development families may use an unfrozen study")
        name = "siren-" + benchmark.fingerprint(spec)[:16]
    run_groups(plan, spec, args.study / (name + ".jsonl"), resume=not plan["frozen"], limit=args.limit)


if __name__ == "__main__":
    main()
