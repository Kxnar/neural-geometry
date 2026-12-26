"""Repeat the network comparison on an explicitly supplied development roster only."""

import argparse
import json
import math
from pathlib import Path

import torch

from . import confirmation as cf
from . import study_contract as contract
from . import thin_features as tf
from .benchmark import fingerprint
from .survival import DEVELOPMENT_SEEDS
from .trained_siren import run_groups


def panel(roster):
    """Check *every* descriptor before drawing even the first development case."""
    cases = roster["cases"]
    if len(cases) != 48 or {g["family"] for g in cases} != set(tf.DEVELOPMENT_FAMILIES):
        raise ValueError("expected the four development families and 48 cases")
    for g in cases:
        if (
            set(g) != {"family", "seed", "index", "width"}
            or type(g["seed"]) is not int
            or g["seed"] not in DEVELOPMENT_SEEDS
            or type(g["index"]) is not int
            or g["index"] < 0
            or (g["width"] is not None and not tf.WIDTHS[0] <= g["width"] <= tf.WIDTHS[1])
        ):
            raise ValueError("invalid development descriptor")
    specs = []
    for settings in roster["candidates"]:
        if set(settings) != {"variant", "steps", "near", "frequency", "lr"}:
            raise ValueError("incomplete candidate")
        spec = {**contract.SIREN, **settings}
        contract.check_network(spec)
        if spec in specs:
            raise ValueError("duplicate candidate")
        specs.append(spec)
    baseline = dict(contract.SIREN, steps=20000, lr=0.001)
    if baseline not in specs or contract.SIREN not in specs:
        raise ValueError("include both the previous reference and the development favourite")
    shapes = [tf.thin_case(**g) for g in cases]
    if len({(g["geometry_id"], g["width"]) for g in shapes}) != 48:
        raise ValueError("duplicate development case")
    return contract.seal(
        dict(
            schema="siren-selection-1",
            roster=roster,
            cases=shapes,
            runtime=contract.runtime(),
            sources=contract.sources(),
        )
    ), specs


def rank(plan, specs, panels):
    """Maximise sampled survival, then minimise failures and paired-panel RMS."""
    scores = []
    for spec, rows in zip(specs, panels, strict=True):
        contract.validate(plan, rows, ["siren"], network=spec)
        ok = [r for r in rows if r["status"] == "ok"]
        scores.append(
            dict(
                settings=spec,
                kept=sum(r["estimate"] == "survived" for r in ok),
                failures=len(rows) - len(ok),
                mean_rms=math.fsum(r["rms"] for r in ok) / len(ok) if ok else None,
                panel_sha256=fingerprint(rows),
            )
        )
    if not any(not r["failures"] for r in scores):
        raise ValueError("no candidate completed the full development panel")
    winner = min(
        scores,
        key=lambda r: (
            -r["kept"],
            r["failures"],
            r["mean_rms"] if r["mean_rms"] is not None else math.inf,
            r["settings"] != contract.SIREN,
        ),
    )
    return contract.seal(
        dict(
            manifest=plan["sha256"],
            scores=scores,
            winner=winner["settings"],
            rule="sampled survival, fewer failures, lower arithmetic mean RMS, preferred setting, roster order",
        )
    )


def receipt(root, *, require_rehearsal=False):
    """Reconstruct the decision from rows before accepting it for a later freeze."""
    plan = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    expected, specs = panel(plan["roster"])
    if expected != plan:
        raise ValueError("selection manifest, code or runtime changed")
    rows = [
        [
            json.loads(line)
            for line in (root / f"candidate-{i}.jsonl").read_text(encoding="utf8").splitlines()
        ]
        for i in range(len(specs))
    ]
    result = rank(plan, specs, rows)
    if result != json.loads((root / "selection.json").read_text(encoding="utf8")):
        raise ValueError("selection does not match the recorded development results")
    if require_rehearsal:
        report = rehearsal_report(root / "rehearsal", result["winner"])
        if report != json.loads((root / "rehearsal.json").read_text(encoding="utf8")):
            raise ValueError("development rehearsal does not match the complete panels")
        result = contract.seal(
            dict(selection=result, winner=result["winner"], rehearsal=fingerprint(report))
        )
    return result


def rehearsal_report(root, spec):
    plans = cf.development(spec)
    cpu, networks = [], []
    for name, expected in zip(("thin", "rms"), plans, strict=True):
        folder = root / name
        if expected != json.loads((folder / "manifest.json").read_text(encoding="utf8")):
            raise ValueError("development rehearsal manifest changed")
        cpu.append(cf.read(folder / "attempts.jsonl"))
        networks.append(cf.read(folder / "siren-sampled.jsonl"))
    return cf.analyse(plans[0], cpu[0], plans[1], cpu[1], *networks, rehearsal=True)


def rehearse(root, spec):
    plans = cf.development(spec)
    if not root.exists():
        cf.write_plans(root, plans)
        cf.cpu(root, plans, processes=1, reserve=2**31)
    for name, plan in zip(("thin", "rms"), plans, strict=True):
        folder = root / name
        if plan != json.loads((folder / "manifest.json").read_text(encoding="utf8")):
            raise ValueError("development rehearsal manifest changed")
        contract.validate(plan, cf.read(folder / "attempts.jsonl"), cf.METHODS)
        run_groups(plan, spec, folder / "siren-sampled.jsonl", resume=True)
    report = rehearsal_report(root, spec)
    (root.parent / "rehearsal.json").write_text(
        json.dumps(report, allow_nan=False, indent=2), encoding="utf8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    plan, specs = panel(json.loads(args.roster.read_text(encoding="utf8")))
    if not torch.cuda.is_available():
        parser.error("development selection requires the GPU host")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.json"
    if manifest.exists():
        if plan != json.loads(manifest.read_text(encoding="utf8")):
            parser.error("roster, sources or environment changed")
    else:
        manifest.write_text(json.dumps(plan, allow_nan=False, indent=2), encoding="utf8")
    panels = [
        run_groups(plan, s, args.out / f"candidate-{i}.jsonl", resume=True) for i, s in enumerate(specs)
    ]
    result = rank(plan, specs, panels)
    (args.out / "selection.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf8")
    rehearse(args.out / "rehearsal", result["winner"])
    print(json.dumps(receipt(args.out, require_rehearsal=True)["winner"], indent=2))


if __name__ == "__main__":
    main()
