import json

import numpy as np
import pytest
import torch

from neural_geometry import benchmark as b
from neural_geometry.statistics import failure_model, holm, mixed, paired


@pytest.mark.parametrize("family", b.FAMILIES)
def test_fields(family):
    g = b.case(314159, family, 0)
    p = torch.tensor(g["center"], dtype=torch.double) + torch.tensor(
        [[0.2, 0.1, 0.04], [0.53, 0.04, 0.07]], dtype=torch.double
    )
    p.requires_grad_()
    v = b.field(p, g)
    assert v.shape == (2, 1) and torch.isfinite(v).all()
    if family in ("torus", "plate", "shell", "multiscale"):
        assert g["label_kind"] == "exact_sdf"
        torch.testing.assert_close(
            torch.autograd.grad(v.sum(), p)[0].norm(dim=1), torch.ones(2, dtype=p.dtype)
        )
    else:
        assert g["label_kind"] == "implicit"


def test_cluster_inference():
    panel = [[1, 2], [2, 3], [3, 4]]
    result = paired(panel, 100, 12)
    assert result == paired(panel, 100, 12)
    assert result["n"] == 3 and result["p"] == 0.25
    assert result["dz"] == 2.5
    assert result["mixed"]["geometry_variance"] == 0.75
    assert result["mixed"]["residual_variance"] == 0.5
    assert mixed(np.array([[0, 1], [0, 1]]))["geometry_variance"] == 0
    assert paired([[1]] * 16, 99, 42)["p"] == 0.01
    assert paired([[1, 1]] * 3, 50, 0)["ci95"] == [1, 1]
    tests = [{"p": 0.04}, {"p": 0.01}, {"p": 0.03}]
    holm(tests)
    assert [r["p_holm"] for r in tests] == [0.06, 0.03, 0.06]


def test_failure_calibration():
    rows = [
        dict(
            split=s,
            geometry_id=f"{s}{i}",
            family="plate",
            radius=0.4,
            feature=0.1,
            method="nearest",
            budget_bytes=budget,
            failed=budget == 256,
        )
        for s in b.DEVELOPMENT
        for i in range(8)
        for budget in (256, 65536)
    ]
    model = failure_model(rows)
    assert model["brier"] < 0.05 and model["ece"] < 0.2
    for r in rows:
        if r["split"] == "validation":
            r["failed"] = not r["failed"]
    flipped = failure_model(rows)
    assert flipped["platt"] == model["platt"] and flipped["brier"] > 0.5
    rows[-1]["geometry_id"] = rows[0]["geometry_id"]
    with pytest.raises(ValueError, match="leakage"):
        failure_model(rows)


def test_development_run(tmp_path, monkeypatch):
    root = str(tmp_path)
    b.main(
        [
            "register",
            root,
            "--size",
            "1",
            "--points",
            "32",
            "--draws",
            "50",
            "--budgets",
            "64",
            "4096",
        ]
    )
    path = tmp_path / "manifest.json"
    plan = json.loads(path.read_text())
    assert plan == b.register(plan["config"])
    assert len({g["geometry_id"] for g in plan["cases"]}) == len(plan["cases"])
    original = b.field
    seen = set()

    def guarded(p, g):
        seen.add(g["split"])
        return original(p, g)

    monkeypatch.setattr(b, "field", guarded)
    b.main(["run", root])
    assert seen == set(b.DEVELOPMENT)
    rows = [
        json.loads(line)
        for line in (tmp_path / "attempts.jsonl").read_text().splitlines()
    ]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(rows) == summary["attempts"] == 192
    assert len({r["uniform_sha256"] for r in rows}) == 24
    assert {r["family"] for r in rows} == set(b.FAMILIES) - {"shell", "periodic"}
    assert all(
        r["failed"] and r["status"] == "infeasible"
        if r["budget_bytes"] == 64
        else r["status"] == "ok" and r["storage"]["total_bytes"] <= 4096
        for r in rows
    )
    assert sorted(r["n"] for r in summary["contrasts"]) == [0, 0, 3, 3]
    plan["config"]["threshold"] = 1
    path.write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        b.main(["run", root])


def test_partial_seed_failure(tmp_path, monkeypatch):
    b.main(["register", str(tmp_path), "--size", "1", "--points", "12", "--draws", "9"])
    plan = json.loads((tmp_path / "manifest.json").read_text())
    original = b.fit

    def broken(method, labels, budget, seed, *args):
        if method == "trilinear" and seed == 1 and labels.g["family"] == "plate":
            raise RuntimeError("synthetic failure")
        return original(method, labels, budget, seed, *args)

    monkeypatch.setattr(b, "fit", broken)
    rows = list(b.records(plan))
    assert sum(r.get("error") == "RuntimeError: synthetic failure" for r in rows) == 4
    result = b.analyze(rows, plan["config"])
    exact = next(c for c in result["contrasts"] if c["label_kind"] == "exact_sdf")
    assert exact["excluded"] == 1 and exact["n"] == 2
