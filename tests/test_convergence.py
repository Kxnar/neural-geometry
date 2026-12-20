import json

import numpy as np
import pytest
import torch

from neural_geometry import convergence as c


@pytest.mark.parametrize(
    "shape,singular",
    [
        ("sphere", [[0, 0, 0]]),
        ("torus", [[0, 0, 0.1], [0.55, 0, 0]]),
        ("thin_box", [[0, 0, 0], [0.6, 0.6, 0], [0.55, 0, 0.03]]),
        ("double_sphere", [[0, 0.2, 0], [0.34, 0, 0], [-0.34, 0, 0]]),
    ],
)
def test_exact_sdf(shape, singular):
    x = torch.tensor(singular + [[0.8, 0.2, 0.1]], dtype=torch.float64)
    d = c.diagnostics(lambda p: c.sdf(p, shape, 0.08), x, shape, 0.08)
    assert d["excluded"] == len(singular)
    assert d["observed_lipschitz"] == pytest.approx(1)
    assert d["eikonal"]["observed_max"] < 1e-12
    for n in [2, 5, 9]:
        grid = c.grid_reference(n, shape, 0.08, c.uniform(128, 17))
        assert grid["fit_labels"] == n**3
        assert grid["metrics"]["observed_max"] <= grid["exact_arithmetic_bound"] + 1e-6


def test_linear():
    d = c.diagnostics(
        lambda x: 3 * x[:, 0] + 4 * x[:, 1], c.uniform(10, 1), "sphere", 0.08
    )
    assert d["observed_lipschitz"] == 5
    assert set(d["eikonal"].values()) == {4}
    assert c.errors(torch.tensor([-3.0, 0.0, 4.0])) == pytest.approx(
        {"l1": 7 / 3, "rms": 5 / np.sqrt(3), "observed_max": 4, "p95": 3.9, "p99": 3.98}
    )


@pytest.mark.parametrize("floor", [False, True])
def test_rates(floor):
    levels = 2.0 ** np.arange(6)
    curves = [a * levels ** (-1.3) + 0.2 * floor for a in [1, 2, 3]]
    row = c.rate(levels, curves, floor, 20, 42)
    assert row["parameters"]["exponent"] == pytest.approx(1.3, abs=1e-5)
    if floor:
        assert row["parameters"]["floor"] == pytest.approx(0.2, abs=1e-5)
    assert row["r2"] == pytest.approx(1)
    lo, hi = row["ci95"]["amplitude"]
    assert lo < 2 < hi
    assert c.rate(levels, curves[:1], floor, 20, 42)["ci95"] is None
    assert c.rate(levels, [[0] * 6], floor, 20, 42)["status"] == "constant"


def test_cli(tmp_path):
    args = [
        "--samples",
        "16",
        "8",
        "24",
        "32",
        "--steps",
        "2",
        "1",
        "--width",
        "4",
        "6",
        "--precision",
        "32",
        "64",
        "--feature",
        ".08",
        ".04",
        "--seeds",
        "2",
        "3",
        "--eval-points",
        "32",
        "--eikonal",
        ".01",
        "--bootstrap",
        "2",
    ]

    def execute(name):
        path = tmp_path / name
        c.main(["--out", str(path), *args])
        manifest, *rows = map(json.loads, path.read_text().splitlines())
        assert "neural_geometry/convergence.py" in manifest["sources"]
        return rows

    rows = execute("a")
    assert rows == execute("b")
    runs = [r for r in rows if r["kind"] == "run"]
    assert len(runs) == 8 * 2 * 2
    for row in runs:
        anchor = next(
            a for a in runs if a["seed"] == row["seed"] and a["axis"] == "anchor"
        )
        changes = {k for k, v in row["config"].items() if anchor["config"][k] != v}
        assert changes == ({row["axis"]} - {"anchor"})
        if "samples" not in changes:
            assert row["train_sha256"] == anchor["train_sha256"]
        assert row["fit_labels"] == row["config"]["samples"]
        assert (
            row["storage"]["payload_bytes"]
            == row["parameters"] * row["config"]["precision"] // 8
        )
    assert runs[0]["metrics"] != runs[len(runs) // 2]["metrics"]
    assert any(r.get("axis") == "samples" and r.get("status") == "ok" for r in rows)
    assert any(r.get("status") == "insufficient_levels" for r in rows)
    with pytest.raises(FileExistsError):
        execute("a")


@pytest.mark.parametrize(
    "options",
    [
        "--seeds 1000003",
        "--precision 16",
        "--samples 2 2",
        "--shape sphere --feature .01 .02",
    ],
)
def test_invalid(tmp_path, options):
    with pytest.raises(SystemExit):
        c.main(["--out", str(tmp_path / "bad"), *options.split()])
