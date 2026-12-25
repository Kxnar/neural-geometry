import json

import numpy as np
import pytest

from neural_geometry import survival as sv
from neural_geometry import thin_features as tf


def config(**changes):
    base = dict(
        families=["gap_balls"], methods=["trilinear", "siren"], widths=[0.04, 0.3],
        budgets=[4096], seeds=[0], seed=1000, spread=False, threshold=0.05, shapes=1,
        points=512, steps=2, batch=16, max_cells=60_000,
    )
    return {**base, **changes}


def test_confirmation_shapes_need_a_freeze():
    for changes in ({"families": ["gap_links"]}, {"seed": 9001}, {"seed": 1020}):
        with pytest.raises(ValueError, match="frozen"):
            sv.register(config(**changes))
    assert sv.register(config(seed=9001), {"methods": []})["frozen"] is not None


def test_run_resume_and_report(tmp_path):
    study = tmp_path / "study"
    sv.main([
        "register", str(study), "--families", "gap_balls", "--methods", "trilinear", "siren",
        "--widths", "0.04", "0.3", "--budgets", "64", "4096", "--shapes", "1", "--points", "512",
        "--steps", "2", "--batch", "16", "--max-cells", "60000",
    ])
    plan = json.loads((study / "manifest.json").read_text())
    jobs = [(g, m, b, 0, plan["config"], plan["sha256"])
            for g in plan["cases"] for m in ("trilinear", "siren") for b in (64, 4096)]
    rows = [sv.attempt(job) for job in jobs]
    (study / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sv.main(["run", str(study), "--processes", "1"])  # nothing left to do
    kept = [json.loads(x) for x in (study / "attempts.jsonl").read_text().splitlines()]
    assert len(kept) == 8 and len({sv.key(r) for r in kept}) == 8
    for r in kept:
        if r["budget_bytes"] == 64:
            assert r["status"] == "infeasible" and r["verdict"] == "lost"
        elif r["method"] == "siren":
            assert r["certified"] and r["verdict"] in ("survived", "lost", "undecided")
            if r["verdict"] == "undecided":
                assert "sampled_level" in r
        else:
            assert r["verdict"] == ("survived" if r["width"] == 0.3 else "lost")
    groups = json.loads((study / "summary.json").read_text())["groups"]
    assert sum(g["n"] for g in groups) == 8


def test_nearest_bounds_are_exact():
    g = tf.thin_case(1000, "wall_sphere", 0, 0.1)
    field = sv.fit("nearest", sv.Source(g), 4096, 0)
    bounds, base = sv.BOUNDS["nearest"](field)
    # Cells strictly inside one voxel are exact constants (zero width).
    n = field.metadata["resolution"]
    voxel_centers = np.linspace(-1, 1, n)
    centers = np.stack(
        np.meshgrid(voxel_centers, voxel_centers, voxel_centers, indexing="ij"), -1
    ).reshape(-1, 3)
    low, high = bounds(centers, 0.25 / base)
    assert np.max(high - low) == 0.0
    # Cells touching a voxel boundary include both adjacent voxels so float32
    # points 1 ulp from the border remain contained.
    c = np.array([[0.0625, 0.0625, 0.0625]])
    lo_b, hi_b = bounds(c, 1 / base)
    x_in = np.nextafter(np.float32(0.125), np.float32(0.0))
    val = field.query(
        sv.torch.tensor([[x_in, np.float32(0.0625), np.float32(0.0625)]])
    ).item()
    assert lo_b[0] - tf.SLACK <= val <= hi_b[0] + tf.SLACK


def test_all_nine_methods_registered_in_bounds():
    expected = {
        "nearest",
        "trilinear",
        "octree",
        "chebyshev",
        "rbf",
        "mesh",
        "siren",
        "fourier",
        "hash_grid",
    }
    assert expected <= set(sv.BOUNDS)


def test_half_width_recovers_a_known_curve():
    rng = np.random.default_rng(3)
    w = np.exp(rng.uniform(np.log(0.01), np.log(0.16), 4000))
    p = 1 / (1 + np.exp(-4 * np.log(w / 0.05)))
    assert sv.half_width(w, rng.random(4000) < p) == pytest.approx(0.05, rel=0.08)
    assert sv.half_width([0.01, 0.1], [1, 1]) is None
    assert sv.half_width([0.01, 0.1, 0.01, 0.1], [1, 0, 1, 0]) is None
    assert sv.wilson(0, 10)[0] == pytest.approx(0, abs=1e-12)
    assert sv.wilson(10, 10)[1] == pytest.approx(1)
