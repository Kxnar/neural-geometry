import json

import numpy as np
import pytest
import torch

from neural_geometry.baselines import BUDGETS, TIERS, Labels, fit
from neural_geometry.compare import break_even, main
from neural_geometry.geometry import sdf
from neural_geometry.triangle_field import TriangleField


@pytest.mark.parametrize("method", TIERS)
def test_fit_repeatable_budgeted_and_no_query_labels(method):
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, -1.0, -1.0]])
    labels = Labels("sphere", 0.08)
    field = fit(method, labels, 4096, 7, 2, 16)
    before = labels.count
    with torch.no_grad():
        values = field.query(points)
        repeat = fit_again(method, points)
    assert before == labels.count
    assert (before == 0) == (method == "oracle")
    assert values.shape == (3, 1) and torch.isfinite(values).all()
    torch.testing.assert_close(values, repeat)
    assert field.storage()["total_bytes"] <= 4096
    if method in ("nearest", "trilinear", "octree", "oracle"):
        torch.testing.assert_close(values, sdf(points, "sphere"))
    if method == "mesh":
        assert field.metadata["nodes"] > 1
        assert values[0] < 0 and values[1] > 0
    if method in ("siren", "fourier", "hash_grid"):
        assert before == 32
        assert field.payload_bytes == sum(
            t.nbytes for t in field.query.state_dict().values()
        )


@torch.enable_grad()
def fit_again(method, points):
    return fit(method, Labels("sphere", 0.08), 4096, 7, 2, 16).query(points).detach()


def test_cube_signed_distance_edges_and_diagonal():
    from scipy.spatial import ConvexHull

    vertices = torch.cartesian_prod(*[torch.tensor([-0.5, 0.5])] * 3).numpy()
    cube = TriangleField(vertices, ConvexHull(vertices).simplices)
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.2, 0.2],
            [0.5, 0.0, 0.0],
            [-0.7, 0.1, 0.1],
            [0.6, 0.6, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )
    expected = [-0.5, -0.1, 0, 0.2, np.sqrt(0.02), np.sqrt(0.75)]
    np.testing.assert_allclose(cube(points).flatten(), expected, atol=1e-6)


def test_chebyshev_interpolates_nodes():
    field = fit("chebyshev", Labels("torus", 0.1), 4096, 0)
    n = field.metadata["resolution"]
    axis = torch.cos(torch.pi * (torch.arange(n) + 0.5) / n)
    points = torch.cartesian_prod(axis, axis, axis)
    torch.testing.assert_close(
        field.query(points), sdf(points, "torus", 0.1), atol=2e-6, rtol=0
    )


def test_records(tmp_path):
    out = tmp_path / "comparison.jsonl"
    threads = torch.get_num_threads()
    try:
        main(
            [
                "--out",
                str(out),
                "--methods",
                "oracle",
                "trilinear",
                "mesh",
                "--seeds",
                "2",
                "3",
                "--budgets",
                "64",
                "4096",
                "--eval-points",
                "32",
                "--resolution",
                "9",
                "--surface-samples",
                "64",
                "--repeats",
                "2",
            ]
        )
    finally:
        torch.set_num_threads(threads)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 12
    assert len({r["uniform_sha256"] for r in rows}) == 1
    for row in rows:
        if row["budget_bytes"] == 64 and row["method"] != "oracle":
            assert row["status"] == "infeasible" and row["reason"]
            continue
        assert row["status"] == "ok"
        assert row["metrics"]["component_count_match"]
        assert len(row["query_batch_ns"]) == 2
        if row["method"] == "oracle":
            assert row["metrics"]["uniform_sdf_mae"] == 0
            assert row["break_even_queries"] is None
    assert BUDGETS[0] == 4096 and BUDGETS[-1] == 4194304
    assert break_even(10, 9, 6, 4) == 14
    assert break_even(10, 6, 9, 4) is None
