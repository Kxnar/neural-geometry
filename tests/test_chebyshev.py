"""Contract tests for the Chebyshev evaluator: every path, one tolerance."""

import copy
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neural_geometry import chebyshev
from neural_geometry.baselines import Labels, fit, polynomial
from neural_geometry.benchmark import FAMILIES, Source, case
from neural_geometry.chebyshev import (
    ChebyshevField,
    chebyshev_basis,
    evaluate_reference_f64,
)
from neural_geometry.evaluation import geometry_metrics

native = pytest.mark.skipif(
    not chebyshev.extension_available(), reason="compiled extension not built"
)
BACKENDS = ["numpy"] + [
    pytest.param(name, marks=native) for name in ("cpp", "cpp_scalar")
]
BUDGETS = {4096: 9, 65536: 25, 524288: 50, 4194304: 101}


@pytest.fixture(scope="module")
def coefficients():
    cache = {}

    def get(budget=65536, family="torus"):
        key = budget, family
        if key not in cache:
            fitted = fit("chebyshev", Source(case(777, family, 0)), budget, 0)
            cache[key] = fitted.query.coeff
        return cache[key]

    return get


def probes(n, count, seed=0):
    """Random points, corners, edges, faces, nodes and points a few ulps from +-1."""
    rng = np.random.default_rng(seed)
    one = np.float32(1)
    close = [one, -one]
    for sign in (1, -1):
        x = np.float32(sign)
        for _ in range(3):
            x = np.nextafter(x, np.float32(0))
            close.append(x)
    nodes = np.cos(np.pi * (np.arange(n) + 0.5) / n).astype(np.float32)
    special = rng.choice(np.concatenate((close, nodes, [0])), (count // 4, 3))
    faces = rng.uniform(-1, 1, (count // 4, 3))
    faces[np.arange(len(faces)), rng.integers(0, 3, len(faces))] = rng.choice(
        [-1, 1], len(faces)
    )
    corners = np.stack(np.meshgrid(*[[-1, 1]] * 3), -1).reshape(-1, 3)
    points = np.concatenate((corners, special, faces, rng.uniform(-1, 1, (count, 3))))
    return points.astype(np.float32)


def gradient_reference(coeff, points):
    c = coeff.astype(np.float64)
    out = []
    for axis in range(3):
        t = [chebyshev_basis(points[:, a], n, a == axis) for a, n in enumerate(c.shape)]
        out.append(np.einsum("ijk,ib,jb,kb->b", c, *t, optimize=True))
    return np.stack(out, 1)


def limit(reference):
    return 1e-6 * max(1.0, np.abs(reference).max())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("budget", BUDGETS)
def test_contract_against_float64_and_shipped_evaluator(coefficients, backend, budget):
    coeff = coefficients(budget)
    n = BUDGETS[budget]
    assert coeff.shape == (n, n, n)
    points = probes(n, 60 if n > 50 else 400)
    value = ChebyshevField(coeff, backend=backend).evaluate_numpy(points)
    reference = evaluate_reference_f64(coeff, points)
    assert np.abs(value - reference).max() <= limit(reference)
    shipped = polynomial(coeff, torch.from_numpy(points)).numpy()[:, 0]
    assert np.abs(value - shipped).max() <= 2e-6


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (1, 2, 9), (2, 1, 1), (3, 5, 8), (7, 4, 17), (25, 6, 3), (4, 33, 16)]
)
def test_small_and_non_cubic_coefficients(backend, shape):
    rng = np.random.default_rng(0)
    decay = 1 + sum(np.ix_(*[np.arange(n) for n in shape]))
    coeff = (rng.normal(size=shape) / decay**4).astype(np.float32)
    points = probes(8, 60)
    value, slope = ChebyshevField(coeff, backend=backend).value_and_gradient_numpy(points)
    reference = evaluate_reference_f64(coeff, points)
    assert np.abs(value - reference).max() <= limit(reference)
    gradient = gradient_reference(coeff, points)
    assert np.abs(slope - gradient).max() <= 3 * limit(gradient)


@pytest.mark.parametrize("table", [False, pytest.param(True, marks=native)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_sizes_splits_and_strides(coefficients, backend, table):
    field = ChebyshevField(coefficients(), backend=backend)
    if table and not field.build_table():
        assert backend == "numpy"
        return
    points = probes(25, 250)
    whole = field.evaluate_numpy(points)
    np.testing.assert_array_equal(whole, field.evaluate_numpy(points))
    for size in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 127, 128, 129, 145):
        np.testing.assert_allclose(field.evaluate_numpy(points[:size]), whole[:size], rtol=0, atol=2e-6)
    tensor = torch.from_numpy(points)
    empty = field(tensor[:0])
    assert empty.shape == (0, 1) and empty.dtype == torch.float32
    expected = torch.from_numpy(whole)[:, None]
    for view, wanted in (
        (tensor[::3], expected[::3]),
        (torch.cat((tensor, tensor), 1)[:, 1:4].flip(1), None),
        (tensor.T.contiguous().T, expected),
    ):
        wanted = field(view.clone().contiguous()) if wanted is None else wanted
        torch.testing.assert_close(field(view), wanted, rtol=0, atol=2e-6)
    backwards = field.evaluate_numpy(points[::-1])[::-1]
    np.testing.assert_allclose(backwards, whole, rtol=0, atol=2e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradient_shares_values_and_matches_float64(coefficients, backend):
    coeff = coefficients()
    field = ChebyshevField(coeff, backend=backend)
    points = probes(25, 400)
    value, slope = field.value_and_gradient_numpy(points)
    np.testing.assert_allclose(value, field.evaluate_numpy(points), rtol=0, atol=1e-6)
    reference = gradient_reference(coeff, points)
    assert np.abs(slope - reference).max() <= limit(reference) * 5
    a, b = field.value_and_gradient(torch.from_numpy(points))
    assert a.shape == (len(points), 1) and b.shape == (len(points), 3)
    empty = field.value_and_gradient(torch.empty(0, 3))
    assert empty[0].shape == (0, 1) and empty[1].shape == (0, 3)


@native
@pytest.mark.parametrize("family", FAMILIES)
def test_table_keeps_its_bounds(coefficients, family):
    coeff = coefficients(family=family)
    points = probes(25, 6000)  # enough to visit the blocks in sorted order
    reference = evaluate_reference_f64(coeff, points)
    gradient = gradient_reference(coeff, points[:2000])
    for backend in ("cpp", "cpp_scalar"):
        field = ChebyshevField(coeff, backend=backend)
        assert field.build_table(gradient=True)
        info = field.table_info
        assert info["value_bound"] <= 5e-7 and info["gradient_bound"] <= 1e-4
        assert info["bytes"] < 20 * 2**20
        value, slope = field.value_and_gradient_numpy(points)
        assert np.abs(value - reference).max() <= limit(reference)
        assert np.abs(slope[:2000] - gradient).max() <= 1e-4 + 5 * limit(gradient)
        assert np.abs(field.evaluate_numpy(points) - reference).max() <= limit(reference)


@native
def test_table_with_few_blocks_uses_wide_and_dense_blocks(coefficients):
    coeff = coefficients()
    points = probes(25, 3000)
    reference = evaluate_reference_f64(coeff, points)
    seen = {"wide_blocks": 0, "dense_blocks": 0}
    for blocks in (3, 9, 13):
        field = ChebyshevField(coeff)
        assert field.build_table(blocks=blocks, gradient=True)
        for key in seen:
            seen[key] += field.table_info[key]
        value, _ = field.value_and_gradient_numpy(points)
        assert np.abs(value - reference).max() <= limit(reference)
    assert min(seen.values()) > 0


@native
@pytest.mark.parametrize("family", FAMILIES)
def test_table_bounds_hold_where_truncation_exceeds_rounding(coefficients, family):
    coeff = coefficients(family=family)
    points = probes(25, 6000)
    reference, gradient = evaluate_reference_f64(coeff, points), gradient_reference(coeff, points)
    for tol in (1e-5, 1e-3):
        field = ChebyshevField(coeff)
        assert field.build_table(gradient=True, value_tol=tol, gradient_tol=100 * tol)
        value, slope = field.value_and_gradient_numpy(points)
        error, slope_error = np.abs(value - reference).max(), np.abs(slope - gradient).max()
        assert error <= field.table_info["value_bound"] + limit(reference) <= tol + limit(reference)
        assert slope_error <= field.table_info["gradient_bound"] + 5 * limit(gradient)
        assert error > 0.01 * tol  # the tolerance is used, not ignored


@native
@pytest.mark.parametrize("count", [40, 6000])  # in the order given, and block by block
def test_table_sends_outside_points_to_the_dense_kernel(coefficients, count):
    plain, field = (ChebyshevField(coefficients()) for _ in range(2))
    assert field.build_table()
    points = probes(25, count)
    points[3] = [1.01, 0, 0]
    points[5, 1] = np.nan
    points[7, 2] = np.inf
    a, b = plain.evaluate_numpy(points), field.evaluate_numpy(points)
    np.testing.assert_allclose(a[3], b[3], rtol=1e-5)
    assert np.isnan(b[5]) and not np.isfinite(b[7])
    keep = ~np.isin(np.arange(len(a)), (3, 5, 7))
    np.testing.assert_allclose(a[keep], b[keep], rtol=0, atol=1e-6)


@native
def test_table_and_dense_queries_share_a_coefficient_snapshot():
    coeff = np.zeros((25, 25, 25), np.float32)
    coeff[0, 0, 0] = 1
    field = ChebyshevField(coeff)
    assert field.build_table()
    coeff[0, 0, 0] = 2
    # The second point uses the dense fallback even with a table.
    points = np.array([[0, 0, 0], [1.01, 0, 0]], np.float32)
    np.testing.assert_array_equal(field.evaluate_numpy(points), [1, 1])
    field.drop_table()
    np.testing.assert_array_equal(field.evaluate_numpy(points), [1, 1])


@native
def test_table_limits_and_copies(coefficients):
    field = ChebyshevField(coefficients())
    assert not field.build_table(max_bytes=100_000) and field.table_info is None
    assert not field.build_table(blocks=20, max_bytes=2**20) and field.table_info is None
    assert not ChebyshevField(coefficients(4096)).build_table()
    assert not ChebyshevField(coefficients(), backend="numpy").build_table()
    assert field.build_table()
    points = probes(25, 50)
    for other in (copy.deepcopy(field), pickle.loads(pickle.dumps(field))):
        assert other.table_info is None
        np.testing.assert_allclose(
            other.evaluate_numpy(points), field.evaluate_numpy(points), rtol=0, atol=1e-6
        )
    # A value-only table must not serve gradients with an unproven bound.
    slope = field.value_and_gradient_numpy(points)[1]
    reference = gradient_reference(field.coeff, points)
    assert np.abs(slope - reference).max() <= 5 * limit(reference)
    field.drop_table()
    assert field.table_info is None


@native
def test_threads_agree_with_one_thread(coefficients):
    points = probes(25, 9000)
    for table in (False, True):
        one, four = ChebyshevField(coefficients()), ChebyshevField(coefficients(), num_threads=4)
        if table:
            assert one.build_table() and four.build_table()
        np.testing.assert_allclose(
            one.evaluate_numpy(points), four.evaluate_numpy(points), rtol=0, atol=2e-6
        )


@native
def test_native_rejects_bad_buffers():
    ext = chebyshev._native
    coeff, points, out = np.ones((2, 2, 2), "f"), np.zeros((4, 3), "f"), np.empty(4, "f")
    for bad, error in (
        ((coeff.astype("d"), points, out), TypeError),
        ((coeff[0], points, out), TypeError),
        ((coeff, points[:, :2].copy(), out), ValueError),
        ((coeff, points, out[:3]), ValueError),
        ((coeff, points, out, np.empty((3, 3), "f")), ValueError),
        ((np.empty((0, 2, 2), "f"), points, out), ValueError),
    ):
        with pytest.raises(error):
            ext.evaluate(*bad)


def test_falls_back_to_numpy_without_the_extension(coefficients, monkeypatch):
    monkeypatch.setattr(chebyshev, "_native", None)
    field = ChebyshevField(coefficients())
    assert field.active_backend == "numpy" and chebyshev.extension_info() is None
    assert not field.build_table()
    points = probes(25, 50)
    reference = evaluate_reference_f64(field.coeff, points)
    assert np.abs(field.evaluate_numpy(points) - reference).max() <= limit(reference)
    with pytest.raises(RuntimeError):
        ChebyshevField(coefficients(), backend="cpp")


def test_grid_matches_points(coefficients):
    field = ChebyshevField(coefficients())
    axes = [torch.linspace(-1, 1, m) for m in (7, 18, 5)]
    points = torch.cartesian_prod(*axes)
    grid = field.evaluate_grid(*axes, slab=3)
    assert grid.shape == (7, 18, 5) and grid.dtype == np.float32
    reference = evaluate_reference_f64(field.coeff, points)
    assert np.abs(grid.ravel() - reference).max() <= 1e-7 * max(1, np.abs(reference).max())
    assert field.evaluate_grid([], [0.0], [0.0]).shape == (0, 1, 1)
    starts = [start for start, _ in field.grid_slabs(*axes, slab=3)]
    assert starts == [0, 3, 6]


def test_geometry_metrics_agree_between_grid_and_points():
    field = fit("chebyshev", Labels("torus", 0.1), 65536, 0).query
    args = SimpleNamespace(
        resolution=33, shape="torus", feature=0.1, surface_samples=500, eval_seed=3, out=None
    )
    fast = geometry_metrics(field, args, "cpu", write_artifacts=False)
    slow = geometry_metrics(lambda p: field(p), args, "cpu", write_artifacts=False)
    for key, value in slow.items():
        if isinstance(value, float):
            assert fast[key] == pytest.approx(value, abs=1e-5), key
        else:
            assert fast[key] == value, key


def test_storage_bytes_ignore_the_evaluator():
    fitted = fit("chebyshev", Source(case(777, "torus", 0)), 65536, 0)
    before = fitted.storage()
    assert before == {"payload_bytes": 62500, "metadata_bytes": 38, "total_bytes": 62538}
    fitted.query.build_table()
    assert fitted.storage() == before
