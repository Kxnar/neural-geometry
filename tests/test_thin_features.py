"""Soundness of the certified merge levels: bounds must hold, verdicts must agree."""

import math

import numpy as np
import pytest
import torch

from neural_geometry import thin_features as tf
from neural_geometry.baselines import fit
from neural_geometry.survival import BOUNDS


class Source:
    def __init__(self, g):
        self.g, self.count = g, 0

    def __call__(self, p):
        self.count += len(p)
        return tf.thin_sdf(p.double(), self.g).float()


def cells(rng, count, half):
    n = round(1 / half)
    return (2 * rng.integers(0, n, (count, 3)) + 1) * half - 1


@pytest.mark.parametrize("family", tf.FAMILIES)
def test_exact_field_is_a_distance_with_the_stated_merge_level(family):
    g = tf.thin_case(5, family, 3, 0.12)
    p = torch.rand(4000, 3, dtype=torch.float64) * 2 - 1
    q = p + 1e-4 * torch.nn.functional.normalize(torch.randn_like(p), dim=1)
    slope = (tf.thin_sdf(p, g) - tf.thin_sdf(q, g)).abs().max().item() / 1e-4
    assert 0.99 < slope <= 1 + 1e-6
    a, b = tf.anchors(g)
    assert np.abs(np.concatenate((a, b))).max() <= 1
    bounds = tf.lipschitz_bounds(Source(g))
    result = tf.survival(bounds, 32, g, tol=0.0, max_cells=150_000)
    low, high = result["level"]
    assert low <= tf.true_level(g) <= high
    assert result["verdict"] == "survived"
    assert tf.survival(bounds, 32, g, max_cells=300_000)["verdict"] == "survived"


def test_shapes_stay_inside_the_cube():
    edge = torch.rand(3000, 3, dtype=torch.float64) * 2 - 1
    axis = torch.arange(3000) % 3
    edge[torch.arange(3000), axis] = edge[torch.arange(3000), axis].sign()
    for family in tf.FAMILIES:
        for i in range(30):
            assert tf.thin_sdf(edge, tf.thin_case(6, family, i)).min() > 0, (family, i)


def test_minimax_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(3, 12))
        pairs = np.array([(i, j) for i in range(n) for j in range(i)])
        edges = pairs[rng.random(len(pairs)) < 0.35].T
        weight = rng.integers(0, 6, n).astype(float)
        weight[0] = -np.inf
        best = np.inf
        for level in np.unique(weight):
            seen, stack = {0}, [0]
            while stack:
                here = stack.pop()
                for s, t in edges.T:
                    for u, v in ((s, t), (t, s)):
                        if u == here and v not in seen and weight[v] <= level:
                            seen.add(v)
                            stack.append(v)
            if n - 1 in seen and weight[0] <= level:
                best = level
                break
        assert tf._minimax(weight, edges, 0, n - 1) == best


@pytest.mark.parametrize("method", ["chebyshev", "trilinear", "octree"])
def test_cell_bounds_contain_dense_samples(method):
    rng = np.random.default_rng(1)
    g = tf.thin_case(5, "gap_plates", 1, 0.05)
    field = fit(method, Source(g), 16384, 0)
    base = 32
    if method == "chebyshev":
        bounds = tf.ChebyshevBounds(field.query.coeff, blocks=8)
    else:
        bounds, base = BOUNDS[method](field)
    for scale in (1, 4):
        half = 1 / (base * scale)
        centers = cells(rng, 400, half)
        # Corner cells: polynomial derivatives are largest there.
        centers[:8] = tf.CORNER * (1 - half)
        low, high = bounds(centers, half)
        # Stay a hair inside so patch borders belong to one cell only.
        offsets = rng.uniform(-1, 1, (400, 60, 3))
        offsets[:, :8] = tf.CORNER
        points = centers[:, None] + offsets * half * (1 - 1e-5)
        value = field.query(torch.from_numpy(points.reshape(-1, 3)).float())
        value = value.numpy().reshape(400, 60)
        assert (value.min(1) >= low - tf.SLACK).all()
        assert (value.max(1) <= high + tf.SLACK).all()


@pytest.mark.parametrize("width", [0.04, 0.3])
def test_verdict_agrees_with_connected_components(width):
    from scipy.ndimage import label

    g = tf.thin_case(5, "gap_balls", 0, width)
    field = fit("chebyshev", Source(g), 16384, 0)
    result = tf.survival(
        tf.ChebyshevBounds(field.query.coeff, blocks=8), 32, g, max_cells=300_000
    )
    axis = torch.linspace(-1, 1, 65)
    volume = field.query(torch.cartesian_prod(axis, axis, axis)).reshape(65, 65, 65)
    parts, _ = label(volume.numpy() < 0)
    a, b = (np.rint((p[0] + 1) * 32).astype(int) for p in tf.anchors(g))
    joined = parts[tuple(a)] == parts[tuple(b)]
    assert result["verdict"] == ("lost" if joined else "survived")
    assert joined == (width == 0.04)


def test_joined_matches_brute_force_on_random_blocks():
    """Random blocks of -1 and 1. Contact at edges only may stay undecided."""
    from scipy.ndimage import label

    rng, seen = np.random.default_rng(4), []
    m = 8
    for trial in range(30):
        negative = rng.random((m, m, m)) < rng.uniform(0.15, 0.45)
        ends = rng.integers(0, m, (2, 3))
        negative[tuple(ends[0])] = True
        negative[tuple(ends[1])] = trial % 10 > 0  # sometimes an end is missing
        count = np.pad(negative.astype(int), ((1, 0),) * 3).cumsum(0).cumsum(1).cumsum(2)

        def bounds(centers, half):
            # Blocks that touch the closed cube, counted with the summed volume.
            low = np.clip(np.ceil((centers - half + 1) * m / 2).astype(int) - 1, 0, m - 1)
            high = np.clip(np.floor((centers + half + 1) * m / 2).astype(int), 0, m - 1) + 1
            inside = 0
            for corner in tf.CORNER:
                at = np.where(corner > 0, high, low)
                inside = inside + corner.prod() * count[tuple(at.T)]
            volume = (high - low).prod(1)
            return np.where(inside > 0, -1.0, 1.0), np.where(inside < volume, 1.0, -1.0)

        points = [(2 * e[None] + 1) / m - 1 for e in ends]
        answer, _, _ = tf.joined(bounds, 4, *points, max_cells=30_000, max_depth=4)
        same = [
            label(negative, structure)[0][tuple(ends.T)]
            for structure in (None, np.ones((3, 3, 3)))
        ]
        faces, corners = (bool(x[0] == x[1] > 0) for x in same)
        if faces:
            assert answer is True
        elif not corners:
            assert answer is False
        else:
            assert answer is not True
        seen.append((faces, corners))
    assert {(True, True), (False, True), (False, False)} == set(seen)


@pytest.mark.parametrize("family", tf.DEVELOPMENT_FAMILIES)
def test_joined_agrees_with_the_bracket(family):
    for width in (0.03, 0.12):
        g = tf.thin_case(5, family, 2, width)
        field = fit("chebyshev", Source(g), 16384, 0)
        bounds = tf.ChebyshevBounds(field.query.coeff)
        quick = tf.survival(bounds, 32, g, max_cells=400_000)
        slow = tf.survival(bounds, 32, g, tol=np.inf, max_cells=400_000)
        assert quick["cells"] <= 400_000
        assert "undecided" in (quick["verdict"], slow["verdict"]) or quick["verdict"] == slow["verdict"]
        assert quick["verdict"] != "undecided"


def test_joined_gives_up_at_its_limits():
    g = tf.thin_case(5, "gap_balls", 0, 0.02)
    bounds = tf.lipschitz_bounds(Source(g))
    for limits in ({"max_cells": 6000}, {"max_depth": 1}):
        answer, used, _ = tf.joined(bounds, 16, *tf.anchors(g), **limits)
        assert answer is None and used <= limits.get("max_cells", np.inf)


def test_an_uncertain_anchor_is_not_proved_lost():
    g = tf.thin_case(5, "gap_balls", 0, 0.1)
    exact = tf.lipschitz_bounds(Source(g))

    def vague(centers, half):
        low, high = exact(centers, half)
        return (low, high) if half else (low - 1, high + 1)

    assert tf.survival(exact, 32, g)["verdict"] == "survived"
    assert tf.survival(vague, 32, g)["verdict"] == "undecided"


def test_a_missing_body_counts_as_lost():
    g = tf.thin_case(5, "gap_balls", 0, 0.1)
    far = tf.lipschitz_bounds(lambda p: torch.full((len(p), 1), 0.5), 0.0)
    assert tf.survival(far, 8, g)["verdict"] == "lost"


def test_chebyshev_bounds_account_for_table_truncation_and_float64_rounding():
    from neural_geometry.chebyshev import evaluate_reference_f64, extension_available

    rng = np.random.default_rng(7)
    g = tf.thin_case(1000, "gap_plates", 0, 0.05)
    field = fit("chebyshev", Source(g), 65536, 0)
    coeff32 = field.query.coeff

    # 1. Float64 coefficients quantized to float32: omitting coeff error would fail.
    scaled64 = coeff32.astype(np.float64) * 1e5 + 0.005
    cb64 = tf.ChebyshevBounds(scaled64, blocks=8, use_table=False)
    assert cb64.coeff_value_error > 1e-3
    pts = rng.uniform(-0.9, 0.9, (200, 3))
    true_vals = evaluate_reference_f64(scaled64, pts)
    raw_vals, _ = cb64._field.value_and_gradient_numpy(pts.astype(np.float32))
    assert np.abs(true_vals - raw_vals).max() > tf.SLACK
    lo64, hi64 = cb64(pts, 0.0)
    assert (true_vals >= lo64).all() and (true_vals <= hi64).all()

    # 2. Multi-block cell (half > 1/blocks) must stay sound.
    cb_multi = tf.ChebyshevBounds(coeff32, blocks=16)
    big_centers = cells(rng, 40, 1 / 8)
    lo_m, hi_m = cb_multi(big_centers, 1 / 8)
    offs = rng.uniform(-1, 1, (40, 80, 3))
    offs[:, :8] = tf.CORNER
    sample_pts = (big_centers[:, None] + offs * (1 / 8)).reshape(-1, 3)
    sample_vals = evaluate_reference_f64(coeff32, sample_pts).reshape(40, 80)
    assert (sample_vals.min(1) >= lo_m - tf.SLACK).all()
    assert (sample_vals.max(1) <= hi_m + tf.SLACK).all()

    # 3. Table value_bound and gradient_bound terms: loose tolerances expose missing terms.
    if extension_available():
        cb_val = tf.ChebyshevBounds(
            coeff32, blocks=8, use_table=True, value_tol=5e-3, gradient_tol=1.0
        )
        assert cb_val.value_bound > 1e-4
        test_pts = rng.uniform(-0.95, 0.95, (2000, 3))
        ref_vals = evaluate_reference_f64(coeff32, test_pts)
        tab_vals, _ = cb_val._field.value_and_gradient_numpy(
            test_pts.astype(np.float32)
        )
        # Without value_bound, raw table values deviate from exact f64 by more than SLACK.
        assert np.abs(ref_vals - tab_vals).max() > tf.SLACK
        lo_v, hi_v = cb_val(test_pts, 0.0)
        assert (ref_vals >= lo_v).all() and (ref_vals <= hi_v).all()

        # Missing gradient_bound test: a high-degree mode truncated at small half
        # where half^2 * hessian << half * gradient_error.
        high_freq = np.zeros((25, 25, 25), dtype=np.float32)
        high_freq[24, 0, 0] = 1e-3
        cb_grad = tf.ChebyshevBounds(
            high_freq, blocks=16, use_table=True, value_tol=5e-3, gradient_tol=5.0
        )
        assert cb_grad.gradient_bound > 0.05
        half = 1 / 4096
        # Zero of T_24(x) near x=1 where T_24(x)=0 (no value error) and |T_24'(x)| is large.
        x0 = math.cos(math.pi / 48)
        edge_centers = np.array([[x0, 0.0, 0.0], [-x0, 0.0, 0.0]])
        lo_g, hi_g = cb_grad(edge_centers, half)
        corners = (edge_centers[:, None] + half * tf.CORNER).reshape(-1, 3)
        cvals = evaluate_reference_f64(high_freq, corners).reshape(2, 8)
        assert (cvals.min(1) >= lo_g).all() and (cvals.max(1) <= hi_g).all()
        # Dropping table truncation bounds exposes the missing terms at the corners.
        cb_grad.gradient_bound = 0.0
        _, hi_no_grad = cb_grad(edge_centers, half)
        assert (hi_g - hi_no_grad >= 3 * half * 0.05).all()
        cb_grad.value_bound = 0.0
        lo_bad, hi_bad = cb_grad(edge_centers, half)
        assert (cvals.max(1) > hi_bad + tf.SLACK).any() or (
            cvals.min(1) < lo_bad - tf.SLACK
        ).any()


def test_anchor_just_below_zero_stays_in_lower_cell():
    g = tf.thin_case(1000, "gap_plates", 80000, 0.05)
    g.update(center=[0.0, -(2.0**-55), 0.0], rotation=[1.0, 0.0, 0.0, 0.0])

    def bounds(p, half):
        return tuple(np.clip(1 + np.ldexp(p[:, 1] + h, 56), -1, 1) for h in (-half, half))

    # Both anchors and the entire line between them have value -1. Adding
    # one to their y coordinate in float64 would put them in a positive cell.
    assert tf.survival(bounds, 8, g, max_depth=1)["verdict"] == "undecided"
    result = tf.survival(bounds, 8, g, tol=np.inf, max_depth=1)
    assert result["level"][0] <= -1 <= result["level"][1]
    assert result["verdict"] == "undecided"


@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("table", [False, True])
def test_finite_coefficients_can_overflow_at_a_rod_anchor(axis, table):
    rod = tf.thin_case(1000, "rod_straight", 80001, 0.05)
    rod.update(center=[0.0, 0.0, 0.0], rotation=[0.5] * 4)
    assert not np.concatenate(tf.anchors(rod))[:, [0, 2]].any()
    coeff = np.zeros((25,) * 3, np.float32)
    terms = np.moveaxis(coeff, axis, 0)[:8:2, 0, 0]
    terms[:] = [-3.3e38, 1e38, 2e38, -2e38]
    exact = terms.astype(float) @ [1, -1, 1, -1]
    assert exact < 0
    with np.errstate(over="ignore", invalid="ignore"):
        bounds = tf.ChebyshevBounds(coeff, use_table=table)
        low, high = bounds(np.zeros((1, 3)), 0.0)
        assert low[0] <= exact <= high[0]
        assert tf.survival(bounds, 4, rod, max_cells=64)["verdict"] != "lost"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_bounds_cannot_decide_connectivity(bad):
    g = tf.thin_case(1000, "gap_plates", 0, 0.05)

    def invalid(p, half):
        return (np.full(len(p), bad),) * 2

    a, b = tf.anchors(g)
    assert tf.joined(invalid, 4, a, b)[0] is None
    assert tf.merge_level(invalid, 4, a, b).sign == 0
    assert tf.survival(invalid, 4, g)["verdict"] == "undecided"


def test_lipschitz_callback_cancellation():
    def canceled(p):
        return (0.2 - p[:, :1] ** 2 + 2.0**24) - 2.0**24 - 0.1

    x = np.array([[0.5, 0.0, 0.0]])
    bounds = tf.lipschitz_bounds(canceled, 2.0, query_error=2e-9)
    low, high = bounds(0 * x, 0.0)
    assert low[0] <= 0.1 <= high[0]
    assert tf.joined(bounds, 16, -x, x)[0] is False
    # A callback that forces float32 needs its own error allowance.
    rounded = tf.lipschitz_bounds(lambda p: canceled(p.float()), 2.0, query_error=1.0)
    assert tf.joined(rounded, 4, -x, x, max_depth=1)[0] is None


def test_hessian_includes_thin_overlap_across_a_block_face():
    bounds = tf.ChebyshevBounds(np.zeros((2, 2, 2)), blocks=2)
    bounds.hessian[1] = 10
    assert bounds._block_curve(np.array([[-0.25 + 1e-12, 0, 0]]), 0.25)[0] == 10
