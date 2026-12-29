"""Independent checks of the tube, quantised edit and whole-volume integral."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from neural_geometry import adaptive_chebyshev as ac
from neural_geometry import repair, separation as sep
from scripts.verify_clearance import PROOFS, stored, verify_narrow, verify_spheres


def test_clipped_segment_against_face_intersections():
    # A segment meeting a closed box has an endpoint inside or meets a face.
    # Include collapsed lines, parallel faces, touches, and reversed paths.
    rng = np.random.default_rng(3303)
    for _ in range(500):
        p, q = [
            [Fraction(int(t), 8) for t in row] for row in rng.integers(-8, 9, (2, 3))
        ]
        r = Fraction(int(rng.integers(0, 4)), 8)
        lo = [Fraction(-1, 4)] * 3
        hi = [Fraction(1, 8), Fraction(0), Fraction(3, 8)]
        times = [0, 1]
        for x, y, low, high in zip(p, q, lo, hi):
            if x != y:
                times.extend([(low - r - x) / (y - x), (high + r - x) / (y - x)])
        expected = any(
            0 <= t <= 1
            and all(
                low - r <= x + t * (y - x) <= high + r
                for x, y, low, high in zip(p, q, lo, hi)
            )
            for t in times
        )
        assert sep._hits(p, q, r, lo, hi) == expected


def polynomial(x2, constant, step=0.125):
    e = ac.exponents(2).tolist()
    c = np.zeros((1, len(e)), np.int64)
    c[0, 0] = constant
    c[0, e.index([2, 0, 0])] = x2
    return ac.encode([(c, np.array([False]), np.array([0]))], 2, step, 0)


def test_closed_tube_known_contact_and_budget():
    # x^2 - 1/4, exactly zero at x = +/- 1/2.
    blob = polynomial(4, 2)
    line = [[0, -0.5, 0], [0, 0.5, 0]]
    proof = sep.certify_tube(blob, line, Fraction(1, 4))
    assert proof is not None and Fraction(-3, 16) <= proof.upper < 0
    assert sep.certify_tube(blob, line, 0.5) is None
    assert sep.certify_tube(blob, line, 0.25, max_boxes=1) is None
    assert sep.certify_tube(blob, [[-0.75, 0, 0], [0.75, 0, 0]], 0) is None
    with pytest.raises(ValueError, match="domain"):
        sep.certify_tube(blob, line, 0.51)
    with pytest.raises(ValueError, match="radius"):
        sep.certify_tube(blob, line, -1)


def test_tube_at_incident_leaf_and_interior_hole():
    levels = [
        (np.zeros((1, 4), int), np.array([True]), np.array([0])),
        (np.zeros((8, 4), int), np.zeros(8, bool), np.zeros(8, int)),
    ]
    levels[1][0][:, 0] = [1] * 4 + [-1] * 4
    blob = ac.encode(levels, 1, 1, 0)
    line = [[0.25, 0.5, 0], [0.25, -0.5, 0]]
    assert sep.certify_tube(blob, line, 0.249)
    # The positive sibling does not own the common face. We still include it.
    assert sep.certify_tube(blob, line, 0.25) is None
    # The inside endpoints alone cannot certify this path.
    assert sep.certify_tube(polynomial(-4, -2), [[-1, 0, 0], [1, 0, 0]], 0) is None


def test_final_support_step_is_checked():
    blob = polynomial(-4, -2)
    anchors = [[-1, 0, 0], [1, 0, 0]]
    supports = [[-0.625, 0, 0]] * 2 + [[0.625, 0, 0]] * 2
    approaches = [anchors[0]] * 2 + [anchors[1]] * 2
    supports[0] = supports[-1]
    # This support is on the wrong side. The final hop must raise the bound.
    assert sep.width_ceiling_squared(
        blob, anchors, supports, [0, 0], steps=3, approaches=approaches
    ) == Fraction(169, 64)
    supports[0] = [0, 0, 0]
    with pytest.raises(ValueError, match="support point"):
        sep.width_ceiling_squared(
            blob, anchors, supports, [0, 0], steps=3, approaches=approaches
        )


def test_dense_gap_and_support_chain():
    c = np.zeros((3,) * 3)
    c[0, 0, 0], c[2, 0, 0] = -0.25, -0.5
    a = [[-1, 0, 0], [1, 0, 0]]
    assert sep.certify_global_slab(c, a, [4, 0, 0], -1, 1)
    assert sep.certify_global_slab(c, a, [2, 0, 0], -1, 1) is None
    assert sep.certify_global_slab(c, [[-0.375, 0, 0], a[1]], [4, 0, 0], -1, 1) is None
    assert sep.global_width_ceiling_squared(c, a, np.array(a) * 0.75) == Fraction(9, 4)
    with pytest.raises(ValueError, match="segment"):
        sep.global_width_ceiling_squared(c, a, a[::-1])
    with pytest.raises(ValueError, match="finite"):
        sep.certify_global_slab(c[:2], a, [4, 0, 0], -1, 1)


def test_dense_tensor_retains_mixed_high_terms():
    # No total-degree truncation in the global fit, even for T_4(x)T_4(y)T_4(z).
    c = np.zeros((5,) * 3)
    c[4, 4, 4] = 1
    net, scale = sep._controls(c, 4)
    x, y, z = (Fraction(1, 3), Fraction(1, 5), Fraction(2, 7))
    for t in (x, y, z):
        while len(net) > 1:
            net = (1 - t) * net[:-1] + t * net[1:]
        net = net[0]
    direct = np.polynomial.chebyshev.chebval3d(
        2 * x - 1, 2 * y - 1, 2 * z - 1, np.vectorize(Fraction, otypes=[object])(c)
    )
    assert net / scale == direct


def quadrature(degree):
    x, w = leggauss(degree + 1)
    points = np.array(list(product(x, repeat=3)))
    weights = np.prod(list(product(w, repeat=3)), axis=1) / 8
    return ac.design(points, degree), weights


@pytest.mark.parametrize("degree", [1, 2, 5])
def test_point_correction_against_constrained_least_squares(degree):
    # Solve the constrained minimum independently in Chebyshev coordinates,
    # integrating the quadratic form using Gauss-Legendre product quadrature.
    grid, weights = quadrature(degree)
    point = np.array([-1.0, -1.0, -0.375])
    evaluation = ac.design(point[None], degree)[0]
    reference = np.linalg.solve(grid.T @ (weights[:, None] * grid), evaluation)
    reference /= evaluation @ reference
    actual = repair.point_correction(degree, point)
    np.testing.assert_allclose(actual, reference, atol=1e-13, rtol=1e-12)


def test_lift_limit_and_reencoding():
    # -x^2 - 1/8 needs two steps to put a whole positive band about x=0.
    blob = polynomial(-4, -5)
    args = (blob, [[-1, 0, 0], [1, 0, 0]], [4, 0, 0], -1, 1)
    assert repair.repair_slab(*args, budget=65536, max_lift=1) is None
    assert repair.repair_slab(*args, budget=1) is None
    fixed, _ = repair.repair_slab(*args, budget=65536)
    assert fixed == polynomial(-4, -3)
    assert repair.mean_square_change(blob, fixed) == Fraction(1, 16)
    # A lift which puts the anchors outside must never be accepted.
    inside = [[-0.3, 0, 0], [0.3, 0, 0]]
    assert repair.repair_slab(blob, inside, *args[2:], budget=65536) is None
    with pytest.raises(ValueError, match="precision"):
        repair.repair_slab(*args, budget=65536, corrections=[(0, [0, 0, 0], 0.1, 8)])


def test_repaired_field_change_against_gauss_quadrature():
    _, blob = stored("narrow")
    fixed = (PROOFS / "narrow-repaired.ngac").read_bytes()
    a, b = ac.AdaptiveField(blob), ac.AdaptiveField(fixed)
    grid, weights = quadrature(a.degree)
    changed = np.flatnonzero((a.coeff != b.coeff).any(axis=1))
    assert len(changed) == 13 and a.leaves == b.leaves == 5279
    assert np.all(a.link[changed] < 0)
    delta = a.coeff[changed].astype(float) - b.coeff[changed].astype(float)
    expected = (((delta @ grid.T) ** 2) @ weights) @ (0.125 ** a.depth[changed])
    assert float(repair.mean_square_change(blob, fixed)) == pytest.approx(
        expected, rel=1e-12, abs=0
    )
    with pytest.raises(ValueError, match="identical tree"):
        repair.mean_square_change(blob, polynomial(1, 2))


def test_saved_narrow_pair_and_repairs():
    tube, slab, optimum, (original, constant, targeted) = verify_narrow()
    assert tube.intersecting == 30 and tube.upper < Fraction("-0.000032")
    assert slab == sep.Separation(5279, 1393, 35787, 17467)
    assert optimum == sep.Separation(5279, 1401, 36800, 17981)
    assert original == pytest.approx(0.00033605771, rel=1e-5)
    assert 1.229 < constant / original < 1.230
    assert 1.0016 < targeted / original < 1.0017


def test_saved_sphere_bounds():
    global_proof, adaptive_proof = verify_spheres()
    assert global_proof == sep.Separation(1, 1, 527, 277)
    assert adaptive_proof == sep.Separation(4341, 3645, 3814, 85)
