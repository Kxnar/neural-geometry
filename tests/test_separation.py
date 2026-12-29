"""Cross-check the exact slab proof without relying on the query kernel."""

from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pytest

from neural_geometry import adaptive_chebyshev as ac
from neural_geometry import separation as sep
from neural_geometry import thin_features as tf
from scripts.verify_clearance import read, verify


def evaluate(net, point, scale):
    d = len(net) - 1
    for p in point:
        weights = [comb(d, i) * p**i * (1 - p) ** (d - i) for i in range(d + 1)]
        net = np.tensordot(weights, net, axes=1)
    return net / scale


@pytest.mark.parametrize("d", [1, 2, 5, 8, 12])
def test_tensor_and_subdivision_against_rational_clenshaw(d):
    rng = np.random.default_rng(2026 + d)
    e = ac.exponents(d)
    coeff = rng.integers(-50, 51, len(e)) / 64
    net, scale = sep._controls(coeff, d)
    dense = np.full((d + 1,) * 3, Fraction(0), dtype=object)
    dense[tuple(e.T)] = list(map(Fraction, coeff))
    point = [Fraction(3, 13), Fraction(2, 5), Fraction(7, 11)]
    for axis in range(3):
        for side, child in enumerate(sep._split(net, axis)):
            original = point.copy()
            original[axis] = (side + point[axis]) / 2
            expected = np.polynomial.chebyshev.chebval3d(
                *(2 * x - 1 for x in original), dense
            )
            assert evaluate(net, original, scale) == expected
            assert evaluate(child, point, scale << d) == expected


def test_supporting_line_matches_all_pairs():
    # Any minimum over the clipped convex hull is a vertex or a crossing
    # of a slab boundary by an edge. Include equalities and repeated x.
    rng = np.random.default_rng(4701)
    for _ in range(500):
        p = rng.integers(-5, 6, (8, 2)).tolist()
        p.sort()
        values = [y for x, y in p if -1 <= x <= 2]
        for (x, y), (u, v) in combinations(p, 2):
            for t in (-1, 2):
                if x < t < u:
                    values.append(Fraction(y * (u - t) + v * (t - x), u - x))
        if values:
            q, net = np.array(p, object).T
            assert sep._positive(net, q, -1, 2) == (min(values) > 0)


def plates():
    # 1/4 - x^2, negative on both sides. Exact widest width is 1.
    powers = ac.exponents(2).tolist()
    coeff = np.zeros((1, len(powers)), np.int64)
    coeff[0, 0] = -1
    coeff[0, powers.index([2, 0, 0])] = -2
    return ac.encode([(coeff, np.array([False]), np.array([0]))], 2, 0.25, 0)


def test_known_gap_and_fail_closed():
    blob = plates()
    anchors = [[-1, 0, 0], [1, 0, 0]]
    assert sep.certify_slab(blob, anchors, (4, 0, 0), -1, 1)
    assert sep.certify_slab(blob, anchors[::-1], (-4, 0, 0), -1, 1)
    # Exact contact, overshoot, and an oblique plane reaching the solid.
    for normal in [(2, 0, 0), (3, 0, 0), (4, 1, 2)]:
        assert sep.certify_slab(blob, anchors, normal, -1, 2) is None
    assert sep.certify_slab(blob, anchors, (2, 0, 0), -1, 1) is None
    assert sep.certify_slab(blob, anchors, (4, 0, 0), -1, 1, max_boxes=1) is None
    assert sep.certify_slab(blob, [anchors[0]] * 2, (4, 0, 0), -1, 1) is None
    assert sep.certify_slab(blob, [[-1, 0, 0], [0.375, 0, 0]], (4, 0, 0), -1, 1) is None
    with pytest.raises(ValueError):
        sep.certify_slab(blob, anchors, (0, 0, 0), -1, 1)
    with pytest.raises(ValueError):
        sep.certify_slab(blob, [[0, 0, np.nan], anchors[0]], (4, 0, 0), -1, 1)


def test_upper_bound_checks_chain_points_and_distances():
    blob = plates()
    anchors = [[-1, 0, 0], [1, 0, 0]]
    supports = [[-0.625, 0, 0]] * 2 + [[0.625, 0, 0]] * 2
    assert sep.width_ceiling_squared(
        blob, anchors, supports, [0, 1], steps=3
    ) == Fraction(25, 16)
    # A one-step jump across the gap is legal but must weaken the bound.
    supports[0] = supports[2]
    assert sep.width_ceiling_squared(
        blob, anchors, supports, [0, 1], steps=1
    ) == Fraction(169, 64)
    with pytest.raises(ValueError, match="chain point"):
        sep.width_ceiling_squared(blob, anchors, supports, [0, 1], steps=4)
    with pytest.raises(ValueError, match="convex"):
        sep.width_ceiling_squared(blob, anchors, supports, [0, 2], steps=4)


def test_closed_faces_and_anchor_ownership():
    # Discontinuous siblings, negative for x<0 and positive for x>=0.
    levels = [
        (np.zeros((1, 4), int), np.array([True]), np.array([0])),
        (np.zeros((8, 4), int), np.zeros(8, bool), np.zeros(8, int)),
    ]
    levels[1][0][:, 0] = [-1] * 4 + [1] * 4
    field = ac.AdaptiveField(ac.encode(levels, 1, 1, 0))
    assert not sep._inside(field, (Fraction(0),) * 3)
    assert sep._inside(field, (-Fraction(1, 2**80), Fraction(0), Fraction(0)))


def test_published_slab_and_display_projection():
    proof = verify()
    assert proof.leaves == 5664 and proof.intersecting == 1569
    s = read("clearance.js", "clearance")
    shape = tf.thin_case(1002, "gap_plates", 2, 0.05)
    n = np.array(s["normal"])
    turn = tf.rotation_matrix(shape["rotation"])
    expected = [n @ shape["center"], *(n @ turn[:, 1:])]
    np.testing.assert_allclose(s["section"], expected, rtol=0, atol=1e-8)
