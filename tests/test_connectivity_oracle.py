"""Compare both connectivity searches with analytically known minimax levels."""

import math
from fractions import Fraction

import numpy as np

from neural_geometry import thin_features as tf


def check_level(bounds, n, a, b, exact, **limits):
    # A nonpositive path exists at equality. The certifier can decline to
    # answer, but both its sign and its numerical bracket must be sound.
    answer, _, _ = tf.joined(bounds, n, a, b, **limits)
    bracket = tf.merge_level(bounds, n, a, b, **limits)
    assert answer is None or answer == (exact <= 0), (n, a, b, exact, answer)
    assert bracket.lower <= exact <= bracket.upper, (n, a, b, exact, bracket)
    return answer


def tent_bounds(axis, tip, slope, sign):
    """Exact range of sign * max(-1, 1 - slope * |x - tip|), rounded out."""
    def bounds(centers, half):
        radius = Fraction(half)
        values = {}
        for x in np.unique(centers[:, axis]):
            distance = abs(Fraction(float(x)) - tip)
            far, near = distance + radius, max(0, distance - radius)
            lo, hi = sorted(sign * max(-1, 1 - slope * d) for d in (far, near))
            values[x] = math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)
        return np.array([values[x] for x in centers[:, axis]]).T

    return bounds


def test_random_thin_features_on_grid_faces():
    rng = np.random.default_rng(7331)
    for n in (3, 4, 5, 6, 7, 8, 9):
        for side in (1, -1):
            axis = int(rng.integers(3))
            a, b = np.zeros((2, 1, 3))
            a[0, axis] = b[0, axis] = side
            a[0, (axis + 1) % 3], b[0, (axis + 1) % 3] = -0.5, 0.5
            # The whole segment lies on the bottom of a narrow valley.
            valley = tent_bounds(axis, Fraction(side), 2**60, -1)
            check_level(valley, n, a, b, -1, max_depth=1)

            # Any path between opposite faces crosses this interior barrier.
            # The tip is an exact rational grid face, often not a float.
            face = int(rng.integers(1, n))
            tip = Fraction(2 * face, n) - 1
            wall = tent_bounds(axis, tip, 2 ** int(rng.integers(58, 127)), 1)
            a[0, axis], b[0, axis] = -1, 1
            check_level(wall, n, a, b, 1, max_depth=1)


def test_random_chebyshev_saddles_against_exact_level():
    # f = peak + scale * ((x-a)^2 + (y-b)^2 - (z-c)^2), up to permutation.
    # Every path crosses z=c where f >= peak. The straight line x=a, y=b
    # attains this lower bound. All coefficients are exact dyadic numbers.
    rng = np.random.default_rng(517)
    decided = set()
    for trial in range(48):
        axis = int(rng.integers(3))
        center = [Fraction(int(k), 8) for k in rng.integers(-4, 5, 3)]
        scale = Fraction(2) ** (-120, 0, 15, 90, 125, 126)[trial % 6]
        peak = scale * (-1, 0, 1, -1)[(trial // 6) % 4] / 8
        constant = peak
        coeff = np.zeros((3, 3, 3), np.float32)
        for i, offset in enumerate(center):
            weight = -scale if i == axis else scale
            constant += weight * (offset**2 + Fraction(1, 2))
            modes = np.moveaxis(coeff, i, 0)
            modes[1, 0, 0] = float(-2 * weight * offset)
            modes[2, 0, 0] = float(weight / 2)
        coeff[0, 0, 0] = float(constant)
        assert np.isfinite(coeff).all() and Fraction(float(coeff[0, 0, 0])) == constant
        a = np.array([center], dtype=float)
        b = a.copy()
        a[0, axis], b[0, axis] = -1, 1
        with np.errstate(over="ignore", invalid="ignore"):
            bounds = tf.ChebyshevBounds(coeff, blocks=4)
            answer = check_level(bounds, int(rng.integers(3, 7)), a, b, peak,
                                 max_depth=3, max_cells=8000)
        if answer is not None:
            decided.add(answer)
    assert decided == {True, False}
