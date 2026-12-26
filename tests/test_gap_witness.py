"""The exact path calculation must agree with rational Clenshaw evaluation."""

from fractions import Fraction
from math import comb

import numpy as np

from neural_geometry.witness import bernstein, integers, prove


def test_bernstein_matches_exact_clenshaw():
    from numpy.polynomial.chebyshev import chebval3d

    rng = np.random.default_rng(121)
    for degree in (1, 3, 7):
        c = rng.integers(-9, 10, size=(degree + 1,) * 3).astype(float) / 32
        a, b = rng.integers(-512, 513, size=(2, 3)) / 512
        v, d = bernstein(*integers(c), a, b)
        n = len(v) - 1
        for j in range(11):
            t = Fraction(j, 10)
            at = [
                Fraction(float(x)) * (1 - t) + Fraction(float(y)) * t
                for x, y in zip(a, b)
            ]
            # Independent exact Clenshaw evaluation at off-grid rational points.
            exact = chebval3d(*at, np.vectorize(Fraction, otypes=[object])(c))
            value = (
                sum(w * comb(n, k) * t**k * (1 - t) ** (n - k) for k, w in enumerate(v))
                / d
            )
            assert value == exact
    c = np.zeros((3,) * 3)
    c[0, 0, 0], c[2, 0, 0] = -0.625, -0.5  # -x^2 - 1/8
    assert prove(c, np.array([[-1.0, 0, 0], [1.0, 0, 0]])) == -125_000_000_000


def test_figure_has_a_negative_path_despite_low_sampled_rms():
    import torch

    from neural_geometry import thin_features as tf
    from neural_geometry.baselines import fit
    from neural_geometry.survival import Source

    shape = tf.thin_case(1002, "gap_plates", 2, 0.05)
    field = fit("chebyshev", Source(shape), 65536, 0)
    assert field.storage()["total_bytes"] == 62538
    points = torch.rand(65536, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    errors = field.query(points).double() - tf.thin_sdf(points.double(), shape)
    assert errors.square().mean().sqrt().item() < 0.0034

    # Fixed witness from the development audit. Only the sign of the exact
    # polynomial along these two segments matters, not how the bend was found.
    a, b = tf.anchors(shape)
    bend = [-0.23787993285145945, -0.22997112186479496, 0.05709093643979676]
    assert prove(field.query.coeff, np.array([a[0], bend, b[0]])) < 0
