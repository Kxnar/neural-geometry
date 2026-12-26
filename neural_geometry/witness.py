"""Exact upper bounds on the stored polynomial along line segments.

All coefficients and vertices are binary floats, interpreted as exact rationals.
Only witness selection and the final display of bounds use floating point.
"""

from math import comb, factorial
from fractions import Fraction

import numpy as np


def integers(data):
    ratios = [float(x).as_integer_ratio() for x in data.flat]
    common = max(y for _, y in ratios)  # denominators are powers of two
    return np.array([x * (common // y) for x, y in ratios], object).reshape(
        data.shape
    ), common


def basis(x, d, degree):
    # d^k T_k(x/d) is integral.
    t = [1, x]
    for _ in range(2, degree + 1):
        t.append(2 * x * t[-1] - d * d * t[-2])
    return np.array([t[k] * d ** (degree - k) for k in range(degree + 1)], object)


def bernstein(c, denom, a, b):
    """Return integer Bernstein coefficients and their positive common denominator."""
    degree = len(c) - 1
    n = 3 * degree
    assert c.shape == (degree + 1,) * 3 and degree > 0
    (p, q), d0 = integers(np.stack([a, b]))
    d = n * d0
    # n+1 exact interpolation values on [0,1], spaced 1/n apart.
    y = []
    for i in range(n + 1):
        u, v, w = [basis(x, d, degree) for x in ((n - i) * p + i * q)]
        y.append(int(u @ ((c @ w) @ v)))
    # Newton forward formula, sum delta^k y_0 * binom(n*t, k).
    power = [0] * (n + 1)
    falling = [1]
    fact = factorial(n)
    for k in range(n + 1):
        scale = y[0] * (fact // factorial(k))
        for j, term in enumerate(falling):
            power[j] += term * scale
        y = [s - r for r, s in zip(y, y[1:])]
        falling = [n * r - k * s for r, s in zip([0] + falling, falling + [0])]
    # t^j has Bernstein coefficients binom(i,j) / binom(n,j).
    scaled = [x * (fact // comb(n, j)) for j, x in enumerate(power)]
    coeff = [sum(comb(i, j) * scaled[j] for j in range(i + 1)) for i in range(n + 1)]
    return coeff, denom * d**n * fact**2


def upper(coeff, den, depth=10):
    """Convex hull bound, recursively halving with exact de Casteljau steps."""
    if max(coeff) < 0 or not depth or max(coeff[0], coeff[-1]) >= 0:
        return Fraction(max(coeff), den)
    n = len(coeff) - 1
    left, right = [], []
    for k in range(n + 1):
        left.append(coeff[0] << (n - k))
        right.append(coeff[-1] << (n - k))
        coeff = [x + y for x, y in zip(coeff, coeff[1:])]
    return max(
        upper(left, den << n, depth - 1), upper(right[::-1], den << n, depth - 1)
    )


def prove(c, line):
    assert np.abs(line).max() <= 1
    nums, den = integers(c)
    bound = max(upper(*bernstein(nums, den, a, b)) for a, b in zip(line, line[1:]))
    # Round up to 10^-12, so the integer in the output also proves the sign.
    return -((-bound.numerator * 10**12) // bound.denominator)
