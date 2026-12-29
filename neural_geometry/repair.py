"""Local changes to a quantised field, followed by a fresh exact slab check."""

from fractions import Fraction
from operator import index

import numpy as np
from numpy.polynomial import chebyshev, legendre

from .adaptive_chebyshev import AdaptiveField, FINE, decode, encode, exponents
from .separation import _slab_cell, certify_slab
from .witness import integers


def point_correction(degree, point):
    """Least mean-square change on the local cube for a unit lift at point.

    In an orthonormal basis, evaluation is a dot product. The shortest
    coefficient vector with dot product one is parallel to that functional.
    Use Legendre for the uniform measure, then store in the Chebyshev basis.
    """
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not (np.abs(point) <= 1).all():
        raise ValueError("Expected one point in local coordinates")
    identity = np.eye(degree + 1)
    # E[P_i^2] = 1/(2i+1). Each column contains P_i in Chebyshev form.
    change = np.zeros_like(identity)
    for i, row in enumerate(identity):
        c = chebyshev.poly2cheb(legendre.leg2poly(row))
        change[: len(c), i] = c
    powers = exponents(degree)
    values = legendre.legvander(point, degree)[np.arange(3), powers].prod(axis=1)
    weights = values * (2 * powers + 1).prod(axis=1)
    tensor = np.zeros((degree + 1,) * 3)
    tensor[tuple(powers.T)] = weights / (weights @ values)
    for axis in range(3):
        tensor = np.moveaxis(np.moveaxis(tensor, axis, -1) @ change.T, -1, axis)
    return tensor[tuple(powers.T)]


def repair_slab(
    blob, anchors, normal, low, high, *, budget, corrections=(), max_lift=8
):
    """Try to open a prescribed slab without adding nodes or reading labels.

    Optional (node, local point, height, fine) corrections target larger leaves.
    For any remaining failures try lifting the constant by a small integer
    number of quantisation steps. These proposals use floating point. Only
    return bytes if they fit and their actual decoded field passes the proof.
    """
    normal = tuple(map(index, normal))
    low, high, budget, max_lift = map(index, (low, high, budget, max_lift))
    if len(normal) != 3 or not any(normal) or low >= high or budget < 1 or max_lift < 0:
        raise ValueError("Invalid slab, byte budget or lift limit")
    levels, degree, step, growth = decode(blob)
    ends = np.cumsum([len(values) for values, _, _ in levels])
    for node, point, height, fine in corrections:
        node, fine = index(node), index(fine)
        if not 0 <= node < ends[-1] or not 0 <= fine < FINE:
            raise ValueError("Invalid node or precision")
        depth = int(ends.searchsorted(node, side="right"))
        values, split, codes = levels[depth]
        j = node - (int(ends[depth - 1]) if depth else 0)
        if split[j] or fine < codes[j] or not 0 < height < np.inf:
            raise ValueError(
                "Expected a positive leaf correction at equal or finer precision"
            )
        unit = step * 2 ** (depth * growth - fine)
        delta = point_correction(degree, point) * (height / unit)
        updated = values[j].astype(float) * 2 ** int(fine - codes[j]) + np.rint(delta)
        if not (np.abs(updated) < 2**31).all():
            raise ValueError("Correction out of range")
        values[j], codes[j] = updated, fine

    field = AdaptiveField(encode(levels, degree, step, growth))
    grid = np.indices((degree + 1,) * 3, dtype=object)
    radius = sum(map(abs, normal))
    start = 0
    for depth, (values, split, fine) in enumerate(levels):
        scale = 1 << depth
        for j in np.flatnonzero(~split):
            node = start + j
            center = sum(
                n * (2 * int(i) + 1 - scale) for n, i in zip(normal, field.cell[node])
            )
            if center + radius < low * scale or center - radius > high * scale:
                continue
            coeff = field.coeff[node].copy()
            unit = step * 2 ** (depth * growth - int(fine[j]))
            original = float(coeff[0])
            for lift in range(max_lift + 1):
                coeff[0] = original + lift * unit
                if _slab_cell(
                    coeff, grid, scale, center, normal, low, high, 100_000, 36
                ):
                    values[j, 0] += lift
                    break
            else:
                return None
        start += len(values)
    candidate = encode(levels, degree, step, growth)
    if len(candidate) > budget:
        return None
    proof = certify_slab(candidate, anchors, normal, low, high)
    if proof is None:
        return None
    return candidate, proof


def mean_square_change(before, after):
    """Exact uniform mean square of the field difference, on the same tree."""
    a, b = AdaptiveField(before), AdaptiveField(after)
    if a.degree != b.degree or not np.array_equal(a.link, b.link):
        raise ValueError("Expected identical tree and polynomial degree")
    powers = exponents(a.degree)
    # Under the uniform probability measure, E[T_n] = 1/(1-n^2) for even n.
    # Use 2 T_i T_j = T_(i+j) + T_|i-j| and independence of the three axes.
    means = [
        Fraction(0) if i % 2 else Fraction(1, 1 - i * i)
        for i in range(2 * a.degree + 1)
    ]
    gram = np.array(
        [
            [(means[i + j] + means[abs(i - j)]) / 2 for i in range(a.degree + 1)]
            for j in range(a.degree + 1)
        ],
        object,
    )
    total = Fraction(0)
    changed = (a.link < 0) & (a.coeff != b.coeff).any(axis=1)
    for j in np.flatnonzero(changed):
        use = a.coeff[j] != b.coeff[j]
        pair, den = integers(np.stack([a.coeff[j, use], b.coeff[j, use]]))
        delta = pair[1] - pair[0]
        p = powers[use]
        products = gram[p[:, None, :], p[None, :, :]].prod(axis=2)
        total += (delta @ products @ delta) / (den**2 * 8 ** int(a.depth[j]))
    return total
