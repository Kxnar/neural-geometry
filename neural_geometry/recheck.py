"""Independent sufficient tests on stored fields. No sampled promotions."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import label

from . import adaptive_chebyshev as ac
from . import thin_features as tf
from .witness import prove

GRID = 64


def product(a, b):
    lo, hi = a
    x, y = b
    ends = lo * x, lo * y, hi * x, hi * y
    return (np.nextafter(np.minimum.reduce(ends), -np.inf), np.nextafter(np.maximum.reduce(ends), np.inf))


def add(a, b):
    return np.nextafter(a[0] + b[0], -np.inf), np.nextafter(a[1] + b[1], np.inf)


@lru_cache
def basis(degree):
    """Outward intervals of T_k on every dyadic bin, including both ends."""
    # Subdivide to reduce dependency in the recurrence. All input endpoints
    # and factors of two are exact. Intersect each step with [-1,1].
    x = np.linspace(-1, 1, GRID * 128 + 1)
    terms = [(np.ones_like(x[:-1]),) * 2, (x[:-1], x[1:])]
    for _ in range(2, degree + 1):
        lo, hi = terms[-2]
        a, b = add(product((2 * x[:-1], 2 * x[1:]), terms[-1]), (-hi, -lo))
        terms.append((np.maximum(a, -1), np.minimum(b, 1)))
    return [(a.reshape(GRID, -1).min(1), b.reshape(GRID, -1).max(1)) for a, b in terms]


def tensor(coeff):
    """Contract one interval axis at a time, keeping the grid axes last."""
    out = (coeff.astype(float),) * 2
    for n in coeff.shape:
        total = (0.0, 0.0)
        for i, term in enumerate(basis(n - 1)):
            total = add(total, product((out[0][i, ..., None], out[1][i, ..., None]), term))
        out = total
    return out


def adaptive(field):
    """Include both polynomials on seams, including edge-only contacts."""
    xyz = np.indices((GRID,) * 3).reshape(3, -1).T
    low = xyz * (2 / GRID) - 1
    row, leaf = ac.leaves_touching(field.link, field.cell, field.depth, low, low + 2 / GRID)
    # In leaf coordinates the intersections span integer runs of basis bins.
    size = 1 << field.depth[leaf].astype(int)
    start = xyz[row] * size[:, None] - GRID * field.cell[leaf].astype(int)
    first = np.clip(start, 0, GRID - 1)
    last = np.clip(start + size[:, None] - 1, first, GRID - 1)
    terms = []
    triangle = np.tri(GRID, dtype=bool).T
    for lo, hi in basis(field.degree):
        left = np.minimum.accumulate(np.where(triangle, lo, np.inf), axis=1)
        right = np.maximum.accumulate(np.where(triangle, hi, -np.inf), axis=1)
        terms.append((left[first, last], right[first, last]))
    total = (0.0, 0.0)
    for col, powers in zip(field.columns, ac.exponents(field.degree), strict=True):
        term = (col[leaf].astype(float),) * 2
        for axis, k in enumerate(powers):
            if k:
                term = product(term, tuple(x[:, axis] for x in terms[k]))
        total = add(total, term)
    lo, hi = np.full(len(xyz), np.inf), np.full(len(xyz), -np.inf)
    np.minimum.at(lo, row, total[0])
    np.maximum.at(hi, row, total[1])
    return lo.reshape((GRID,) * 3), hi.reshape((GRID,) * 3)


def trilinear(values):
    # Subdivide twice at exact midpoints. A multilinear function attains
    # its extrema on a box at vertices.
    lo = hi = values.astype(float)
    for _ in range(2):
        for axis in range(3):

            def refine(v, direction):
                x = np.moveaxis(v, axis, 0)
                y = np.empty((2 * len(x) - 1, *x.shape[1:]))
                y[::2] = x
                y[1::2] = np.nextafter((x[:-1] + x[1:]) / 2, direction)
                return np.moveaxis(y, 0, axis)

            lo, hi = refine(lo, -np.inf), refine(hi, np.inf)
    for axis in range(3):

        def ends(v):
            x = np.moveaxis(v, axis, 0)
            return np.moveaxis(x[:-1], 0, axis), np.moveaxis(x[1:], 0, axis)

        lo, hi = np.minimum(*ends(lo)), np.maximum(*ends(hi))
    return lo, hi


def decision(lo, hi, g):
    """Sufficient paths use faces. Possible paths include corner contact."""
    if g["kind"] == "wall":
        lo, hi = -hi, -lo
    if not tf._valid_bounds(lo, hi):
        return None, None
    a, b = (tuple(tf._anchor_cells(p, len(lo)).T) for p in tf.anchors(g))
    if (lo[a] > 0).any() or (lo[b] > 0).any():
        return "lost", "anchor"
    if (hi[a] >= 0).any() or (hi[b] >= 0).any():
        return None, None

    def connected(grid, structure):
        parts, _ = label(grid, structure=structure)
        return bool((set(parts[a]) & set(parts[b])) - {0})

    rod = g["kind"] == "rod"
    if connected(hi < 0, None):
        return ("survived" if rod else "lost"), "path"
    if not connected(lo <= 0, np.ones((3,) * 3)):
        return ("lost" if rod else "survived"), "cut"
    return None, None


def audit(method, field, g, verdict):
    if verdict == "undecided":
        return "not_decisive"
    if method == "trilinear":
        limits = trilinear(field.query.args[0])
    elif method == "adaptive":
        limits = adaptive(field.query)
    else:
        limits = tensor(field.query.coeff)
    result, kind = decision(*limits, g)
    if result is not None:
        return "interval_" + kind if result == verdict else "conflict"
    if method == "chebyshev":
        a, b = tf.anchors(g)
        # A negative segment suffices to demonstrate contact. For rods
        # there is exactly one anchor at each end.
        coeff = field.query.coeff
        if prove(-coeff if g["kind"] == "wall" else coeff, np.stack((a[0], b[0]))) < 0:
            return "exact_path" if (verdict == "survived") == (g["kind"] == "rod") else "conflict"
    return "inconclusive"
