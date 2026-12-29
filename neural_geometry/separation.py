"""Prove that a whole slab separates two points in a decoded adaptive field.

Coefficients are the exact binary32 values returned by the decoder. Only the
geometry of that piecewise polynomial is certified, not rounded query results.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, lcm
from operator import index

import numpy as np

from .adaptive_chebyshev import AdaptiveField, exponents
from .witness import basis, integers


@dataclass(frozen=True)
class Separation:
    leaves: int
    intersecting: int
    boxes: int
    splits: int


@lru_cache
def _transform(d):
    """Chebyshev on [-1,1] to degree-d Bernstein on [0,1], scaled by a common integer."""
    scale = lcm(*(comb(d, i) for i in range(d + 1)))
    matrix = np.empty((d + 1, d + 1), object)
    for i in range(d + 1):
        for j in range(d + 1):
            # T_j(2t-1) has coefficients (-1)^(j-k) C(2j,2k)/C(j,k).
            # Elevate to degree d by multiplying by (t + (1-t))^(d-j).
            matrix[i, j] = (scale // comb(d, i)) * sum(
                (-1) ** (j - k) * comb(2 * j, 2 * k) * comb(d - j, i - k)
                for k in range(max(0, i - (d - j)), min(i, j) + 1)
            )
    return matrix, scale


def _controls(coeff, d):
    """Return the tensor control net and its positive common denominator."""
    matrix, scale = _transform(d)
    net = np.zeros((d + 1,) * 3, object)
    values, denominator = integers(coeff)
    net[tuple(exponents(d).T)] = values
    for axis in range(3):
        net = np.moveaxis(np.moveaxis(net, axis, -1) @ matrix.T, -1, axis)
    return net, denominator * scale**3


def _split(net, axis):
    """de Casteljau at 1/2. Both halves have the extra positive scale 2^d."""
    row = np.moveaxis(net, axis, 0)
    d = len(row) - 1
    left, right = np.empty_like(row), np.empty_like(row)
    for i in range(d + 1):
        left[i] = row[0] * (1 << (d - i))
        right[d - i] = row[-1] * (1 << (d - i))
        row = row[:-1] + row[1:]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def _positive(net, projection, low, high):
    """Is the convex hull of (projection, value) above zero within the slab?"""
    bad = net <= 0
    if not bad.any():
        return True
    # Try a line through (low, 0) of nonnegative slope, or its mirror
    # through (high, 0). If the net is strictly above it, so is the field.
    if (projection[bad] < low).all():
        x = projection - low
    elif (projection[bad] > high).all():
        x = high - projection
    else:
        return False
    # Every bad point needs slope > (-value)/(-x). Compare the largest
    # lower bound with every strict upper bound by cross multiplication.
    a, b = 0, 1
    for value, offset in zip(net[bad], x[bad]):
        if -value * b > -offset * a:
            a, b = -value, -offset
    return all(v * b > t * a for v, t in zip(net.flat, x.flat) if t > 0)


def _inside(field, point):
    """Test strict negativity at an anchor, resolving half-open faces exactly."""
    local = list(point)
    node = 0
    while field.link[node] >= 0:
        bits = [int(x >= 0) for x in local]
        node = int(field.link[node]) + 4 * bits[0] + 2 * bits[1] + bits[2]
        local = [2 * x + 1 - 2 * bit for x, bit in zip(local, bits)]
    values, _ = integers(field.coeff[node])
    u, v, w = [basis(x.numerator, x.denominator, field.degree) for x in local]
    return (
        sum(
            c * u[i] * v[j] * w[k]
            for c, (i, j, k) in zip(values, exponents(field.degree))
        )
        < 0
    )


def _points(rows, count):
    points = np.asarray(rows, dtype=np.float64)
    if points.shape != (count, 3) or not (np.abs(points) <= 1).all():
        raise ValueError(f"Expected {count} points inside the domain")
    return [tuple(Fraction(float(x)) for x in row) for row in points]


def _lerp(p, q, t):
    return tuple(x + t * (y - x) for x, y in zip(p, q))


def _distance_squared(p, q):
    return sum((x - y) ** 2 for x, y in zip(p, q))


def width_ceiling_squared(blob, anchors, supports, weights, *, steps):
    """Bound the width of ANY empty slab separating the two anchors.

    Two support points per side. Link each to its anchor by equally spaced
    negative samples. A slab wider than the largest step cannot pass between
    neighbours, so it must also separate any two convex combinations of the
    respective supports. Their distance then bounds its width from above.
    No claim is made about the field *between* samples.
    """
    steps = index(steps)
    weights = tuple(map(Fraction, weights))
    if steps < 1 or len(weights) != 2 or not all(0 <= t <= 1 for t in weights):
        raise ValueError("Expected positive step count and two convex weights")
    field = AdaptiveField(blob)
    anchors = _points(anchors, 2)
    supports = _points(supports, 4)
    bound = Fraction(0)
    pair = []
    for i, start in enumerate(anchors):
        first, second = supports[2 * i : 2 * i + 2]
        pair.append(_lerp(first, second, weights[i]))
        for end in (first, second):
            bound = max(bound, _distance_squared(start, end) / steps**2)
            for k in range(steps + 1):
                if not _inside(field, _lerp(start, end, Fraction(k, steps))):
                    raise ValueError("A chain point is not strictly inside")
    return max(bound, _distance_squared(*pair))


def certify_slab(blob, anchors, normal, low, high, *, max_boxes=100_000):
    """Prove separation by low <= normal dot x <= high within [-1,1]^3.

    Supply integer plane parameters and two binary64 endpoints. Both must be
    strictly inside the solid, on opposite sides. Return None for an unproved
    claim, including a depleted box budget. A failed proof is not a bridge.
    """
    normal = tuple(map(index, normal))
    low, high, max_boxes = map(index, (low, high, max_boxes))
    if len(normal) != 3 or not any(normal) or low >= high or max_boxes < 1:
        raise ValueError("Expected a nonempty slab and positive box budget")
    anchors = _points(anchors, 2)
    a, b = sorted(sum(n * x for n, x in zip(normal, p)) for p in anchors)
    if not a < low < high < b:
        return None
    field = AdaptiveField(blob)
    if not all(_inside(field, point) for point in anchors):
        return None

    d = field.degree
    grid = np.indices((d + 1,) * 3, dtype=object)
    radius = sum(map(abs, normal))
    boxes = splits = intersecting = 0
    # Check each incident leaf on its *closed* box. No continuity across
    # faces is assumed, and either convention for assigning a face is safe.
    for node in np.flatnonzero(field.link < 0):
        scale = 1 << int(field.depth[node])
        center = sum(
            n * (2 * int(i) + 1 - scale) for n, i in zip(normal, field.cell[node])
        )
        if center + radius < low * scale or center - radius > high * scale:
            continue
        intersecting += 1
        net, _ = _controls(field.coeff[node], d)
        # Coordinates have Bernstein controls at i/d. Scale projections by
        # d * 2^depth so every comparison uses Python integers.
        offset = d * (center - sum(normal))
        stack = [
            (net, offset, [2 * n for n in normal], low * scale * d, high * scale * d, 0)
        ]
        while stack:
            net, offset, steps, lo, hi, depth = stack.pop()
            if offset + d * sum(max(0, t) for t in steps) < lo:
                continue
            if offset + d * sum(min(0, t) for t in steps) > hi:
                continue
            if boxes >= max_boxes:
                return None
            boxes += 1
            projection = offset + sum(t * axis for t, axis in zip(steps, grid))
            if _positive(net, projection, lo, hi):
                continue
            # A nonpositive corner in the slab prevents a strict bound.
            corners = np.s_[::d, ::d, ::d]
            q = projection[corners]
            if ((net[corners] <= 0) & (lo <= q) & (q <= hi)).any():
                return None
            # Up to twelve halvings along each axis. Bound stack depth and
            # integer growth even if the polynomial touches zero.
            if depth == 36:
                return None
            axis = (depth + 2) % 3
            splits += 1
            left, right = _split(net, axis)
            half = [v if k == axis else 2 * v for k, v in enumerate(steps)]
            stack.append(
                (right, 2 * offset + d * half[axis], half, 2 * lo, 2 * hi, depth + 1)
            )
            stack.append((left, 2 * offset, half, 2 * lo, 2 * hi, depth + 1))
    return Separation(field.leaves, intersecting, boxes, splits)
