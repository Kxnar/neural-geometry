"""Local changes to a quantised field, followed by a fresh exact slab check."""

from fractions import Fraction
from functools import lru_cache
from operator import index

import numpy as np
from numpy.polynomial import chebyshev, legendre

from .adaptive_chebyshev import AdaptiveField, FINE, decode, design, encode, exponents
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


def _samples(degree, normal, low, high):
    """Probe the intersection of the local cube and band, including cut edges."""
    axis = np.linspace(-1, 1, 2 * degree + 1)
    u, v = np.meshgrid(axis, axis)
    points = []
    # Clip axis-parallel grid lines to the slab, retaining both ends.
    for i, n in enumerate(normal):
        if not n:
            continue
        j, k = (i + 1) % 3, (i + 2) % 3
        other = normal[j] * u + normal[k] * v
        a, b = sorted((low, high), reverse=n < 0)
        left = np.maximum(-1, (a - other) / n)
        right = np.minimum(1, (b - other) / n)
        use = left <= right
        for t in (left, (left + right) / 2, right):
            points.append(np.roll(np.stack([t[use], u[use], v[use]], 1), i, axis=1))
    return np.concatenate(points)


def _project(coeff, degree, normal, low, high, unit):
    """Successively project onto sampled sign constraints, then quantise."""
    points = _samples(degree, normal, low, high)
    matrix = design(points, degree)
    delta = np.zeros_like(coeff, dtype=float)
    # Aim one fine step above zero. New constraints can spoil earlier ones.
    # This is a proposal only: a separate exact check covers the entire band.
    for _ in range(16):
        values = matrix @ (coeff + delta)
        if not len(values) or values.min() >= unit:
            break
        j = values.argmin()
        delta += (unit - values[j]) * point_correction(degree, points[j])
    return np.rint(delta / unit)


@lru_cache
def _inverse_gram(degree):
    """Metric for evaluation functionals under the uniform cube measure."""
    p = exponents(degree)
    gram = _gram(degree).astype(float)[p[:, None, :], p[None, :, :]].prod(axis=2)
    return np.linalg.inv(gram)


def _dual_project(coeff, degree, normal, low, high, unit):
    """Approximate a joint minimum-change lift in units of the original step."""
    matrix = design(_samples(degree, normal, low, high), degree)
    if not len(matrix):
        return np.zeros_like(coeff, dtype=float)
    target = 1 - matrix @ (coeff.astype(float) / unit)
    # Minimise delta.T G delta / 2 subject to A delta >= target. Scale
    # each row to have unit dual curvature, a G^-1 a.T = 1.
    directions = matrix @ _inverse_gram(degree)
    norm = np.sqrt((directions * matrix).sum(axis=1))
    matrix /= norm[:, None]
    directions /= norm[:, None]
    target /= norm
    weights = np.zeros(len(target))
    delta = np.zeros_like(coeff, dtype=float)
    for _ in range(128):
        # Best single dual coordinate step. Unlike successive point lifts,
        # this can withdraw a correction when its constraint becomes slack.
        residual = target - matrix @ delta
        step = np.maximum(-weights, residual)
        gain = step * (2 * residual - step)
        j = gain.argmax()
        if gain[j] < 1e-12:
            break
        weights[j] += step[j]
        delta += step[j] * directions[j]
    return np.rint(delta)


def _lift(coeff, unit, limit, cell):
    """Find the first passing constant shift by doubling, then bisection.

    Raising the constant preserves every successful local bound, so it can
    only prune the subdivision tree. Work with rounded trial coefficients.
    """
    trial = coeff.copy()

    def passes(lift):
        trial[0] = float(coeff[0]) + lift * unit
        return _slab_cell(trial, *cell, 100_000, 36) is not None

    lo, hi = -1, 0
    while not passes(hi):
        if hi == limit:
            return None
        lo, hi = hi, min(limit, max(1, 2 * hi))
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if passes(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _upgrade(coeff, values, fine, lift, unit, cell, strategy):
    """Find the best proposed improvement over a constant lift on one leaf."""
    grid, scale, center, normal, low, high = cell
    degree = grid.shape[1] - 1
    if strategy == "dual":
        delta = _dual_project(
            coeff, degree, normal, low * scale - center, high * scale - center, unit
        )
        proposals = [(fine, delta)]
    else:
        proposals = [(FINE - 1, np.zeros_like(coeff, dtype=float))]
    if strategy in ("project", "project_fine"):
        # Before decoder rounding, |T_k| <= 1 bounds the perturbation from
        # rounding N coefficients by N*q/2. If possible, keep this at most
        # 1/8 of the constant lift, avoiding new bits on large corrections.
        code = fine if strategy == "project" else FINE - 1
        while code < FINE - 1 and lift * (1 << (code - fine)) < 4 * len(coeff):
            code += 1
        delta = _project(
            coeff,
            degree,
            normal,
            low * scale - center,
            high * scale - center,
            unit / (1 << (code - fine)),
        )
        proposals.append((code, delta))
    best = None
    cost = (unit * lift) ** 2
    for code, delta in proposals:
        factor = 1 << (code - fine)
        quantum = unit / factor
        trial = (coeff + delta * quantum).astype(np.float32)
        extra = _lift(trial, quantum, lift * factor, cell)
        if extra is None:
            continue
        delta[0] += extra
        updated = values * factor + delta
        if not (np.abs(updated) < 2**31).all():
            continue
        change = _leaf_change(
            coeff, (coeff + delta * quantum).astype(np.float32), degree
        )
        gain = (cost - float(change)) / scale**3
        if gain > 0 and (best is None or gain > best[0]):
            best = gain, updated, code
    return best


def _pack(levels, degree, step, growth, upgrades, budget):
    """Try ranked prefixes and report whether the full encoding fit."""
    upgrades.sort(key=lambda row: row[0], reverse=True)
    # Entropy coding is global. Size need not be monotone, so bisection is a
    # heuristic for selecting a prefix, never a substitute for measuring it.
    saved = []
    for _, depth, j, _, _ in upgrades:
        values, _, fine = levels[depth]
        saved.append((values[j].copy(), fine[j]))

    def apply(count):
        for i, (_, depth, j, updated, code) in enumerate(upgrades):
            values, _, fine = levels[depth]
            values[j], fine[j] = (updated, code) if i < count else saved[i]

    def pack(count):
        apply(count)
        return encode(levels, degree, step, growth)

    hi = len(upgrades)
    best = pack(hi)
    if len(best) <= budget:
        apply(0)
        return best, True
    lo, best = -1, None
    while hi > lo + 1:
        mid = (lo + hi) // 2
        candidate = pack(mid)
        if len(candidate) <= budget:
            lo, best = mid, candidate
        else:
            hi = mid
    apply(0)  # Restore the constant lifts for an alternative allocation.
    return best, False


def repair_slab(
    blob,
    anchors,
    normal,
    low,
    high,
    *,
    budget,
    corrections=(),
    max_lift=8,
    strategy="constant",
):
    """Try to open a prescribed slab without adding nodes or reading labels.

    Optional (node, local point, height, fine) corrections target larger leaves.
    For any remaining failures try lifting the constant by a small integer
    number of quantisation steps. "refine" also tries shifts at the finest
    precision. "project" adds automatic point corrections on the slab.
    "project_fine" always uses the finest precision for these projections.
    "project_budget" also tries joint projections at the original precision
    if the complete set of "project" upgrades does not fit.
    All require a feasible initial constant lift in each failing leaf and spend
    spare bytes to reduce whole-volume change. Proposals are numerical. Only
    return bytes if they fit and their actual decoded field passes the proof.
    """
    if strategy not in (
        "constant",
        "refine",
        "project",
        "project_fine",
        "project_budget",
    ):
        raise ValueError("Unknown repair strategy")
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
    failures = []
    for depth, (values, split, fine) in enumerate(levels):
        scale = 1 << depth
        for j in np.flatnonzero(~split):
            node = start + j
            center = sum(
                n * (2 * int(i) + 1 - scale) for n, i in zip(normal, field.cell[node])
            )
            if center + radius < low * scale or center - radius > high * scale:
                continue
            coeff = field.coeff[node]
            unit = step * 2 ** (depth * growth - int(fine[j]))
            cell = grid, scale, center, normal, low, high
            lift = _lift(coeff, unit, max_lift, cell)
            if lift is None:
                return None
            if strategy != "constant" and lift:
                failures.append(
                    (depth, j, coeff, values[j].copy(), int(fine[j]), lift, unit, cell)
                )
            values[j, 0] += lift
        start += len(values)

    modes = ("project", "dual") if strategy == "project_budget" else (strategy,)
    candidates = []
    for mode in modes:
        upgrades = []
        for depth, j, *args in failures:
            proposal = _upgrade(*args, mode)
            if proposal is not None:
                gain, updated, code = proposal
                upgrades.append((gain, depth, j, updated, code))
        candidate, complete = _pack(levels, degree, step, growth, upgrades, budget)
        if candidate is not None and candidate not in candidates:
            candidates.append(candidate)
        if complete:
            break

    # Rank actual decoded changes, then check every candidate we might return.
    # A tight local bound can fail after decoding or exhaust the global limit.
    if len(candidates) > 1:
        candidates.sort(key=lambda candidate: mean_square_change(blob, candidate))
    for candidate in candidates:
        proof = certify_slab(candidate, anchors, normal, low, high)
        if proof is not None:
            return candidate, proof
    return None


def mean_square_change(before, after):
    """Exact uniform mean square of the field difference, on the same tree."""
    a, b = AdaptiveField(before), AdaptiveField(after)
    if a.degree != b.degree or not np.array_equal(a.link, b.link):
        raise ValueError("Expected identical tree and polynomial degree")
    total = Fraction(0)
    changed = (a.link < 0) & (a.coeff != b.coeff).any(axis=1)
    for j in np.flatnonzero(changed):
        total += _leaf_change(a.coeff[j], b.coeff[j], a.degree) / 8 ** int(a.depth[j])
    return total


@lru_cache
def _gram(degree):
    # Under the uniform probability measure, E[T_n] = 1/(1-n^2) for even n.
    # Use 2 T_i T_j = T_(i+j) + T_|i-j| and independence of the three axes.
    means = [
        Fraction(0) if i % 2 else Fraction(1, 1 - i * i) for i in range(2 * degree + 1)
    ]
    return np.array(
        [
            [(means[i + j] + means[abs(i - j)]) / 2 for i in range(degree + 1)]
            for j in range(degree + 1)
        ],
        object,
    )


def _leaf_change(a, b, degree):
    gram, powers = _gram(degree), exponents(degree)
    use = a != b
    if not use.any():
        return Fraction(0)
    pair, den = integers(np.stack([a[use], b[use]]))
    delta = pair[1] - pair[0]
    p = powers[use]
    products = gram[p[:, None, :], p[None, :, :]].prod(axis=2)
    return (delta @ products @ delta) / den**2
