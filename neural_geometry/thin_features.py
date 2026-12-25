"""Do thin gaps, walls and rods survive reconstruction? Certified, not sampled.

Two parts of a shape are linked by the path that stays as deep inside the solid
as it can. The largest field value on that path is the *merge level*

    m(f) = min over paths from A to B of max f along the path.

For two bodies separated by a gap of width w, an exact signed distance has
m = w/2, and the gap survives in a reconstruction g exactly when m(g) > 0. For a
rod of thickness w joining its two ends m = -w/2, and it survives when m(g) < 0.
A wall between a cavity and the outside is the rod case for -f.

Merge levels are stable: |m(f) - m(g)| <= max |f - g|. A mean error has no such
guarantee, which is why RMS cannot answer the question.

`merge_level` brackets m(g) using rigorous lower and upper bounds of g on cubic
cells. A continuous path visits a chain of face-adjacent closed cells, so the
same minimax problem on cell lower bounds is a lower bound for m, and on cell
upper bounds is an upper bound. Cells that cannot matter are discarded or
merged, and the rest are split. Bounds hold up to the stated rounding slack.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SLACK = 2e-6
DEVELOPMENT_FAMILIES = ("gap_balls", "gap_plates", "wall_sphere", "rod_straight")
HELDOUT_FAMILIES = ("gap_links", "wall_capsule", "rod_arc")
FAMILIES = DEVELOPMENT_FAMILIES + HELDOUT_FAMILIES
WIDTHS = (0.01, 0.16)


def thin_case(seed, family, index, width=None):
    """Randomly placed and rotated shape with one feature of known width."""
    from .benchmark import fingerprint

    if family not in FAMILIES:
        raise ValueError(family)
    key = fingerprint(["thin", seed, family, index])
    rng = np.random.default_rng(int(key, 16))
    low, high = np.log(WIDTHS)
    drawn = float(np.exp(rng.uniform(low, high)))
    quaternion = rng.normal(size=4)
    return {
        "geometry_id": key,
        "family": family,
        "kind": family.split("_")[0],
        "label_kind": "exact_sdf",
        "width": drawn if width is None else float(width),
        "center": rng.uniform(-0.08, 0.08, 3).tolist(),
        "rotation": (quaternion / np.linalg.norm(quaternion)).tolist(),
        "size": rng.uniform(0, 1, 3).tolist(),
        "eval_seed": int(fingerprint([key, "points"])[:15], 16),
    }


def rotation_matrix(quaternion):
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _dimensions(g):
    u, v, s = g["size"]
    w = g["width"]
    return {
        "gap_balls": (0.22 + 0.1 * u, 0.22 + 0.1 * v),
        "gap_plates": (0.3 + 0.18 * u, 0.3 + 0.18 * v, 0.08 + 0.1 * s),
        "wall_sphere": (0.4 + 0.2 * u,),
        "rod_straight": (0.4 + 0.25 * u,),
        "gap_links": (0.36 + 0.06 * u,),
        "wall_capsule": (0.2 + 0.15 * u, 0.28 + 0.08 * v),
        "rod_arc": (0.4 + 0.2 * u, (0.55 + 0.25 * v) * math.pi),
    }[g["family"]] + (w,)


def thin_sdf(points, g):
    """Exact signed distance, negative inside. Bodies are disjoint, so min is exact."""
    turn = points.new_tensor(rotation_matrix(g["rotation"]))
    q = (points - points.new_tensor(g["center"])) @ turn
    norm = lambda a: a.norm(dim=-1, keepdim=True)
    x, y, z = q[:, :1], q[:, 1:2], q[:, 2:]
    family, dims = g["family"], _dimensions(g)
    w = dims[-1]
    if family == "gap_balls":
        a, b, _ = dims
        left = norm(q + q.new_tensor([w / 2 + a, 0, 0])) - a
        right = norm(q - q.new_tensor([w / 2 + b, 0, 0])) - b
        return torch.minimum(left, right)
    if family == "gap_plates":
        a, b, h, _ = dims
        d = torch.cat((x.abs() - a, y.abs() - b, (z.abs() - w / 2 - h).abs() - h), 1)
        return norm(d.relu()) + d.amax(1, keepdim=True).clamp_max(0)
    if family == "wall_sphere":
        return (norm(q) - dims[0]).abs() - w / 2
    if family == "rod_straight":
        return norm(torch.cat((x - x.clamp(-dims[0], dims[0]), y, z), 1)) - w / 2
    if family == "gap_links":
        # Each core circle passes through the other's center: they stay exactly
        # one major radius apart, so the gap has constant width.
        major = dims[0]
        minor = (major - w) / 2
        x = x + major / 2
        first = norm(torch.cat((norm(torch.cat((x, y), 1)) - major, z), 1))
        second = norm(torch.cat((norm(torch.cat((x - major, z), 1)) - major, y), 1))
        return torch.minimum(first, second) - minor
    if family == "wall_capsule":
        half, radius, _ = dims
        core = norm(torch.cat((x - x.clamp(-half, half), y, z), 1))
        return (core - radius).abs() - w / 2
    major, half_angle, _ = dims
    angle = torch.atan2(y, x).clamp(-half_angle, half_angle)
    nearest = torch.cat((major * angle.cos(), major * angle.sin(), 0 * z), 1)
    return norm(q - nearest) - w / 2


def anchors(g):
    """World points that lie deep in part A and part B, and the merge level sought."""
    family, dims = g["family"], _dimensions(g)
    w = dims[-1]
    corners = [[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    if family == "gap_balls":
        a, b = [[-(w / 2 + dims[0]), 0, 0]], [[w / 2 + dims[1], 0, 0]]
    elif family == "gap_plates":
        a, b = [[0, 0, -(w / 2 + dims[2])]], [[0, 0, w / 2 + dims[2]]]
    elif family == "rod_straight":
        a, b = [[-dims[0], 0, 0]], [[dims[0], 0, 0]]
    elif family == "gap_links":
        a, b = [[-1.5 * dims[0], 0, 0]], [[1.5 * dims[0], 0, 0]]
    elif family == "rod_arc":
        c, s = dims[0] * math.cos(dims[1]), dims[0] * math.sin(dims[1])
        a, b = [[c, -s, 0]], [[c, s, 0]]
    else:
        a, b = [[0, 0, 0]], None
    turn, center = rotation_matrix(g["rotation"]), np.array(g["center"])
    world = lambda p: np.array(p, float) @ turn.T + center
    outside = np.array(corners, float)
    return world(a), outside if b is None else world(b)


def true_level(g):
    """Merge level of the exact field, after negating walls."""
    return g["width"] / 2 if g["kind"] != "rod" else -g["width"] / 2


@dataclass
class Bracket:
    lower: float
    upper: float
    cells: int
    resolution: int

    @property
    def sign(self):
        return 1 if self.lower > 0 else -1 if self.upper < 0 else 0


def _minimax(weight, edges, a, b):
    """Smallest possible largest node weight on a path from node a to node b.

    Bisect on the level. If a and b are not yet connected, contract what is and
    keep the heavier edges. Otherwise drop the heavier edges. Either way about
    half of the edges go, so the total work is linear in their number.
    """
    level = np.maximum(weight[edges[0]], weight[edges[1]])
    values, rank = np.unique(level, return_inverse=True)
    rank = rank.reshape(-1)
    source, target = edges
    low, high, n = 0, len(values), len(weight)
    while low < high:
        middle = (low + high) // 2
        light = rank <= middle
        count, label = connected_components(
            coo_matrix(
                (np.ones(light.sum(), np.int8), (source[light], target[light])),
                shape=(n, n),
            ),
            directed=False,
        )
        if label[a] == label[b]:
            high, keep = middle, light
        else:
            low, n = middle + 1, count
            source, target, a, b = label[source], label[target], label[a], label[b]
            keep = ~light & (source != target)
        source, target, rank = source[keep], target[keep], rank[keep]
    return float(values[low]) if low < len(values) else math.inf


def _lookup(keys, wanted):
    where = np.searchsorted(keys, wanted)
    where[where == len(keys)] = 0
    return np.where(keys[where] == wanted, where, -1) if len(keys) else where * 0 - 1


def merge_level(bounds, base, a, b, tol=0.0, max_cells=1_500_000, max_depth=8):
    """Bracket the merge level between point sets a and b in [-1,1]^3.

    bounds(centers, half) returns lower and upper bounds of the field on cubes.
    Refinement stops once the sign is certain and the bracket is within tol, or
    when the next level would exceed max_cells.
    """
    lower, upper = -math.inf, math.inf
    axis = np.arange(base, dtype=np.int64)
    cells = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    settled = []  # (cells per axis, sorted keys, component ids) of merged cells
    groups = 0
    total = 0
    n = base
    pack = lambda c, m: (c[:, 0] * m + c[:, 1]) * m + c[:, 2]
    for _ in range(max_depth + 1):
        half = 1 / n
        keys = pack(cells, n)
        order = np.argsort(keys)
        cells, keys = cells[order], keys[order]
        low, high = bounds((2 * cells + 1) * half - 1, half)
        low, high = np.asarray(low, float) - SLACK, np.asarray(high, float) + SLACK
        total += len(cells)
        count = len(cells)

        def locate(coords):
            """Node of each cell coordinate: active, merged earlier, or -1."""
            node = _lookup(keys, pack(coords, n))
            for size, old, component in settled:
                hit = _lookup(old, pack(coords // (n // size), size))
                node = np.where(
                    (node < 0) & (hit >= 0), count + component[np.maximum(hit, 0)], node
                )
            return node

        source, target = [], []
        for d in range(3):
            for step in (-1, 1):
                moved = cells.copy()
                moved[:, d] += step
                valid = np.flatnonzero((moved[:, d] >= 0) & (moved[:, d] < n))
                node = locate(moved[valid])
                keep = (node >= 0) & ((step == 1) | (node >= count))
                source.append(valid[keep])
                target.append(node[keep])
        ends = []
        for k, points in enumerate((a, b)):
            coords = np.clip(((points + 1) * n / 2).astype(np.int64), 0, n - 1)
            node = np.unique(locate(coords))
            node = node[node >= 0]
            if not len(node):
                raise ValueError("cell bounds contradict each other at an anchor")
            ends.append(count + groups + k)
            source.append(node)
            target.append(np.full(len(node), ends[-1]))
        edges = np.stack((np.concatenate(source), np.concatenate(target)))
        nodes = count + groups + 2
        edges = np.unique(edges[0] * nodes + edges[1])
        edges = np.stack((edges // nodes, edges % nodes))
        free = np.full(groups + 2, -np.inf)
        lower = max(lower, _minimax(np.concatenate((low, free)), edges, *ends))
        upper = min(upper, max(lower, _minimax(np.concatenate((high, free)), edges, *ends)))
        decided = lower > 0 or upper < 0
        if decided and upper - lower <= tol:
            break
        merged = high <= lower
        active = ~merged & (low <= upper)
        if 8 * active.sum() > max_cells or not active.any():
            break
        if merged.any():
            solid = np.concatenate((merged, np.ones(groups, bool), np.zeros(2, bool)))
            inner = solid[edges[0]] & solid[edges[1]]
            graph = coo_matrix((np.ones(inner.sum()), edges[:, inner]), shape=(nodes,) * 2)
            _, component = connected_components(graph, directed=False)
            used = np.unique(component[solid])
            relabel = np.searchsorted(used, component)
            settled = [
                (size, old, relabel[count + ids]) for size, old, ids in settled
            ]
            settled.append((n, keys[merged], relabel[:count][merged]))
            groups = len(used)
        offsets = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
        cells = (2 * cells[active][:, None] + offsets).reshape(-1, 3)
        n *= 2
    return Bracket(lower, upper, total, n)


def lipschitz_bounds(query, constant=1.0, chunk=65536):
    """Cell bounds for a field with a known Lipschitz constant."""

    def bounds(centers, half):
        value = np.concatenate(
            [
                query(torch.from_numpy(c.astype(np.float32))).numpy()[:, 0]
                for c in np.array_split(centers, max(1, len(centers) // chunk))
            ]
        )
        radius = constant * math.sqrt(3) * half
        return value - radius, value + radius

    return bounds


CORNER = np.stack(np.meshgrid(*[[-1, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)


def multilinear_bounds(query, chunk=65536):
    """Exact range on cells inside one trilinear patch: corner minimum and maximum."""

    def bounds(centers, half):
        low, high = [], []
        # Stay strictly inside the patch, where the field may jump at the boundary.
        reach = half * (1 - 1e-5)
        for c in np.array_split(centers, max(1, len(centers) // chunk)):
            p = (c[:, None] + reach * CORNER).reshape(-1, 3)
            v = query(torch.from_numpy(p.astype(np.float32))).numpy().reshape(-1, 8)
            low.append(v.min(1))
            high.append(v.max(1))
        # The field varies by at most 1e-5 of the corner spread over the trim.
        return np.concatenate(low) - 1e-5, np.concatenate(high) + 1e-5

    return bounds


def _chebyshev_basis(x, n, order=0):
    """Values of T_0..T_{n-1} or their first derivatives, shape (n, len(x))."""
    t = np.empty((n, len(x)), x.dtype)
    d = np.zeros_like(t)
    t[0] = 1
    if n > 1:
        t[1], d[1] = x, 1
    for k in range(2, n):
        t[k] = 2 * x * t[k - 1] - t[k - 2]
        d[k] = 2 * t[k - 1] + 2 * x * d[k - 1] - d[k - 2]
    return d if order else t


class ChebyshevBounds:
    """Second-order Taylor bounds for a tensor Chebyshev expansion.

    On a cube with center c and half side s,
    |g(x) - g(c)| <= s |grad g(c)|_1 + s^2/2 * sum_ij max |d_i d_j g|.
    Each second derivative is re-expanded in Chebyshev polynomials on every block
    of a coarse grid. Since |T_k| <= 1 there, the sum of absolute coefficients
    bounds it on the block.
    """

    def __init__(self, coeff, blocks=16):
        self.coeff = np.asarray(coeff, np.float64)
        self.blocks = blocks
        n = len(self.coeff)
        nodes = np.cos(np.pi * (np.arange(n) + 0.5) / n)
        fit = np.cos(np.pi * np.outer(np.arange(n), np.arange(n) + 0.5) / n) * 2 / n
        fit[0] /= 2
        starts = (2 * np.arange(blocks) + 1) / blocks - 1
        local = (starts[:, None] + nodes / blocks).ravel()
        change = np.einsum(
            "ij,kbj->bik", fit, _chebyshev_basis(local, n).reshape(n, blocks, n)
        ).reshape(blocks * n, n)
        derive = np.polynomial.chebyshev.chebder(np.eye(n))
        derive = np.vstack((derive, np.zeros((n - len(derive), n))))
        self.hessian = np.zeros((blocks,) * 3)
        for i in range(3):
            for j in range(i, 3):
                c = self.coeff
                for axis in (i, j):
                    c = np.moveaxis(np.tensordot(derive, c, (1, axis)), 0, axis)
                total = self._block_sums(c, change, n)
                self.hessian += total * (1 if i == j else 2)

    def _block_sums(self, c, change, n):
        b = self.blocks
        c = np.tensordot(c, change, (2, 1))  # x, y, block*z
        c = np.tensordot(c, change, (1, 1))  # x, block*z, block*y
        out = np.empty((b, b, b))
        for k in range(b):
            slab = np.abs(np.tensordot(change[k * n : (k + 1) * n], c, (1, 0))).sum(0)
            out[k] = slab.reshape(b, n, b, n).sum((1, 3)).T
        return out

    def values(self, points):
        n = len(self.coeff)
        x, y, z = points.T
        t = [_chebyshev_basis(v, n) for v in (x, y, z)]
        d = [_chebyshev_basis(v, n, 1) for v in (x, y, z)]
        flat = self.coeff.reshape(n * n, n)
        inner = (flat @ t[2]).reshape(n, n, -1)
        slope = (flat @ d[2]).reshape(n, n, -1)
        row = np.einsum("ijk,jk->ik", inner, t[1])
        return (
            np.einsum("ik,ik->k", row, t[0]),
            np.stack(
                (
                    np.einsum("ik,ik->k", row, d[0]),
                    np.einsum("ik,ik->k", np.einsum("ijk,jk->ik", inner, d[1]), t[0]),
                    np.einsum("ik,ik->k", np.einsum("ijk,jk->ik", slope, t[1]), t[0]),
                )
            ),
        )

    def __call__(self, centers, half):
        low, high = [], []
        for c in np.array_split(centers, max(1, len(centers) // 4096)):
            value, slope = self.values(c)
            block = np.clip(((c + 1) * self.blocks / 2).astype(int), 0, self.blocks - 1)
            curve = self.hessian[tuple(block.T)]
            reach = half * np.abs(slope).sum(0) + half**2 / 2 * curve
            low.append(value - reach)
            high.append(value + reach)
        return np.concatenate(low), np.concatenate(high)


def negated(bounds):
    def flipped(centers, half):
        low, high = bounds(centers, half)
        return -np.asarray(high), -np.asarray(low)

    return flipped


def survival(bounds, base, g, tol=0.0, **limits):
    """Certified verdict for one reconstruction of a thin case.

    lost means that the parts are joined (gap, wall), that they came apart (rod)
    or that one of them is missing at its anchor point.
    """
    a, b = anchors(g)
    if g["kind"] == "wall":
        bounds = negated(bounds)
    bracket = merge_level(bounds, base, a, b, tol, **limits)
    wanted = -1 if g["kind"] == "rod" else 1
    verdict = {wanted: "survived", -wanted: "lost", 0: "undecided"}[bracket.sign]
    # Parts that vanished cannot be separated: both must still be there.
    if np.max(bounds(np.concatenate((a, b)), 0.0)[1]) >= -SLACK:
        verdict = "lost"
    scale = true_level(g)
    ratio = sorted((bracket.lower / scale, bracket.upper / scale))
    return {
        "verdict": verdict,
        "level": [bracket.lower, bracket.upper],
        "true_level": scale,
        "relative_level": ratio,
        "cells": bracket.cells,
        "resolution": bracket.resolution,
    }
