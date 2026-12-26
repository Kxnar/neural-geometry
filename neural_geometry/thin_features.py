"""Do thin gaps, walls and rods survive reconstruction?

Two parts of a shape are linked by the path that stays as deep inside the solid
as it can. The largest field value on that path is the *merge level*

    m(f) = min over paths from A to B of max f along the path.

For two bodies separated by a gap of width w, an exact signed distance has
m = w/2, and the gap survives in a reconstruction g exactly when m(g) > 0. For a
rod of thickness w joining its two ends m = -w/2, and it survives when m(g) < 0.
A wall between a cavity and the outside is the rod case for -f.

Merge levels are stable: |m(f) - m(g)| <= max |f - g|. A mean error has no such
guarantee, which is why RMS cannot answer the question.

`merge_level` brackets m(g) given valid lower and upper bounds of g on cubic
cells. A continuous path visits a chain of face-adjacent closed cells, so the
same minimax problem on cell lower bounds is a lower bound for m, and on cell
upper bounds is an upper bound. Cells that cannot matter are discarded or
merged, and the rest are split. Numerical enclosures must account for evaluation
error. The extra decision slack alone cannot guarantee that they do.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .chebyshev import ChebyshevField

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


def _minimax(weight, edges, a, b, low_hint=-math.inf, high_hint=math.inf):
    """Smallest possible largest node weight on a path from node a to node b.

    Bisect on the level with O(E) median partitioning. If a and b are not yet
    connected, contract what is and keep the heavier edges. Otherwise drop the
    heavier edges. Either way at least half of the edges go, so the total work
    is linear in their number without sorting all edges up front.
    """
    source, target = edges
    if not len(source):
        return float(low_hint) if a == b else math.inf
    source = np.asarray(source, dtype=np.int32)
    target = np.asarray(target, dtype=np.int32)
    level = np.maximum(weight[source], weight[target])
    n = len(weight)
    best = math.inf

    if high_hint < math.inf:
        keep = level < high_hint
        if not keep.all():
            source, target, level = source[keep], target[keep], level[keep]
            best = float(high_hint)

    if low_hint > -math.inf and len(level):
        light = level <= low_hint
        if light.any():
            count, label = connected_components(
                coo_matrix(
                    (np.ones(int(light.sum()), np.float64), (source[light], target[light])),
                    shape=(n, n),
                ).tocsr(),
                directed=False,
            )
            if label[a] == label[b]:
                return float(low_hint)
            n = count
            source, target = label[source], label[target]
            a, b = int(label[a]), int(label[b])
            keep = (~light) & (source != target)
            source, target, level = source[keep], target[keep], level[keep]

    while len(level):
        mid = len(level) // 2
        pivot = float(np.partition(level, mid)[mid])
        light = level <= pivot
        count, label = connected_components(
            coo_matrix(
                (np.ones(int(light.sum()), np.float64), (source[light], target[light])),
                shape=(n, n),
            ).tocsr(),
            directed=False,
        )
        if label[a] == label[b]:
            best = pivot
            keep = level < pivot
        else:
            n = count
            source, target = label[source], label[target]
            a, b = int(label[a]), int(label[b])
            keep = (~light) & (source != target)
        source, target, level = source[keep], target[keep], level[keep]
    return best


def _lookup(keys, wanted):
    where = np.searchsorted(keys, wanted)
    where[where == len(keys)] = 0
    return np.where(keys[where] == wanted, where, -1) if len(keys) else where * 0 - 1


def _locate_settled(coords, n, settled):
    """Component index for each coordinate in settled levels, or -1."""
    out = np.full(len(coords), -1, dtype=np.int32)
    if not settled or not len(coords):
        return out
    miss = np.arange(len(coords), dtype=np.intp)
    for size, old, component in settled:
        sub = coords[miss] // (n // size)
        keys = (sub[:, 0] * size + sub[:, 1]) * size + sub[:, 2]
        hit = _lookup(old, keys)
        found = hit >= 0
        if found.any():
            out[miss[found]] = component[hit[found]]
            miss = miss[~found]
            if not len(miss):
                break
    return out


def _anchor_cells(points, n):
    """Floor (x + 1) n / 2 exactly, including just below a cell face."""
    def cell(x):
        num, den = float(x).as_integer_ratio()
        if abs(num) > den:
            raise ValueError("anchor outside the cube")
        return min((num + den) * int(n) // (2 * den), n - 1)

    return np.array([[cell(x) for x in p] for p in points], dtype=np.int64)


def _valid_bounds(low, high):
    return np.isfinite(low).all() and np.isfinite(high).all() and np.all(np.asarray(low) <= high)


def _cell_bounds(bounds, cells, n):
    """Enclose each closed grid cell even when 1/n is not representable."""
    n = int(n)
    if n & (n - 1) == 0:
        half = 1 / n
        return bounds((2 * cells + 1) * half - 1, half)

    # A single division rounds the exact center by at most 2^-54 in [-1, 1].
    # Round the radius up on a 2^-52 lattice and add one unit for that
    # displacement and endpoint arithmetic. Then 1 - half is exact, so the
    # boundary cells can be centered on the domain without leaving a gap.
    unit = 1 << 52
    half = ((unit + n - 1) // n + 1) / unit
    centers = (2 * cells + 1 - n) / n
    np.clip(centers, half - 1, 1 - half, out=centers)
    return bounds(centers, half)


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
    offsets = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    dense = True
    for depth in range(max_depth + 1):
        if dense:
            keys = np.arange(len(cells), dtype=np.int64)
        else:
            keys = (cells[:, 0] * n + cells[:, 1]) * n + cells[:, 2]
            order = np.argsort(keys)
            cells, keys = cells[order], keys[order]
        low, high = _cell_bounds(bounds, cells, n)
        if not _valid_bounds(low, high):
            return Bracket(-math.inf, math.inf, total + len(cells), n)
        low, high = np.asarray(low, float) - SLACK, np.asarray(high, float) + SLACK
        total += len(cells)
        count = len(cells)

        source, target = [], []
        strides = (n * n, n, 1)
        if dense:
            for d in range(3):
                valid = np.flatnonzero(cells[:, d] < n - 1).astype(np.int32)
                source.append(valid)
                target.append(valid + strides[d])
        else:
            for d in range(3):
                if d == 2:
                    adj = np.zeros(count, dtype=bool)
                    adj[:-1] = (cells[:-1, 2] < n - 1) & (keys[1:] == keys[:-1] + 1)
                    hit_src = np.flatnonzero(adj).astype(np.int32)
                    hit_dst = hit_src + 1
                    source.append(hit_src)
                    target.append(hit_dst)
                    if settled:
                        miss_plus = np.flatnonzero((cells[:, 2] < n - 1) & (~adj))
                        if len(miss_plus):
                            coords = cells[miss_plus].copy()
                            coords[:, 2] += 1
                            snode = _locate_settled(coords, n, settled)
                            keep = snode >= 0
                            if keep.any():
                                source.append(miss_plus[keep].astype(np.int32))
                                target.append((count + snode[keep]).astype(np.int32))
                        has_minus = np.zeros(count, dtype=bool)
                        has_minus[1:] = adj[:-1]
                        need_minus = np.flatnonzero((~has_minus) & (cells[:, 2] > 0))
                        if len(need_minus):
                            coords = cells[need_minus].copy()
                            coords[:, 2] -= 1
                            snode = _locate_settled(coords, n, settled)
                            keep = snode >= 0
                            if keep.any():
                                source.append(need_minus[keep].astype(np.int32))
                                target.append((count + snode[keep]).astype(np.int32))
                else:
                    valid = np.flatnonzero(cells[:, d] < n - 1)
                    node = _lookup(keys, keys[valid] + strides[d])
                    hit = node >= 0
                    hit_src = valid[hit].astype(np.int32)
                    hit_dst = node[hit].astype(np.int32)
                    source.append(hit_src)
                    target.append(hit_dst)
                    if settled:
                        miss_plus = valid[~hit]
                        if len(miss_plus):
                            coords = cells[miss_plus].copy()
                            coords[:, d] += 1
                            snode = _locate_settled(coords, n, settled)
                            keep = snode >= 0
                            if keep.any():
                                source.append(miss_plus[keep].astype(np.int32))
                                target.append((count + snode[keep]).astype(np.int32))
                        has_minus = np.zeros(count, dtype=bool)
                        has_minus[hit_dst] = True
                        need_minus = np.flatnonzero((~has_minus) & (cells[:, d] > 0))
                        if len(need_minus):
                            coords = cells[need_minus].copy()
                            coords[:, d] -= 1
                            snode = _locate_settled(coords, n, settled)
                            keep = snode >= 0
                            if keep.any():
                                source.append(need_minus[keep].astype(np.int32))
                                target.append((count + snode[keep]).astype(np.int32))

        ends = []
        for k, points in enumerate((a, b)):
            coords = _anchor_cells(points, n)
            akeys = (coords[:, 0] * n + coords[:, 1]) * n + coords[:, 2]
            node = akeys if dense else _lookup(keys, akeys)
            if settled and (node < 0).any():
                miss = node < 0
                snode = _locate_settled(coords[miss], n, settled)
                node = np.where(miss, -1, node)
                idx = np.flatnonzero(miss)
                found = snode >= 0
                node[idx[found]] = count + snode[found]
            node = np.unique(node[node >= 0]).astype(np.int32)
            if not len(node):
                raise ValueError("cell bounds contradict each other at an anchor")
            ends.append(count + groups + k)
            source.append(node)
            target.append(np.full(len(node), ends[-1], dtype=np.int32))

        edges = (np.concatenate(source), np.concatenate(target))
        nodes = count + groups + 2
        free = np.full(groups + 2, -np.inf)
        lower = max(
            lower,
            _minimax(np.concatenate((low, free)), edges, *ends, low_hint=lower, high_hint=upper),
        )
        upper = min(
            upper,
            max(
                lower,
                _minimax(
                    np.concatenate((high, free)),
                    edges,
                    *ends,
                    low_hint=lower,
                    high_hint=upper,
                ),
            ),
        )
        decided = lower > 0 or upper < 0
        if depth == max_depth or (decided and upper - lower <= tol):
            break
        merged = high <= lower
        active = ~merged & (low <= upper)
        if 8 * active.sum() > max_cells or not active.any():
            break
        if merged.any():
            solid = np.concatenate((merged, np.ones(groups, bool), np.zeros(2, bool)))
            inner = solid[edges[0]] & solid[edges[1]]
            graph = coo_matrix(
                (np.ones(int(inner.sum()), np.int8), (edges[0][inner], edges[1][inner])),
                shape=(nodes,) * 2,
            )
            _, component = connected_components(graph, directed=False)
            used = np.unique(component[solid])
            relabel = np.searchsorted(used, component).astype(np.int32)
            settled = [
                (size, old, relabel[count + ids]) for size, old, ids in settled
            ]
            settled.append((n, keys[merged], relabel[:count][merged]))
            groups = len(used)
        cells = (2 * cells[active][:, None] + offsets).reshape(-1, 3)
        n *= 2
        dense = False
    return Bracket(lower, upper, total, n)


def _reach(start, solid, indptr, indices, enough):
    """Fewest open nodes on a path from start to each node, itself included.

    Solid nodes cost nothing. Solid nodes are never neighbors of each other.
    Stops once enough(k, dist) says that costs above k do not matter.
    """
    far = np.iinfo(np.int32).max
    dist = np.full(len(solid), far, np.int32)
    dist[start] = np.where(solid[start], 0, 1)

    def neighbors(nodes):
        size = indptr[nodes + 1] - indptr[nodes]
        jump = np.repeat(indptr[nodes] - np.concatenate(([0], size.cumsum()[:-1])), size)
        near = indices[jump + np.arange(len(jump))]
        return np.unique(near[dist[near] == far])

    ready = {0: np.unique(start[solid[start]]), 1: np.unique(start[~solid[start]])}
    k = 0
    while k in ready:
        found = neighbors(ready[k]) if len(ready[k]) else ready[k]
        free = found[solid[found]]
        dist[free] = k
        dist[found[~solid[found]]] = k + 1
        beyond = neighbors(free) if len(free) else free
        dist[beyond] = k + 1
        fresh = np.concatenate((found[~solid[found]], beyond))
        if enough(k, dist):
            break
        if len(fresh) or k + 1 in ready:
            ready[k + 1] = np.concatenate((ready.get(k + 1, fresh[:0]), fresh))
        k += 1
    return dist


def joined(bounds, base, a, b, max_cells=1_500_000, max_depth=8):
    """Whether the set field <= 0 joins point sets a and b.

    Returns (answer, cells used, cells per axis at the finest level). The answer is
    None if the limits are reached first. It needs far fewer cells than merge_level
    because it settles one level only and refines only where a and b may still meet.

    The cube is divided into closed cells of mixed sizes. A cell is out if its lower
    bound is positive, solid if its upper bound is negative, and open otherwise.
    If no chain of open and solid cells links a and b, no path does: where a path
    crosses an edge or a corner, all cells around that point are open or solid.
    A chain of solid cells is a path. Which cells are refined affects only the cost.
    """
    if base << max_depth > 1 << 19:
        raise ValueError("cells too small for the key format")
    offsets = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    axis = np.arange(base, dtype=np.int64)
    cell = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    depth = np.zeros(len(cell), np.int64)
    state = np.empty(0, np.int8)  # 0 out, 1 open, 2 solid, -1 divided
    keys = ids = np.empty(0, np.int64)
    edges = np.empty((3, 0), np.int64)  # fine cell, equal or coarser cell, direction
    fresh = np.arange(len(cell))

    def pack(d, c):
        return ((d << 19 | c[:, 0]) << 19 | c[:, 1]) << 19 | c[:, 2]

    def find(d, c):
        """Undivided cell that contains cell c of depth d, or -1 if that is divided."""
        out, todo = np.full(len(c), -1), np.arange(len(c))
        for up in range(max_depth + 1):
            todo = todo[d[todo] >= up]
            if not len(todo):
                break
            hit = _lookup(keys, pack(d[todo] - up, c[todo] >> up))
            out[todo[hit >= 0]] = ids[hit[hit >= 0]]
            todo = todo[hit < 0]
        return out

    def link(node, side):
        c, along = cell[node].copy(), side >> 1
        c[np.arange(len(c)), along] += 2 * (side & 1) - 1
        at = c[np.arange(len(c)), along]
        inside = (at >= 0) & (at < base << depth[node])
        node, side = node[inside], side[inside]
        other = find(depth[node], c[inside])
        keep = (other >= 0) & (state[other] > 0)
        return np.stack((node[keep], other[keep], side[keep]))

    corners = [_anchor_cells(p, base << max_depth) for p in (a, b)]
    used = 0
    while True:
        value = np.zeros(len(fresh), np.int8)
        for d in np.unique(depth[fresh]):
            some = np.flatnonzero(depth[fresh] == d)
            low, high = _cell_bounds(bounds, cell[fresh[some]], base << int(d))
            if not _valid_bounds(low, high):
                return None, used + len(fresh), base << int(depth.max())
            value[some] = np.where(low > SLACK, 0, np.where(high < -SLACK, 2, 1))
        used += len(fresh)
        state = np.concatenate((state, value))
        new = pack(depth[fresh], cell[fresh])
        whole = state[ids] >= 0
        keys, ids = np.concatenate((keys[whole], new)), np.concatenate((ids[whole], fresh))
        order = np.argsort(keys, kind="stable")
        keys, ids = keys[order], ids[order]
        # A cell links to neighbors of its own size or larger. If such a neighbor was
        # divided, look again; its parts look for their own neighbors.
        ends = state[edges[:2]]
        again = edges[:, (ends[0] > 0) & (ends[1] < 0)]
        kept = fresh[value > 0]
        edges = np.concatenate(
            (
                edges[:, (ends > 0).all(0)],
                link(again[0], again[2]),
                link(np.repeat(kept, 6), np.tile(np.arange(6), len(kept))),
            ),
            1,
        )
        top = np.full(1, max_depth)
        sets = [find(np.repeat(top, len(c)), c) for c in corners]
        sets = [np.unique(s[state[s] > 0]) for s in sets]
        finest = base << int(depth[ids].max())
        if not all(len(s) for s in sets):
            return False, used, finest
        # Contract solid cells that touch, then search from both ends.
        both = (state[edges[:2]] == 2).all(0)
        shape = (len(state),) * 2
        count, label = connected_components(
            coo_matrix((np.ones(both.sum(), np.int8), edges[:2, both]), shape=shape), directed=False
        )
        solid = np.zeros(count, bool)
        solid[label[state == 2]] = True
        starts = [np.unique(label[s]) for s in sets]
        if solid[np.intersect1d(*starts)].any():
            return True, used, finest
        s, t = label[edges[:2, ~both]]
        graph = coo_matrix(
            (np.ones(2 * len(s), np.int8), (np.concatenate((s, t)), np.concatenate((t, s)))),
            shape=(count, count),
        ).tocsr()
        margin = lambda k: k + max(1, k // 2)
        best = math.inf

        def near_b(k, dist):
            nonlocal best
            best = min(best, int(dist[starts[1]].min()))
            return k >= margin(best) if best < np.iinfo(np.int32).max else False

        from_a = _reach(starts[0], solid, graph.indptr, graph.indices, near_b)
        best = int(from_a[starts[1]].min())
        if best == np.iinfo(np.int32).max:
            return False, used, finest
        from_b = _reach(starts[1], solid, graph.indptr, graph.indices, lambda k, _: k >= margin(best))
        node = np.flatnonzero(state == 1)
        cost = from_a[label[node]].astype(np.int64) + from_b[label[node]] - 1
        chosen = cost <= margin(best)
        node, cost = node[chosen], cost[chosen]
        # Coarse cells first: a cheap chain is often cheap only because it is coarse.
        chosen = depth[node] == depth[node].min()
        node, cost = node[chosen], cost[chosen]
        if depth[node[0]] == max_depth:
            return None, used, finest
        room = max(0, (max_cells - used) // 8)
        if len(node) > room:
            node = node[np.argsort(cost, kind="stable")[:room]]
        if not len(node):
            return None, used, finest
        state[node] = -1
        fresh = np.arange(8 * len(node)) + len(state)
        cell = np.concatenate((cell, (2 * cell[node][:, None] + offsets).reshape(-1, 3)))
        depth = np.concatenate((depth, np.repeat(depth[node] + 1, 8)))


CORNER = np.stack(np.meshgrid(*[[-1, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)


def boxes(first, last):
    """Row number and index triple of everything in the index boxes first..last (N, 3)."""
    size = last - first + 1
    count = size.prod(1)
    row = np.repeat(np.arange(len(first)), count)
    at = np.arange(len(row)) - np.repeat(count.cumsum() - count, count)
    at, z = np.divmod(at, size[row, 2])
    x, y = np.divmod(at, size[row, 1])
    return row, first[row] + np.stack((x, y, z), 1)


def lipschitz_bounds(query, constant=1.0, chunk=65536, *, query_error=0.0):
    """Enclose a Lipschitz field given an absolute callback error allowance.

    The callback receives float64 centers. Beyond final float32 rounding, its
    error relative to the intended field must be at most query_error. A bound
    on variation alone says nothing about cancellation inside the callback.
    """
    if not (0 <= constant < math.inf and 0 <= query_error < math.inf):
        raise ValueError("Lipschitz constant and query error must be finite and nonnegative")

    def bounds(centers, half):
        value = np.concatenate(
            [
                query(torch.from_numpy(c.astype(np.float64, copy=False))).numpy()[:, 0]
                for c in np.array_split(centers, max(1, len(centers) // chunk))
            ]
        ).astype(float)
        # Allow callbacks to round the center and the result to float32.
        radius = constant * math.sqrt(3) * (half + 2.0**-24) + 2.0**-23 * np.abs(value) + query_error
        return value - radius, value + radius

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

    Point values and gradients are evaluated with the float32 ChebyshevField
    (and its compiled block table when available). Table truncation estimates
    (value_bound, 3 * half * gradient_bound), float64-to-float32 coefficient
    quantization bounds, center rounding and float32 arithmetic are added to every
    cell bound. The last is ROUNDING times the sum of the absolute terms: all
    |T_k| <= 1 and |T_k'| <= k^2. This rounding allowance is empirical, not a
    forward-error proof for arbitrary coefficients, transforms or degrees.
    """

    ROUNDING = 2.0**-17  # 128 float32 roundings per term

    def __init__(
        self,
        coeff,
        blocks=16,
        *,
        use_table=True,
        value_tol=5e-7,
        gradient_tol=1e-4,
    ):
        self.coeff = np.asarray(coeff, np.float64)
        self.blocks = blocks
        self._field = ChebyshevField(self.coeff)
        delta = self.coeff - self._field.coeff.astype(np.float64)
        self.coeff_value_error = float(np.abs(delta).sum())
        nx, ny, nz = self.coeff.shape
        deg2 = (
            np.arange(nx, dtype=np.float64)[:, None, None] ** 2
            + np.arange(ny, dtype=np.float64)[None, :, None] ** 2
            + np.arange(nz, dtype=np.float64)[None, None, :] ** 2
        )
        self.coeff_gradient_l1_error = float((np.abs(delta) * deg2).sum())
        self.value_rounding = self.ROUNDING * float(np.abs(self.coeff).sum())
        self.gradient_rounding = self.ROUNDING * float((np.abs(self.coeff) * deg2).sum())

        self.value_bound = 0.0
        self.gradient_bound = 0.0
        if use_table and self._field.build_table(
            gradient=True, value_tol=value_tol, gradient_tol=gradient_tol
        ):
            self.value_bound = float(self._field.table_info["value_bound"])
            self.gradient_bound = float(self._field.table_info["gradient_bound"])

        n = len(self.coeff)
        nodes = np.cos(np.pi * (np.arange(n) + 0.5) / n)
        fit = np.cos(np.pi * np.outer(np.arange(n), np.arange(n) + 0.5) / n) * 2 / n
        fit[0] /= 2
        starts = (2 * np.arange(blocks) + 1) / blocks - 1
        local = (starts[:, None] + nodes / blocks).ravel()
        change = np.einsum(
            "ij,kbj->bik", fit, _chebyshev_basis(local, n).reshape(n, blocks, n)
        )
        # Keep exact leading local modes m and bound modes >= m by triangle inequality.
        tail_max = [
            float(np.abs(change[:, k:, :]).sum(1).max()) if k < n else 0.0
            for k in range(n + 1)
        ]
        m = max(1, min(n, next(k for k, v in enumerate(tail_max) if v <= 1e-4)))
        head = np.ascontiguousarray(change[:, :m, :].reshape(blocks * m, n))
        tail_l1 = np.abs(change[:, m:, :]).sum(1) if m < n else None
        all_l1 = np.abs(change).sum(1) if m < n else None

        derive = np.polynomial.chebyshev.chebder(np.eye(n))
        derive = np.vstack((derive, np.zeros((n - len(derive), n))))
        self.hessian = np.zeros((blocks,) * 3)
        for i in range(3):
            for j in range(i, 3):
                c = self.coeff
                for axis in (i, j):
                    c = np.moveaxis(np.tensordot(derive, c, (1, axis)), 0, axis)
                total = self._block_sums(c, head, m, tail_l1, all_l1)
                self.hessian += total * (1 if i == j else 2)

    def _block_sums(self, c, head, m, tail_l1, all_l1):
        b = self.blocks
        t = np.tensordot(c, head, (2, 1))  # x, y, block*m
        t = np.tensordot(t, head, (1, 1))  # x, block*m, block*m
        out = np.empty((b, b, b))
        for k in range(b):
            slab = np.abs(np.tensordot(head[k * m : (k + 1) * m], t, (1, 0))).sum(0)
            out[k] = slab.reshape(b, m, b, m).sum((1, 3)).T
        if tail_l1 is not None:
            ac = np.abs(c)
            out += (
                np.einsum("bi,cj,dk,ijk->bcd", tail_l1, all_l1, all_l1, ac, optimize=True)
                + np.einsum("bi,cj,dk,ijk->bcd", all_l1, tail_l1, all_l1, ac, optimize=True)
                + np.einsum("bi,cj,dk,ijk->bcd", all_l1, all_l1, tail_l1, ac, optimize=True)
            )
        return out

    def values(self, points):
        val, slope = self._field.value_and_gradient_numpy(points)
        return val.astype(np.float64), slope.T.astype(np.float64)

    def _block_curve(self, c, half):
        """Largest Hessian bound over the blocks that a cube overlaps."""
        low, high = ((c + sign * half + 1) * self.blocks / 2 for sign in (-1, 1))
        # Second derivatives are continuous, so a block touched at a face adds nothing.
        first = np.clip(np.floor(low), 0, self.blocks - 1).astype(int)
        last = np.maximum(first, np.minimum(np.ceil(high), self.blocks).astype(int) - 1)
        if (first == last).all():
            return self.hessian[tuple(first.T)]
        row, at = boxes(first, last)
        curve = np.zeros(len(c))
        np.maximum.at(curve, row, self.hessian[tuple(at.T)])
        return curve

    def __call__(self, centers, half):
        pts = np.asarray(centers, dtype=np.float64)
        if not len(pts):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        pts_f32 = pts.astype(np.float32)
        value_f32, slope_f32 = self._field.value_and_gradient_numpy(pts_f32)
        value = value_f32.astype(np.float64)
        grad_l1 = np.abs(slope_f32).sum(axis=1, dtype=np.float64)
        # Rigorous float64->float32 center rounding bound: <= 0.5 * eps_f32 * max(1, |c|).
        max_coord = max(1.0, float(np.abs(pts_f32).max()))
        s_eff = half + 6e-8 * max_coord
        curve = self._block_curve(pts, half)
        val_err = self.coeff_value_error + self.value_bound + self.value_rounding
        grad_err = (
            self.coeff_gradient_l1_error + 3.0 * self.gradient_bound + self.gradient_rounding
        )
        reach = val_err + s_eff * (grad_l1 + grad_err) + 0.5 * s_eff**2 * curve
        # Finite coefficients do not preclude float32 intermediate overflow.
        valid = np.isfinite(value) & np.isfinite(reach)
        value = np.where(valid, value, 0.0)
        reach = np.where(valid, reach, np.inf)
        return value - reach, value + reach


def negated(bounds):
    def flipped(centers, half):
        low, high = bounds(centers, half)
        return -np.asarray(high), -np.asarray(low)

    return flipped


def survival(bounds, base, g, tol=None, **limits):
    """Verdict for one reconstruction, conditional on valid cell bounds.

    lost means that the parts are joined (gap, wall), that they came apart (rod)
    or that one of them is missing at its anchor point. With tol, the merge level
    is bracketed as well, which takes many more cells.
    """
    a, b = anchors(g)
    if g["kind"] == "wall":
        bounds = negated(bounds)
    scale = true_level(g)
    out = {"true_level": scale}
    if tol is None:
        answer, out["cells"], out["resolution"] = joined(bounds, base, a, b, **limits)
    else:
        bracket = merge_level(bounds, base, a, b, tol, **limits)
        answer = {-1: True, 0: None, 1: False}[bracket.sign]
        out.update(
            level=[bracket.lower, bracket.upper],
            relative_level=sorted((bracket.lower / scale, bracket.upper / scale)),
            cells=bracket.cells,
            resolution=bracket.resolution,
        )
    verdict = "undecided"
    if answer is not None:
        verdict = "survived" if answer == (g["kind"] == "rod") else "lost"
    # Parts that vanished cannot be separated: both must still be there.
    anchors_lo, anchors_hi = bounds(np.concatenate((a, b)), 0.0)
    if not _valid_bounds(anchors_lo, anchors_hi):
        return {"verdict": "undecided", **out}
    low, high = np.max(anchors_lo), np.max(anchors_hi)
    if low > SLACK:
        verdict = "lost"
    elif high >= -SLACK and verdict == "survived":
        verdict = "undecided"
    return {"verdict": verdict, **out}
