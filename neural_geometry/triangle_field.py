"""CPU signed distance to closed meshes. Median-split BVH with packed leaves."""

import numpy as np
import torch


def dot(a, b):
    return np.sum(a * b, axis=-1)


def leaf_distances(points, triangles):
    """Squared distance via plane projection inside a face, segments elsewhere."""
    p = points[:, None, :]
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    n2 = dot(normal, normal)
    interior = np.broadcast_to(n2 > 0, (len(points), len(a))).copy()
    best = np.full(interior.shape, np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        delta = p - start
        interior &= dot(np.cross(edge, delta), normal) >= 0
        t = np.clip(dot(delta, edge) / np.maximum(dot(edge, edge), 1e-100), 0, 1)
        residual = delta - t[..., None] * edge
        best = np.minimum(best, dot(residual, residual))
    plane = dot(p - a, normal) ** 2 / np.maximum(n2, 1e-100)
    return np.where(interior, plane, best).min(axis=1)


def crossings(points, triangles):
    """+X ray parity. Half-open scanlines in Z, then half-open spans in Y."""
    x, y, z = points.T[:, :, None]
    a, b, c = triangles.transpose(1, 0, 2)
    inside = np.zeros((len(points), len(a)), dtype=bool)
    for start, end in ((a, b), (b, c), (c, a)):
        # Canonical edge direction gives identical rounding on shared edges.
        flip = (start[:, 2] > end[:, 2])[:, None]
        lo, hi = np.where(flip, end, start), np.where(flip, start, end)
        dy, dz = (hi - lo).T[1:]
        inside ^= (
            (lo[:, 2] <= z)
            & (z < hi[:, 2])
            & ((y - lo[:, 1]) * dz < (z - lo[:, 2]) * dy)
        )
    nx, ny, nz = np.cross(b - a, c - a).T
    side = (a[:, 0] - x) * nx + (a[:, 1] - y) * ny + (a[:, 2] - z) * nz
    return np.logical_xor.reduce(inside & (side * nx > 0), axis=1)


class TriangleField:
    def __init__(self, vertices, faces):
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        self.faces = np.array(faces, dtype=np.int32, order="C", copy=True)
        bounds, links = [], []

        def build(i, j):
            triangles = self.vertices[self.faces[i:j]]
            low, high = triangles.min((0, 1)), triangles.max((0, 1))
            node = len(links)
            bounds.append([low, high])
            links.append((-i - 1, j))
            if j - i > 16:
                axis = (high - low).argmax()
                order = triangles[:, :, axis].mean(1).argsort(kind="stable")
                self.faces[i:j] = self.faces[i:j][order]
                mid = (i + j) // 2
                links[node] = (build(i, mid), build(mid, j))
            return node

        build(0, len(faces))
        self.bounds = np.asarray(bounds, dtype=np.float32)
        self.links = np.asarray(links, dtype=np.int32)

    def __call__(self, points):
        p = points.numpy().astype(np.float64)
        best = np.full(len(p), np.inf)
        inside = np.zeros(len(p), dtype=bool)

        def visit(node, ids):
            low, high = self.bounds[node]
            q = p[ids]
            delta = np.maximum(np.maximum(low - q, q - high), 0)
            nearby = dot(delta, delta) <= best[ids]
            ray = (q[:, 0] <= high[0]) & (delta[:, 1:] == 0).all(1)
            left, right = self.links[node]
            if left < 0:
                tri = self.vertices[self.faces[-left - 1 : right]].astype(np.float64)
                if nearby.any():
                    subset = ids[nearby]
                    best[subset] = np.minimum(
                        best[subset], leaf_distances(p[subset], tri)
                    )
                if ray.any():
                    inside[ids[ray]] ^= crossings(q[ray], tri)
            else:
                subset = ids[nearby | ray]
                if len(subset):
                    visit(left, subset)
                    visit(right, subset)

        visit(0, np.arange(len(p)))
        return torch.from_numpy(np.where(inside, -1, 1) * np.sqrt(best)).float()[
            :, None
        ]
