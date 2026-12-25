"""Rigorous cell bounds for every representation in neural_geometry.baselines.

Each bounds callable accepts cell centers (N, 3) and half side length `half`
and returns (low, high) float64 arrays bounding the fitted field on every closed
cube [c - half, c + half]^3, including float32 evaluation rounding allowances.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

_CORNERS_01 = np.array(
    [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64
)
_CORNERS_INT = _CORNERS_01.astype(np.int64)
_EPS_F32 = float(np.finfo(np.float32).eps)  # 1.1920929e-7


def _trilinear_corners(corner_vals, t_lo, t_hi):
    """Evaluate trilinear interpolant at all 8 corners of [t_lo, t_hi] in [0, 1]^3.

    corner_vals: (N, 8) float64 with corner order (0,0,0), (0,0,1), ..., (1,1,1).
    t_lo, t_hi: (N, 3) float64 in [0, 1].
    Returns (min_val, max_val) each of shape (N,).
    """
    # Build the 8 corner coordinates of the sub-box [t_lo, t_hi]: shape (N, 8, 3)
    c = _CORNERS_01[None, :, :]
    pts = (1.0 - c) * t_lo[:, None, :] + c * t_hi[:, None, :]  # (N, 8_sub, 3)
    # Trilinear weights for each of the 8 sub-corners wrt the 8 voxel corners: (N, 8_sub, 8_vox)
    tx, ty, tz = pts[..., 0:1], pts[..., 1:2], pts[..., 2:3]
    cx, cy, cz = _CORNERS_01[:, 0], _CORNERS_01[:, 1], _CORNERS_01[:, 2]
    wx = np.where(cx == 1, tx, 1.0 - tx)
    wy = np.where(cy == 1, ty, 1.0 - ty)
    wz = np.where(cz == 1, tz, 1.0 - tz)
    vals = np.einsum("nsc,nc->ns", wx * wy * wz, corner_vals)
    return vals.min(axis=1), vals.max(axis=1)


class NearestBounds:
    """Exact voxel range for nearest-neighbor grid_query (order=0).

    A cell may overlap multiple voxels, including when float32 coordinate
    rounding (x_f32 + 1) pushes points near a half-integer border into the
    adjacent voxel.
    """

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)
        if self.values.ndim != 3:
            raise ValueError(f"Expected 3D grid values, got {self.values.shape}")
        self.n = self.values.shape[0]

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        n = self.n
        scale = (n - 1) * 0.5
        # Float32 (x_f32 + 1) can round by up to 0.5 * eps_f32 * max(2, |x + 1|) <= 2e-7.
        pad = 2.5e-7 * max(1.0, float(np.abs(c).max()) + half)
        u_lo = ((c - half) - pad + 1.0) * scale
        u_hi = ((c + half) + pad + 1.0) * scale
        # map_coordinates(..., order=0, mode="nearest") rounds half up: floor(u + 0.5).
        k_lo = np.clip(np.floor(u_lo + 0.5).astype(np.intp), 0, n - 1)
        k_hi = np.clip(np.floor(u_hi + 0.5).astype(np.intp), 0, n - 1)
        k_hi = np.maximum(k_hi, k_lo)

        span = (k_hi - k_lo).max(axis=1)
        low = np.empty(len(c), dtype=np.float64)
        high = np.empty(len(c), dtype=np.float64)

        single = span == 0
        if single.any():
            v = self.values[k_lo[single, 0], k_lo[single, 1], k_lo[single, 2]]
            low[single] = v
            high[single] = v

        pair = span == 1
        if pair.any():
            lo_p, hi_p = k_lo[pair], k_hi[pair]
            # Gather all 8 combinations of (lo_p, hi_p) per axis
            gx = np.where(_CORNERS_INT[:, 0] == 1, hi_p[:, 0:1], lo_p[:, 0:1])
            gy = np.where(_CORNERS_INT[:, 1] == 1, hi_p[:, 1:2], lo_p[:, 1:2])
            gz = np.where(_CORNERS_INT[:, 2] == 1, hi_p[:, 2:3], lo_p[:, 2:3])
            vals = self.values[gx, gy, gz]
            low[pair] = vals.min(axis=1)
            high[pair] = vals.max(axis=1)

        wide = np.flatnonzero(span >= 2)
        for idx in wide:
            lx, ly, lz = k_lo[idx]
            hx, hy, hz = k_hi[idx]
            sub = self.values[lx : hx + 1, ly : hy + 1, lz : hz + 1]
            low[idx] = sub.min()
            high[idx] = sub.max()

        return low, high


class TrilinearBounds:
    """Exact range for continuous trilinear grid_query (order=1).

    On any cell inside one voxel, the extrema occur at the 8 cell corners.
    On cells spanning multiple voxels, the extrema occur at the vertices of the
    clipped sub-grid. Float32 coordinate rounding is bounded via the exact
    per-axis grid Lipschitz constants.
    """

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)
        if self.values.ndim != 3:
            raise ValueError(f"Expected 3D grid values, got {self.values.shape}")
        self.n = self.values.shape[0]
        if self.n > 1:
            self.axis_lip = (
                float(np.abs(np.diff(self.values, axis=0)).max())
                + float(np.abs(np.diff(self.values, axis=1)).max())
                + float(np.abs(np.diff(self.values, axis=2)).max())
            )
        else:
            self.axis_lip = 0.0

    def _eval_points(self, u):
        """Exact float64 trilinear evaluation at grid coordinates u (M, 3)."""
        n = self.n
        if n == 1:
            return np.full(len(u), self.values[0, 0, 0], dtype=np.float64)
        u = np.clip(u, 0.0, n - 1.0)
        i = np.minimum(np.floor(u).astype(np.intp), n - 2)
        t = u - i
        ix, iy, iz = i[:, 0], i[:, 1], i[:, 2]
        tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
        v = self.values
        c00 = v[ix, iy, iz] * (1.0 - tz) + v[ix, iy, iz + 1] * tz
        c01 = v[ix, iy + 1, iz] * (1.0 - tz) + v[ix, iy + 1, iz + 1] * tz
        c10 = v[ix + 1, iy, iz] * (1.0 - tz) + v[ix + 1, iy, iz + 1] * tz
        c11 = v[ix + 1, iy + 1, iz] * (1.0 - tz) + v[ix + 1, iy + 1, iz + 1] * tz
        c0 = c00 * (1.0 - ty) + c01 * ty
        c1 = c10 * (1.0 - ty) + c11 * ty
        return c0 * (1.0 - tx) + c1 * tx

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        n = self.n
        if n == 1:
            v = np.full(len(c), self.values[0, 0, 0], dtype=np.float64)
            return v, v.copy()
        scale = (n - 1) * 0.5
        u_lo = np.clip((c - half + 1.0) * scale, 0.0, n - 1.0)
        u_hi = np.clip((c + half + 1.0) * scale, 0.0, n - 1.0)

        i_lo = np.clip(np.floor(u_lo + 1e-12).astype(np.intp), 0, n - 2)
        i_hi = np.clip(np.ceil(u_hi - 1e-12).astype(np.intp) - 1, 0, n - 2)
        i_hi = np.maximum(i_hi, i_lo)

        low = np.empty(len(c), dtype=np.float64)
        high = np.empty(len(c), dtype=np.float64)
        single = (i_lo == i_hi).all(axis=1)
        if single.any():
            idx = i_lo[single]
            ix, iy, iz = idx[:, 0:1], idx[:, 1:2], idx[:, 2:3]
            gx = ix + _CORNERS_INT[:, 0]
            gy = iy + _CORNERS_INT[:, 1]
            gz = iz + _CORNERS_INT[:, 2]
            cvals = self.values[gx, gy, gz]
            t_lo = np.clip(u_lo[single] - idx, 0.0, 1.0)
            t_hi = np.clip(u_hi[single] - idx, 0.0, 1.0)
            low[single], high[single] = _trilinear_corners(cvals, t_lo, t_hi)

        multi = np.flatnonzero(~single)
        for m in multi:
            axes = []
            for a in range(3):
                pts = [u_lo[m, a]]
                for k in range(int(i_lo[m, a]) + 1, int(i_hi[m, a]) + 1):
                    if u_lo[m, a] < k < u_hi[m, a]:
                        pts.append(float(k))
                if u_hi[m, a] > pts[-1]:
                    pts.append(u_hi[m, a])
                axes.append(np.array(pts, dtype=np.float64))
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
            vals = self._eval_points(grid)
            low[m] = vals.min()
            high[m] = vals.max()

        # Float32 (x_f32 + 1) coordinate rounding + map_coordinates float32 arithmetic.
        max_x = max(1.0, float(np.abs(c).max()) + half)
        eps_u = 2.5e-7 * max_x * scale
        err = eps_u * self.axis_lip + 1e-6 * np.maximum(1.0, np.maximum(np.abs(low), np.abs(high)))
        return low - err, high + err


class OctreeBounds:
    """Exact range over all octree leaves overlapping a query cube.

    Handles coarse cells containing multiple leaves, T-junction discontinuities,
    and float32 coordinate rounding across patch borders.
    """

    def __init__(self, values, links):
        self.values = np.asarray(values, dtype=np.float64)
        self.links = np.asarray(links, dtype=np.int32)
        m = len(self.links)
        self.origins = np.zeros((m, 3), dtype=np.float64)
        self.sizes = np.ones(m, dtype=np.float64)
        self.depths = np.zeros(m, dtype=np.int32)

        # Top-down geometry fill (parents always precede children in baselines.octree,
        # use an explicit stack so arbitrary node ordering also works).
        stack = [0]
        order = []
        while stack:
            u = stack.pop()
            order.append(u)
            base = int(self.links[u])
            if base >= 0:
                child_size = self.sizes[u] * 0.5
                child_depth = self.depths[u] + 1
                orig = self.origins[u]
                for c_idx in range(8):
                    child = base + c_idx
                    self.origins[child] = orig + _CORNERS_01[c_idx] * child_size
                    self.sizes[child] = child_size
                    self.depths[child] = child_depth
                    stack.append(child)

        # Bottom-up subtree min/max over leaf corner values.
        self.sub_min = self.values.min(axis=1).copy()
        self.sub_max = self.values.max(axis=1).copy()
        for u in reversed(order):
            base = int(self.links[u])
            if base >= 0:
                self.sub_min[u] = self.sub_min[base : base + 8].min()
                self.sub_max[u] = self.sub_max[base : base + 8].max()
        self.max_depth = int(self.depths.max()) if m else 0

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        count = len(c)
        if not count:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()

        # Float32 (x_f32 + 1) / 2 can round across a dyadic patch border by <= 1.2e-7.
        pad = 2.5e-7 * max(1.0, float(np.abs(c).max()) + half)
        u_lo = np.clip((c - half + 1.0) * 0.5 - pad, 0.0, 1.0)
        u_hi = np.clip((c + half + 1.0) * 0.5 + pad, 0.0, 1.0)

        out_lo = np.full(count, np.inf, dtype=np.float64)
        out_hi = np.full(count, -np.inf, dtype=np.float64)

        q_cells = np.arange(count, dtype=np.intp)
        q_nodes = np.zeros(count, dtype=np.intp)

        while len(q_cells):
            base = self.links[q_nodes]
            is_leaf = base < 0

            if is_leaf.any():
                lc = q_cells[is_leaf]
                ln = q_nodes[is_leaf]
                orig = self.origins[ln]
                inv_size = 1.0 / self.sizes[ln][:, None]
                t_lo = np.clip((u_lo[lc] - orig) * inv_size, 0.0, 1.0)
                t_hi = np.clip((u_hi[lc] - orig) * inv_size, 0.0, 1.0)
                v_lo, v_hi = _trilinear_corners(self.values[ln], t_lo, t_hi)
                np.minimum.at(out_lo, lc, v_lo)
                np.maximum.at(out_hi, lc, v_hi)

            internal = ~is_leaf
            if not internal.any():
                break

            ic = q_cells[internal]
            inodes = q_nodes[internal]
            ibases = base[internal]
            orig = self.origins[inodes]
            size = self.sizes[inodes][:, None]
            contained = (u_lo[ic] <= orig).all(axis=1) & (u_hi[ic] >= orig + size).all(axis=1)
            if contained.any():
                cc = ic[contained]
                cn = inodes[contained]
                np.minimum.at(out_lo, cc, self.sub_min[cn])
                np.maximum.at(out_hi, cc, self.sub_max[cn])

            partial = ~contained
            if not partial.any():
                break

            pc = ic[partial]
            pb = ibases[partial]
            mid = orig[partial] + 0.5 * size[partial]
            lo_p = u_lo[pc]
            hi_p = u_hi[pc]
            # octree_query uses bits = (local * 2 >= 1); pad already covers float32 rounding.
            # Left child owns [orig, mid), right child owns [mid, orig + size].
            left_x = lo_p[:, 0] < mid[:, 0]
            right_x = hi_p[:, 0] >= mid[:, 0]
            left_y = lo_p[:, 1] < mid[:, 1]
            right_y = hi_p[:, 1] >= mid[:, 1]
            left_z = lo_p[:, 2] < mid[:, 2]
            right_z = hi_p[:, 2] >= mid[:, 2]

            next_c, next_n = [], []
            for bit_x, mx in ((0, left_x), (4, right_x)):
                for bit_y, my in ((0, left_y), (2, right_y)):
                    mxy = mx & my
                    if not mxy.any():
                        continue
                    for bit_z, mz in ((0, left_z), (1, right_z)):
                        mask = mxy & mz
                        if mask.any():
                            next_c.append(pc[mask])
                            next_n.append(pb[mask] + (bit_x | bit_y | bit_z))
            if not next_c:
                break
            q_cells = np.concatenate(next_c)
            q_nodes = np.concatenate(next_n)

        fp_err = 1e-6 * np.maximum(1.0, np.maximum(np.abs(out_lo), np.abs(out_hi)))
        return out_lo - fp_err, out_hi + fp_err


def is_closed_mesh(faces, num_vertices=None):
    """True if the mesh is non-empty and every undirected edge has even valence."""
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return False
    nv = int(faces.max()) + 1 if num_vertices is None else int(num_vertices)
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.concatenate((e0, e1, e2), axis=0)
    if (edges[:, 0] == edges[:, 1]).any():
        # Filter degenerate zero-length edges; they contribute no boundary.
        edges = edges[edges[:, 0] != edges[:, 1]]
        if len(edges) == 0:
            return False
    keys = edges[:, 0] * nv + edges[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    return bool((counts % 2 == 0).all())


class MeshBounds:
    """Lipschitz-1 cell bounds for TriangleField.

    Closed meshes have 1-Lipschitz signed distance. Open meshes can flip sign
    away from the surface across ray-parity shadows, so they fall back to the
    always-sound unsigned distance envelope [-|d| - r, |d| + r].
    """

    def __init__(self, triangle_field, chunk=2048):
        self.field = triangle_field
        self.chunk = int(chunk)
        self.closed = is_closed_mesh(triangle_field.faces, len(triangle_field.vertices))

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        c_f32 = c.astype(np.float32)
        parts = []
        for start in range(0, len(c_f32), self.chunk):
            chunk = c_f32[start : start + self.chunk]
            parts.append(self.field(torch.from_numpy(chunk)).numpy()[:, 0])
        val = np.concatenate(parts).astype(np.float64)
        max_x = max(1.0, float(np.abs(c_f32).max()))
        s_eff = half + 6e-8 * max_x
        fp_err = 1e-6 * np.maximum(1.0, np.abs(val))
        radius = math.sqrt(3.0) * s_eff + fp_err
        if self.closed:
            return val - radius, val + radius
        bound = np.abs(val) + radius
        return -bound, bound


class RBFBounds:
    """Second-order convex curvature bounds for polyharmonic RBF g(x) = sum w_j ||x - p_j||.

    For kernels strictly outside the cell circumsphere (r_j > 1.5 R), ||x - p_j|| is
    smooth and convex with Hessian eigenvalues in [0, 1/(r_j - R)], so
        0 <= ||x - p_j|| - r_j - u_j . (x - c) <= R^2 / (2 * (r_j - R)).
    For kernels near or inside the cell (r_j <= 1.5 R), exact min/max distances from
    p_j to the closed cube [c - s, c + s]^3 are used directly.
    """

    def __init__(self, centers, weights, chunk=4096):
        self.centers = np.ascontiguousarray(centers, dtype=np.float64)
        self.centers_sq = (self.centers * self.centers).sum(axis=1)
        self.weights = np.ascontiguousarray(weights, dtype=np.float64).reshape(-1)
        self.abs_weights = np.abs(self.weights)
        self.pos_weights = np.maximum(self.weights, 0.0)
        self.neg_weights = np.minimum(self.weights, 0.0)
        self.chunk = int(chunk)

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        p = self.centers
        p_sq = self.centers_sq
        w = self.weights
        w_pos = self.pos_weights
        w_neg = self.neg_weights
        w_abs = self.abs_weights
        low_parts, high_parts = [], []
        for start in range(0, len(c), self.chunk):
            cb = np.ascontiguousarray(c[start : start + self.chunk], dtype=np.float64)
            max_x = max(1.0, float(np.abs(cb).max()) + half)
            s = half + 6e-8 * max_x
            radius = math.sqrt(3.0) * s

            # Distance matrix via BLAS (no (B, M, 3) allocation).
            c_sq = (cb * cb).sum(axis=1, keepdims=True)
            r2 = np.maximum(c_sq + p_sq[None, :] - 2.0 * (cb @ p.T), 0.0)
            r = np.sqrt(r2)
            thresh = max(1.5 * radius, 1e-12)
            far = r > thresh

            safe_r = np.where(far, r, 1.0)
            coef = np.where(far, w[None, :] / safe_r, 0.0)
            val_far = np.where(far, r, 0.0) @ w
            grad_far = coef.sum(axis=1, keepdims=True) * cb - coef @ p
            lin_reach = s * np.abs(grad_far).sum(axis=1)

            rem = np.where(far, 0.5 * radius * radius / np.maximum(r - radius, 1e-30), 0.0)
            rem_hi = rem @ w_pos
            rem_lo = rem @ w_neg

            near_lo = np.zeros(len(cb), dtype=np.float64)
            near_hi = np.zeros(len(cb), dtype=np.float64)
            bi, mi = np.nonzero(~far)
            if len(bi):
                abs_d = np.abs(cb[bi] - p[mi])
                d_min = np.linalg.norm(np.maximum(abs_d - s, 0.0), axis=1)
                d_max = np.linalg.norm(abs_d + s, axis=1)
                wn = w[mi]
                lo_n = np.where(wn >= 0, wn * d_min, wn * d_max)
                hi_n = np.where(wn >= 0, wn * d_max, wn * d_min)
                np.add.at(near_lo, bi, lo_n)
                np.add.at(near_hi, bi, hi_n)

            # Float32 torch.cdist @ weights rounding allowance (M <= 512).
            fp_err = 8.0 * _EPS_F32 * ((r + radius) @ w_abs) + 1e-6
            low_parts.append(val_far - lin_reach + rem_lo + near_lo - fp_err)
            high_parts.append(val_far + lin_reach + rem_hi + near_hi + fp_err)
        return np.concatenate(low_parts), np.concatenate(high_parts)


def _sin_interval(lo, hi):
    """Exact minimum and maximum of sin(t) on each interval [lo, hi]."""
    two_pi = 2.0 * math.pi
    half_pi = 0.5 * math.pi
    s_lo = np.sin(lo)
    s_hi = np.sin(hi)
    mn = np.minimum(s_lo, s_hi)
    mx = np.maximum(s_lo, s_hi)
    full = (hi - lo) >= two_pi
    has_max = full | (np.ceil((lo - half_pi) / two_pi) <= np.floor((hi - half_pi) / two_pi))
    has_min = full | (np.ceil((lo + half_pi) / two_pi) <= np.floor((hi + half_pi) / two_pi))
    mx = np.where(has_max, 1.0, mx)
    mn = np.where(has_min, -1.0, mn)
    return mn, mx


def _prop_linear(m, J, r, weight, bias, s):
    """Affine-plus-error propagation through y = x @ weight.T + bias (float32 BLAS).

    J has shape (B, 3, in_dim) so every layer is a single contiguous BLAS matmul.
    """
    abs_w = np.abs(weight)
    in_dim = weight.shape[1]
    rho = np.float32(s) * np.abs(J).sum(axis=1) + r
    m_out = m @ weight.T + bias
    J_out = (J.reshape(-1, in_dim) @ weight.T).reshape(len(m), 3, weight.shape[0])
    r_out = r @ abs_w.T
    # Covers both PyTorch float32 inference and float32 bound propagation rounding.
    scale = np.float32(8.0 * _EPS_F32 * math.sqrt(in_dim))
    fp = scale * ((np.abs(m) + rho) @ abs_w.T + np.abs(bias)) + np.float32(5e-7)
    return m_out, J_out, r_out + fp


def _prop_relu(m, J, r, s):
    """Optimal parallel linear relaxation (CROWN/zonotope) for ReLU."""
    rho = np.float32(s) * np.abs(J).sum(axis=1) + r
    lo = m - rho
    hi = m + rho
    active = lo >= 0.0
    inactive = hi <= 0.0
    cross = (~active) & (~inactive)

    zero = np.float32(0.0)
    m_out = np.where(active, m, zero)
    J_out = np.where(active[:, None, :], J, zero)
    r_out = np.where(active, r, zero)
    if cross.any():
        span = np.where(cross, hi - lo, np.float32(1.0))
        lam = np.where(cross, hi / span, zero)
        mu = np.where(cross, -hi * lo / (np.float32(2.0) * span), zero)
        m_out = np.where(cross, lam * m + mu, m_out)
        J_out = np.where(cross[:, None, :], lam[:, None, :] * J, J_out)
        r_out = np.where(cross, lam * r + mu + np.float32(5e-7), r_out)
    return m_out, J_out, r_out


def _prop_sin(m, J, r, s, phase_shift=0.0):
    """Linear-plus-quadratic Taylor relaxation for sin(z + phase_shift), capped by exact range."""
    z = m + np.float32(phase_shift)
    rho = np.float32(s) * np.abs(J).sum(axis=1) + r
    lo = (z - rho).astype(np.float64)
    hi = (z + rho).astype(np.float64)
    s_lo, s_hi = _sin_interval(lo, hi)

    # Second derivative is -sin(t) in [-s_hi, -s_lo].
    # Keep linear slope J_tay whenever Taylor remainder r_tay < interval half-width r_int,
    # because linear slopes cancel across neurons while intervals add up.
    rho64 = rho.astype(np.float64)
    rho2 = rho64 * rho64
    rem_lo = 0.5 * np.minimum(0.0, -s_hi) * rho2
    rem_hi = 0.5 * np.maximum(0.0, -s_lo) * rho2
    z64 = z.astype(np.float64)
    c_z = np.cos(z64)
    m_tay = np.sin(z64) + 0.5 * (rem_lo + rem_hi)
    r_tay = np.abs(c_z) * r.astype(np.float64) + 0.5 * (rem_hi - rem_lo) + 2e-6

    m_int = 0.5 * (s_lo + s_hi)
    r_int = 0.5 * (s_hi - s_lo) + 2e-6
    use_tay = r_tay < r_int

    m_out = np.where(use_tay, m_tay, m_int).astype(np.float32)
    J_out = np.where(use_tay[:, None, :], c_z.astype(np.float32)[:, None, :] * J, np.float32(0.0))
    r_out = np.where(use_tay, r_tay, r_int).astype(np.float32)
    return m_out, J_out, r_out


def _extract_linear(layer):
    w = np.ascontiguousarray(layer.weight.detach().cpu().numpy(), dtype=np.float32)
    b = (
        np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype=np.float32)
        if layer.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    return w, b


class SirenBounds:
    """First-order linear-plus-remainder propagation through a SIREN Field."""

    def __init__(self, model, chunk=2048):
        self.chunk = int(chunk)
        self.layers = []
        for module in model.net:
            if hasattr(module, "linear") and hasattr(module, "omega"):
                w, b = _extract_linear(module.linear)
                omega = float(module.omega)
                self.layers.append(("sine", w * omega, b * omega))
            elif isinstance(module, nn.Linear):
                w, b = _extract_linear(module)
                self.layers.append(("linear", w, b))
            else:
                raise TypeError(f"Unsupported SIREN layer: {type(module).__name__}")

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        eye = np.eye(3, dtype=np.float32)
        low_parts, high_parts = [], []
        for start in range(0, len(c), self.chunk):
            cb = c[start : start + self.chunk]
            max_x = max(1.0, float(np.abs(cb).max()) + half)
            s = half
            m = np.ascontiguousarray(cb, dtype=np.float32)
            J = np.broadcast_to(eye, (len(cb), 3, 3)).copy()
            r = np.full((len(cb), 3), 1.2e-7 * max_x, dtype=np.float32)
            for kind, w, b in self.layers:
                m, J, r = _prop_linear(m, J, r, w, b, s)
                if kind == "sine":
                    m, J, r = _prop_sin(m, J, r, s)
            rho = s * np.abs(J[:, :, 0].astype(np.float64)).sum(axis=1) + r[:, 0].astype(np.float64)
            m0 = m[:, 0].astype(np.float64)
            low_parts.append(m0 - rho)
            high_parts.append(m0 + rho)
        return np.concatenate(low_parts), np.concatenate(high_parts)


class FourierBounds:
    """First-order linear-plus-remainder propagation through a Fourier ReLU Field."""

    def __init__(self, model, chunk=2048):
        self.chunk = int(chunk)
        self.phase_w = np.ascontiguousarray(
            (2.0 * math.pi) * model.basis.detach().cpu().numpy().T, dtype=np.float32
        )
        self.phase_b = np.zeros(self.phase_w.shape[0], dtype=np.float32)
        self.layers = []
        for module in model.net:
            if isinstance(module, nn.Linear):
                self.layers.append(("linear", *_extract_linear(module)))
            elif isinstance(module, nn.ReLU):
                self.layers.append(("relu", None, None))
            else:
                raise TypeError(f"Unsupported Fourier layer: {type(module).__name__}")

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        eye = np.eye(3, dtype=np.float32)
        low_parts, high_parts = [], []
        for start in range(0, len(c), self.chunk):
            cb = c[start : start + self.chunk]
            max_x = max(1.0, float(np.abs(cb).max()) + half)
            s = half
            m = np.ascontiguousarray(cb, dtype=np.float32)
            J = np.broadcast_to(eye, (len(cb), 3, 3)).copy()
            r = np.full((len(cb), 3), 1.2e-7 * max_x, dtype=np.float32)
            pm, pJ, pr = _prop_linear(m, J, r, self.phase_w, self.phase_b, s)
            sm, sJ, sr = _prop_sin(pm, pJ, pr, s, 0.0)
            cm, cJ, cr = _prop_sin(pm, pJ, pr, s, 0.5 * math.pi)
            m = np.concatenate((sm, cm), axis=1)
            J = np.concatenate((sJ, cJ), axis=2)
            r = np.concatenate((sr, cr), axis=1)
            for kind, w, b in self.layers:
                if kind == "linear":
                    m, J, r = _prop_linear(m, J, r, w, b, s)
                else:
                    m, J, r = _prop_relu(m, J, r, s)
            rho = s * np.abs(J[:, :, 0].astype(np.float64)).sum(axis=1) + r[:, 0].astype(np.float64)
            m0 = m[:, 0].astype(np.float64)
            low_parts.append(m0 - rho)
            high_parts.append(m0 + rho)
        return np.concatenate(low_parts), np.concatenate(high_parts)


class HashGridBounds:
    """Exact trilinear encoding Taylor model + ReLU MLP propagation for LocalEncodedField."""

    def __init__(self, model, chunk=4096):
        self.chunk = int(chunk)
        self.resolutions = model.resolutions.detach().cpu().numpy().astype(np.int64)
        self.table_sizes = model.table_sizes.detach().cpu().numpy().astype(np.int64)
        self.table_offsets = model.table_offsets.detach().cpu().numpy().astype(np.int64)
        self.dense_levels = model.dense_levels.detach().cpu().numpy().astype(bool)
        self.hash_primes = model.hash_primes.detach().cpu().numpy().astype(np.int64)
        self.domain = model.domain_bounds.detach().cpu().numpy().astype(np.float64)
        self.table = model.table.detach().cpu().numpy().astype(np.float64)
        self.f_dim = self.table.shape[1]
        self.level_span = []
        for offset, size in zip(self.table_offsets, self.table_sizes):
            sub = self.table[int(offset) : int(offset + size)]
            self.level_span.append(sub.max(axis=0) - sub.min(axis=0))
        self.layers = []
        for module in model.net:
            if isinstance(module, nn.Linear):
                self.layers.append(("linear", *_extract_linear(module)))
            elif isinstance(module, nn.ReLU):
                self.layers.append(("relu", None, None))
            else:
                raise TypeError(f"Unsupported HashGrid layer: {type(module).__name__}")

    def _lookup_vertices(self, level_idx, verts):
        """Look up table entries for integer vertex coords verts (..., 3)."""
        res = int(self.resolutions[level_idx])
        offset = int(self.table_offsets[level_idx])
        if self.dense_levels[level_idx]:
            side = res + 1
            idx = verts[..., 0] + side * verts[..., 1] + (side * side) * verts[..., 2]
        else:
            p0, p1, p2 = (int(v) for v in self.hash_primes)
            idx = ((verts[..., 0] * p0) ^ (verts[..., 1] * p1) ^ (verts[..., 2] * p2)) % int(
                self.table_sizes[level_idx]
            )
        return self.table[idx + offset]

    def _encode_bounds(self, cb, half):
        d0, d1 = self.domain[0], self.domain[1]
        inv_span = 1.0 / (d1 - d0)
        max_x = max(1.0, float(np.abs(cb).max()) + half)
        pad_x = 1.5e-7 * max_x
        unit_lo = np.clip((cb - half - d0) * inv_span, 0.0, 1.0)
        unit_hi = np.clip((cb + half - d0) * inv_span, 0.0, 1.0)
        unit_mid = 0.5 * (unit_lo + unit_hi)
        unit_half = 0.5 * (unit_hi - unit_lo)

        m_list, J_list, r_list = [], [], []
        for lvl, res in enumerate(self.resolutions):
            r_int = int(res)
            u_lo = unit_lo * r_int
            u_hi = unit_hi * r_int
            b_lo = np.minimum(np.floor(u_lo + 1e-12).astype(np.int64), r_int - 1)
            b_hi = np.minimum(
                np.maximum(b_lo, np.ceil(u_hi - 1e-12).astype(np.int64) - 1), r_int - 1
            )

            m_l = np.empty((len(cb), self.f_dim), dtype=np.float64)
            J_l = np.zeros((len(cb), 3, self.f_dim), dtype=np.float64)
            r_l = np.empty((len(cb), self.f_dim), dtype=np.float64)

            single = (b_lo == b_hi).all(axis=1)
            if single.any():
                b_s = b_lo[single]  # (Bs, 3)
                verts = b_s[:, None, :] + _CORNERS_INT[None, :, :]  # (Bs, 8, 3)
                f = self._lookup_vertices(lvl, verts)  # (Bs, 8, F)
                # Corner order: 0:000, 1:001, 2:010, 3:011, 4:100, 5:101, 6:110, 7:111
                t0 = np.clip(unit_mid[single] * r_int - b_s, 0.0, 1.0)  # (Bs, 3)
                tau = unit_half[single] * r_int  # (Bs, 3)
                tx, ty, tz = t0[:, 0:1], t0[:, 1:2], t0[:, 2:3]
                ox, oy, oz = 1.0 - tx, 1.0 - ty, 1.0 - tz

                # Exact trilinear value E(t0)
                c00 = f[:, 0] * oz + f[:, 1] * tz
                c01 = f[:, 2] * oz + f[:, 3] * tz
                c10 = f[:, 4] * oz + f[:, 5] * tz
                c11 = f[:, 6] * oz + f[:, 7] * tz
                c0 = c00 * oy + c01 * ty
                c1 = c10 * oy + c11 * ty
                val = c0 * ox + c1 * tx

                # Exact first partial derivatives wrt (tx, ty, tz)
                dx = c1 - c0
                dy = (c01 - c00) * ox + (c11 - c10) * tx
                dz00 = f[:, 1] - f[:, 0]
                dz01 = f[:, 3] - f[:, 2]
                dz10 = f[:, 5] - f[:, 4]
                dz11 = f[:, 7] - f[:, 6]
                dz = (dz00 * oy + dz01 * ty) * ox + (dz10 * oy + dz11 * ty) * tx

                # Exact mixed second derivatives and third derivative (exact Taylor remainder!)
                dxy = (c11 - c10) - (c01 - c00)
                dyz = (dz01 - dz00) * ox + (dz11 - dz10) * tx
                dxz = (dz10 * oy + dz11 * ty) - (dz00 * oy + dz01 * ty)
                dxyz = (dz11 - dz10) - (dz01 - dz00)

                # Scale derivatives wrt x: dt_a / dx_a = res / (d1_a - d0_a) when unclamped;
                # if clamped on an axis (unit_half == 0), derivative along that axis is 0.
                scale_x = np.where(
                    unit_half[single] > 0.0, r_int * inv_span[None, :], 0.0
                )
                J_s = np.stack(
                    (
                        dx * scale_x[:, 0:1],
                        dy * scale_x[:, 1:2],
                        dz * scale_x[:, 2:3],
                    ),
                    axis=1,
                )
                # Float32 coordinate shift pad_x may step eps_t into an adjacent hashed
                # voxel; continuity bounds the change by sum(eps_t) * level_span.
                eps_t = pad_x * r_int * inv_span
                tau_eff = tau + eps_t[None, :]
                rem = (
                    tau_eff[:, 0:1] * tau_eff[:, 1:2] * np.abs(dxy)
                    + tau_eff[:, 1:2] * tau_eff[:, 2:3] * np.abs(dyz)
                    + tau_eff[:, 0:1] * tau_eff[:, 2:3] * np.abs(dxz)
                    + tau_eff[:, 0:1] * tau_eff[:, 1:2] * tau_eff[:, 2:3] * np.abs(dxyz)
                    + eps_t[0] * np.abs(dx)
                    + eps_t[1] * np.abs(dy)
                    + eps_t[2] * np.abs(dz)
                    + float(eps_t.sum()) * self.level_span[lvl][None, :]
                    + 2e-6 * np.maximum(1.0, np.abs(f).max(axis=1))
                )
                m_l[single] = val
                J_l[single] = J_s
                r_l[single] = rem

            multi = np.flatnonzero(~single)
            for idx in multi:
                lx, ly, lz = b_lo[idx]
                hx, hy, hz = b_hi[idx]
                gx = np.arange(lx, hx + 2, dtype=np.int64)
                gy = np.arange(ly, hy + 2, dtype=np.int64)
                gz = np.arange(lz, hz + 2, dtype=np.int64)
                verts = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
                feats = self._lookup_vertices(lvl, verts)
                lo_f = feats.min(axis=0)
                hi_f = feats.max(axis=0)
                fp = 2e-6 * np.maximum(1.0, np.maximum(np.abs(lo_f), np.abs(hi_f)))
                m_l[idx] = 0.5 * (lo_f + hi_f)
                r_l[idx] = 0.5 * (hi_f - lo_f) + fp

            m_list.append(m_l)
            J_list.append(J_l)
            r_list.append(r_l)

        # Raw normalized xyz feature: unit * 2 - 1
        m_xyz = unit_mid * 2.0 - 1.0
        J_xyz = np.zeros((len(cb), 3, 3), dtype=np.float64)
        for a in range(3):
            J_xyz[:, a, a] = np.where(unit_half[:, a] > 0.0, 2.0 * inv_span[a], 0.0)
        r_xyz = np.broadcast_to(2.0 * pad_x * inv_span[None, :] + 1e-7, (len(cb), 3)).copy()
        m_list.append(m_xyz)
        J_list.append(J_xyz)
        r_list.append(r_xyz)

        return (
            np.concatenate(m_list, axis=1).astype(np.float32),
            np.concatenate(J_list, axis=2).astype(np.float32),
            np.concatenate(r_list, axis=1).astype(np.float32),
        )

    def __call__(self, centers, half):
        c = np.asarray(centers, dtype=np.float64)
        if not len(c):
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()
        low_parts, high_parts = [], []
        for start in range(0, len(c), self.chunk):
            cb = c[start : start + self.chunk]
            s = half
            m, J, r = self._encode_bounds(cb, half)
            for kind, w, b in self.layers:
                if kind == "linear":
                    m, J, r = _prop_linear(m, J, r, w, b, s)
                else:
                    m, J, r = _prop_relu(m, J, r, s)
            rho = s * np.abs(J[:, :, 0].astype(np.float64)).sum(axis=1) + r[:, 0].astype(np.float64)
            m0 = m[:, 0].astype(np.float64)
            low_parts.append(m0 - rho)
            high_parts.append(m0 + rho)
        return np.concatenate(low_parts), np.concatenate(high_parts)
