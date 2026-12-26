"""Lower and upper bounds of the fitted fields of baselines.py on cubes.

Every object here is called with cell centers (N, 3) and the half side of the cells
and returns bounds that hold on the closed cubes. They cover the field that the
stored numbers define and the float32 values that its query returns. Cells must lie
in [-1, 1]^3. The bounds themselves are computed in float64 without directed rounding;
thin_features.SLACK covers that.

Bounds of the Chebyshev fields are in thin_features.py and adaptive_chebyshev.py.
"""

import copy
import math

import numpy as np
import torch

from .adaptive_chebyshev import OCTANTS, leaves_touching
from .thin_features import CORNER, boxes, lipschitz_bounds

U = 2.0**-24  # largest relative error of one float32 operation
# Grid queries compute (x + 1) * scale in float32. That moves a point by at most
# 2U each for the sum and the product, and U more if x itself was rounded.
SHIFT = 5 * U


def spread(count, row, low, high):
    """Smallest low and largest high of each row."""
    out = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(out[0], row, low)
    np.maximum.at(out[1], row, high)
    return out


def trilinear_range(v, low, high):
    """Range of trilinear interpolants v (N, 2, 2, 2) on the boxes low..high in [0, 1]^3."""
    for axis in range(3):
        # Replace the corners along the first axis by the ends of the box, put them last.
        first, step = v[:, 0], v[:, 1] - v[:, 0]
        v = np.stack([first + step * t[:, axis, None, None] for t in (low, high)], -1)
    v = v.reshape(len(v), 8)
    return v.min(1), v.max(1)


class NearestBounds:
    """Range over the voxels of a nearest-neighbor grid that a cube touches."""

    def __init__(self, values):
        self.values = np.asarray(values, float)

    def __call__(self, centers, half):
        n = len(self.values)
        voxel = lambda x: np.clip(np.floor((x + 1) * (n - 1) / 2 + 0.5), 0, n - 1).astype(int)
        row, at = boxes(voxel(centers - half - SHIFT), voxel(centers + half + SHIFT))
        value = self.values[tuple(at.T)]
        return spread(len(centers), row, value, value)


class TrilinearBounds:
    """Range of a trilinear grid: extremes lie at corners of the cube cut by the grid."""

    def __init__(self, values):
        self.values = np.asarray(values, float)
        steepest = sum(np.abs(np.diff(self.values, axis=a)).max() for a in range(3))
        self.moved = SHIFT * (len(self.values) - 1) / 2 * steepest

    def __call__(self, centers, half):
        n = len(self.values)
        low, high = ((centers + s * half + 1) * (n - 1) / 2 for s in (-1, 1))
        # The field is continuous, so a voxel touched at its face only adds nothing.
        first = np.clip(np.floor(low + 1e-9), 0, n - 2).astype(int)
        last = np.maximum(first, np.minimum(np.ceil(high - 1e-9) - 1, n - 2).astype(int))
        row, at = boxes(first, last)
        corners = self.values[tuple((at[:, None] + OCTANTS).transpose(2, 0, 1))]
        ends = (np.clip(x[row] - at, 0, 1) for x in (low, high))
        low, high = spread(len(centers), row, *trilinear_range(corners.reshape(-1, 2, 2, 2), *ends))
        error = self.moved + 2 * U * np.maximum(np.abs(low), np.abs(high))
        return low - error, high + error


class OctreeBounds:
    """Range over the octree leaves that a cube touches. The field may jump between them."""

    def __init__(self, values, links):
        self.values = np.asarray(values, float).reshape(-1, 2, 2, 2)
        self.links = np.asarray(links).astype(np.int64)
        self.cell = np.zeros((len(self.links), 3), np.int64)
        self.depth = np.zeros(len(self.links), np.int64)
        node = np.zeros(1, np.int64)
        while len(node):
            node = node[self.links[node] >= 0]
            child = self.links[node][:, None] + np.arange(8)
            self.cell[child] = 2 * self.cell[node][:, None] + OCTANTS
            self.depth[child] = self.depth[node][:, None] + 1
            node = child.ravel()
        # At most 16 float32 operations per term of the interpolation.
        self.error = 16 * U * np.abs(self.values).max((1, 2, 3))

    def __call__(self, centers, half):
        low, high = centers - half - SHIFT, centers + half + SHIFT
        row, leaf = leaves_touching(self.links, self.cell, self.depth, low, high)
        size = 2.0 ** self.depth[leaf][:, None] / 2
        ends = (np.clip((x[row] + 1) * size - self.cell[leaf], 0, 1) for x in (low, high))
        low, high = trilinear_range(self.values[leaf], *ends)
        return spread(len(centers), row, low - self.error[leaf], high + self.error[leaf])


def closed(faces):
    """Whether every edge belongs to an even number of triangles."""
    edges = np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, ::2])), 1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return len(edges) > 0 and not (np.unique(edges, axis=0, return_counts=True)[1] % 2).any()


def mesh_bounds(field):
    """The signed distance to a closed mesh has Lipschitz constant 1.

    The parity test changes sign away from an open surface. Then only the size of the
    distance is bounded, which never proves anything about the sign.
    """
    bounds = lipschitz_bounds(field)
    if closed(field.faces):
        return bounds

    def unsigned(centers, half):
        reach = np.abs(bounds(centers, half)).max(0)
        return -reach, reach

    return unsigned


class RBFBounds:
    """Bounds for g(x) = sum of w_j |x - p_j|, kernel by kernel.

    |x - p| is convex and its second derivatives are at most 1 / |x - p|. On a cube
    with center c in a ball of radius R < r = |c - p| it therefore exceeds its tangent
    plane at c by 0 to R^2 / (2 (r - R)). For kernels closer than 1.5 R the smallest
    and largest distance to the cube are used instead.

    The query obtains distances from |x|^2 + |p|^2 - 2 x.p in float32, which loses
    digits next to a kernel, and adds up hundreds of terms. Both are bounded for the
    worst case, which is far above any error observed.
    """

    def __init__(self, centers, weights, chunk=2048):
        self.centers = np.asarray(centers, float)
        self.weights = np.asarray(weights, float).ravel()
        self.chunk = chunk

    def __call__(self, centers, half):
        parts = [
            self._bounds(c, half)
            for c in np.array_split(centers, max(1, len(centers) // self.chunk))
        ]
        return tuple(np.concatenate(x) for x in zip(*parts, strict=True))

    def _bounds(self, c, half):
        p, w = self.centers, self.weights
        radius = math.sqrt(3) * half
        square = (c * c).sum(1)[:, None] + (p * p).sum(1) - 2 * (c @ p.T)
        r = np.sqrt(np.maximum(square, 0))
        # Below 1e-6 cancellation would spoil the distance.
        far = r > max(1.5 * radius, 1e-6)
        slope = np.where(far, w / np.where(far, r, 1), 0)
        value = np.where(far, r, 0) @ w
        tilt = half * np.abs(slope.sum(1)[:, None] * c - slope @ p).sum(1)
        bend = np.where(far, radius**2 / 2 / np.where(far, r - radius, 1), 0)
        low = value - tilt + bend @ np.minimum(w, 0)
        high = value + tilt + bend @ np.maximum(w, 0)
        row, k = np.nonzero(~far)
        gap = np.abs(c[row] - p[k])
        ends = [
            w[k] * np.linalg.norm(x, axis=1) for x in (np.maximum(gap - half, 0), gap + half)
        ]
        np.add.at(low, row, np.minimum(*ends))
        np.add.at(high, row, np.maximum(*ends))
        # The terms of a squared distance add up to at most 12, within 100 U.
        square = 100 * U
        error = np.minimum(
            math.sqrt(square), square / np.maximum(r - radius, 1e-30)
        ) + (len(w) + 2) * U * (r + radius)
        error = error @ np.abs(w)
        return low - error, high + error


class NetworkBounds:
    """Affine arithmetic through a small network.

    The inputs of every layer are written as middle + slope @ t + rest, where t in
    [-1, 1]^3 is the position in the cube and |rest| <= radius. Linear layers map that
    exactly. Activations are replaced by a line and a bound on the distance to it.
    The slopes cancel between neurons where plain intervals would add up.

    radius also contains the rounding errors of a float32 evaluation: at most k U times
    the sum of the absolute terms for k operations per term, in any order of summation.
    """

    def __init__(self, layers, encode=None, chunk=1024):
        self.layers = [(np.asarray(w, float), np.asarray(b, float), kind) for w, b, kind in layers]
        self.encode = encode or self.position
        self.chunk = chunk

    @staticmethod
    def position(c, half):
        return c, np.broadcast_to(half * np.eye(3), (len(c), 3, 3)), np.full(c.shape, U)

    def __call__(self, centers, half):
        lows, highs = [], []
        for c in np.array_split(centers, max(1, len(centers) // self.chunk)):
            state = self.encode(c, half)
            for weight, bias, kind in self.layers:
                state = self.linear(*state, weight, bias)
                if kind:
                    state = getattr(self, kind)(*state)
            middle, slope, radius = (x[..., 0] for x in state)
            reach = np.abs(slope).sum(1) + radius
            lows.append(middle - reach)
            highs.append(middle + reach)
        return np.concatenate(lows), np.concatenate(highs)

    @staticmethod
    def linear(middle, slope, radius, weight, bias):
        size = np.abs(weight).T
        largest = np.abs(middle) + np.abs(slope).sum(1) + radius
        rounding = (len(size) + 5) * U * (largest @ size + np.abs(bias))
        return middle @ weight.T + bias, slope @ weight.T, radius @ size + rounding

    @staticmethod
    def sine(middle, slope, radius):
        """sin(m + d) = sin m cos d + cos m sin d for |d| <= reach.

        cos d lies in [cos reach, 1]. sin d is replaced by a d with a = sin(reach) / reach;
        the difference is largest where cos d = a.
        """
        reach = np.minimum(np.abs(slope).sum(1) + radius, math.pi)
        a = np.sinc(reach / math.pi)
        off = np.sqrt(np.maximum(1 - a * a, 0)) - a * np.arccos(np.clip(a, -1, 1))
        dip = (1 - np.cos(reach)) / 2
        s, c = np.sin(middle), np.cos(middle)
        gain = a * c
        rest = np.abs(s) * dip + np.abs(c) * np.maximum(off, 0)
        return s * (1 - dip), gain[:, None] * slope, np.abs(gain) * radius + rest + 4 * U

    @staticmethod
    def relu(middle, slope, radius):
        """Between low and high, max(z, 0) lies up to -a low above a z, a = high / (high - low)."""
        reach = np.abs(slope).sum(1) + radius
        low, high = middle - reach, middle + reach
        a = np.where(low >= 0, 1.0, np.where(high <= 0, 0.0, high / np.maximum(2 * reach, 1e-300)))
        rest = np.where((low < 0) & (high > 0), -a * low / 2, 0)
        return a * middle + rest, a[:, None] * slope, a * radius + rest


def _affine(layer, scale=1.0):
    return tuple(scale * x.detach().cpu().double().numpy() for x in (layer.weight, layer.bias))


def siren_bounds(model):
    hidden = [(*_affine(s.linear, s.omega), "sine") for s in model.net[:-1]]
    return NetworkBounds([*hidden, (*_affine(model.net[-1]), None)])


def _relu_layers(net):
    linear = [layer for layer in net if isinstance(layer, torch.nn.Linear)]
    return [(*_affine(x), "relu") for x in linear[:-1]] + [(*_affine(linear[-1]), None)]


def fourier_bounds(model):
    phase = 2 * math.pi * model.basis.detach().cpu().double().numpy().T
    shift = np.repeat((0, math.pi / 2), len(phase))  # cos z = sin(z + pi / 2)
    first = np.concatenate((phase, phase)), shift, "sine"
    return NetworkBounds([first, *_relu_layers(model.net)])


def hash_grid_bounds(model):
    """Features are trilinear on a cube inside one voxel of a level.

    An affine function minus a trilinear one is largest at a corner, so the corners give
    slope and radius exactly. A cube across several voxels gets the range of the level.
    """
    exact = copy.deepcopy(model).double()
    levels = [
        (int(r), model.table[o : o + s].detach().double().numpy())
        for r, o, s in zip(model.resolutions, model.table_offsets, model.table_sizes, strict=True)
    ]
    origin, end = model.domain_bounds.double().numpy()

    @torch.no_grad()
    def encode(c, half):
        points = torch.from_numpy((c[:, None] + half * CORNER).reshape(-1, 3))
        feature = exact.encode(points).numpy().reshape(len(c), 8, -1)
        middle = feature.mean(1)
        slope = np.einsum("nkf,ka->naf", feature, CORNER) / 8
        radius = np.abs(feature - middle[:, None] - CORNER @ slope).max(1)
        f = levels[0][1].shape[1]
        for i, (resolution, table) in enumerate(levels):
            part = slice(i * f, (i + 1) * f)
            unit = resolution / (end - origin)
            low, high = ((c + s * half - origin) * unit for s in (-1, 1))
            wide = (np.ceil(high - 1e-9) - np.floor(low + 1e-9) > 1).any(1)
            least, most = table.min(0), table.max(0)
            middle[wide, part] = (least + most) / 2
            slope[wide, :, part] = 0
            radius[wide, part] = (most - least) / 2
            radius[:, part] += SHIFT * unit.sum() * (most - least) + 16 * U * np.abs(table).max(0)
        scale = 2 / (end - origin)
        position = (c - origin) * scale - 1
        tilt = np.broadcast_to(half * np.diag(scale), (len(c), 3, 3))
        return (
            np.concatenate((middle, position), 1),
            np.concatenate((slope, tilt), 2),
            np.concatenate((radius, np.broadcast_to(SHIFT * scale, c.shape)), 1),
        )

    return NetworkBounds(_relu_layers(model.net), encode)
