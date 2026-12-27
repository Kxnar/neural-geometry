"""Fast evaluation of 3D tensor-product Chebyshev fields on [-1, 1]^3.

The coefficients are the stored representation. Everything else here is derived
from them at run time. `ChebyshevField` evaluates with a compiled kernel if the
optional extension was built and with NumPy otherwise. `build_table` trades some
working memory for speed on scattered points, `evaluate_grid` is the fast path for
lattices.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    from . import _chebyshev as _native
except ImportError:
    _native = None
_HAS_AVX2 = _native is not None and _native.info()["avx2_fma"]

# Maximum number of float32 elements in the (nx, ny, B) NumPy contraction intermediate.
# 1_000_000 floats ~= 4 MiB scratch per call.
_MAX_SCRATCH_FLOATS = 1_000_000


def extension_available() -> bool:
    """Return True if the compiled C++ Chebyshev extension is loaded."""
    return _native is not None


def extension_info() -> dict | None:
    """Return compiler and SIMD capability metadata from the C++ extension, or None."""
    if _native is None:
        return None
    return dict(_native.info())


def chebyshev_basis(coords, n, derivative=False):
    """T_0..T_{n-1}, or their first derivatives, in float64 with shape (n, len(coords))."""
    x = np.asarray(coords, dtype=np.float64)
    t = np.ones((n, len(x)))
    if n > 1:
        t[1] = x
    for k in range(2, n):
        t[k] = 2 * x * t[k - 1] - t[k - 2]
    if not derivative:
        return t
    d = np.zeros_like(t)
    if n > 1:
        d[1] = 1
    for k in range(2, n):
        d[k] = 2 * t[k - 1] + 2 * x * d[k - 1] - d[k - 2]
    return d


def evaluate_reference_f64(coeff: np.ndarray, points: np.ndarray | torch.Tensor) -> np.ndarray:
    """Reference float64 evaluation of float32 Chebyshev coefficients.

    Returns a 1D float64 array of shape (N,).
    """
    c = np.asarray(coeff, dtype=np.float64)
    if c.ndim != 3:
        raise ValueError(f"Expected 3D coefficient tensor, got shape {c.shape}")
    pts = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
    n_pts = pts.shape[0]
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64)

    nx, ny, nz = c.shape
    c2d = np.ascontiguousarray(c.reshape(nx * ny, nz))
    chunk = max(1, min(n_pts, _MAX_SCRATCH_FLOATS // max(1, nx * ny)))
    out = np.empty((n_pts,), dtype=np.float64)
    for start in range(0, n_pts, chunk):
        stop = min(start + chunk, n_pts)
        sl = pts[start:stop]
        tx = chebyshev_basis(sl[:, 0], nx)
        ty = chebyshev_basis(sl[:, 1], ny)
        tz = chebyshev_basis(sl[:, 2], nz)
        a = (c2d @ tz).reshape(nx, ny, stop - start)
        b = np.einsum("ijb,jb->ib", a, ty)
        out[start:stop] = np.einsum("ib,ib->b", b, tx)
    return out


def _contract(reversed_coeff, points, gradient):
    """NumPy contraction of one chunk: values and, if asked for, gradients (3, B).

    Coefficients and bases run from the highest degree down. The largest terms are
    then added last, which keeps the float32 rounding error near 1e-7 for every n.
    """
    nx, ny, nz = reversed_coeff.shape

    def bases(derivative):
        return [
            chebyshev_basis(points[:, a], n, derivative)[::-1].astype(np.float32, order="C")
            for a, n in enumerate((nx, ny, nz))
        ]

    def last(t):
        return (reversed_coeff.reshape(nx * ny, nz) @ t).reshape(nx, ny, -1)

    tx, ty, tz = bases(False)
    inner = last(tz)
    row = np.einsum("ijb,jb->ib", inner, ty)
    value = np.einsum("ib,ib->b", row, tx)
    if not gradient:
        return value, None
    dx, dy, dz = bases(True)
    return value, np.stack(
        (
            np.einsum("ib,ib->b", row, dx),
            np.einsum("ib,ib->b", np.einsum("ijb,jb->ib", inner, dy), tx),
            np.einsum("ib,ib->b", np.einsum("ijb,jb->ib", last(dz), ty), tx),
        )
    )


def block_axis(coeff, axis, blocks, value_tol, gradient_tol):
    """Cut one axis into blocks and re-expand T_0..T_{n-1} on each of them.

    Blocks are evenly spaced in arccos(x), where T_k oscillates evenly, so all of
    them need about the same local degree. Returns float32 inner edges, centers and
    inverse half widths, the change of basis (block, new term, old term), and bounds
    (block, 2) on the value and on any partial derivative of all the terms beyond the
    ones returned. The bounds use |T_k| <= 1 and |T_k'| <= k^2 on [-1, 1].
    """
    n = coeff.shape[axis]
    edges = (-np.cos(np.pi * np.arange(blocks + 1) / blocks)).astype(np.float32)
    edges[0], edges[-1] = -1, 1
    low, high = edges[:-1].astype(np.float64), edges[1:].astype(np.float64)
    mid = ((low + high) / 2).astype(np.float32)
    half = np.maximum(high - mid, mid - low)
    scale = np.nextafter((1 / half).astype(np.float32), np.float32(0))

    angle = np.pi * (np.arange(n) + 0.5) / n
    fit = np.cos(np.outer(np.arange(n), angle)) * 2 / n
    fit[0] /= 2
    nodes = mid[:, None] + np.cos(angle) / scale[:, None].astype(np.float64)
    basis = chebyshev_basis(nodes.ravel(), n).reshape(n, blocks, n)
    change = fit @ basis.transpose(1, 2, 0)
    # Sum over the other axes first: a little looser than bounding every new
    # coefficient, but the terms beyond the last one kept are tiny either way.
    size = np.abs(np.moveaxis(coeff, axis, 0).reshape(n, -1)).sum(1, dtype=np.float64)
    value = np.abs(change) @ size
    steepest = max(terms - 1 for terms in coeff.shape) ** 2
    slope = value * np.maximum(np.arange(n) ** 2 * scale[:, None].astype(np.float64), steepest)
    # tail[..., q] bounds what is lost by keeping q terms.
    tail = np.zeros((blocks, n + 1, 2))
    tail[:, :n] = np.stack((value, slope), -1)[:, ::-1].cumsum(1)[:, ::-1]
    worst = tail.max(0)
    small = worst[:, 0] <= 0.02 * value_tol
    if gradient_tol > 0:
        small &= worst[:, 1] <= 0.02 * gradient_tol
    terms = min(16, int(np.argmax(small)))
    terms = max(1, terms)
    return edges[1:-1], mid, scale, np.ascontiguousarray(change[:, :terms]), tail[:, terms].copy()


class ChebyshevField:
    """Callable 3D tensor-product Chebyshev interpolant on [-1, 1]^3.

    backend is "auto", "numpy", "cpp" or "cpp_scalar". The last one is the compiled
    kernel without AVX2, mostly useful for tests.
    """

    def __init__(self, coeff, *, chunk_size=None, backend="auto", num_threads=1):
        # Own one aligned snapshot so the dense fallback cannot see changes
        # to the caller's array after the block table has been built.
        arr = np.array(coeff, dtype=np.float32, order="C", copy=True)
        if arr.ndim != 3 or min(arr.shape) < 1:
            raise ValueError(f"Expected non-empty 3D coefficient tensor, got shape {arr.shape}")
        if backend not in ("auto", "cpp", "cpp_scalar", "numpy"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if backend in ("cpp", "cpp_scalar") and _native is None:
            raise RuntimeError("Compiled _chebyshev extension is not available")
        if num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        if chunk_size is None:
            chunk_size = max(1, min(1024, _MAX_SCRATCH_FLOATS // (arr.shape[0] * arr.shape[1])))
        elif chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        arr.flags.writeable = False
        self.coeff = arr
        self.backend = backend
        self.num_threads = int(num_threads)
        self.chunk_size = int(chunk_size)
        self.table_info = None
        self._table = None

    def __getstate__(self):
        # The table is derived data in native memory: rebuild it after unpickling.
        return {**self.__dict__, "_table": None, "table_info": None}

    @property
    def shape(self):
        return self.coeff.shape

    @property
    def active_backend(self):
        if self.backend == "numpy" or _native is None:
            return "numpy"
        if self.backend == "cpp_scalar" or not _HAS_AVX2:
            return "cpp_scalar"
        return "cpp_avx2"

    def build_table(
        self,
        *,
        blocks=None,
        gradient=False,
        value_tol=5e-7,
        gradient_tol=1e-4,
        max_bytes=64 * 2**20,
    ):
        """Re-expand the field on small blocks to speed up later point queries.

        The table is working memory, not part of the stored representation: about
        8 MB for n = 25 against 62.5 kB of coefficients. value_tol and gradient_tol
        target the estimated contribution of discarded terms. table_info reports
        those estimates. Total error also includes transforms, float32 storage
        and evaluation roundoff and may exceed the targets.
        Returns False, and leaves the field as it was, when there is no
        compiled kernel, when the field is too small to gain, or when the table would
        exceed max_bytes.
        """
        largest = max(self.shape)
        if self.active_backend == "numpy" or self.coeff.size < 4096 or value_tol <= 0:
            return False
        if gradient and gradient_tol <= 0:
            raise ValueError("gradient_tol must be positive")
        if blocks is None:
            # Below about 0.6 n blocks the local degree grows and the table with it.
            blocks = min(round(0.8 * largest), int((max_bytes / 1700) ** (1 / 3)))
            if blocks < 0.6 * largest:
                return False
        elif not 1 <= blocks <= 1024:
            raise ValueError("blocks must be between 1 and 1024")
        slope_tol = float(gradient_tol) if gradient else 0.0
        axes = tuple(block_axis(self.coeff, a, blocks, value_tol, slope_tol) for a in range(3))
        built = _native.build_table(self.coeff, axes, value_tol, slope_tol, int(max_bytes))
        if built is None:
            return False
        self._table, self.table_info = built
        self.table_info["gradient"] = bool(gradient)
        return True

    def drop_table(self):
        self._table = self.table_info = None

    def _evaluate(self, points, gradient):
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
        count = len(pts)
        value = np.empty(count, np.float32)
        slope = np.empty((count, 3), np.float32) if gradient else None
        if count == 0:
            return value, slope
        if self.active_backend == "numpy":
            flipped = self.coeff[::-1, ::-1, ::-1].copy()
            for start in range(0, count, self.chunk_size):
                part = slice(start, start + self.chunk_size)
                value[part], g = _contract(flipped, pts[part], gradient)
                if gradient:
                    slope[part] = g.T
            return value, slope
        table = self._table
        if gradient and table is not None and not self.table_info["gradient"]:
            table = None
        _native.evaluate(
            self.coeff,
            pts,
            value,
            gradient=slope,
            force_scalar=self.backend == "cpp_scalar",
            num_threads=self.num_threads,
            table=table,
        )
        return value, slope

    def evaluate_numpy(self, points):
        """Evaluate (N, 3) points, converted to float32, into a float32 (N,) array."""
        return self._evaluate(points, False)[0]

    def value_and_gradient_numpy(self, points):
        """Values (N,) and gradients (N, 3) in float32, sharing one contraction."""
        return self._evaluate(points, True)

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        """Evaluate an (N, 3) tensor in [-1, 1]^3, returning an (N, 1) float32 tensor."""
        value = self.evaluate_numpy(self._to_numpy(points))
        return torch.from_numpy(value)[:, None].to(points.device)

    def value_and_gradient(self, points: torch.Tensor):
        """Values (N, 1) and gradients (N, 3) of an (N, 3) tensor."""
        value, slope = self.value_and_gradient_numpy(self._to_numpy(points))
        return (
            torch.from_numpy(value)[:, None].to(points.device),
            torch.from_numpy(slope).to(points.device),
        )

    @staticmethod
    def _to_numpy(points):
        if not isinstance(points, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(points).__name__}")
        return points.detach().to(device="cpu", dtype=torch.float32).numpy()

    def grid_slabs(self, x_axis, y_axis, z_axis, slab=16):
        """Yield (start, values) for successive x slabs of a lattice.

        One axis is contracted at a time, so a large lattice costs about nx
        multiply-adds per output instead of nx*ny*nz. The work is done in float64.
        Memory is one slab plus nx values per (y, z) pair.
        """
        if slab < 1:
            raise ValueError("slab must be positive")
        nx, ny, nz = self.shape
        axes = [np.asarray(a, dtype=np.float32) for a in (x_axis, y_axis, z_axis)]
        if any(a.ndim != 1 for a in axes):
            raise ValueError("grid axes must be one-dimensional")
        tx, ty, tz = (chebyshev_basis(a, n) for a, n in zip(axes, self.shape))
        plane = (self.coeff.reshape(nx * ny, nz).astype(np.float64) @ tz).reshape(nx, ny, -1)
        plane = np.matmul(ty.T, plane).reshape(nx, -1)
        for start in range(0, len(axes[0]), slab):
            part = tx[:, start : start + slab].T
            yield start, (part @ plane).reshape(len(part), len(axes[1]), len(axes[2]))

    def evaluate_grid(self, x_axis, y_axis, z_axis, slab=16):
        """Values on the lattice x_axis x y_axis x z_axis as float32 (len x, len y, len z)."""
        out = np.empty((len(x_axis), len(y_axis), len(z_axis)), np.float32)
        for start, values in self.grid_slabs(x_axis, y_axis, z_axis, slab):
            out[start : start + len(values)] = values
        return out
