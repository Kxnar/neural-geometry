"""Fast tensor-product Chebyshev evaluator for 3D fields on [-1, 1]^3."""

from __future__ import annotations

import numpy as np
import torch

try:
    from . import _chebyshev as _native
except ImportError:
    _native = None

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


def chebyshev_basis(coords: np.ndarray, n: int) -> np.ndarray:
    """Evaluate T_0..T_{n-1}(coords) in float64 and return contiguous float32 (n, B)."""
    x = np.asarray(coords, dtype=np.float64)
    b = x.shape[0]
    out = np.empty((n, b), dtype=np.float32)
    if n == 0 or b == 0:
        return out
    t0 = np.ones(b, dtype=np.float64)
    out[0] = t0
    if n == 1:
        return out
    t1 = x
    out[1] = t1
    two_x = 2.0 * x
    for k in range(2, n):
        t2 = two_x * t1 - t0
        out[k] = t2
        t0, t1 = t1, t2
    return out


def chebyshev_basis_f64(coords: np.ndarray, n: int) -> np.ndarray:
    """Evaluate T_0..T_{n-1}(coords) in float64, returning float64 (n, B)."""
    x = np.asarray(coords, dtype=np.float64)
    b = x.shape[0]
    out = np.empty((n, b), dtype=np.float64)
    if n == 0 or b == 0:
        return out
    out[0] = 1.0
    if n == 1:
        return out
    out[1] = x
    two_x = 2.0 * x
    for k in range(2, n):
        out[k] = two_x * out[k - 1] - out[k - 2]
    return out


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
        tx = chebyshev_basis_f64(sl[:, 0], nx)
        ty = chebyshev_basis_f64(sl[:, 1], ny)
        tz = chebyshev_basis_f64(sl[:, 2], nz)
        a = (c2d @ tz).reshape(nx, ny, stop - start)
        b = np.einsum("ijb,jb->ib", a, ty)
        out[start:stop] = np.einsum("ib,ib->b", b, tx)
    return out


def _eval_numpy_contraction(
    coeff_2d: np.ndarray,
    shape: tuple[int, int, int],
    pts: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    """Pure NumPy chunked tensor contraction in float32 with float64 basis."""
    n_pts = pts.shape[0]
    out = np.empty((n_pts,), dtype=np.float32)
    if n_pts == 0:
        return out
    nx, ny, nz = shape
    for start in range(0, n_pts, chunk_size):
        stop = min(start + chunk_size, n_pts)
        sl = pts[start:stop]
        tx = chebyshev_basis(sl[:, 0], nx)
        ty = chebyshev_basis(sl[:, 1], ny)
        tz = chebyshev_basis(sl[:, 2], nz)
        a = (coeff_2d @ tz).reshape(nx, ny, stop - start)
        b = np.einsum("ijb,jb->ib", a, ty)
        out[start:stop] = np.einsum("ib,ib->b", b, tx)
    return out


class ChebyshevField:
    """Callable 3D tensor-product Chebyshev interpolant on [-1, 1]^3."""

    def __init__(
        self,
        coeff: np.ndarray,
        *,
        chunk_size: int | None = None,
        backend: str = "auto",
        num_threads: int = 1,
    ):
        arr = np.ascontiguousarray(coeff, dtype=np.float32)
        if arr.ndim != 3 or min(arr.shape) < 1:
            raise ValueError(f"Expected non-empty 3D coefficient tensor, got shape {arr.shape}")
        if backend not in ("auto", "cpp", "cpp_scalar", "numpy"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if backend in ("cpp", "cpp_scalar") and _native is None:
            raise RuntimeError("Compiled _chebyshev extension is not available")
        if num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        self.coeff = arr
        self._coeff_2d = arr.reshape(arr.shape[0] * arr.shape[1], arr.shape[2])
        self.backend = backend
        self.num_threads = int(num_threads)
        if chunk_size is None:
            nx, ny, _ = arr.shape
            chunk_size = max(1, min(1024, _MAX_SCRATCH_FLOATS // max(1, nx * ny)))
        elif chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = int(chunk_size)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.coeff.shape

    @property
    def active_backend(self) -> str:
        if self.backend == "numpy":
            return "numpy"
        if self.backend == "cpp_scalar":
            return "cpp_scalar"
        if _native is not None:
            return "cpp_avx2" if _native.info()["avx2_fma"] else "cpp_scalar"
        return "numpy"

    def evaluate_numpy(self, points: np.ndarray) -> np.ndarray:
        """Evaluate on float32 (N, 3) numpy points, returning float32 (N,) array."""
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {pts.shape}")
        n_pts = pts.shape[0]
        if n_pts == 0:
            return np.empty((0,), dtype=np.float32)
        if self.backend != "numpy" and _native is not None:
            out = np.empty((n_pts,), dtype=np.float32)
            _native.evaluate(
                self.coeff,
                pts,
                out,
                force_scalar=(self.backend == "cpp_scalar"),
                num_threads=self.num_threads,
            )
            return out
        return _eval_numpy_contraction(self._coeff_2d, self.coeff.shape, pts, self.chunk_size)

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        """Evaluate on float32 (N, 3) tensor in [-1, 1]^3, returning (N, 1) float32 tensor."""
        if not isinstance(points, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(points).__name__}")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"Expected points of shape (N, 3), got {tuple(points.shape)}")
        if points.shape[0] == 0:
            return torch.empty((0, 1), dtype=torch.float32, device=points.device)
        pts = points.detach().to(device="cpu", dtype=torch.float32).numpy()
        values = self.evaluate_numpy(pts)
        out = torch.from_numpy(values).unsqueeze(1)
        if points.device.type != "cpu":
            out = out.to(device=points.device)
        return out
