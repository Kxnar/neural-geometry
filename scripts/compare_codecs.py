"""Compare off-the-shelf 3D grid compressors against global and adaptive Chebyshev fields.

    python -m scripts.compare_codecs run runs/codecs
    python -m scripts.compare_codecs report runs/codecs

Tests ZFP (zfpy), SZ3 (pysz), and 3D block-DCT with quantisation and zstd/zlib
against global Chebyshev (25^3 float32) and the adaptive Chebyshev format under a
fixed byte ceiling (default 65,536 bytes). Codecs whose optional packages are not
installed are skipped.

For every grid compressor and every shape, this script searches over grid sizes
n in [17, 257], codec modes, tolerances/step sizes that fit within the byte ceiling
(including all headers needed to decode), and trilinear vs tricubic interpolation,
keeping the combination with the lowest RMS error on the evaluation points. That
per-shape oracle selection favours the grid baselines over the fixed-settings
Chebyshev methods.

Only development seeds (1000..1019) and development families are permitted here.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
import zlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.fft import dctn, idctn
from scipy.ndimage import map_coordinates, spline_filter

from neural_geometry import benchmark, thin_features
from neural_geometry.baselines import fit

try:
    import zfpy
except ImportError:
    zfpy = None

try:
    import pysz
except ImportError:
    pysz = None

try:
    import zstandard
except ImportError:
    zstandard = None

ALLOWED_SEEDS = range(1000, 1020)
DEFAULT_SEEDS = (1000, 1001, 1002, 1003, 1004)
DEFAULT_FAMILIES = benchmark.FAMILIES + thin_features.DEVELOPMENT_FAMILIES
ALL_METHODS = ("chebyshev", "adaptive", "zfp", "sz3", "dct3d")

# Candidate grid resolutions in [17, 257] aligned to each codec's block/dyadic structure.
ZFP_GRIDS = (17, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256)
SZ3_GRIDS = (17, 33, 65, 97, 129, 193, 257)
DCT_GRIDS = (17, 32, 48, 64, 96, 128, 192, 256)

ZFP_HEADER_STRUCT = struct.Struct("<4sB")  # magic, interp_order (5 bytes)
SZ3_HEADER_STRUCT = struct.Struct("<4sHBB")  # magic, n, dtype_code, interp_order (8 bytes)
DCT_HEADER_STRUCT = struct.Struct("<4sHBBBBHf")  # magic, n, bs, width, backend, interp, k_nz, step (16 bytes)


class Source:
    """Counted point-label oracle in double precision, rounded to float32."""

    def __init__(self, g: dict):
        self.g = g
        self.count = 0

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        self.count += len(points)
        if self.g["family"] in thin_features.FAMILIES:
            return thin_features.thin_sdf(points.double(), self.g).float()
        return benchmark.field(points.double(), self.g).float()


def geometry(seed: int, family: str, index: int = 0) -> dict:
    if seed not in ALLOWED_SEEDS:
        raise ValueError(f"Only development seeds {ALLOWED_SEEDS.start}..{ALLOWED_SEEDS.stop - 1} are allowed")
    if family in thin_features.DEVELOPMENT_FAMILIES:
        return thin_features.thin_case(seed, family, index)
    if family in benchmark.FAMILIES:
        return benchmark.case(seed, family, index)
    raise ValueError(f"Disallowed or unknown family: {family}")


def available_codecs() -> dict[str, bool]:
    return {
        "chebyshev": True,
        "adaptive": True,
        "zfp": zfpy is not None,
        "sz3": pysz is not None,
        "dct3d": True,
        "zstd": zstandard is not None,
    }


def sample_grid(fn, n: int, batch_slices: int = 4) -> np.ndarray:
    """Evaluate a field callable on a uniform n^3 grid on [-1, 1]^3 as float32."""
    axis = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    out = np.empty((n, n, n), dtype=np.float32)
    yy, zz = np.meshgrid(axis, axis, indexing="ij")
    yz = np.stack((yy.ravel(), zz.ravel()), axis=1)
    plane_len = len(yz)
    step = max(1, min(batch_slices, max(1, 262_144 // max(1, plane_len))))
    for start in range(0, n, step):
        stop = min(start + step, n)
        xs = axis[start:stop]
        pts = np.empty((len(xs) * plane_len, 3), dtype=np.float32)
        pts[:, 0] = np.repeat(xs, plane_len)
        pts[:, 1:] = np.tile(yz, (len(xs), 1))
        vals = fn(torch.from_numpy(pts)).numpy()[:, 0]
        out[start:stop] = vals.reshape(len(xs), n, n)
    return out


class GridInterpolator:
    """Callable query wrapper matching neural_geometry field conventions."""

    def __init__(self, volume: np.ndarray, order: int):
        self.n = volume.shape[0]
        self.order = int(order)
        if self.order == 3:
            self._data = spline_filter(volume, order=3, mode="nearest", output=np.float32)
        else:
            self._data = np.ascontiguousarray(volume, dtype=np.float32)

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        pts = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else np.asarray(points)
        out = np.empty(len(pts), dtype=np.float32)
        scale = (self.n - 1) / 2.0
        prefilter = False
        for start in range(0, len(pts), 65536):
            stop = min(start + 65536, len(pts))
            coords = (pts[start:stop].T.astype(np.float32) + 1.0) * scale
            out[start:stop] = map_coordinates(
                self._data, coords, order=self.order, mode="nearest", prefilter=prefilter
            )
        return torch.from_numpy(out)[:, None]


def _frequency_order(bs: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.indices((bs, bs, bs)).reshape(3, -1)
    order = np.lexsort((idx[2], idx[1], idx[0], idx.sum(0)))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return order, inv


_FREQ_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_freq_order(bs: int) -> tuple[np.ndarray, np.ndarray]:
    if bs not in _FREQ_CACHE:
        _FREQ_CACHE[bs] = _frequency_order(bs)
    return _FREQ_CACHE[bs]


# --- Self-contained codec encode/decode functions ---


def encode_zfp(volume: np.ndarray, mode: str, param: float | int, interp_order: int = 1) -> bytes:
    if zfpy is None:
        raise RuntimeError("zfpy is not installed")
    arr = np.ascontiguousarray(volume, dtype=np.float32)
    if mode == "accuracy":
        raw = zfpy.compress_numpy(arr, tolerance=float(param), write_header=True)
    elif mode == "precision":
        raw = zfpy.compress_numpy(arr, precision=int(param), write_header=True)
    elif mode == "rate":
        raw = zfpy.compress_numpy(arr, rate=float(param), write_header=True)
    else:
        raise ValueError(f"Unknown ZFP mode: {mode}")
    return ZFP_HEADER_STRUCT.pack(b"ZFP1", int(interp_order)) + raw


def decode_zfp(blob: bytes) -> tuple[np.ndarray, int]:
    if zfpy is None:
        raise RuntimeError("zfpy is not installed")
    magic, interp_order = ZFP_HEADER_STRUCT.unpack_from(blob, 0)
    if magic != b"ZFP1":
        raise ValueError("Invalid ZFP1 header")
    vol = zfpy.decompress_numpy(blob[ZFP_HEADER_STRUCT.size :])
    return np.ascontiguousarray(vol, dtype=np.float32), int(interp_order)


def encode_sz3(volume: np.ndarray, algo_name: str, abs_bound: float, interp_order: int = 1) -> bytes:
    if pysz is None:
        raise RuntimeError("pysz is not installed")
    arr = np.ascontiguousarray(volume, dtype=np.float32)
    n = arr.shape[0]
    if arr.shape != (n, n, n):
        raise ValueError("SZ3 wrapper expects cubic n^3 volumes")
    cfg = pysz.szConfig(arr.shape)
    cfg.cmprAlgo = getattr(pysz.szAlgorithm, algo_name)
    cfg.errorBoundMode = pysz.szErrorBoundMode.ABS
    cfg.absErrorBound = float(abs_bound)
    cfg.openmp = False
    compressed, _ = pysz.sz.compress(arr, cfg)
    return SZ3_HEADER_STRUCT.pack(b"SZ31", n, 0, int(interp_order)) + compressed.tobytes()


def decode_sz3(blob: bytes) -> tuple[np.ndarray, int]:
    if pysz is None:
        raise RuntimeError("pysz is not installed")
    magic, n, dtype_code, interp_order = SZ3_HEADER_STRUCT.unpack_from(blob, 0)
    if magic != b"SZ31" or dtype_code != 0:
        raise ValueError("Invalid SZ31 header")
    payload = np.frombuffer(blob, dtype=np.uint8, offset=SZ3_HEADER_STRUCT.size)
    vol, _ = pysz.sz.decompress(payload, np.float32, (n, n, n))
    return np.ascontiguousarray(vol, dtype=np.float32), int(interp_order)


def _dct_forward_blocks(volume: np.ndarray, bs: int) -> tuple[np.ndarray, int, int]:
    n = volume.shape[0]
    pad = (-n) % bs
    arr = np.pad(volume, ((0, pad), (0, pad), (0, pad)), mode="edge") if pad else volume
    g = arr.shape[0] // bs
    blocks = arr.reshape(g, bs, g, bs, g, bs).transpose(0, 2, 4, 1, 3, 5)
    coeff = dctn(blocks, type=2, axes=(-3, -2, -1), norm="ortho").reshape(-1, bs**3)
    order, _ = _get_freq_order(bs)
    # Transposed by frequency shell: shape (bs^3, n_blocks)
    return np.ascontiguousarray(coeff[:, order].T, dtype=np.float32), g, n


def _dct_pack_from_coeffs(
    ct: np.ndarray,
    n: int,
    bs: int,
    step: float,
    backend: str,
    interp_order: int = 1,
    level: int = 6,
    row_max: np.ndarray | None = None,
) -> bytes:
    half = 0.5 * float(step)
    if row_max is not None:
        nz_rows = np.flatnonzero(row_max >= half)
        k_nz = int(nz_rows[-1]) + 1 if len(nz_rows) else 0
    else:
        k_nz = ct.shape[0]
    if k_nz == 0:
        raw = b""
        width = 1
    else:
        sub = np.rint(ct[:k_nz] / float(step)).astype(np.int32)
        nz = np.flatnonzero(np.any(sub != 0, axis=1))
        k_nz = int(nz[-1]) + 1 if len(nz) else 0
        if k_nz == 0:
            raw = b""
            width = 1
        else:
            sub = sub[:k_nz]
            u = ((sub << 1) ^ (sub >> 31)).astype(np.uint32)
            maxv = int(u.max())
            if maxv < 256:
                raw = u.astype(np.uint8).tobytes()
                width = 1
            elif maxv < 65536:
                a = u.astype(np.uint16)
                raw = np.concatenate(((a & 0xFF).astype(np.uint8), (a >> 8).astype(np.uint8))).tobytes()
                width = 2
            else:
                raw = np.concatenate([((u >> s) & 0xFF).astype(np.uint8) for s in (0, 8, 16, 24)]).tobytes()
                width = 4
    if backend == "zstd":
        if zstandard is None:
            raise RuntimeError("zstandard is not installed")
        payload = zstandard.ZstdCompressor(level=level).compress(raw)
        backend_id = 1
    elif backend == "zlib":
        payload = zlib.compress(raw, level=level)
        backend_id = 0
    else:
        raise ValueError(f"Unknown DCT3D backend: {backend}")
    header = DCT_HEADER_STRUCT.pack(b"DCT3", n, bs, width, backend_id, int(interp_order), k_nz, float(step))
    return header + payload


def encode_dct3d(
    volume: np.ndarray, bs: int, step: float, backend: str, interp_order: int = 1, level: int = 6
) -> bytes:
    ct, _, n = _dct_forward_blocks(volume, bs)
    return _dct_pack_from_coeffs(ct, n, bs, step, backend, interp_order, level=level)


def decode_dct3d(blob: bytes) -> tuple[np.ndarray, int]:
    magic, n, bs, width, backend_id, interp_order, k_nz, step = DCT_HEADER_STRUCT.unpack_from(blob, 0)
    if magic != b"DCT3":
        raise ValueError("Invalid DCT3 header")
    payload = blob[DCT_HEADER_STRUCT.size :]
    if backend_id == 1:
        if zstandard is None:
            raise RuntimeError("zstandard is required to decode this DCT3D stream")
        raw = zstandard.ZstdDecompressor().decompress(payload)
    elif backend_id == 0:
        raw = zlib.decompress(payload)
    else:
        raise ValueError(f"Unknown DCT3D backend id: {backend_id}")
    padded = ((n + bs - 1) // bs) * bs
    g = padded // bs
    n_blocks = g**3
    ct = np.zeros((bs**3, n_blocks), dtype=np.float32)
    if k_nz > 0:
        planes = np.frombuffer(raw, dtype=np.uint8).reshape(width, k_nz, n_blocks)
        u = np.zeros((k_nz, n_blocks), dtype=np.uint32)
        for idx_b in range(width):
            u |= planes[idx_b].astype(np.uint32) << (8 * idx_b)
        q = ((u >> 1).astype(np.int32)) ^ (-(u & 1).astype(np.int32))
        ct[:k_nz] = q.astype(np.float32) * np.float32(step)
    _, inv = _get_freq_order(bs)
    blocks = ct.T[:, inv].reshape(g, g, g, bs, bs, bs)
    vol = idctn(blocks, type=2, axes=(-3, -2, -1), norm="ortho")
    vol = vol.transpose(0, 3, 1, 4, 2, 5).reshape(padded, padded, padded)[:n, :n, :n]
    return np.ascontiguousarray(vol, dtype=np.float32), int(interp_order)


def decode_codec_blob(codec_name: str, blob: bytes) -> tuple[np.ndarray, int]:
    if codec_name == "zfp":
        return decode_zfp(blob)
    if codec_name == "sz3":
        return decode_sz3(blob)
    if codec_name == "dct3d":
        return decode_dct3d(blob)
    raise ValueError(f"Unknown grid codec: {codec_name}")


# --- Per-codec tolerance/parameter search ---


def _bsearch_log_param(
    encode_fn,
    budget: int,
    lo: float,
    hi: float,
    steps: int = 10,
    init: float | None = None,
    target_fill: float = 0.985,
):
    """Find smallest positive parameter in [lo, hi] whose blob fits <= budget.

    Uses exponential bracketing from `init` to avoid expensive near-lossless probes
    on large volumes, then log-bisects until `steps` or `target_fill * budget`.
    """
    if init is None:
        init = math.sqrt(lo * hi)
    cur = min(hi, max(lo, init))
    blob = encode_fn(cur)
    best = None
    if len(blob) <= budget:
        best = (blob, cur)
        if len(blob) >= target_fill * budget:
            return best
        # Shrink until we exceed budget or hit lo
        hi_b = cur
        lo_b = cur
        while lo_b > lo:
            nxt = max(lo, lo_b / 8.0)
            b2 = encode_fn(nxt)
            if len(b2) <= budget:
                best = (b2, nxt)
                if len(b2) >= target_fill * budget:
                    return best
                hi_b = nxt
                lo_b = nxt
                if nxt == lo:
                    return best
            else:
                lo_b = nxt
                break
        else:
            return best
    else:
        # Grow until we fit or hit hi
        lo_b = cur
        hi_b = cur
        while hi_b < hi:
            nxt = min(hi, hi_b * 8.0)
            b2 = encode_fn(nxt)
            if len(b2) <= budget:
                best = (b2, nxt)
                if len(b2) >= target_fill * budget:
                    return best
                hi_b = nxt
                break
            lo_b = nxt
            hi_b = nxt
        if best is None:
            return None

    log_lo, log_hi = math.log(lo_b), math.log(hi_b)
    for _ in range(steps):
        mid = math.exp(0.5 * (log_lo + log_hi))
        b_mid = encode_fn(mid)
        if len(b_mid) <= budget:
            best = (b_mid, mid)
            if len(b_mid) >= target_fill * budget:
                break
            log_hi = math.log(mid)
        else:
            log_lo = math.log(mid)
    return best


def _score_decoded(vol: np.ndarray, pts: np.ndarray, truth: np.ndarray, near_mask: np.ndarray) -> dict[int, dict]:
    """Evaluate both trilinear (1) and tricubic (3) on a decoded grid."""
    out = {}
    for order in (1, 3):
        # The spline prefilter is part of decode_seconds. Charge it once,
        # outside the query timer, as for other prepared query objects.
        query = GridInterpolator(vol, order)
        t0 = perf_counter()
        pred = query(pts).numpy()[:, 0]
        query_s = perf_counter() - t0
        err = np.abs(pred.astype(np.float64) - truth.astype(np.float64))
        out[order] = {
            "rms": float(np.sqrt(np.mean(err**2))),
            "near_rms": float(np.sqrt(np.mean(err[near_mask] ** 2))) if near_mask.any() else float("nan"),
            "near_max": float(err[near_mask].max()) if near_mask.any() else float("nan"),
            "max": float(err.max()),
            "query_seconds": float(query_s),
        }
    return out


def search_zfp(
    get_grid,
    pts: np.ndarray,
    truth: np.ndarray,
    near_mask: np.ndarray,
    budget: int,
    grids: tuple[int, ...] = ZFP_GRIDS,
) -> dict | None:
    if zfpy is None:
        return None
    t_search = perf_counter()
    best = None
    for n in grids:
        # Block count sets the fixed-rate budget. Variable-length modes can
        # use less than one byte per block, especially on sparse fields.
        blocks = ((n + 3) // 4) ** 3
        vol = get_grid(n)
        candidates: list[tuple[str, float | int, bytes]] = []

        # Mode 1: fixed-accuracy (tolerance)
        res_acc = _bsearch_log_param(
            lambda tol: encode_zfp(vol, "accuracy", tol, 1),
            budget,
            lo=1e-7,
            hi=4.0,
            steps=10,
            init=1e-3 if n >= 48 else 1e-5,
        )
        if res_acc is not None:
            candidates.append(("accuracy", float(res_acc[1]), res_acc[0]))

        # Mode 2: fixed-precision (integer precision 1..32, binary search for largest that fits)
        lo_p, hi_p = 1, 32
        best_p = None
        while lo_p <= hi_p:
            mid_p = (lo_p + hi_p) // 2
            blob = encode_zfp(vol, "precision", mid_p, 1)
            if len(blob) <= budget:
                best_p = (mid_p, blob)
                lo_p = mid_p + 1
            else:
                hi_p = mid_p - 1
        if best_p is not None:
            candidates.append(("precision", int(best_p[0]), best_p[1]))

        # Mode 3: fixed-rate, only when >= 1.0 bits/value (low rates can crash zfpy C bindings)
        max_rate = ((budget - ZFP_HEADER_STRUCT.size - 64) * 8.0) / (blocks * 64)
        if max_rate >= 1.0:
            rate = min(32.0, max_rate)
            blob = encode_zfp(vol, "rate", rate, 1)
            while len(blob) > budget and rate > 1.0:
                rate = max(1.0, rate * 0.95)
                blob = encode_zfp(vol, "rate", rate, 1)
            if len(blob) <= budget:
                candidates.append(("rate", float(rate), blob))

        for mode, param, blob in candidates:
            dec, _ = decode_zfp(blob)
            scores = _score_decoded(dec, pts, truth, near_mask)
            for order, sc in scores.items():
                if best is None or sc["rms"] < best["rms"]:
                    final_blob = ZFP_HEADER_STRUCT.pack(b"ZFP1", order) + blob[ZFP_HEADER_STRUCT.size :]
                    best = {
                        **sc,
                        "bytes": len(final_blob),
                        "n": n,
                        "mode": mode,
                        "param": param,
                        "interp": "tricubic" if order == 3 else "trilinear",
                        "interp_order": order,
                        "fit_labels": int(n**3),
                        "_blob": final_blob,
                    }
    if best is None:
        return None
    best["search_seconds"] = float(perf_counter() - t_search)
    # Time single compress & decode of the winning configuration
    vol = get_grid(best["n"])
    t0 = perf_counter()
    win_blob = encode_zfp(vol, best["mode"], best["param"], best["interp_order"])
    best["compress_seconds"] = float(perf_counter() - t0)
    t0 = perf_counter()
    dec, order = decode_zfp(win_blob)
    if order == 3:
        _ = spline_filter(dec, order=3, mode="nearest", output=np.float32)
    best["decode_seconds"] = float(perf_counter() - t0)
    return best


def search_sz3(
    get_grid,
    pts: np.ndarray,
    truth: np.ndarray,
    near_mask: np.ndarray,
    budget: int,
    grids: tuple[int, ...] = SZ3_GRIDS,
) -> dict | None:
    if pysz is None:
        return None
    t_search = perf_counter()
    best = None
    for n in grids:
        vol = get_grid(n)
        for algo_name in ("INTERP", "INTERP_LORENZO"):
            res = _bsearch_log_param(
                lambda tol, a=algo_name: encode_sz3(vol, a, tol, 1),
                budget,
                lo=1e-7,
                hi=4.0,
                steps=9,
                init=1e-4 if n >= 129 else 1e-5,
            )
            if res is None:
                continue
            blob, tol = res
            dec, _ = decode_sz3(blob)
            scores = _score_decoded(dec, pts, truth, near_mask)
            for order, sc in scores.items():
                if best is None or sc["rms"] < best["rms"]:
                    final_blob = SZ3_HEADER_STRUCT.pack(b"SZ31", n, 0, order) + blob[SZ3_HEADER_STRUCT.size :]
                    best = {
                        **sc,
                        "bytes": len(final_blob),
                        "n": n,
                        "mode": algo_name,
                        "param": float(tol),
                        "interp": "tricubic" if order == 3 else "trilinear",
                        "interp_order": order,
                        "fit_labels": int(n**3),
                        "_blob": final_blob,
                    }
    if best is None:
        return None
    best["search_seconds"] = float(perf_counter() - t_search)
    vol = get_grid(best["n"])
    t0 = perf_counter()
    win_blob = encode_sz3(vol, best["mode"], best["param"], best["interp_order"])
    best["compress_seconds"] = float(perf_counter() - t0)
    t0 = perf_counter()
    dec, order = decode_sz3(win_blob)
    if order == 3:
        _ = spline_filter(dec, order=3, mode="nearest", output=np.float32)
    best["decode_seconds"] = float(perf_counter() - t0)
    return best


def search_dct3d(
    get_grid,
    pts: np.ndarray,
    truth: np.ndarray,
    near_mask: np.ndarray,
    budget: int,
    grids: tuple[int, ...] = DCT_GRIDS,
) -> dict | None:
    t_search = perf_counter()
    backends = ["zstd"] if zstandard is not None else ["zlib"]
    best = None
    for n in grids:
        vol = get_grid(n)
        block_sizes = (8, 16) if n >= 32 else (8,)
        for bs in block_sizes:
            ct, _, nn = _dct_forward_blocks(vol, bs)
            row_max = np.abs(ct).max(axis=1)
            for backend in backends:
                lvl = 3 if backend == "zstd" else 6
                res = _bsearch_log_param(
                    lambda st, c=ct, b=backend, lv=lvl, rm=row_max: _dct_pack_from_coeffs(
                        c, nn, bs, st, b, 1, level=lv, row_max=rm
                    ),
                    budget,
                    lo=1e-6,
                    hi=8.0,
                    steps=9,
                    init=2e-3 if n >= 128 else 1e-4,
                )
                if res is None:
                    continue
                blob, step = res
                dec, _ = decode_dct3d(blob)
                scores = _score_decoded(dec, pts, truth, near_mask)
                for order, sc in scores.items():
                    if best is None or sc["rms"] < best["rms"]:
                        magic, n2, bs2, width, backend_id, _, k_nz, st2 = DCT_HEADER_STRUCT.unpack_from(blob, 0)
                        final_blob = (
                            DCT_HEADER_STRUCT.pack(magic, n2, bs2, width, backend_id, order, k_nz, st2)
                            + blob[DCT_HEADER_STRUCT.size :]
                        )
                        best = {
                            **sc,
                            "bytes": len(final_blob),
                            "n": n,
                            "mode": f"b{bs}_{backend}",
                            "param": float(step),
                            "bs": bs,
                            "backend": backend,
                            "level": lvl,
                            "interp": "tricubic" if order == 3 else "trilinear",
                            "interp_order": order,
                            "fit_labels": int(n**3),
                            "_blob": final_blob,
                        }
            del ct
    if best is None:
        return None
    best["search_seconds"] = float(perf_counter() - t_search)
    vol = get_grid(best["n"])
    t0 = perf_counter()
    win_blob = encode_dct3d(
        vol, best["bs"], best["param"], best["backend"], best["interp_order"], level=best["level"]
    )
    best["compress_seconds"] = float(perf_counter() - t0)
    t0 = perf_counter()
    dec, order = decode_dct3d(win_blob)
    if order == 3:
        _ = spline_filter(dec, order=3, mode="nearest", output=np.float32)
    best["decode_seconds"] = float(perf_counter() - t0)
    return best


def evaluate_shape(g: dict, methods: list[str], budget: int, n_points: int) -> dict[str, dict]:
    """Run requested methods on one shape and return metrics keyed by method."""
    gen = torch.Generator().manual_seed(g["eval_seed"])
    p = torch.rand(n_points, 3, generator=gen) * 2 - 1
    truth_t = Source(g)(p)
    truth = truth_t.numpy()[:, 0]
    pts = p.numpy()
    near_mask = np.abs(truth) < 0.05

    grid_cache: dict[int, tuple[np.ndarray, float]] = {}

    def get_grid(n: int) -> np.ndarray:
        if n not in grid_cache:
            # Keep memory bounded: evict grids >= 192 before allocating another large one
            if n >= 192:
                for old_n in [k for k in list(grid_cache) if k >= 192]:
                    del grid_cache[old_n]
                gc.collect()
            t0 = perf_counter()
            vol = sample_grid(Source(g), n)
            grid_cache[n] = (vol, perf_counter() - t0)
        return grid_cache[n][0]

    results: dict[str, dict] = {}
    for method in methods:
        if method in ("chebyshev", "adaptive"):
            labels = Source(g)
            t0 = perf_counter()
            model = fit(method, labels, budget, 0)
            build_s = perf_counter() - t0
            t0 = perf_counter()
            pred = model.query(p).numpy()[:, 0]
            query_s = perf_counter() - t0
            err = np.abs(pred.astype(np.float64) - truth.astype(np.float64))
            results[method] = {
                "rms": float(np.sqrt(np.mean(err**2))),
                "near_rms": float(np.sqrt(np.mean(err[near_mask] ** 2))) if near_mask.any() else float("nan"),
                "near_max": float(err[near_mask].max()) if near_mask.any() else float("nan"),
                "max": float(err.max()),
                "bytes": int(model.storage()["total_bytes"]),
                "fit_labels": int(labels.count),
                "build_seconds": float(build_s),
                "query_seconds": float(query_s),
            }
        elif method == "zfp":
            res = search_zfp(get_grid, pts, truth, near_mask, budget)
            if res is not None:
                res.pop("_blob", None)
                sample_s = grid_cache[res["n"]][1] if res["n"] in grid_cache else 0.0
                res["sample_seconds"] = float(sample_s)
                res["build_seconds"] = float(sample_s + res["compress_seconds"])
                results[method] = res
        elif method == "sz3":
            res = search_sz3(get_grid, pts, truth, near_mask, budget)
            if res is not None:
                res.pop("_blob", None)
                sample_s = grid_cache[res["n"]][1] if res["n"] in grid_cache else 0.0
                res["sample_seconds"] = float(sample_s)
                res["build_seconds"] = float(sample_s + res["compress_seconds"])
                results[method] = res
        elif method == "dct3d":
            res = search_dct3d(get_grid, pts, truth, near_mask, budget)
            if res is not None:
                res.pop("_blob", None)
                sample_s = grid_cache[res["n"]][1] if res["n"] in grid_cache else 0.0
                res["sample_seconds"] = float(sample_s)
                res["build_seconds"] = float(sample_s + res["compress_seconds"])
                results[method] = res
    grid_cache.clear()
    gc.collect()
    return results


def load_rows(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.glob("codecs-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _check_panel(rows: list[dict]) -> None:
    """Do not pool budgets, sample counts, duplicates or unpaired shapes."""
    panels = {}
    settings = {(r["budget"], r.get("eval_points")) for r in rows}
    if len(settings) > 1:
        raise ValueError("mixed budgets or evaluation counts: report each run separately")
    for r in rows:
        shapes = panels.setdefault(r["method"], set())
        shape = (r["seed"], r["family"])
        if shape in shapes:
            raise ValueError(f"duplicate result for {shape} and {r['method']}")
        shapes.add(shape)
    if len({frozenset(shapes) for shapes in panels.values()}) > 1:
        raise ValueError("methods cover different shapes: complete the comparison before reporting")


def summarize(directory: Path) -> None:
    rows = load_rows(directory)
    if not rows:
        print(f"No results found in {directory}")
        return
    _check_panel(rows)
    methods_present = [m for m in ALL_METHODS if any(r["method"] == m for r in rows)]
    by_family: dict[str, dict[str, list[dict]]] = {}
    by_method: dict[str, list[dict]] = {}
    for r in rows:
        by_family.setdefault(r["family"], {}).setdefault(r["method"], []).append(r)
        by_method.setdefault(r["method"], []).append(r)

    print("Note: grid codecs (zfp, sz3, dct3d) use per-shape oracle selection of n, mode,")
    print("tolerance and trilinear/tricubic interpolation by RMS error, favouring the baselines.\n")

    print("Overall summary across all evaluated shapes (geometric mean of errors, median bytes/time):")
    header = (
        f"{'Method':10s} | {'N':>3s} | {'GeoRMS':>9s} | {'GeoNear':>9s} | {'GeoMax':>9s} | "
        f"{'MedBytes':>8s} | {'MedBuild':>8s} | {'MedSrch':>8s} | {'MedQry':>7s}"
    )
    print(header)
    print("-" * len(header))
    for m in methods_present:
        rs = by_method[m]
        g_rms = float(np.exp(np.mean(np.log([x["rms"] for x in rs]))))
        near_vals = [x["near_rms"] for x in rs if not math.isnan(x["near_rms"])]
        g_near = float(np.exp(np.mean(np.log(near_vals)))) if near_vals else float("nan")
        g_max = float(np.exp(np.mean(np.log([x["max"] for x in rs]))))
        med_b = int(np.median([x["bytes"] for x in rs]))
        med_t = float(np.median([x["build_seconds"] for x in rs]))
        srch = [x.get("search_seconds", x["build_seconds"]) for x in rs]
        med_s = float(np.median(srch))
        med_q = float(np.median([x["query_seconds"] for x in rs]))
        print(
            f"{m:10s} | {len(rs):3d} | {g_rms:9.3e} | {g_near:9.3e} | {g_max:9.3e} | "
            f"{med_b:8d} | {med_t:7.2f}s | {med_s:7.2f}s | {med_q*1e3:5.1f}ms"
        )

    print("\nBy family (mean RMS / mean near-surface RMS / max error across seeds):")
    fam_order = [f for f in DEFAULT_FAMILIES if f in by_family] + [
        f for f in sorted(by_family) if f not in DEFAULT_FAMILIES
    ]
    for fam in fam_order:
        print(f"\n[{fam}]")
        for m in methods_present:
            rs = by_family[fam].get(m, [])
            if not rs:
                continue
            m_rms = float(np.mean([x["rms"] for x in rs]))
            m_near = float(np.mean([x["near_rms"] for x in rs]))
            m_max = float(np.max([x["max"] for x in rs]))
            med_b = int(np.median([x["bytes"] for x in rs]))
            med_t = float(np.median([x["build_seconds"] for x in rs]))
            extra = ""
            if "n" in rs[0]:
                ns = sorted({x["n"] for x in rs})
                modes = sorted({x["mode"] for x in rs})
                interps = sorted({x["interp"] for x in rs})
                extra = f" | n={ns} modes={modes} interp={interps}"
            print(
                f"  {m:10s} n={len(rs)} rms={m_rms:.3e} near={m_near:.3e} max={m_max:.3e} "
                f"bytes={med_b:5d} build={med_t:5.2f}s{extra}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=("run", "report"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--budget", type=int, default=65536)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES))
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(ALL_METHODS))
    parser.add_argument("--points", type=int, default=50000)
    args = parser.parse_args(argv)

    if args.action == "report":
        summarize(args.directory)
        return

    torch.set_num_threads(1)
    avail = available_codecs()
    active_methods = []
    for m in args.methods:
        if avail.get(m, False):
            active_methods.append(m)
        else:
            print(f"Skipping {m}: optional package not installed", flush=True)

    args.directory.mkdir(parents=True, exist_ok=True)
    out_path = args.directory / "codecs-0of1.jsonl"
    previous = load_rows(args.directory)
    if any(r["budget"] != args.budget or r.get("eval_points") != args.points for r in previous):
        raise ValueError("budget or evaluation count differs or is unknown: use a fresh directory")
    done = {(r["seed"], r["family"], r["method"], r["budget"]) for r in previous}

    with torch.no_grad(), out_path.open("a", encoding="utf-8") as stream:
        for family in args.families:
            for seed in args.seeds:
                todo = [m for m in active_methods if (seed, family, m, args.budget) not in done]
                if not todo:
                    continue
                g = geometry(seed, family, 0)
                res_map = evaluate_shape(g, todo, args.budget, args.points)
                for m, metrics in res_map.items():
                    row = {
                        "seed": seed,
                        "family": family,
                        "budget": args.budget,
                        "eval_points": args.points,
                        "method": m,
                        "width": g.get("width"),
                        **metrics,
                    }
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    done.add((seed, family, m, args.budget))
                summary_line = ", ".join(
                    f"{m}={res_map[m]['rms']:.2e}" for m in todo if m in res_map
                )
                print(f"[{family:12s} seed={seed}] {summary_line}", flush=True)


if __name__ == "__main__":
    main()
