"""Pack a triangle mesh (.ply or .obj) into a byte-budgeted adaptive Chebyshev (.ngf) file.

    python -m neural_geometry.pack mesh.ply out.ngf --bytes 65536
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

from . import adaptive_chebyshev as ac
from .mesh_sdf import (
    GridSDF,
    check_watertight,
    exact_sdf_grid,
    largest_component,
    load_mesh,
    normalize_mesh,
    repair_holes,
)

NGF_MAGIC = b"NGF1"
NGF_HEADER = struct.Struct("<4sffffI")  # magic, cx, cy, cz, scale, header_crc32 (24 bytes)


def wrap_ngf(blob: bytes, center: np.ndarray, scale: float) -> bytes:
    """Wrap a raw adaptive Chebyshev blob with a CRC-checked NGF1 world-transform header."""
    cx, cy, cz = (float(v) for v in center)
    sc = float(scale)
    if not (all(math.isfinite(v) for v in (cx, cy, cz, sc)) and sc > 0.0):
        raise ValueError("Invalid normalization transform")
    body = struct.pack("<4sffff", NGF_MAGIC, cx, cy, cz, sc)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc) + blob


def unwrap_ngf(data: bytes) -> tuple[bytes, np.ndarray, float]:
    """Read either an NGF1-wrapped file or a raw 0xAC adaptive Chebyshev blob.

    Returns (adaptive_blob, center, scale) where world = local / scale + center.
    """
    if len(data) >= NGF_HEADER.size and data[:4] == NGF_MAGIC:
        magic, cx, cy, cz, scale, crc = NGF_HEADER.unpack_from(data, 0)
        if magic != NGF_MAGIC:
            raise ValueError("Invalid NGF1 magic")
        expected = zlib.crc32(data[:20]) & 0xFFFFFFFF
        if crc != expected:
            raise ValueError("NGF1 header checksum mismatch")
        if not (all(math.isfinite(v) for v in (cx, cy, cz, scale)) and scale > 0.0):
            raise ValueError("Invalid NGF1 transform values")
        return data[NGF_HEADER.size :], np.array([cx, cy, cz], dtype=np.float64), float(scale)
    if len(data) >= 1 and data[0] == ac.MAGIC:
        return data, np.zeros(3, dtype=np.float64), 1.0
    raise ValueError("Unrecognized .ngf file header")


def pack_mesh(
    mesh_path: str | Path,
    out_path: str | Path,
    *,
    budget_bytes: int = 65536,
    grid_resolution: int = 257,
    bound: float = 0.9,
    repair: bool = True,
    keep_largest: bool = False,
    raw: bool = False,
) -> dict:
    """Convert a triangle mesh into a byte-budgeted .ngf adaptive Chebyshev field."""
    if budget_bytes <= (0 if raw else NGF_HEADER.size):
        raise ValueError("Byte budget is too small")
    if grid_resolution < 9:
        raise ValueError("Grid resolution must be at least 9")
    if not (0.1 <= bound < 1.0):
        raise ValueError("Normalization bound must lie in [0.1, 1.0)")

    verts, faces = load_mesh(mesh_path)
    verts, center, scale = normalize_mesh(verts, bound=bound)
    topo = check_watertight(verts, faces)
    repaired = {"holes_filled": 0, "added_faces": 0}
    if not topo["watertight"] and repair:
        verts, faces, repaired = repair_holes(verts, faces)
    if keep_largest:
        verts, faces, _ = largest_component(verts, faces)
    final_topo = check_watertight(verts, faces)
    if not final_topo["watertight"]:
        raise ValueError(
            f"Mesh is not watertight (boundary_edges={final_topo['boundary_edges']}, "
            f"nonmanifold_edges={final_topo['nonmanifold_edges']}, "
            f"inconsistent_edges={final_topo['inconsistent_edges']})"
        )

    grid = exact_sdf_grid(verts, faces, n=grid_resolution)
    source = GridSDF(grid, order=3)

    payload_budget = budget_bytes if raw else budget_bytes - NGF_HEADER.size
    blob = ac.compress(source, payload_budget)
    if blob is None:
        raise ValueError(f"Could not fit adaptive field into {budget_bytes} bytes")

    packed = blob if raw else wrap_ngf(blob, center, scale)
    if len(packed) > budget_bytes:
        raise ValueError(f"Encoded output ({len(packed)} bytes) exceeds budget ({budget_bytes} bytes)")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(packed)

    field = ac.AdaptiveField(blob)
    return {
        "bytes": len(packed),
        "payload_bytes": len(blob),
        "leaves": int(field.leaves),
        "degree": int(field.degree),
        "fit_labels": int(source.count),
        "holes_filled": int(repaired["holes_filled"]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mesh", type=Path, help="Input triangle mesh (.ply or .obj)")
    parser.add_argument("out", type=Path, help="Output adaptive field file (.ngf)")
    parser.add_argument("--bytes", dest="budget_bytes", type=int, default=65536, help="Maximum output size in bytes")
    parser.add_argument("--grid", type=int, default=257, help="Exact reference SDF grid resolution (default: 257)")
    parser.add_argument("--bound", type=float, default=0.9, help="Normalized extent inside [-1, 1]^3 (default: 0.9)")
    parser.add_argument("--no-repair", action="store_true", help="Do not cap simple boundary loops")
    parser.add_argument("--keep-largest", action="store_true", help="Keep only the largest connected component")
    parser.add_argument("--raw", action="store_true", help="Write raw 0xAC adaptive blob without NGF1 transform header")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    try:
        info = pack_mesh(
            args.mesh,
            args.out,
            budget_bytes=args.budget_bytes,
            grid_resolution=args.grid,
            bound=args.bound,
            repair=not args.no_repair,
            keep_largest=args.keep_largest,
            raw=args.raw,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Packed {args.mesh} -> {args.out}: {info['bytes']} bytes "
        f"(degree {info['degree']}, {info['leaves']} leaves, {info['fit_labels']} labels)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
