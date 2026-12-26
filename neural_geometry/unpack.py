"""Unpack an adaptive Chebyshev (.ngf) field to a Wavefront OBJ triangle mesh.

    python -m neural_geometry.unpack out.ngf mesh.obj --resolution 257
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from skimage.measure import marching_cubes

from .adaptive_chebyshev import AdaptiveField
from .mesh_sdf import save_obj
from .pack import unwrap_ngf


@torch.no_grad()
def evaluate_volume(field: AdaptiveField, resolution: int) -> np.ndarray:
    """Evaluate an AdaptiveField on a uniform resolution^3 grid in [-1, 1]^3."""
    axis = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    yy, zz = np.meshgrid(axis, axis, indexing="ij")
    yz = np.stack((yy.ravel(), zz.ravel()), axis=1)
    plane_len = len(yz)
    step = max(1, min(4, max(1, 262_144 // max(1, plane_len))))

    vol = np.empty((resolution, resolution, resolution), dtype=np.float32)
    for start in range(0, resolution, step):
        stop = min(start + step, resolution)
        xs = axis[start:stop]
        pts = np.empty((len(xs) * plane_len, 3), dtype=np.float32)
        pts[:, 0] = np.repeat(xs, plane_len)
        pts[:, 1:] = np.tile(yz, (len(xs), 1))
        vals = field(torch.from_numpy(pts)).numpy()[:, 0]
        vol[start:stop] = vals.reshape(len(xs), resolution, resolution)
    return vol


def unpack_mesh(
    ngf_path: str | Path,
    out_path: str | Path,
    *,
    resolution: int = 257,
    level: float = 0.0,
    apply_transform: bool = True,
) -> dict:
    """Extract an isosurface triangle mesh from an .ngf file and write it as .obj."""
    if resolution < 4:
        raise ValueError("Resolution must be at least 4")
    data = Path(ngf_path).read_bytes()
    blob, center, scale = unwrap_ngf(data)
    field = AdaptiveField(blob)
    vol = evaluate_volume(field, resolution)
    if not (float(vol.min()) < level < float(vol.max())):
        raise ValueError(
            f"Isosurface level {level} does not lie inside field range [{vol.min():.4g}, {vol.max():.4g}]"
        )
    spacing = (2.0 / (resolution - 1),) * 3
    verts, faces, _, _ = marching_cubes(vol, level=level, spacing=spacing)
    verts = verts.astype(np.float64) - 1.0
    if apply_transform:
        verts = verts / scale + center
    save_obj(out_path, verts, faces)
    return {
        "vertices": int(len(verts)),
        "faces": int(len(faces)),
        "resolution": int(resolution),
        "bytes": len(data),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("ngf", type=Path, help="Input adaptive field file (.ngf)")
    parser.add_argument("out", type=Path, help="Output Wavefront OBJ mesh (.obj)")
    parser.add_argument("--resolution", type=int, default=257, help="Marching-cubes grid resolution (default: 257)")
    parser.add_argument("--level", type=float, default=0.0, help="Isosurface level (default: 0.0)")
    parser.add_argument(
        "--no-transform",
        action="store_true",
        help="Output vertices in normalized [-1, 1]^3 coordinates instead of restoring NGF1 world transform",
    )
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    try:
        info = unpack_mesh(
            args.ngf,
            args.out,
            resolution=args.resolution,
            level=args.level,
            apply_transform=not args.no_transform,
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Unpacked {args.ngf} -> {args.out}: "
        f"{info['vertices']} vertices, {info['faces']} faces at {info['resolution']}^3"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
