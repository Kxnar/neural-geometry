"""Render a 4-panel offline sphere-traced comparison of a real 3D scan at 64 KiB.

    python -m scripts.plot_scan docs/images/real-scan.png --data-dir runs/meshes --mesh armadillo

Panels (left to right, identical camera and lighting):
1. Reference scan (257^3 exact signed distance grid, tricubic)
2. Global Chebyshev interpolant (64 KiB)
3. Best off-the-shelf grid codec from Stage 1 (SZ3, 64 KiB)
4. Adaptive Chebyshev format (64 KiB)
"""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_geometry.adaptive_chebyshev import AdaptiveField
from neural_geometry.chebyshev import ChebyshevField
from neural_geometry.mesh_sdf import GridSDF
from scripts.compare_codecs import GridInterpolator, decode_sz3

INK = "#191919"
MUTED = "#666666"
BORDER = "#d0d0d0"

# Camera presets (eye, target, up, fov_deg) for normalized [-0.9, 0.9]^3 scans.
CAMERAS = {
    "armadillo": (
        np.array([0.62, 0.34, -2.98], dtype=np.float64),
        np.array([0.02, -0.02, 0.00], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        42.0,
    ),
    "bunny": (
        np.array([-0.55, 0.50, 2.50], dtype=np.float64),
        np.array([-0.03, 0.02, 0.00], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        40.0,
    ),
    "dragon": (
        np.array([0.55, 0.50, 2.35], dtype=np.float64),
        np.array([0.00, -0.02, 0.00], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        40.0,
    ),
}


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


@torch.no_grad()
def eval_field(query_fn, pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(len(pts), dtype=np.float32)
    for start in range(0, len(pts), 65536):
        stop = min(start + 65536, len(pts))
        t = torch.from_numpy(np.ascontiguousarray(pts[start:stop], dtype=np.float32))
        out[start:stop] = query_fn(t).numpy()[:, 0]
    return out


def ray_box_intersect(origin: np.ndarray, dirs: np.ndarray, bound: float = 0.98) -> tuple[np.ndarray, np.ndarray]:
    inv_d = 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1e-12)
    t0 = (-bound - origin) * inv_d
    t1 = (bound - origin) * inv_d
    tmin = np.maximum(np.minimum(t0, t1).max(axis=1), 0.0)
    tmax = np.minimum(np.maximum(t0, t1).min(axis=1), 10.0)
    return tmin, tmax


def sphere_trace(
    query_fn,
    width: int,
    height: int,
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray,
    fov_deg: float = 40.0,
    max_steps: int = 120,
    step_scale: float = 0.72,
    eps_hit: float = 3e-4,
    normal_eps: float = 2.0e-3,
    bg_color: tuple[float, float, float] = (0.98, 0.985, 0.99),
) -> np.ndarray:
    """Offline sphere tracer with bisection refinement, central normals, and 5-tap SDF AO."""
    forward = _normalize(target - eye)
    right = _normalize(np.cross(forward, up))
    cam_up = _normalize(np.cross(right, forward))

    aspect = width / height
    half_h = np.tan(np.deg2rad(fov_deg * 0.5))
    half_w = half_h * aspect

    u = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    v = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0
    uu, vv = np.meshgrid(u, v)
    dirs = _normalize(
        forward[None, :]
        + (uu.ravel() * half_w)[:, None] * right[None, :]
        + (vv.ravel() * half_h)[:, None] * cam_up[None, :]
    )

    n_rays = len(dirs)
    tmin, tmax = ray_box_intersect(eye, dirs, bound=0.97)
    active = np.flatnonzero(tmax > tmin)

    t_cur = tmin[active].copy()
    t_prev = t_cur.copy()
    t_max_a = tmax[active].copy()
    hit_idx = []
    hit_t_lo = []
    hit_t_hi = []
    hit_exact_idx = []
    hit_exact_t = []

    for _ in range(max_steps):
        if len(active) == 0:
            break
        pts = eye[None, :] + t_cur[:, None] * dirs[active]
        d = eval_field(query_fn, pts)

        # Crossed inside the surface -> bracket for bisection
        crossed = d < 0.0
        if crossed.any():
            hit_idx.append(active[crossed])
            hit_t_lo.append(t_prev[crossed])
            hit_t_hi.append(t_cur[crossed])

        # Already within hit tolerance on the outside
        close = (~crossed) & (d < eps_hit)
        if close.any():
            hit_exact_idx.append(active[close])
            hit_exact_t.append(t_cur[close])

        still = (~crossed) & (~close)
        if not still.any():
            break
        active = active[still]
        t_prev = t_cur[still]
        t_max_a = t_max_a[still]
        step = np.maximum(d[still] * step_scale, eps_hit * 1.5)
        t_cur = t_prev + step
        inside_box = t_cur <= t_max_a
        active = active[inside_box]
        t_prev = t_prev[inside_box]
        t_cur = t_cur[inside_box]
        t_max_a = t_max_a[inside_box]

    # Refine bracketed crossings with 8 steps of bisection
    final_idx_parts = list(hit_exact_idx)
    final_t_parts = list(hit_exact_t)
    if hit_idx:
        b_idx = np.concatenate(hit_idx)
        lo = np.concatenate(hit_t_lo)
        hi = np.concatenate(hit_t_hi)
        b_dirs = dirs[b_idx]
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            dm = eval_field(query_fn, eye[None, :] + mid[:, None] * b_dirs)
            inside = dm < 0.0
            hi = np.where(inside, mid, hi)
            lo = np.where(inside, lo, mid)
        final_idx_parts.append(b_idx)
        final_t_parts.append(0.5 * (lo + hi))

    img = np.empty((n_rays, 3), dtype=np.float32)
    img[:] = bg_color
    if not final_idx_parts:
        return img.reshape(height, width, 3)

    h_idx = np.concatenate(final_idx_parts)
    h_t = np.concatenate(final_t_parts)
    h_pts = eye[None, :] + h_t[:, None] * dirs[h_idx]

    # Central-difference normals directly from the field
    e = normal_eps
    grad = np.empty((len(h_pts), 3), dtype=np.float64)
    for axis in range(3):
        p_plus = h_pts.copy()
        p_minus = h_pts.copy()
        p_plus[:, axis] += e
        p_minus[:, axis] -= e
        grad[:, axis] = eval_field(query_fn, p_plus) - eval_field(query_fn, p_minus)
    normals = _normalize(grad)

    # 5-tap SDF ambient occlusion along surface normal
    ao = np.ones(len(h_pts), dtype=np.float64)
    ao_weight = 0.55
    for k, dist in enumerate((0.012, 0.028, 0.055, 0.10, 0.17)):
        sample_p = np.clip(h_pts + dist * normals, -0.99, 0.99)
        sd = eval_field(query_fn, sample_p).astype(np.float64)
        ao -= (ao_weight / (2.0**k)) * np.clip((dist - sd) / dist, 0.0, 1.0)
    ao = np.clip(ao, 0.22, 1.0)

    # 3-point studio lighting in camera-relative world coordinates
    view = -dirs[h_idx]
    l_key = _normalize(0.55 * right + 0.72 * cam_up - 0.65 * forward)
    l_fill = _normalize(-0.78 * right + 0.25 * cam_up - 0.45 * forward)
    l_rim = _normalize(-0.25 * right + 0.68 * cam_up + 0.70 * forward)

    ndotl_key = np.clip(np.sum(normals * l_key[None, :], axis=1), 0.0, 1.0)
    ndotl_fill = np.clip(np.sum(normals * l_fill[None, :], axis=1), 0.0, 1.0)
    ndotl_rim = np.clip(np.sum(normals * l_rim[None, :], axis=1), 0.0, 1.0)

    half_key = _normalize(l_key[None, :] + view)
    spec = np.clip(np.sum(normals * half_key, axis=1), 0.0, 1.0) ** 36.0

    # Cool ceramic blue-slate albedo matching repository visual language
    albedo = np.array([0.46, 0.66, 0.86], dtype=np.float64)
    key_col = np.array([1.02, 0.99, 0.95], dtype=np.float64)
    fill_col = np.array([0.74, 0.84, 0.98], dtype=np.float64)
    rim_col = np.array([0.92, 0.96, 1.00], dtype=np.float64)
    amb_col = np.array([0.24, 0.27, 0.32], dtype=np.float64)

    color = (
        albedo[None, :]
        * (
            amb_col[None, :] * ao[:, None]
            + 0.88 * ndotl_key[:, None] * key_col[None, :] * (0.40 + 0.60 * ao[:, None])
            + 0.34 * ndotl_fill[:, None] * fill_col[None, :] * ao[:, None]
            + 0.24 * ndotl_rim[:, None] * rim_col[None, :] * ao[:, None]
        )
        + 0.22 * spec[:, None] * key_col[None, :] * ao[:, None]
    )
    # Soft gamma curve (sRGB-like)
    color = np.clip(color, 0.0, 1.0) ** (1.0 / 2.2)
    img[h_idx] = color.astype(np.float32)
    return img.reshape(height, width, 3)


def render_ssaa(query_fn, size: int, eye, target, up, fov_deg: float, ssaa: int = 2) -> np.ndarray:
    hi = sphere_trace(query_fn, size * ssaa, size * ssaa, eye, target, up, fov_deg=fov_deg)
    if ssaa == 1:
        return hi
    return hi.reshape(size, ssaa, size, ssaa, 3).mean(axis=(1, 3))


def load_panels(data_dir: Path, mesh: str) -> tuple[list[tuple[str, str, object]], dict]:
    mesh_dir = data_dir / mesh
    grid_ref = np.load(mesh_dir / "ref_257.npy")
    ref_field = GridSDF(grid_ref, order=3)

    cheb_coeff = np.load(mesh_dir / "chebyshev_64k_coeff.npy")
    cheb_field = ChebyshevField(cheb_coeff)

    sz3_blob = (mesh_dir / "sz3_64k.bin").read_bytes()
    sz3_vol, sz3_order = decode_sz3(sz3_blob)
    sz3_field = GridInterpolator(sz3_vol, sz3_order)

    ada_blob = (mesh_dir / "adaptive_64k.ngf").read_bytes()
    ada_field = AdaptiveField(ada_blob)

    stats = {}
    results_path = data_dir / "meshes-results.jsonl"
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["mesh"] == mesh and r["budget"] == 65536:
                stats[r["method"]] = r

    def fmt_sub(method: str, fallback_bytes: int) -> str:
        r = stats.get(method)
        if not r:
            return f"{fallback_bytes / 1024:.1f} KiB"
        return f"{r['bytes'] / 1024:.1f} KiB, surf mean {r['surface_mean']:.4f}, p95 {r['surface_p95']:.4f}"

    panels = [
        ("Reference scan", "257³ exact SDF (watertight)", ref_field),
        ("Global Chebyshev", fmt_sub("chebyshev", 62538), cheb_field),
        ("SZ3 (best grid codec)", fmt_sub("sz3", len(sz3_blob)), sz3_field),
        ("Adaptive Chebyshev", fmt_sub("adaptive", len(ada_blob)), ada_field),
    ]
    return panels, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("runs/meshes"))
    parser.add_argument("--mesh", choices=list(CAMERAS), default="armadillo")
    parser.add_argument("--size", type=int, default=360, help="Rendered pixels per panel")
    parser.add_argument("--ssaa", type=int, default=2, help="Supersampling factor (1 or 2)")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    eye, target, up, fov = CAMERAS[args.mesh]
    panels, _ = load_panels(args.data_dir, args.mesh)

    images = []
    for title, subtitle, field in panels:
        print(f"Rendering {args.mesh} / {title} ({args.size}px, ssaa={args.ssaa})...", flush=True)
        images.append((title, subtitle, render_ssaa(field, args.size, eye, target, up, fov, ssaa=args.ssaa)))

    fig, axes = plt.subplots(
        1,
        len(images),
        figsize=(3.15 * len(images), 3.65),
        gridspec_kw={"wspace": 0.07, "left": 0.01, "right": 0.99, "top": 0.84, "bottom": 0.02},
    )
    for ax, (title, subtitle, rgb) in zip(axes, images, strict=True):
        ax.imshow(rgb, interpolation="bilinear")
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(0.9)
        ax.set_title(title, color=INK, fontsize=11.5, loc="left", pad=20)
        ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=8.4, va="bottom")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    pil_img = Image.open(buf).convert("RGB")
    # Save optimized PNG; if > 390 KB, apply mild adaptive palette quantization (256 colors)
    pil_img.save(args.out, format="PNG", optimize=True)
    size_bytes = args.out.stat().st_size
    if size_bytes > 395_000:
        q_img = pil_img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
        q_img.save(args.out, format="PNG", optimize=True)
        size_bytes = args.out.stat().st_size
    print(f"Saved {args.out} ({size_bytes / 1024:.1f} KiB, {pil_img.size[0]}x{pil_img.size[1]})", flush=True)


if __name__ == "__main__":
    main()
