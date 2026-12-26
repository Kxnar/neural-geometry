"""Evaluate global Chebyshev, adaptive Chebyshev, SZ3, and trilinear grids on real 3D scans.

    python -m scripts.compare_meshes prepare runs/meshes
    python -m scripts.compare_meshes run runs/meshes
    python -m scripts.compare_meshes report runs/meshes

Meshes are expected outside the repository (default: ~/.cache/cv-push/neural-geometry/meshes),
each in its own data-only folder without scripts. Meshes are scaled uniformly into
[-0.9, 0.9]^3. The reference signed distance field is tricubic B-spline interpolation
of a 257^3 grid of exact triangle signed distances (computed once with an AABB BVH
and exact +X scanline ray parity, and verified against exact TriangleField queries on
10,000 random points).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from neural_geometry import adaptive_chebyshev as ac
from neural_geometry.baselines import fit
from neural_geometry.mesh_sdf import (
    GridSDF,
    check_watertight,
    exact_sdf_grid,
    largest_component,
    load_mesh,
    mesh_unsigned_distances,
    normalize_mesh,
    repair_holes,
    verify_sdf_grid,
)
from neural_geometry.metrics import mesh_from_volume, mesh_surface_samples
from scripts.compare_codecs import (
    GridInterpolator,
    SZ3_GRIDS,
    decode_sz3,
    sample_grid,
    search_sz3,
)

DEFAULT_MESH_DIR = Path.home() / ".cache" / "cv-push" / "neural-geometry" / "meshes"
BUDGETS = (16384, 65536, 262144)
METHODS = ("trilinear", "chebyshev", "sz3", "adaptive")

MESH_SPECS = {
    "bunny": {
        "rel_path": "bunny/bun_zipper.ply",
        "archive": "bunny/bunny.tar.gz",
        "source_url": "https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz",
        "licence": (
            "Stanford Computer Graphics Laboratory: free for research and scholarly "
            "publications with credit; non-commercial."
        ),
        "keep_largest": False,
        "eval_seed": 20001,
    },
    "armadillo": {
        "rel_path": "armadillo/Armadillo.ply",
        "archive": "armadillo/Armadillo.ply.gz",
        "source_url": "https://graphics.stanford.edu/pub/3Dscanrep/armadillo/Armadillo.ply.gz",
        "licence": (
            "Stanford Computer Graphics Laboratory: free for research and scholarly "
            "publications with credit; non-commercial."
        ),
        "keep_largest": False,
        "eval_seed": 20002,
    },
    "dragon": {
        "rel_path": "dragon/dragon_vrip.ply",
        "archive": "dragon/dragon_recon.tar.gz",
        "source_url": "https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz",
        "licence": (
            "Stanford Computer Graphics Laboratory: free for research and scholarly "
            "publications with credit; non-commercial; respectful renderings only."
        ),
        "keep_largest": True,
        "eval_seed": 20003,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_one(name: str, mesh_dir: Path, out_dir: Path, n: int = 257, verify_points: int = 10000) -> dict:
    spec = MESH_SPECS[name]
    ply_path = mesh_dir / spec["rel_path"]
    arc_path = mesh_dir / spec["archive"]
    if not ply_path.exists():
        raise FileNotFoundError(f"Missing mesh file: {ply_path}")

    mesh_out = out_dir / name
    mesh_out.mkdir(parents=True, exist_ok=True)
    meta_path = mesh_out / "meta.json"
    grid_path = mesh_out / "ref_257.npy"

    if meta_path.exists() and grid_path.exists():
        print(f"[{name}] reusing cached {grid_path}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = perf_counter()
    verts, faces = load_mesh(ply_path)
    verts, center, scale = normalize_mesh(verts, bound=0.9)
    raw_info = check_watertight(verts, faces)

    repair_info = {"holes_filled": 0, "added_faces": 0}
    comp_info = {"components_before": raw_info["components"], "dropped_faces": 0}
    if not raw_info["watertight"]:
        verts, faces, repair_info = repair_holes(verts, faces)
    if spec["keep_largest"]:
        verts, faces, comp_info = largest_component(verts, faces)
    final_info = check_watertight(verts, faces)
    if not final_info["watertight"]:
        raise RuntimeError(f"Mesh {name} is still not watertight after repair: {final_info}")

    t_sdf0 = perf_counter()
    grid = exact_sdf_grid(verts, faces, n=n)
    sdf_s = perf_counter() - t_sdf0
    np.save(grid_path, grid)

    t_ver0 = perf_counter()
    verification = verify_sdf_grid(verts, faces, grid, n_points=verify_points, seed=spec["eval_seed"])
    ver_s = perf_counter() - t_ver0

    meta = {
        "name": name,
        "source_url": spec["source_url"],
        "licence": spec["licence"],
        "ply_file": spec["rel_path"],
        "ply_sha256": sha256_file(ply_path),
        "archive_sha256": sha256_file(arc_path) if arc_path.exists() else None,
        "normalize_center": center.tolist(),
        "normalize_scale": float(scale),
        "raw_topology": raw_info,
        "repair": repair_info,
        "component_filter": comp_info,
        "final_topology": final_info,
        "grid_n": int(n),
        "grid_min": float(grid.min()),
        "grid_max": float(grid.max()),
        "inside_fraction": float((grid < 0).mean()),
        "sdf_build_seconds": float(sdf_s),
        "verify_seconds": float(ver_s),
        "verification": verification,
        "total_prepare_seconds": float(perf_counter() - t0),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[{name}] prepared 257^3 exact SDF in {sdf_s:.1f}s "
        f"(node_max={verification['node_max']:.2e}, tricubic_rms={verification['tricubic']['rms']:.2e}, "
        f"sign_mismatch={verification['tricubic']['sign_mismatch']:.4f})",
        flush=True,
    )
    del grid
    gc.collect()
    return meta


def eval_field_on_grid(query_fn, n: int) -> np.ndarray:
    """Evaluate a field query callable on a uniform n^3 grid in [-1, 1]^3."""
    if hasattr(query_fn, "evaluate_grid"):
        axis = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        return np.asarray(query_fn.evaluate_grid(axis, axis, axis), dtype=np.float32)
    return sample_grid(query_fn, n)


def surface_distance_vs_ref(
    v_ref: np.ndarray,
    f_ref: np.ndarray,
    ref_pts: np.ndarray,
    vol_pred: np.ndarray,
    n_samples: int = 100_000,
    seed: int = 0,
) -> dict:
    """Two-sided mean, 95th-percentile, and max point-to-triangle distance between extracted surfaces."""
    v_pred, f_pred = mesh_from_volume(vol_pred)
    if len(f_pred) == 0:
        return {
            "pred_faces": 0,
            "surface_mean": float("nan"),
            "surface_p95": float("nan"),
            "surface_p95_maxdir": float("nan"),
            "surface_max": float("nan"),
        }
    rng = np.random.default_rng(seed)
    pred_pts = mesh_surface_samples(v_pred, f_pred, n_samples, rng)
    d_pr = mesh_unsigned_distances(v_ref, f_ref, pred_pts)
    d_rp = mesh_unsigned_distances(v_pred, f_pred, ref_pts)
    both = np.concatenate((d_rp, d_pr))
    return {
        "pred_faces": int(len(f_pred)),
        "surface_mean": float(0.5 * (d_rp.mean() + d_pr.mean())),
        "surface_p95": float(np.percentile(both, 95)),
        "surface_p95_maxdir": float(max(np.percentile(d_rp, 95), np.percentile(d_pr, 95))),
        "surface_max": float(max(d_rp.max(), d_pr.max())),
    }


def load_rows(out_dir: Path) -> list[dict]:
    path = out_dir / "meshes-results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_benchmark(
    names: list[str],
    mesh_dir: Path,
    out_dir: Path,
    budgets: list[int],
    methods: list[str],
    n_points: int = 50000,
    surface_n: int = 193,
    surface_samples: int = 100_000,
) -> None:
    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "meshes-results.jsonl"
    done = {(r["mesh"], r["budget"], r["method"]) for r in load_rows(out_dir)}

    with torch.no_grad(), results_path.open("a", encoding="utf-8") as stream:
        for name in names:
            prepare_one(name, mesh_dir, out_dir)
            mesh_out = out_dir / name
            grid_ref = np.load(mesh_out / "ref_257.npy")
            ref_field = GridSDF(grid_ref, order=3)

            gen = torch.Generator().manual_seed(MESH_SPECS[name]["eval_seed"])
            p = torch.rand(n_points, 3, generator=gen) * 2 - 1
            pts = p.numpy()
            truth = ref_field(p).numpy()[:, 0]
            near_mask = np.abs(truth) < 0.05

            # Extract reference surface once on surface_n^3
            vol_ref_surf = grid_ref if surface_n == grid_ref.shape[0] else sample_grid(ref_field, surface_n)
            v_ref, f_ref = mesh_from_volume(vol_ref_surf)
            rng_ref = np.random.default_rng(MESH_SPECS[name]["eval_seed"] + 99)
            ref_pts = mesh_surface_samples(v_ref, f_ref, surface_samples, rng_ref)
            del vol_ref_surf
            gc.collect()

            # Small grid cache for SZ3 across budgets
            sz3_grids_cache: dict[int, tuple[np.ndarray, float]] = {}

            def get_sz3_grid(n_g: int, _ref=grid_ref, _field=ref_field) -> np.ndarray:
                if n_g == _ref.shape[0]:
                    return _ref
                if n_g not in sz3_grids_cache:
                    if n_g >= 192:
                        for old in [k for k in list(sz3_grids_cache) if k >= 192]:
                            del sz3_grids_cache[old]
                        gc.collect()
                    t0 = perf_counter()
                    vol = sample_grid(_field, n_g)
                    sz3_grids_cache[n_g] = (vol, perf_counter() - t0)
                return sz3_grids_cache[n_g][0]

            for budget in budgets:
                for method in methods:
                    if (name, budget, method) in done:
                        continue
                    row: dict = {
                        "mesh": name,
                        "budget": int(budget),
                        "method": method,
                        "surface_n": int(surface_n),
                        "eval_points": int(n_points),
                        "ref_definition": "tricubic_257_exact",
                    }
                    if method in ("trilinear", "chebyshev", "adaptive"):
                        ref_field.count = 0
                        t0 = perf_counter()
                        if method == "adaptive":
                            blob = ac.compress(ref_field, budget - 128)
                            if blob is None:
                                raise RuntimeError(f"Adaptive failed for {name} at {budget}")
                            query_fn = ac.AdaptiveField(blob)
                            # Save 64 KiB blob for Stage 3 figure
                            if budget == 65536:
                                (mesh_out / "adaptive_64k.ngf").write_bytes(blob)
                            total_bytes = len(blob) + len(
                                json.dumps({"method": "adaptive"}, sort_keys=True, separators=(",", ":")).encode()
                            )
                        else:
                            model = fit(method, ref_field, budget, 0)
                            query_fn = model.query
                            total_bytes = int(model.storage()["total_bytes"])
                            if budget == 65536 and method == "chebyshev":
                                np.save(mesh_out / "chebyshev_64k_coeff.npy", query_fn.coeff)
                        build_s = perf_counter() - t0
                        fit_labels = int(ref_field.count)
                        t0 = perf_counter()
                        pred = query_fn(p).numpy()[:, 0]
                        query_s = perf_counter() - t0
                        err = np.abs(pred.astype(np.float64) - truth.astype(np.float64))
                        vol_pred = eval_field_on_grid(query_fn, surface_n)
                        surf = surface_distance_vs_ref(
                            v_ref, f_ref, ref_pts, vol_pred, n_samples=surface_samples, seed=MESH_SPECS[name]["eval_seed"]
                        )
                        del vol_pred
                        row.update(
                            rms=float(np.sqrt(np.mean(err**2))),
                            near_rms=float(np.sqrt(np.mean(err[near_mask] ** 2))),
                            near_max=float(err[near_mask].max()),
                            max=float(err.max()),
                            bytes=int(total_bytes),
                            fit_labels=fit_labels,
                            build_seconds=float(build_s),
                            query_seconds=float(query_s),
                            **surf,
                        )
                    elif method == "sz3":
                        res = search_sz3(get_sz3_grid, pts, truth, near_mask, budget, grids=SZ3_GRIDS)
                        if res is None:
                            print(f"Skipping sz3 for {name}@{budget}: pysz not installed or infeasible", flush=True)
                            continue
                        blob = res.pop("_blob")
                        if budget == 65536:
                            (mesh_out / "sz3_64k.bin").write_bytes(blob)
                        dec_vol, order = decode_sz3(blob)
                        interp_fn = GridInterpolator(dec_vol, order)
                        vol_pred = dec_vol if surface_n == dec_vol.shape[0] else sample_grid(interp_fn, surface_n)
                        surf = surface_distance_vs_ref(
                            v_ref, f_ref, ref_pts, vol_pred, n_samples=surface_samples, seed=MESH_SPECS[name]["eval_seed"]
                        )
                        del dec_vol, interp_fn, vol_pred
                        sample_s = 0.0 if res["n"] == grid_ref.shape[0] else sz3_grids_cache[res["n"]][1]
                        res["sample_seconds"] = float(sample_s)
                        res["build_seconds"] = float(sample_s + res["compress_seconds"])
                        row.update(res, **surf)

                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    done.add((name, budget, method))
                    print(
                        f"[{name:9s} {budget // 1024:3d}KiB {method:9s}] "
                        f"rms={row['rms']:.2e} near={row['near_rms']:.2e} max={row['max']:.2e} "
                        f"surf_mean={row['surface_mean']:.2e} p95={row['surface_p95']:.2e} "
                        f"bytes={row['bytes']} t={row['build_seconds']:.2f}s",
                        flush=True,
                    )
                    gc.collect()

            sz3_grids_cache.clear()
            del grid_ref, ref_field, ref_pts, v_ref, f_ref
            gc.collect()


def report(out_dir: Path) -> None:
    rows = load_rows(out_dir)
    if not rows:
        print(f"No mesh benchmark results in {out_dir}")
        return

    for name in MESH_SPECS:
        meta_path = out_dir / name / "meta.json"
        if meta_path.exists():
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            v = m["verification"]
            print(
                f"Mesh {name}: faces={m['final_topology']['faces']} "
                f"(raw watertight={m['raw_topology']['watertight']}, holes_filled={m['repair']['holes_filled']}, "
                f"dropped_faces={m['component_filter']['dropped_faces']}), "
                f"sha256={m['ply_sha256'][:12]}... | "
                f"257^3 check vs exact BVH (10k pts): node_max={v['node_max']:.2e}, "
                f"tricubic_rms={v['tricubic']['rms']:.2e}, tricubic_near={v['tricubic']['near_rms']:.2e}, "
                f"sign_err={v['tricubic']['sign_mismatch']:.4%}"
            )

    print(
        "\nNote: Reference truth is tricubic interpolation of the exact 257^3 mesh SDF grid. "
        "SZ3 uses per-shape/budget oracle selection over n in [17, 257], mode, tolerance, and "
        "trilinear/tricubic interpolation by RMS error.\n"
    )
    header = (
        f"{'Mesh':9s} | {'KiB':>3s} | {'Method':9s} | {'RMS':>9s} | {'NearRMS':>9s} | {'MaxErr':>9s} | "
        f"{'SurfMean':>9s} | {'SurfP95':>9s} | {'Bytes':>7s} | {'Build':>7s} | {'Detail'}"
    )
    print(header)
    print("-" * (len(header) + 20))
    for name in MESH_SPECS:
        for budget in BUDGETS:
            for method in METHODS:
                matches = [r for r in rows if r["mesh"] == name and r["budget"] == budget and r["method"] == method]
                if not matches:
                    continue
                r = matches[-1]
                detail = ""
                if method == "sz3":
                    detail = f"n={r['n']} {r['mode']} {r['interp']}"
                print(
                    f"{name:9s} | {budget // 1024:3d} | {method:9s} | {r['rms']:9.3e} | "
                    f"{r['near_rms']:9.3e} | {r['max']:9.3e} | {r['surface_mean']:9.3e} | "
                    f"{r['surface_p95']:9.3e} | {r['bytes']:7d} | {r['build_seconds']:6.2f}s | {detail}"
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=("prepare", "run", "report"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR)
    parser.add_argument("--meshes", nargs="+", choices=list(MESH_SPECS), default=list(MESH_SPECS))
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--points", type=int, default=50000)
    parser.add_argument("--surface-n", type=int, default=193)
    args = parser.parse_args(argv)

    if args.action == "prepare":
        for name in args.meshes:
            prepare_one(name, args.mesh_dir, args.directory)
    elif args.action == "run":
        run_benchmark(
            args.meshes,
            args.mesh_dir,
            args.directory,
            args.budgets,
            args.methods,
            n_points=args.points,
            surface_n=args.surface_n,
        )
    else:
        report(args.directory)


if __name__ == "__main__":
    main()
