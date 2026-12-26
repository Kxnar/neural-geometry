"""Mesh I/O, watertightness checks/repair, and exact 3D signed distance grids."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates, spline_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .metrics import mesh_from_volume, mesh_surface_samples

try:
    from . import _mesh_bvh as _native_bvh
except ImportError:
    _native_bvh = None

_PLY_TYPES = {
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "short": ("i2", 2),
    "int16": ("i2", 2),
    "ushort": ("u2", 2),
    "uint16": ("u2", 2),
    "int": ("i4", 4),
    "int32": ("i4", 4),
    "uint": ("u4", 4),
    "uint32": ("u4", 4),
    "float": ("f4", 4),
    "float32": ("f4", 4),
    "double": ("f8", 8),
    "float64": ("f8", 8),
}


def load_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices (V, 3) float64 and triangulated faces (F, 3) int32 from a PLY file."""
    path = Path(path)
    with path.open("rb") as f:
        magic = f.readline().decode("ascii").strip()
        if magic != "ply":
            raise ValueError(f"Not a PLY file: {path}")
        fmt = None
        elements: list[tuple[str, int, list[tuple]]] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError("Unexpected EOF in PLY header")
            line = raw.decode("ascii").strip()
            if line == "end_header":
                break
            if not line or line.startswith(("comment", "obj_info")):
                continue
            parts = line.split()
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                elements.append((parts[1], int(parts[2]), []))
            elif parts[0] == "property":
                if not elements:
                    raise ValueError("PLY property before element")
                if parts[1] == "list":
                    elements[-1][2].append(("list", parts[2], parts[3], parts[4]))
                else:
                    elements[-1][2].append(("scalar", parts[1], parts[2]))

        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError(f"Unsupported PLY format: {fmt}")

        vertices = None
        faces_list: list[np.ndarray] = []

        if fmt == "ascii":
            for name, count, props in elements:
                if name == "vertex":
                    names = [p[2] for p in props if p[0] == "scalar"]
                    ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
                    verts = np.empty((count, 3), dtype=np.float64)
                    for i in range(count):
                        toks = f.readline().split()
                        verts[i, 0] = float(toks[ix])
                        verts[i, 1] = float(toks[iy])
                        verts[i, 2] = float(toks[iz])
                    vertices = verts
                elif name == "face":
                    # Find index of the list property among properties
                    list_idx = next(i for i, p in enumerate(props) if p[0] == "list")
                    tris = []
                    for _ in range(count):
                        toks = f.readline().split()
                        pos = list_idx
                        k = int(toks[pos])
                        idxs = [int(toks[pos + 1 + j]) for j in range(k)]
                        for j in range(1, k - 1):
                            tris.append((idxs[0], idxs[j], idxs[j + 1]))
                    faces_list.append(np.asarray(tris, dtype=np.int32))
                else:
                    for _ in range(count):
                        f.readline()
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            for name, count, props in elements:
                has_list = any(p[0] == "list" for p in props)
                if not has_list:
                    dt = np.dtype([(p[2], endian + _PLY_TYPES[p[1]][0]) for p in props])
                    data = np.fromfile(f, dtype=dt, count=count)
                    if name == "vertex":
                        vertices = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64)
                elif name == "face":
                    # Fast path when all faces have the same list length (very common for triangle meshes)
                    # Check if format is [optional scalars..., list(count_type, idx_type)]
                    pre_bytes = sum(_PLY_TYPES[p[1]][1] for p in props if p[0] == "scalar")
                    list_prop = next(p for p in props if p[0] == "list")
                    cnt_dt = np.dtype(endian + _PLY_TYPES[list_prop[1]][0])
                    idx_dt = np.dtype(endian + _PLY_TYPES[list_prop[2]][0])
                    # Read remainder of element in one buffer and parse
                    # Try fixed-3 triangle fast check by peeking
                    pos_start = f.tell()
                    row_bytes_tri = pre_bytes + cnt_dt.itemsize + 3 * idx_dt.itemsize
                    raw = f.read(count * row_bytes_tri)
                    if len(raw) == count * row_bytes_tri:
                        # Verify whether every face has count == 3
                        rec_dt = np.dtype(
                            [
                                ("pre", f"V{pre_bytes}"),
                                ("k", cnt_dt),
                                ("idx", idx_dt, (3,)),
                            ]
                            if pre_bytes
                            else [("k", cnt_dt), ("idx", idx_dt, (3,))]
                        )
                        arr = np.frombuffer(raw, dtype=rec_dt)
                        if np.all(arr["k"] == 3):
                            faces_list.append(arr["idx"].astype(np.int32, copy=True))
                            continue
                    # General fallback for variable-length polygon faces
                    f.seek(pos_start)
                    tris = []
                    list_pos = next(i for i, p in enumerate(props) if p[0] == "list")
                    pre_skip = sum(_PLY_TYPES[p[1]][1] for p in props[:list_pos])
                    post_skip = sum(_PLY_TYPES[p[1]][1] for p in props[list_pos + 1 :])
                    for _ in range(count):
                        if pre_skip:
                            f.read(pre_skip)
                        k = int(np.frombuffer(f.read(cnt_dt.itemsize), dtype=cnt_dt)[0])
                        idxs = np.frombuffer(f.read(k * idx_dt.itemsize), dtype=idx_dt)
                        for j in range(1, k - 1):
                            tris.append((int(idxs[0]), int(idxs[j]), int(idxs[j + 1])))
                        if post_skip:
                            f.read(post_skip)
                    faces_list.append(np.asarray(tris, dtype=np.int32))
                else:
                    raise ValueError(f"Unsupported binary list element: {name}")

        if vertices is None or not faces_list:
            raise ValueError(f"PLY file missing vertices or faces: {path}")
        faces = faces_list[0] if len(faces_list) == 1 else np.vstack(faces_list)
        return vertices, faces


def load_obj(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices (V, 3) float64 and triangulated faces (F, 3) int32 from an OBJ file."""
    verts = []
    tris = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "f" and len(parts) >= 4:
                idxs = []
                n_v = len(verts)
                for tok in parts[1:]:
                    idx = int(tok.split("/")[0])
                    idxs.append(idx - 1 if idx > 0 else n_v + idx)
                for j in range(1, len(idxs) - 1):
                    tris.append((idxs[0], idxs[j], idxs[j + 1]))
    if not verts or not tris:
        raise ValueError(f"OBJ file missing vertices or faces: {path}")
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def load_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a PLY or OBJ triangle mesh."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".ply":
        return load_ply(p)
    if ext == ".obj":
        return load_obj(p)
    raise ValueError(f"Unsupported mesh format: {ext} (expected .ply or .obj)")


def save_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Write vertices and triangle faces to a Wavefront OBJ file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v in vertices:
            f.write(f"v {v[0]:.7g} {v[1]:.7g} {v[2]:.7g}\n")
        for tri in faces:
            f.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")


def normalize_mesh(vertices: np.ndarray, bound: float = 0.9) -> tuple[np.ndarray, np.ndarray, float]:
    """Center bounding box at origin and uniformly scale into [-bound, bound]^3."""
    verts = np.asarray(vertices, dtype=np.float64)
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    center = 0.5 * (lo + hi)
    half_extent = float(np.max(hi - lo) * 0.5)
    if half_extent <= 0:
        raise ValueError("Degenerate mesh with zero bounding-box extent")
    scale = float(bound) / half_extent
    return (verts - center) * scale, center, scale


def check_watertight(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """Inspect manifoldness, boundary edges, orientation consistency, and components."""
    f = np.asarray(faces, dtype=np.int64)
    degen = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    f_valid = f[~degen]

    e01 = f_valid[:, [0, 1]]
    e12 = f_valid[:, [1, 2]]
    e20 = f_valid[:, [2, 0]]
    directed = np.vstack((e01, e12, e20))
    undirected = np.sort(directed, axis=1)

    n_v = int(len(vertices))
    u_keys = undirected[:, 0] * n_v + undirected[:, 1]
    _, u_counts = np.unique(u_keys, return_counts=True)
    boundary_edges = int(np.sum(u_counts == 1))
    nonmanifold_edges = int(np.sum(u_counts > 2))

    d_keys = directed[:, 0] * n_v + directed[:, 1]
    _, d_counts = np.unique(d_keys, return_counts=True)
    inconsistent_edges = int(np.sum(d_counts > 1))

    graph = coo_matrix(
        (np.ones(len(undirected), dtype=np.int8), (undirected[:, 0], undirected[:, 1])),
        shape=(n_v, n_v),
    ).tocsr()
    used_v = np.unique(f_valid)
    _, labels = connected_components(graph, directed=False)
    n_components = int(len(np.unique(labels[used_v]))) if len(used_v) else 0

    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "degenerate_faces": int(degen.sum()),
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "inconsistent_edges": inconsistent_edges,
        "components": n_components,
        "watertight": boundary_edges == 0 and nonmanifold_edges == 0 and inconsistent_edges == 0,
    }


def repair_holes(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Close simple boundary loops by centroid-fan triangulation and drop degenerate faces.

    Also keeps only the largest connected component if small disconnected fragments exist
    only when asked; by default repairs all simple boundary loops on the mesh.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    valid = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    f = f[valid]

    n_v = len(verts)
    directed = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])).astype(np.int64)
    undirected = np.sort(directed, axis=1)
    u_keys = undirected[:, 0] * n_v + undirected[:, 1]
    uniq, inv, counts = np.unique(u_keys, return_inverse=True, return_counts=True)
    is_boundary = counts[inv] == 1
    b_edges = directed[is_boundary]

    if len(b_edges) == 0:
        return verts, f, {"holes_filled": 0, "added_faces": 0}

    # For a boundary edge (a -> b) belonging to an existing face, the cap triangle must use (b -> a -> center)
    # so that the edge is traversed in the opposite direction, maintaining consistent outward winding.
    adj: dict[int, list[int]] = defaultdict(list)
    for a, b in b_edges:
        adj[int(b)].append(int(a))

    visited_edges: set[tuple[int, int]] = set()
    new_verts = list(verts)
    new_faces: list[tuple[int, int, int]] = []
    holes = 0

    for start_u, nbrs in list(adj.items()):
        for nxt in nbrs:
            if (start_u, nxt) in visited_edges:
                continue
            loop = [start_u]
            cur_u, cur_v = start_u, nxt
            while (cur_u, cur_v) not in visited_edges:
                visited_edges.add((cur_u, cur_v))
                loop.append(cur_v)
                if cur_v == start_u:
                    break
                candidates = [w for w in adj.get(cur_v, ()) if (cur_v, w) not in visited_edges]
                if not candidates:
                    break
                cur_u, cur_v = cur_v, candidates[0]
            if len(loop) >= 4 and loop[-1] == start_u:
                ring = loop[:-1]
                center_idx = len(new_verts)
                new_verts.append(verts[ring].mean(axis=0))
                for i in range(len(ring)):
                    u = ring[i]
                    v = ring[(i + 1) % len(ring)]
                    new_faces.append((u, v, center_idx))
                holes += 1

    out_v = np.asarray(new_verts, dtype=np.float64)
    out_f = np.vstack((f, np.asarray(new_faces, dtype=np.int32))) if new_faces else f
    return out_v, out_f, {"holes_filled": holes, "added_faces": len(new_faces)}


def largest_component(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Keep only the largest connected mesh component and compact vertex indices."""
    verts = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])).astype(np.int64)
    graph = coo_matrix(
        (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
        shape=(len(verts), len(verts)),
    ).tocsr()
    n_comp, labels = connected_components(graph, directed=False)
    if n_comp <= 1:
        return verts, f, {"components_before": int(n_comp), "dropped_faces": 0}
    face_comp = labels[f[:, 0]]
    counts = np.bincount(face_comp)
    keep_comp = int(np.argmax(counts))
    kept_f = f[face_comp == keep_comp]
    used_v, inv = np.unique(kept_f, return_inverse=True)
    new_v = verts[used_v]
    new_f = inv.reshape(-1, 3).astype(np.int32)
    return new_v, new_f, {
        "components_before": int(n_comp),
        "dropped_faces": int(len(f) - len(kept_f)),
    }


def _subdivide_large_triangles(
    vertices: np.ndarray, faces: np.ndarray, max_radius: float = 0.025
) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint-subdivide any triangle with centroid-to-vertex radius > max_radius.

    Preserves the exact triangle surface geometry while bounding triangle radii so
    cKDTree exact distance pruning remains fast even after capping large holes.
    """
    tris = vertices[faces]  # (F, 3, 3)
    for _ in range(8):
        cent = tris.mean(axis=1, keepdims=True)
        rad = np.linalg.norm(tris - cent, axis=2).max(axis=1)
        big = rad > max_radius
        if not big.any():
            break
        keep = tris[~big]
        b = tris[big]
        a, bb, c = b[:, 0], b[:, 1], b[:, 2]
        ab = 0.5 * (a + bb)
        bc = 0.5 * (bb + c)
        ca = 0.5 * (c + a)
        split = np.concatenate(
            (
                np.stack((a, ab, ca), axis=1),
                np.stack((ab, bb, bc), axis=1),
                np.stack((ca, bc, c), axis=1),
                np.stack((ab, bc, ca), axis=1),
            ),
            axis=0,
        )
        tris = np.concatenate((keep, split), axis=0)
    return tris, np.linalg.norm(tris - tris.mean(axis=1, keepdims=True), axis=2).max(axis=1)


def _point_triangle_dist2_pairs(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance between points (N, 3) and matching triangles (N, 3, 3)."""
    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    ab = b - a
    ac = c - a
    ap = points - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = points - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = points - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default: interior projection
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-30, denom, 1.0)
    v_int = vb / safe_denom
    w_int = vc / safe_denom
    closest = a + ab * v_int[:, None] + ac * w_int[:, None]

    # Region 1: vertex A
    m = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m[:, None], a, closest)

    # Region 2: vertex B
    m = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m[:, None], b, closest)

    # Region 3: edge AB
    m = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t = d1 / np.where(np.abs(d1 - d3) > 1e-30, d1 - d3, 1.0)
    closest = np.where(m[:, None], a + t[:, None] * ab, closest)

    # Region 4: vertex C
    m = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m[:, None], c, closest)

    # Region 5: edge AC
    m = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t = d2 / np.where(np.abs(d2 - d6) > 1e-30, d2 - d6, 1.0)
    closest = np.where(m[:, None], a + t[:, None] * ac, closest)

    # Region 6: edge BC
    m = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    num = d4 - d3
    den = (d4 - d3) + (d5 - d6)
    t = num / np.where(np.abs(den) > 1e-30, den, 1.0)
    closest = np.where(m[:, None], b + t[:, None] * (c - b), closest)

    diff = points - closest
    return np.einsum("ij,ij->i", diff, diff)


def _scanline_inside_grid(vertices: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    """Exact +X ray-parity inside/outside mask on a uniform n^3 grid in [-1, 1]^3.

    Uses the same canonical half-open edge rule as TriangleField.crossings so shared
    edges and vertices never double-count on watertight meshes.
    """
    axis = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    h = 2.0 / (n - 1)
    # Parity flips at ix_first where axis[ix] < x_hit; suffix XOR from ix = n-1 down to 0
    # gives parity of crossings strictly to the right (+X) of axis[ix].
    flips = np.zeros((n, n, n), dtype=np.bool_)

    tris = vertices[faces]  # (F, 3, 3)
    # Process triangles in batches
    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    normal = np.cross(b - a, c - a)
    nx = normal[:, 0]
    # Skip triangles parallel to X rays (nx == 0)
    active = np.flatnonzero(nx != 0.0)
    if len(active) == 0:
        return flips

    t_a = a[active]
    t_b = b[active]
    t_c = c[active]
    t_n = normal[active]
    t_nx = nx[active]
    # Plane equation: (x - ax)*nx + (y - ay)*ny + (z - az)*nz = 0
    # => x_hit(y, z) = (d_plane - y*ny - z*nz) / nx
    d_plane = np.einsum("ij,ij->i", t_a, t_n)

    ymin = np.minimum(np.minimum(t_a[:, 1], t_b[:, 1]), t_c[:, 1])
    ymax = np.maximum(np.maximum(t_a[:, 1], t_b[:, 1]), t_c[:, 1])
    zmin = np.minimum(np.minimum(t_a[:, 2], t_b[:, 2]), t_c[:, 2])
    zmax = np.maximum(np.maximum(t_a[:, 2], t_b[:, 2]), t_c[:, 2])

    iy0 = np.clip(np.ceil((ymin + 1.0) / h).astype(np.int64), 0, n)
    iy1 = np.clip(np.floor((ymax + 1.0) / h).astype(np.int64), -1, n - 1)
    iz0 = np.clip(np.ceil((zmin + 1.0) / h).astype(np.int64), 0, n)
    iz1 = np.clip(np.floor((zmax + 1.0) / h).astype(np.int64), -1, n - 1)

    ny_span = np.maximum(0, iy1 - iy0 + 1)
    nz_span = np.maximum(0, iz1 - iz0 + 1)
    counts = ny_span * nz_span
    valid = np.flatnonzero(counts > 0)
    if len(valid) == 0:
        return flips

    # Chunk by total (triangle, scanline) pairs so memory stays small (< 50 MB)
    edges_spec = ((t_a, t_b), (t_b, t_c), (t_c, t_a))
    # Precompute canonical lo/hi for each of the 3 edges
    canon = []
    for s, e in edges_spec:
        flip = s[:, 2] > e[:, 2]
        lo = np.where(flip[:, None], e, s)
        hi = np.where(flip[:, None], s, e)
        canon.append((lo, hi, hi[:, 1] - lo[:, 1], hi[:, 2] - lo[:, 2]))

    chunk_limit = 500_000
    pos = 0
    while pos < len(valid):
        csum = np.cumsum(counts[valid[pos:]])
        take = int(np.searchsorted(csum, chunk_limit, side="right"))
        take = max(1, take)
        sel = valid[pos : pos + take]
        pos += take

        cnt = counts[sel]
        total = int(cnt.sum())
        tri_id = np.repeat(sel, cnt)
        offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nz_s = nz_span[tri_id]
        dy_i, dz_i = np.divmod(offsets, nz_s)
        iy = iy0[tri_id] + dy_i
        iz = iz0[tri_id] + dz_i
        y = axis[iy]
        z = axis[iz]

        hit = np.zeros(total, dtype=np.bool_)
        for lo, hi, edy, edz in canon:
            lo_y = lo[tri_id, 1]
            lo_z = lo[tri_id, 2]
            hi_z = hi[tri_id, 2]
            hit ^= (lo_z <= z) & (z < hi_z) & ((y - lo_y) * edz[tri_id] < (z - lo_z) * edy[tri_id])

        if not hit.any():
            continue
        h_tri = tri_id[hit]
        h_iy = iy[hit]
        h_iz = iz[hit]
        h_y = y[hit]
        h_z = z[hit]

        x_hit = (d_plane[h_tri] - h_y * t_n[h_tri, 1] - h_z * t_n[h_tri, 2]) / t_nx[h_tri]
        # Grid points with axis[ix] < x_hit see this crossing in +X.
        # Strict inequality axis[ix] < x_hit matches (x_hit - x) * nx^2 > 0 in TriangleField.crossings.
        # Largest ix such that -1 + ix * h < x_hit:
        ix_max = np.ceil((x_hit + 1.0) / h).astype(np.int64) - 1
        keep = ix_max >= 0
        if not keep.any():
            continue
        ix_clamped = np.minimum(ix_max[keep], n - 1)
        # Use uint8 XOR accumulation via np.add.at on flat indices mod 2
        flat = (ix_clamped * n + h_iy[keep]) * n + h_iz[keep]
        # Count parity per cell
        uniq_f, f_cnt = np.unique(flat, return_counts=True)
        odd = uniq_f[(f_cnt & 1) == 1]
        if len(odd):
            flips.ravel()[odd] ^= True

    # Suffix XOR from x = n-1 down to 0
    inside = np.logical_xor.accumulate(flips[::-1], axis=0)[::-1]
    return np.ascontiguousarray(inside)


def exact_sdf_points(
    vertices: np.ndarray,
    faces: np.ndarray,
    points: np.ndarray,
    max_radius: float = 0.025,
    k_nearest: int = 8,
) -> np.ndarray:
    """Provably exact signed distance at arbitrary query points (N, 3) via centroid cKDTree + ray parity."""
    from .triangle_field import TriangleField

    # For point verification (e.g. 10,000 points), TriangleField BVH is exact and self-contained.
    tf = TriangleField(vertices, faces)
    pts = np.asarray(points, dtype=np.float32)
    out = np.empty(len(pts), dtype=np.float32)
    for start in range(0, len(pts), 2048):
        stop = min(start + 2048, len(pts))
        out[start:stop] = tf(torch.from_numpy(pts[start:stop])).numpy()[:, 0]
    return out


def exact_sdf_grid(
    vertices: np.ndarray,
    faces: np.ndarray,
    n: int = 257,
    max_radius: float = 0.025,
    k_nearest: int = 8,
    chunk_size: int = 65536,
) -> np.ndarray:
    """Compute exact float32 signed distance on a uniform n^3 grid in [-1, 1]^3.

    Uses the compiled C++ AABB BVH when available (with a pure-NumPy fallback)
    for exact unsigned distances, and exact +X scanline ray parity for signs.
    """
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)

    inside = _scanline_inside_grid(verts, f, n)

    if _native_bvh is not None:
        grid = np.empty((n, n, n), dtype=np.float32)
        _native_bvh.unsigned_distance_grid(verts, f, int(n), grid)
        grid[inside] = -grid[inside]
        return grid

    tris, radii = _subdivide_large_triangles(verts, f, max_radius=max_radius)
    centroids = tris.mean(axis=1)
    r_max = float(radii.max())
    tree = cKDTree(centroids)

    axis = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    yy, zz = np.meshgrid(axis, axis, indexing="ij")
    yz = np.stack((yy.ravel(), zz.ravel()), axis=1)
    plane_len = len(yz)

    grid = np.empty((n, n, n), dtype=np.float32)
    slices_per_chunk = max(1, chunk_size // plane_len)

    for s0 in range(0, n, slices_per_chunk):
        s1 = min(s0 + slices_per_chunk, n)
        xs = axis[s0:s1]
        m = len(xs) * plane_len
        pts = np.empty((m, 3), dtype=np.float64)
        pts[:, 0] = np.repeat(xs, plane_len)
        pts[:, 1:] = np.tile(yz, (len(xs), 1))

        k = min(k_nearest, len(centroids))
        dists, idxs = tree.query(pts, k=k, workers=1)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        best_d2 = np.full(m, np.inf, dtype=np.float64)
        for j in range(k):
            d2 = _point_triangle_dist2_pairs(pts, tris[idxs[:, j]])
            best_d2 = np.minimum(best_d2, d2)

        best_d = np.sqrt(best_d2)
        # Provable exactness condition: any triangle outside the k nearest centroids has
        # centroid distance >= dists[:, -1], so triangle distance >= dists[:, -1] - r_max.
        need = np.flatnonzero(best_d > dists[:, -1] - r_max)
        if len(need):
            radii_q = best_d[need] + r_max + 1e-9
            # Group ball queries in sub-batches to keep peak memory tiny
            for b0 in range(0, len(need), 4096):
                b1 = min(b0 + 4096, len(need))
                sub_need = need[b0:b1]
                lists = tree.query_ball_point(pts[sub_need], r=radii_q[b0:b1], workers=1)
                lens = np.array([len(lst) for lst in lists], dtype=np.int64)
                total_pairs = int(lens.sum())
                if total_pairs == 0:
                    continue
                p_rep = np.repeat(sub_need, lens)
                t_all = np.concatenate([np.asarray(lst, dtype=np.int64) for lst in lists if lst])
                d2_all = _point_triangle_dist2_pairs(pts[p_rep], tris[t_all])
                np.minimum.at(best_d2, p_rep, d2_all)

        signed = np.where(inside[s0:s1].ravel(), -1.0, 1.0) * np.sqrt(best_d2)
        grid[s0:s1] = signed.astype(np.float32).reshape(len(xs), n, n)

    return grid


class GridSDF:
    """Fast callable SDF defined by interpolation of a precomputed n^3 exact distance grid."""

    def __init__(self, grid: np.ndarray, order: int = 3):
        self.grid = np.ascontiguousarray(grid, dtype=np.float32)
        self.n = self.grid.shape[0]
        self.order = int(order)
        if self.order == 3:
            self._coeffs = spline_filter(self.grid, order=3, mode="nearest", output=np.float32)
        else:
            self._coeffs = self.grid
        self.count = 0

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        pts = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else np.asarray(points)
        self.count += len(pts)
        out = np.empty(len(pts), dtype=np.float32)
        scale = (self.n - 1) / 2.0
        for start in range(0, len(pts), 65536):
            stop = min(start + 65536, len(pts))
            coords = (pts[start:stop].T.astype(np.float32) + 1.0) * scale
            out[start:stop] = map_coordinates(
                self._coeffs, coords, order=self.order, mode="nearest", prefilter=False
            )
        return torch.from_numpy(out)[:, None]


def verify_sdf_grid(
    vertices: np.ndarray,
    faces: np.ndarray,
    grid: np.ndarray,
    n_points: int = 10000,
    seed: int = 0,
) -> dict:
    """Check an exact n^3 SDF grid against TriangleField BVH on grid nodes and random points."""
    rng = np.random.default_rng(seed)
    n = grid.shape[0]
    axis = np.linspace(-1.0, 1.0, n, dtype=np.float64)

    # 1. Check 2,000 random grid nodes directly against exact TriangleField BVH
    node_idx = rng.integers(0, n, size=(min(2000, n_points), 3))
    node_pts = np.stack((axis[node_idx[:, 0]], axis[node_idx[:, 1]], axis[node_idx[:, 2]]), axis=1)
    exact_nodes = exact_sdf_points(vertices, faces, node_pts)
    grid_nodes = grid[node_idx[:, 0], node_idx[:, 1], node_idx[:, 2]]
    node_err = np.abs(grid_nodes.astype(np.float64) - exact_nodes.astype(np.float64))

    # 2. Check n_points random points in [-1, 1]^3 for trilinear and tricubic interpolation
    rand_pts = rng.uniform(-1.0, 1.0, size=(n_points, 3)).astype(np.float32)
    exact_rand = exact_sdf_points(vertices, faces, rand_pts)
    near = np.abs(exact_rand) < 0.05

    report: dict = {
        "n": int(n),
        "n_points": int(n_points),
        "node_rms": float(np.sqrt(np.mean(node_err**2))),
        "node_max": float(node_err.max()),
        "node_sign_mismatch": int(np.sum((grid_nodes < 0) != (exact_nodes < 0))),
    }
    for name, order in (("trilinear", 1), ("tricubic", 3)):
        field = GridSDF(grid, order=order)
        pred = field(torch.from_numpy(rand_pts)).numpy()[:, 0]
        err = np.abs(pred.astype(np.float64) - exact_rand.astype(np.float64))
        report[name] = {
            "rms": float(np.sqrt(np.mean(err**2))),
            "near_rms": float(np.sqrt(np.mean(err[near] ** 2))) if near.any() else float("nan"),
            "max": float(err.max()),
            "sign_mismatch": float(np.mean((pred < 0) != (exact_rand < 0))),
        }
    return report


def mesh_unsigned_distances(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Exact unsigned distance from query points (N, 3) to a triangle mesh."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    p = np.ascontiguousarray(points, dtype=np.float64)
    if _native_bvh is not None:
        out = np.empty(len(p), dtype=np.float64)
        _native_bvh.unsigned_distances(v, f, p, out)
        return out
    from .triangle_field import TriangleField

    tf = TriangleField(v, f)
    out = np.empty(len(p), dtype=np.float64)
    for start in range(0, len(p), 2048):
        stop = min(start + 2048, len(p))
        out[start:stop] = np.abs(tf(torch.from_numpy(p[start:stop].astype(np.float32))).numpy()[:, 0])
    return out


def surface_metrics(
    vol_ref: np.ndarray,
    vol_pred: np.ndarray,
    n_samples: int = 100_000,
    seed: int = 0,
) -> dict:
    """Two-sided mean, 95th-percentile, and max point-to-triangle surface distance."""
    v_ref, f_ref = mesh_from_volume(vol_ref)
    v_pred, f_pred = mesh_from_volume(vol_pred)
    if len(f_ref) == 0 or len(f_pred) == 0:
        return {
            "ref_faces": int(len(f_ref)),
            "pred_faces": int(len(f_pred)),
            "surface_mean": float("nan"),
            "surface_p95": float("nan"),
            "surface_p95_maxdir": float("nan"),
            "surface_max": float("nan"),
        }
    rng = np.random.default_rng(seed)
    pts_ref = mesh_surface_samples(v_ref, f_ref, n_samples, rng)
    pts_pred = mesh_surface_samples(v_pred, f_pred, n_samples, rng)
    d_rp = mesh_unsigned_distances(v_pred, f_pred, pts_ref)
    d_pr = mesh_unsigned_distances(v_ref, f_ref, pts_pred)
    both = np.concatenate((d_rp, d_pr))
    return {
        "ref_faces": int(len(f_ref)),
        "pred_faces": int(len(f_pred)),
        "surface_mean": float(0.5 * (d_rp.mean() + d_pr.mean())),
        "surface_p95": float(np.percentile(both, 95)),
        "surface_p95_maxdir": float(max(np.percentile(d_rp, 95), np.percentile(d_pr, 95))),
        "surface_max": float(max(d_rp.max(), d_pr.max())),
    }
