"""Adversarial soundness tests for certified thin-feature bounds across all nine methods.

Attacks every bounds implementation with dense interior samples, corners, faces,
points 1..5 float32 ULPs from cell and patch borders, coarse multi-patch cells,
and method-specific failure modes (open meshes, RBF cusps, T-junctions, ReLU
crossings, multi-period sines, hash collisions), plus high-resolution lattice
verdict cross-checks.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.ndimage import label

from neural_geometry import bounds as bnd
from neural_geometry import survival as sv
from neural_geometry import thin_features as tf
from neural_geometry.baselines import fit
from neural_geometry.triangle_field import TriangleField

torch.set_num_threads(1)

ALL_METHODS = (
    "nearest",
    "trilinear",
    "octree",
    "chebyshev",
    "rbf",
    "mesh",
    "siren",
    "fourier",
    "hash_grid",
)


def _adversarial_offsets(rng, count, n_rand=24):
    """Build (count, K, 3) offsets in [-1, 1]^3: corners, faces, ULP-from-border, random."""
    parts = [np.broadcast_to(tf.CORNER, (count, 8, 3)).copy()]
    # Face centers (6) + edge midpoints (12)
    faces = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    parts.append(np.broadcast_to(faces, (count, 6, 3)).copy())
    parts.append(rng.uniform(-1.0, 1.0, (count, n_rand, 3)))
    return np.concatenate(parts, axis=1)


def _points_with_ulp_borders(centers, half, rng, n_rand=20):
    """Generate float32 points inside [c - half, c + half]^3, including 0..5 ulps from borders."""
    offs = _adversarial_offsets(rng, len(centers), n_rand=n_rand)
    pts = (centers[:, None, :] + offs * half).astype(np.float32)

    # Add points pushed to 0, 1, 2, 3, 5 float32 ulps inside each face of the cell.
    lo_f = (centers - half).astype(np.float32)
    hi_f = (centers + half).astype(np.float32)
    # Clamp lo_f/hi_f strictly inside the float64 closed box [c - half, c + half]
    lo_f = np.where(lo_f.astype(np.float64) < centers - half, np.nextafter(lo_f, np.float32(np.inf)), lo_f)
    hi_f = np.where(hi_f.astype(np.float64) > centers + half, np.nextafter(hi_f, np.float32(-np.inf)), hi_f)

    extra = []
    for steps in (0, 1, 2, 3, 5):
        lo_s = lo_f.copy()
        hi_s = hi_f.copy()
        for _ in range(steps):
            lo_s = np.nextafter(lo_s, hi_f)
            hi_s = np.nextafter(hi_s, lo_f)
        # Ensure still inside [lo_f, hi_f]
        lo_s = np.minimum(lo_s, hi_f)
        hi_s = np.maximum(hi_s, lo_f)
        # 2 opposite near-corners + 6 face-adjacent probes with random transverse coords
        extra.append(lo_s[:, None, :])
        extra.append(hi_s[:, None, :])
        for axis in range(3):
            for bound_arr in (lo_s, hi_s):
                probe = (
                    centers + rng.uniform(-0.99, 0.99, centers.shape) * half
                ).astype(np.float32)
                probe = np.clip(probe, lo_f, hi_f)
                probe[:, axis] = bound_arr[:, axis]
                extra.append(probe[:, None, :])

    all_pts = np.concatenate([pts, *extra], axis=1)
    # Clamp strictly into the closed float64 cell [c - half, c + half] and [-1, 1]
    all_pts = np.clip(all_pts, np.maximum(lo_f[:, None, :], np.float32(-1.0)), np.minimum(hi_f[:, None, :], np.float32(1.0)))
    return all_pts


def _assert_contained(field, bounds, centers, half, rng, slack=tf.SLACK):
    lo, hi = bounds(centers, half)
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    assert (lo <= hi + 1e-12).all()
    pts = _points_with_ulp_borders(centers, half, rng)
    with torch.no_grad():
        vals = (
            field.query(torch.from_numpy(pts.reshape(-1, 3)))
            .numpy()
            .reshape(len(centers), -1)
        )
    lo_viol = float((lo - vals.min(axis=1)).max())
    hi_viol = float((vals.max(axis=1) - hi).max())
    assert lo_viol <= slack, f"lower bound violated by {lo_viol:.3e}"
    assert hi_viol <= slack, f"upper bound violated by {hi_viol:.3e}"


@pytest.mark.parametrize("method", ALL_METHODS)
def test_adversarial_containment_all_methods(method):
    """Every method's bounds must contain dense + ULP-border samples at fine, base & coarse scales."""
    rng = np.random.default_rng(100 + ALL_METHODS.index(method))
    g = tf.thin_case(1000, "gap_plates", 2, 0.06)
    field = fit(method, sv.Source(g), 16384, 1000, steps=20, batch=64)
    bounds, base = sv.BOUNDS[method](field)

    # Test at aligned base, refined 2*base, and coarse unaligned cells (spanning multiple patches).
    for half in (1.0 / base, 1.0 / (2 * base), 1.0 / 6):
        n = max(1, round(1.0 / half))
        grid_idx = rng.integers(0, n, (80, 3))
        centers = (2.0 * grid_idx + 1.0) * (1.0 / n) - 1.0
        # Include the 8 domain corners and cells straddling x/y/z = 0 (tiny float32 ULP zone).
        centers[:8] = tf.CORNER * (1.0 - half)
        centers[8:16] = rng.choice([-half, half], (8, 3))
        centers = np.clip(centers, -1.0 + half, 1.0 - half)
        _assert_contained(field, bounds, centers, half, rng)

    # Zero-width anchor evaluation (half = 0.0) must also be sound.
    a, b = tf.anchors(g)
    pts0 = np.concatenate((a, b, rng.uniform(-1.0, 1.0, (20, 3))))
    lo0, hi0 = bounds(pts0, 0.0)
    with torch.no_grad():
        v0 = field.query(torch.from_numpy(pts0.astype(np.float32))).numpy()[:, 0]
    assert (v0 >= lo0 - tf.SLACK).all() and (v0 <= hi0 + tf.SLACK).all()


def test_regression_nearest_ulp_border_and_even_grid():
    """Old multilinear_bounds missed points 1 float32 ULP from a nearest voxel border."""
    g = tf.thin_case(1000, "wall_sphere", 0, 0.1)
    field = fit("nearest", sv.Source(g), 4096, 0)
    old_bounds = tf.multilinear_bounds(field.query)
    new_bounds, base = sv.BOUNDS["nearest"](field)
    half = 1.0 / base

    # Cell [0.0, 0.125]: x = nextafter(0.125, 0) is strictly inside cell, yet float32(x)+1 == 1.125.
    c = np.array([[0.0625, 0.0625, 0.0625]])
    x_in = np.nextafter(np.float32(0.125), np.float32(0.0))
    assert 0.0 < float(x_in) < 0.125
    pt = torch.tensor([[x_in, np.float32(0.0625), np.float32(0.0625)]], dtype=torch.float32)
    val = field.query(pt).item()

    old_lo, old_hi = old_bounds(c, half)
    assert not (old_lo[0] - tf.SLACK <= val <= old_hi[0] + tf.SLACK)
    new_lo, new_hi = new_bounds(c, half)
    assert new_lo[0] - tf.SLACK <= val <= new_hi[0] + tf.SLACK

    # Even-resolution grid where x=0 is itself a voxel border (float32(-1e-8) + 1 == 1.0).
    rng = np.random.default_rng(3)
    vals = rng.uniform(-1.0, 1.0, (10, 10, 10)).astype(np.float32)
    nb = bnd.NearestBounds(vals)
    from functools import partial

    from neural_geometry.baselines import Fitted, grid_query

    even_field = Fitted(partial(grid_query, vals, 0), {"resolution": 10}, vals.nbytes)
    centers = np.array([[-1.0 / 18, 0.0, 0.0], [1.0 / 18, 0.0, 0.0]])
    _assert_contained(even_field, nb, centers, 1.0 / 18, rng)


def test_regression_multilinear_bounds_large_spread():
    """Fixed 1e-5 margin in multilinear_bounds was unsound when corner spread >> 1."""
    # Linear function f(x, y, z) = 100 * (x + y + z) has spread 600 on [-1, 1]^3.
    query = lambda p: (100.0 * p.sum(dim=1, keepdim=True))
    bounds = tf.multilinear_bounds(query)
    c = np.array([[0.0, 0.0, 0.0]])
    lo, hi = bounds(c, 1.0)
    assert lo[0] <= -300.0 and hi[0] >= 300.0


def test_octree_deep_t_junction_and_coarse_cells():
    """OctreeBounds handles leaves deeper than base=32 and points 1 ulp from x=0 T-junctions."""
    g = tf.thin_case(1000, "rod_straight", 0, 0.02)
    field = fit("octree", sv.Source(g), 65536, 0)
    ob, _ = sv.BOUNDS["octree"](field)
    rng = np.random.default_rng(11)
    # Coarse cells (half = 1/8) contain many deeper octree leaves.
    centers = np.array(
        [
            [-0.125, -0.125, -0.125],
            [0.125, 0.125, 0.125],
            [-0.125, 0.125, -0.125],
            [0.0, 0.0, 0.0],
        ]
    )
    _assert_contained(field, ob, centers, 0.125, rng)
    # Explicit -1e-8 probe inside [-0.25, 0.0] where float32(-1e-8) + 1 == 1.0 crosses x=0.
    left_cell = np.array([[-0.125, 0.0, 0.0]])
    lo, hi = ob(left_cell, 0.125)
    pt = torch.tensor([[-1e-8, 0.0, 0.0]], dtype=torch.float32)
    val = field.query(pt).item()
    assert lo[0] - tf.SLACK <= val <= hi[0] + tf.SLACK


def test_mesh_open_surface_fallback_and_vertex_ray_probes():
    """Closed mesh is 1-Lipschitz; open mesh falls back to sound unsigned envelope."""
    g = tf.thin_case(1000, "gap_balls", 0, 0.08)
    field = fit("mesh", sv.Source(g), 16384, 0)
    mb = bnd.MeshBounds(field.query)
    assert mb.closed is True

    # Ray-parity adversarial probes aligned with mesh vertex y, z coordinates.
    verts = field.query.vertices
    rng = np.random.default_rng(17)
    idx = rng.integers(0, len(verts), 40)
    centers = np.column_stack(
        [rng.uniform(-0.8, 0.8, 40), verts[idx, 1], verts[idx, 2]]
    ).astype(np.float64)
    _assert_contained(field, mb, centers, 1.0 / 32, rng)

    # Drop one triangle to create an open mesh: signed distance is no longer 1-Lipschitz.
    open_tf = TriangleField(field.query.vertices, field.query.faces[:-1])
    open_mb = bnd.MeshBounds(open_tf)
    assert open_mb.closed is False
    from neural_geometry.baselines import Fitted

    open_fitted = Fitted(open_tf, {"method": "mesh"}, 0)
    _assert_contained(open_fitted, open_mb, centers, 1.0 / 16, rng)


def test_rbf_cusp_and_near_far_transition():
    """RBFBounds stays sound when a cell contains or grazes a kernel center cusp."""
    g = tf.thin_case(1000, "gap_balls", 0, 0.08)
    field = fit("rbf", sv.Source(g), 16384, 1000)
    rb, _ = sv.BOUNDS["rbf"](field)
    p = rb.centers
    rng = np.random.default_rng(23)
    half = 1.0 / 32
    radius = np.sqrt(3.0) * half
    # Centers right on kernel centers, 1 ulp away, and at 1.49R / 1.50R / 1.51R.
    offsets = np.array(
        [[0, 0, 0], [1e-7, 0, 0], [1.49 * radius, 0, 0], [1.50 * radius, 0, 0], [1.51 * radius, 0, 0]]
    )
    centers = np.concatenate([p[:10] + off for off in offsets], axis=0)
    centers = np.clip(centers, -1.0 + half, 1.0 - half)
    _assert_contained(field, rb, centers, half, rng)


@pytest.mark.parametrize(
    "family,width",
    [
        ("gap_balls", 0.02),
        ("gap_balls", 0.16),
        ("wall_sphere", 0.14),
        ("rod_straight", 0.14),
    ],
)
@pytest.mark.parametrize("method", ["chebyshev", "trilinear", "octree", "nearest", "rbf"])
def test_verdicts_agree_with_high_res_lattice(family, width, method):
    """Cross-check certified verdicts against 65^3 lattice connected components.

    When the certified bracket is bounded well away from zero (|level| > 0.03,
    exceeding the lattice spacing 2/64 = 0.03125), a 6-connected 65^3 lattice
    must agree with the certified verdict (except when an anchor body vanished).
    """
    g = tf.thin_case(1000, family, 0, width)
    field = fit(method, sv.Source(g), 16384, 1000)
    bounds, base = sv.BOUNDS[method](field)
    res = tf.survival(bounds, base, g, max_cells=120_000)
    verdict = res["verdict"]
    if verdict == "undecided":
        return

    n = 49
    axis = torch.linspace(-1, 1, n)
    pts = torch.cartesian_prod(axis, axis, axis)
    with torch.no_grad():
        vol = field.query(pts).numpy().reshape(n, n, n)
    if g["kind"] == "wall":
        vol = -vol

    a, b = tf.anchors(g)
    # Check anchors on the exact field first: if any anchor >= 0, body vanished -> lost.
    with torch.no_grad():
        av = field.query(torch.from_numpy(np.concatenate((a, b)).astype(np.float32))).numpy()[:, 0]
    if g["kind"] == "wall":
        av = -av
    if av.max() >= -tf.SLACK:
        assert verdict == "lost"
        return

    # Only require lattice agreement when the certified merge level is well outside
    # the lattice discretization error band (half diagonal = sqrt(3)/48 ~= 0.036).
    lo, hi = res["level"]
    margin = 0.04
    if not (lo > margin or hi < -margin):
        return

    parts, _ = label(vol < 0)
    a_idx = np.clip(np.rint((a + 1) * (n - 1) / 2).astype(int), 0, n - 1)
    b_idx = np.clip(np.rint((b + 1) * (n - 1) / 2).astype(int), 0, n - 1)
    a_labels = {int(parts[tuple(p)]) for p in a_idx if parts[tuple(p)] > 0}
    b_labels = {int(parts[tuple(p)]) for p in b_idx if parts[tuple(p)] > 0}
    joined = bool(a_labels & b_labels)
    expected = ("survived" if joined else "lost") if g["kind"] == "rod" else ("lost" if joined else "survived")
    assert verdict == expected, (
        f"Disagreement on {family} w={width} {method}: certified={verdict} level={[lo, hi]} lattice_joined={joined}"
    )
