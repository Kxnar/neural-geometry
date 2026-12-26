"""Attempts to find a point of a fitted field outside its cell bounds.

Corners, faces, random points and points a few float32 steps from cell and patch
borders; cells across several patches; fields whose large terms cancel; and one case
for every special branch. The bounds must hold without the certifier's extra slack.
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import torch
from scipy.ndimage import label

from neural_geometry import bounds as bnd
from neural_geometry import survival as sv
from neural_geometry import thin_features as tf
from neural_geometry.baselines import Fitted, fit, grid_query, octree_query
from neural_geometry.chebyshev import ChebyshevField, evaluate_reference_f64
from neural_geometry.models import Field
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
    "adaptive",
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


def _assert_contained(field, bounds, centers, half, rng, slack=1e-12):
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
    assert (v0 >= lo0).all() and (v0 <= hi0).all()


def test_nearest_points_next_to_a_voxel_border():
    """x + 1 rounds to the border in float32, so the query returns the next voxel."""
    g = tf.thin_case(1000, "wall_sphere", 0, 0.1)
    field = fit("nearest", sv.Source(g), 4096, 0)
    bounds, base = sv.BOUNDS["nearest"](field)
    x = np.nextafter(np.float32(0.125), np.float32(0))
    value = field.query(torch.tensor([[x, 0.0625, 0.0625]], dtype=torch.float32)).item()
    below = field.query(torch.tensor([[0.124, 0.0625, 0.0625]])).item()
    assert value != below
    low, high = bounds(np.full((1, 3), 0.0625), 1 / base)
    assert low[0] <= value <= high[0]

    # On an even grid x = 0 is a border itself.
    rng = np.random.default_rng(3)
    values = rng.uniform(-1, 1, (10, 10, 10)).astype(np.float32)
    even = Fitted(partial(grid_query, values, 0), {}, 0)
    centers = np.array([[-1 / 18, 0, 0], [1 / 18, 0, 0]])
    _assert_contained(even, bnd.NearestBounds(values), centers, 1 / 18, rng)


def _large_fields():
    """Fields of size 1000 with small values around the origin."""
    rng = np.random.default_rng(12)
    sign = np.array([[[1, -1], [-1, 1]], [[-1, 1], [1, -1]]], np.float32)
    corners = 1000 * sign
    yield "trilinear", partial(grid_query, corners, 1), bnd.TrilinearBounds(corners)
    values = torch.from_numpy(corners.reshape(1, 8))
    links = torch.tensor([-1], dtype=torch.int32)
    yield "octree", partial(octree_query, values, links), bnd.OctreeBounds(values.numpy(), links.numpy())
    # The value at the origin is the alternating sum over even degrees: it cancels.
    coeff = np.zeros((25, 25, 25), np.float32)
    coeff[::4, 0, 0], coeff[2::4, 0, 0] = 1000 / 7, 1000 / 6
    for table in (False, True):
        yield "chebyshev", ChebyshevField(coeff), tf.ChebyshevBounds(coeff, use_table=table)
    p, w = (rng.uniform(-1, 1, (64, 3)), rng.normal(size=64) * 1000)
    p, w = (torch.from_numpy(x.astype(np.float32)) for x in (p, w))
    query = lambda x: torch.cdist(x, p) @ w[:, None]
    yield "rbf", query, bnd.RBFBounds(p.numpy(), w.numpy())
    torch.manual_seed(0)
    model = Field("siren", 32, 2)
    with torch.no_grad():
        for x in model.parameters():
            x *= 3
    yield "siren", model, bnd.siren_bounds(model)


def test_rounding_allowances_grow_with_the_terms_not_with_the_value():
    rng = np.random.default_rng(13)
    points = np.concatenate((rng.uniform(-0.01, 0.01, (3000, 3)), rng.uniform(-1, 1, (1000, 3))))
    points = points.astype(np.float32)
    for name, query, bounds in _large_fields():
        with torch.no_grad():
            value = query(torch.from_numpy(points)).numpy()[:, 0]
        low, high = bounds(points.astype(float), 0.0)
        assert ((low <= value) & (value <= high)).all(), name
        # The allowance is not vacuous either.
        assert (high - low).max() < 1e-3 * np.abs(value).max() + 0.01, name


def test_chebyshev_bounds_hold_for_random_large_coefficients():
    rng = np.random.default_rng(14)
    coeff = (rng.normal(size=(17, 17, 17)) * 10).astype(np.float32)
    bounds = tf.ChebyshevBounds(coeff)
    for half in (1 / 6, 1 / 32, 1 / 1024):
        n = round(1 / half)
        centers = (2 * rng.integers(0, n, (30, 3)) + 1) / n - 1
        points = centers[:, None] + half * np.concatenate((tf.CORNER, rng.uniform(-1, 1, (60, 3))))
        value = evaluate_reference_f64(coeff, points.reshape(-1, 3)).reshape(30, -1)
        low, high = bounds(centers, half)
        assert (value.min(1) >= low).all() and (value.max(1) <= high).all()


@pytest.mark.parametrize("activation", ["sine", "relu"])
def test_activation_relaxations_contain_the_function(activation):
    rng = np.random.default_rng(15)
    n = 4000
    middle = rng.uniform(-8, 8, (n, 1))
    slope = rng.normal(size=(n, 3, 1)) * 10 ** rng.uniform(-6, 1, (n, 1, 1))
    radius = 10 ** rng.uniform(-9, 1, (n, 1)) * rng.integers(0, 2, (n, 1))
    out, tilt, rest = getattr(bnd.NetworkBounds, activation)(middle, slope, radius)
    f = np.sin if activation == "sine" else lambda z: np.maximum(z, 0)
    t = np.concatenate((np.broadcast_to(tf.CORNER, (n, 8, 3)), rng.uniform(-1, 1, (n, 200, 3))), 1)
    e = np.concatenate((np.tile([-1, 1], 4), rng.uniform(-1, 1, 200)))
    z = middle + (t @ slope)[..., 0] + radius * e
    line = out + (t @ tilt)[..., 0]
    assert (np.abs(f(z) - line) <= rest + 1e-12).all()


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
    assert lo[0] <= val <= hi[0]


def test_mesh_open_surface_fallback_and_vertex_ray_probes():
    """An open mesh has no sign, so nothing may be proved about it."""
    g = tf.thin_case(1000, "gap_balls", 0, 0.08)
    field = fit("mesh", sv.Source(g), 16384, 0)
    mb = bnd.mesh_bounds(field.query)
    assert bnd.closed(field.query.faces)

    # Ray-parity adversarial probes aligned with mesh vertex y, z coordinates.
    verts = field.query.vertices
    rng = np.random.default_rng(17)
    idx = rng.integers(0, len(verts), 40)
    centers = np.column_stack(
        [rng.uniform(-0.8, 0.8, 40), verts[idx, 1], verts[idx, 2]]
    ).astype(np.float64)
    _assert_contained(field, mb, centers, 1.0 / 32, rng)

    # Drop the triangle furthest from the rays, which go towards +x from the anchors.
    faces = field.query.faces
    first = verts[faces][:, :, 0].max(1).argmin()
    open_tf = TriangleField(verts, np.delete(faces, first, 0))
    open_mb = bnd.mesh_bounds(open_tf)
    assert not bnd.closed(open_tf.faces)
    open_fitted = Fitted(open_tf, {"method": "mesh"}, 0)
    _assert_contained(open_fitted, open_mb, centers, 1.0 / 16, rng)
    # Both balls are there, so the parts are not proved lost.
    ends = torch.from_numpy(np.concatenate(tf.anchors(g))).float()
    assert (open_tf(ends) < 0).all()
    assert tf.survival(open_mb, 16, g, max_cells=20_000)["verdict"] == "undecided"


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
@pytest.mark.parametrize("method", ["chebyshev", "adaptive", "trilinear", "octree", "nearest", "rbf"])
def test_verdicts_agree_with_high_res_lattice(family, width, method):
    """Both certifiers agree with connected components of a 49^3 lattice.

    When the certified bracket is bounded well away from zero (|level| > 0.03,
    comparable to the lattice spacing 1/24), a 6-connected lattice
    must agree with the certified verdict (except when an anchor body vanished).
    """
    g = tf.thin_case(1000, family, 0, width)
    field = fit(method, sv.Source(g), 16384, 1000)
    bounds, base = sv.BOUNDS[method](field)
    res = tf.survival(bounds, base, g, tol=np.inf, max_cells=120_000)
    verdict = res["verdict"]
    quick = tf.survival(bounds, base, g, max_cells=120_000)["verdict"]
    assert "undecided" in (quick, verdict) or quick == verdict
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
