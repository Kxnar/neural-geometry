"""Soundness of the certified merge levels: bounds must hold, verdicts must agree."""

import numpy as np
import pytest
import torch

from neural_geometry import thin_features as tf
from neural_geometry.baselines import fit


class Source:
    def __init__(self, g):
        self.g, self.count = g, 0

    def __call__(self, p):
        self.count += len(p)
        return tf.thin_sdf(p.double(), self.g).float()


def cells(rng, count, half):
    n = round(1 / half)
    return (2 * rng.integers(0, n, (count, 3)) + 1) * half - 1


@pytest.mark.parametrize("family", tf.FAMILIES)
def test_exact_field_is_a_distance_with_the_stated_merge_level(family):
    g = tf.thin_case(5, family, 3, 0.12)
    p = torch.rand(4000, 3, dtype=torch.float64) * 2 - 1
    q = p + 1e-4 * torch.nn.functional.normalize(torch.randn_like(p), dim=1)
    slope = (tf.thin_sdf(p, g) - tf.thin_sdf(q, g)).abs().max().item() / 1e-4
    assert 0.99 < slope <= 1 + 1e-6
    a, b = tf.anchors(g)
    assert np.abs(np.concatenate((a, b))).max() <= 1
    result = tf.survival(tf.lipschitz_bounds(Source(g)), 32, g, max_cells=150_000)
    low, high = result["level"]
    assert low <= tf.true_level(g) <= high
    assert result["verdict"] == "survived"


def test_shapes_stay_inside_the_cube():
    edge = torch.rand(3000, 3, dtype=torch.float64) * 2 - 1
    axis = torch.arange(3000) % 3
    edge[torch.arange(3000), axis] = edge[torch.arange(3000), axis].sign()
    for family in tf.FAMILIES:
        for i in range(30):
            assert tf.thin_sdf(edge, tf.thin_case(6, family, i)).min() > 0, (family, i)


def test_minimax_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(3, 12))
        pairs = np.array([(i, j) for i in range(n) for j in range(i)])
        edges = pairs[rng.random(len(pairs)) < 0.35].T
        weight = rng.integers(0, 6, n).astype(float)
        weight[0] = -np.inf
        best = np.inf
        for level in np.unique(weight):
            seen, stack = {0}, [0]
            while stack:
                here = stack.pop()
                for s, t in edges.T:
                    for u, v in ((s, t), (t, s)):
                        if u == here and v not in seen and weight[v] <= level:
                            seen.add(v)
                            stack.append(v)
            if n - 1 in seen and weight[0] <= level:
                best = level
                break
        assert tf._minimax(weight, edges, 0, n - 1) == best


@pytest.mark.parametrize("method", ["chebyshev", "trilinear", "octree"])
def test_cell_bounds_contain_dense_samples(method):
    rng = np.random.default_rng(1)
    g = tf.thin_case(5, "gap_plates", 1, 0.05)
    field = fit(method, Source(g), 16384, 0)
    base = 32
    if method == "chebyshev":
        bounds = tf.ChebyshevBounds(field.query.args[0], blocks=8)
    else:
        bounds = tf.multilinear_bounds(field.query)
        base = field.metadata.get("resolution", 33) - 1
    for scale in (1, 4):
        half = 1 / (base * scale)
        centers = cells(rng, 400, half)
        # Corner cells: polynomial derivatives are largest there.
        centers[:8] = tf.CORNER * (1 - half)
        low, high = bounds(centers, half)
        # Stay a hair inside so patch borders belong to one cell only.
        offsets = rng.uniform(-1, 1, (400, 60, 3))
        offsets[:, :8] = tf.CORNER
        points = centers[:, None] + offsets * half * (1 - 1e-5)
        value = field.query(torch.from_numpy(points.reshape(-1, 3)).float())
        value = value.numpy().reshape(400, 60)
        assert (value.min(1) >= low - tf.SLACK).all()
        assert (value.max(1) <= high + tf.SLACK).all()


@pytest.mark.parametrize("width", [0.04, 0.3])
def test_verdict_agrees_with_connected_components(width):
    from scipy.ndimage import label

    g = tf.thin_case(5, "gap_balls", 0, width)
    field = fit("chebyshev", Source(g), 16384, 0)
    result = tf.survival(
        tf.ChebyshevBounds(field.query.args[0], blocks=8), 32, g, max_cells=300_000
    )
    axis = torch.linspace(-1, 1, 65)
    volume = field.query(torch.cartesian_prod(axis, axis, axis)).reshape(65, 65, 65)
    parts, _ = label(volume.numpy() < 0)
    a, b = (np.rint((p[0] + 1) * 32).astype(int) for p in tf.anchors(g))
    joined = parts[tuple(a)] == parts[tuple(b)]
    assert result["verdict"] == ("lost" if joined else "survived")
    assert joined == (width == 0.04)


def test_a_missing_body_counts_as_lost():
    g = tf.thin_case(5, "gap_balls", 0, 0.1)
    far = tf.lipschitz_bounds(lambda p: torch.full((len(p), 1), 0.5), 0.0)
    assert tf.survival(far, 8, g)["verdict"] == "lost"
