"""The adaptive codec: exact bytes, budgets, determinism and sound bounds."""

import struct
import zlib
from fractions import Fraction

import numpy as np
import pytest
import torch

from neural_geometry import adaptive_chebyshev as ac
from neural_geometry import benchmark
from neural_geometry import thin_features as tf
from neural_geometry.baselines import Infeasible, fit


class Source:
    def __init__(self, g):
        self.g, self.count = g, 0

    def __call__(self, p):
        self.count += len(p)
        exact = tf.thin_sdf if "width" in self.g else benchmark.field
        return exact(p.double(), self.g).float()


@pytest.fixture(scope="module")
def plates():
    g = tf.thin_case(1001, "gap_plates", 0, 0.08)
    return g, ac.compress(Source(g), 16000)


def random_levels(rng, degree, spread):
    levels, n = [], 1
    for depth in range(4):
        values = rng.laplace(0, spread, (n, len(ac.exponents(degree))))
        split = rng.random(n) < (0.7 if depth < 3 else 0)
        if depth == 0:
            split[:] = True
        fine = rng.integers(0, ac.FINE, n)
        levels.append((np.rint(values).astype(np.int64), split, fine))
        n = 8 * split.sum()
        if not n:
            break
    return levels


@pytest.mark.parametrize("degree,spread", [(1, 0.2), (3, 3), (5, 0.5), (5, 900), (6, 1e5)])
def test_symbols_round_trip_exactly(degree, spread):
    levels = random_levels(np.random.default_rng(degree), degree, spread)
    blob = ac.encode(levels, degree, 0.125, 1.5)
    read, *settings = ac.decode(blob)
    assert settings == [degree, 0.125, 1.5]
    assert len(read) == len(levels)
    for old, new in zip(levels, read):
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)
    assert ac.encode(read, *settings) == blob


@pytest.mark.parametrize("degree", [1, 5, 8, ac.MAX_DEGREE])
def test_restriction_is_exact(degree):
    """Against rational arithmetic, so that every machine decodes the same bits."""

    def chebyshev(x):
        t = [Fraction(1), x]
        while len(t) <= degree:
            t.append(2 * x * t[-1] - t[-2])
        return t

    e = ac.exponents(degree)
    rows = np.random.default_rng(0).choice(len(e), min(len(e), 12), replace=False)
    point = [Fraction(3, 7), Fraction(-5, 9), Fraction(2, 11)]
    child = [chebyshev(v) for v in point]
    for octant, matrix in zip(ac.OCTANTS, ac.restriction(degree)):
        parent = [chebyshev((v + 2 * int(o) - 1) / 2) for v, o in zip(point, octant)]
        for row in rows:
            i, j, k = e[row]
            found = sum(
                Fraction(float(c)) * child[0][p] * child[1][q] * child[2][r]
                for c, (p, q, r) in zip(matrix[row], e)
            )
            assert found == parent[0][i] * parent[1][j] * parent[2][k]


def test_symbol_counts_fill_the_coder_exactly():
    rng = np.random.default_rng(0)
    for model in [(0, 0, 0), (255, 255, 255), *rng.integers(0, 256, (200, 3))]:
        f = ac.frequencies(model)
        assert f.sum() == ac.MASS and f.min() >= 1
        np.testing.assert_array_equal(f, f[::-1])


def test_damaged_bytes_are_rejected(plates):
    blob = plates[1]
    cuts = [blob[:n] for n in (*range(0, 300, 7), len(blob) // 2, len(blob) - 1)]
    for bad in (*cuts, blob + b"\0\0", b"\0" + blob[1:]):
        with pytest.raises(ValueError):
            ac.decode(bad)
    rng = np.random.default_rng(0)
    for at in (*range(60), *rng.integers(0, len(blob), 60)):
        bad = bytearray(blob)
        bad[at] ^= 1 << rng.integers(8)
        with pytest.raises(ValueError):
            ac.decode(bytes(bad))


def sealed(blob):
    """The same bytes with a checksum that matches."""
    n = ac.HEADER.size
    crc = zlib.crc32(blob[n + 4 :], zlib.crc32(blob[:n]))
    return blob[:n] + struct.pack("<I", crc) + blob[n + 4 :]


def test_hostile_bytes_cannot_crash_the_decoder():
    g = tf.thin_case(1001, "rod_straight", 0, 0.08)
    blob = ac.compress(Source(g), 3000)
    assert sealed(blob) == blob
    rng = np.random.default_rng(1)
    p = torch.rand(20, 3) * 2 - 1
    refused = 0
    for trial in range(300):
        bad = bytearray(blob)
        # Half of the damage goes to the header and models, where it hurts most.
        limit = 200 if trial % 2 else len(blob)
        for at in rng.integers(0, limit, rng.integers(1, 6)):
            bad[at] = rng.integers(256)
        try:
            field = ac.AdaptiveField(sealed(bytes(bad)))
        except ValueError:
            refused += 1
        else:
            assert torch.isfinite(field(p)).all()
    assert refused > 250


def test_a_few_bytes_cannot_claim_a_huge_tree():
    size = len(ac.exponents(5))
    levels, n = [], 1
    for depth in range(6):
        zero = np.zeros((n, size), np.int64)
        levels.append((zero, np.full(n, depth < 5), np.zeros(n, np.int64)))
        n *= 8
    blob = ac.encode(levels, 5, 0.1, 1.0)
    assert len(blob) < 40000  # for 37,449 nodes
    with pytest.raises(ValueError, match="more nodes"):
        ac.decode(blob)


def test_label_limit_is_kept():
    labels = Source(benchmark.case(1001, "csg", 0))
    blob = ac.compress(labels, 16000, ac.Settings(degree=3, samples=5, max_labels=60000))
    assert blob is not None and 30000 < labels.count <= 60000


@pytest.mark.parametrize("budget", [4096, 16384, 65536, 1 << 20])
def test_budget_and_accounting(budget):
    g = benchmark.case(1001, "csg", 0)
    labels = Source(g)
    model = fit("adaptive", labels, budget, 0)
    storage = model.storage()
    assert storage["total_bytes"] <= budget
    assert labels.count > 0
    p = torch.rand(4000, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    rms = lambda m: (m.query(p) - Source(g)(p)).square().mean().sqrt()
    if budget <= 65536:
        blob = ac.compress(Source(g), budget - 128)
        assert storage["payload_bytes"] == len(blob) > 0.9 * budget
        assert torch.equal(ac.AdaptiveField(blob)(p), model.query(p))
        assert rms(model) < 0.5 * rms(fit("chebyshev", Source(g), budget, 0))


def test_infeasible_budget():
    g = benchmark.case(1001, "csg", 0)
    with pytest.raises(Infeasible):
        fit("adaptive", Source(g), 170, 0)


def test_an_interpolant_is_refused():
    with pytest.raises(ValueError, match="samples"):
        ac.compress(None, 1000, ac.Settings(degree=5, samples=6))


def test_periodic_field_is_not_mistaken_for_a_constant():
    g = benchmark.case(1000, "periodic", 1)
    model = fit("adaptive", Source(g), 65536, 0)
    p = torch.rand(4000, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    assert (model.query(p) - Source(g)(p)).abs().max() < 1e-3


def test_query_covers_faces_and_the_whole_cube(plates):
    field = ac.AdaptiveField(plates[1])
    axis = torch.linspace(-1, 1, 17)
    p = torch.cartesian_prod(axis, axis, axis)
    assert (field(p) - Source(plates[0])(p)).abs().max() < 0.05
    leaf = field.locate((p.numpy().astype(float) + 1) / 2)
    low = field.cell[leaf] * 0.5 ** field.depth[leaf][:, None].astype(float)
    side = 0.5 ** field.depth[leaf][:, None].astype(float)
    unit = (p.numpy().astype(float) + 1) / 2
    assert ((unit >= low) & (unit <= low + side)).all()


@pytest.mark.parametrize("n", [4, 32, 256])
def test_bounds_contain_dense_samples_across_seams(plates, n):
    field = ac.AdaptiveField(plates[1])
    rng = np.random.default_rng(n)
    centers = (2 * rng.integers(0, n, (300, 3)) + 1) / n - 1
    low, high = ac.AdaptiveBounds(field)(centers, 1 / n)
    offset = rng.uniform(-1, 1, (300, 80, 3))
    # Half of the coordinates lie on faces, where neighbours may own the point.
    offset[:, 27:54][rng.random((300, 27, 3)) < 0.5] = 1
    offset[:, :27] = ac.cube(np.array([-1.0, 0, 1]))
    p = torch.from_numpy((centers[:, None] + offset / n).reshape(-1, 3))
    value = field(p).numpy().reshape(300, 80)
    assert (value.min(1) >= low).all() and (value.max(1) <= high).all()
    if n == 256:
        assert np.median((high - low) / (value.max(1) - value.min(1))) < 1.2


def test_gap_lost_by_the_global_polynomial_is_certified(plates):
    field = ac.AdaptiveField(plates[1])
    found = tf.survival(ac.AdaptiveBounds(field), 32, plates[0], max_cells=300_000)
    assert found["verdict"] == "survived"
    other = fit("chebyshev", Source(plates[0]), 16384, 0)
    bounds = tf.ChebyshevBounds(other.query.coeff, blocks=8)
    assert tf.survival(bounds, 32, plates[0], max_cells=300_000)["verdict"] == "lost"


def test_audit_finds_and_repairs_a_gap_no_label_saw():
    g = tf.thin_case(1000, "gap_plates", 0, 0.02)
    blobs = [
        ac.compress(Source(g), 65408, ac.Settings(audits=audits)) for audits in (0, 3)
    ]
    missed = [ac.audit(Source(g), blob, ac.Settings()).sum() for blob in blobs]
    assert missed[0] > 0 and missed[1] < missed[0]
    # The gap's middle plane must stay outside. Before the repair it does not.
    a, b, _, _ = tf._dimensions(g)
    q = np.random.default_rng(0).uniform(-1, 1, (200_000, 3)) * [a, b, 0]
    p = torch.from_numpy(q @ tf.rotation_matrix(g["rotation"]).T + g["center"]).float()
    lowest = [ac.AdaptiveField(blob)(p).min() for blob in blobs]
    assert lowest[0] < 0 < lowest[1]
