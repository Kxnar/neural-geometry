"""The compiled adaptive kernel must agree with NumPy and refuse bad arguments."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import neural_geometry
from neural_geometry import adaptive_chebyshev as ac
from neural_geometry import benchmark

native = pytest.mark.skipif(ac._native is None, reason="compiled extension not built")


def test_stale_extension_falls_back_to_python(monkeypatch):
    def unexpected(*args):
        pytest.fail("stale binary was called")

    old = SimpleNamespace(symbols=unexpected, check=unexpected, evaluate=unexpected)
    monkeypatch.setattr(neural_geometry, "_adaptive", old, raising=False)
    monkeypatch.setattr(ac, "_native", ac._load_native())
    assert ac._native is None
    levels = [(np.array([[4, 0, 0, 0]]), np.array([False]), np.array([0]))]
    field = ac.AdaptiveField(ac.encode(levels, 1, 0.125, 1.5))
    assert field.rows is None
    assert field(torch.zeros(1, 3)).item() == 0.5


def test_numpy_fallback_propagates_nan_on_each_axis(monkeypatch):
    monkeypatch.setattr(ac, "_native", None)
    levels = [(np.array([[4, 0, 0, 0]]), np.array([False]), np.array([0]))]
    field = ac.AdaptiveField(ac.encode(levels, 1, 0.125, 1.5))
    points = torch.zeros(4, 3)
    points[:3].fill_diagonal_(float("nan"))
    with np.errstate(invalid="raise"):
        out = field(points)
    assert out[:3].isnan().all()
    assert out[3].item() == 0.5


@pytest.fixture(scope="module", params=[1, 5, 8])
def fields(request):
    """The same blob decoded with and without the kernel."""
    labels = benchmark.Source(benchmark.case(1002, "csg", 0))
    degree = request.param
    blob = ac.compress(labels, 6000, ac.Settings(degree=degree, samples=degree + 2))
    compiled = ac.AdaptiveField(blob)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ac, "_native", None)
        plain = ac.AdaptiveField(blob)
    assert plain.rows is None
    return compiled, plain


def probes():
    """Random points, points on many leaf faces and points a few ulps off them."""
    axis = torch.linspace(-1, 1, 17)
    grid = torch.cartesian_prod(axis, axis, axis)
    p = torch.rand(5003, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    off = [torch.nextafter(grid, torch.full_like(grid, v)) for v in (-1.0, 1.0)]
    return torch.cat((p, grid, *off))


def test_both_decoders_read_the_same_field(fields):
    compiled, plain = fields
    for name in ("columns", "link", "depth", "cell", "top"):
        np.testing.assert_array_equal(getattr(compiled, name), getattr(plain, name))


@native
@pytest.mark.parametrize("simd", [True, False])
def test_kernel_matches_numpy(fields, simd):
    compiled, plain = fields
    compiled.simd = simd
    p = probes()
    assert (compiled(p) - plain(p)).abs().max() < 4e-6
    for n in (0, 1, 7, 8, 9, 63, 64, 65):
        assert compiled(p[:n]).shape == (n, 1)
        # Eight points at a time or one by one: rounding may differ, no more.
        assert torch.allclose(compiled(p[:n]), compiled(p)[:n], rtol=0, atol=2e-6)
    strided = p.flip(0).T.contiguous().T
    assert torch.equal(compiled(strided), compiled(p.flip(0)))


@native
@pytest.mark.parametrize("simd", [True, False])
def test_kernel_survives_any_float(fields, simd):
    compiled, _ = fields
    compiled.simd = simd
    odd = torch.tensor([np.nan, np.inf, -np.inf, 1e38, -1e38, 5.0, -5.0, 0.0, 1e-45])
    p = torch.cartesian_prod(odd, odd, odd)
    out = compiled(p)[:, 0]
    assert out[p.isnan().any(1)].isnan().all()
    assert torch.isfinite(out[(p.abs() <= 1).all(1)]).all()


@native
def test_kernel_refuses_inconsistent_arrays(fields):
    f = fields[0]
    p, out = np.zeros((4, 3), np.float32), np.zeros(4, np.float32)
    good = [f.rows, f.link, f.top, f.degree, ac.TOP, ac.MAX_DEPTH, p, out, True]
    ac._native.evaluate(*good)
    for at, value in [
        (0, f.rows[:-1]),
        (0, f.rows[:, :4].copy()),
        (0, f.rows.astype(float)),
        (1, f.link[:-1]),
        (2, f.top[:-1]),
        (3, 0),
        (3, 13),
        (4, 3),
        (5, 11),
        (6, p[:, :2].copy()),
        (7, out[:3]),
    ]:
        bad = list(good)
        bad[at] = value
        with pytest.raises((ValueError, TypeError)):
            ac._native.evaluate(*bad)
    for link in ([0], [1], [-1, 0], [5] + [-1] * 8):
        with pytest.raises(ValueError):
            ac._native.check(np.array(link, np.int32), np.zeros(1, np.int32))
    with pytest.raises(ValueError):
        ac._native.check(f.link, np.array([len(f.link)], np.int32))


@native
def test_symbol_decoder_refuses_bad_tables():
    freq = np.stack([ac.frequencies((128, 128, 128))])
    blob = ac.rans_encode([(np.zeros(9, int), np.full(9, ac.LIMIT))], freq, 2)
    read = ac.Decoder(freq, 2, blob, b"")
    for context in ([1], [-1], [1 << 40]):
        with pytest.raises(ValueError):
            read(np.array(context, np.int64))
    np.testing.assert_array_equal(read(np.zeros(9, np.int64)), 0)
    read.finish()
    with pytest.raises(ValueError, match="truncated"):
        read(np.zeros(100_000, np.int64))
