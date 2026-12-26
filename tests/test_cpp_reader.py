"""cpp/adaptive_field.hpp must agree with the Python decoder on good and on bad files."""

import re
import struct
import subprocess
import zlib

import numpy as np
import pytest
import torch

from neural_geometry import adaptive_chebyshev as ac
from scripts.fuzz_seeds import seeds

SEEDS = dict(seeds())
native = pytest.mark.skipif(ac._native is None, reason="compiled extension not built")


def read_native(blob):
    degree, link, coeff = ac._native.decode(blob)
    link = np.frombuffer(link, np.int32)
    nested = np.frombuffer(coeff, np.float32).reshape(len(link), -1)
    rows = np.empty_like(nested)
    rows[:, np.lexsort(ac.exponents(degree).T[::-1])] = nested
    return degree, link, rows


def same(ours, theirs):
    """Equal to the last bit; NaN and the sign of zero count."""
    return ours[0] == theirs[0] and all(a.tobytes() == b.tobytes() for a, b in zip(ours[1:], theirs[1:]))


def test_the_corpus_covers_the_format():
    fields = [ac.expand(blob) for blob in SEEDS.values()]
    assert len(fields) >= 30
    assert {5, 8, ac.MAX_DEGREE} < {f[0] for f in fields}
    assert min(len(f[1]) for f in fields) == 1
    deepest = [len(ac.decode(blob)[0]) - 1 for blob in SEEDS.values()]
    assert min(deepest) == 0 and max(deepest) == ac.MAX_DEPTH


@native
@pytest.mark.parametrize("name", SEEDS)
def test_coefficients_agree_bit_for_bit(name):
    assert same(read_native(SEEDS[name]), ac.expand(SEEDS[name]))


def attempt(read, blob):
    try:
        return read(blob)
    except ValueError:
        return None


@native
@pytest.mark.parametrize("name", [n for n in SEEDS if len(SEEDS[n]) < 4000][::4])
def test_damaged_files_are_judged_alike(name):
    rng, good, outcomes = np.random.default_rng(len(name)), SEEDS[name], []
    for case in range(60):
        blob = bytearray(good)
        kind = case % 4
        if kind == 0:
            del blob[int(rng.integers(len(blob))) :]
        elif kind == 1:
            blob += rng.bytes(int(rng.integers(1, 5)))
        for _ in range(int(rng.integers(1, 4)) if kind > 1 else 0):
            # Half of the changes go to the header and the statistics.
            end = len(blob) if rng.random() < 0.5 else min(len(blob), 80)
            blob[int(rng.integers(end))] ^= 1 << int(rng.integers(8))
        if len(blob) >= 24 and case % 20:
            blob[20:24] = struct.pack("<I", zlib.crc32(blob[24:], zlib.crc32(blob[:20])))
        ours, theirs = attempt(read_native, bytes(blob)), attempt(ac.expand, bytes(blob))
        assert (ours is None) == (theirs is None), (case, bytes(blob))
        assert ours is None or same(ours, theirs)
        outcomes.append(ours is None)
    assert any(outcomes)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """The example program, built with the compiler that builds the extensions."""
    pytest.importorskip("setuptools")
    from distutils.ccompiler import new_compiler
    from distutils.errors import CCompilerError, DistutilsPlatformError
    from distutils.sysconfig import customize_compiler

    folder, compiler = tmp_path_factory.mktemp("sample"), new_compiler()
    customize_compiler(compiler)
    msvc = compiler.compiler_type == "msvc"
    flags = ["/std:c++17", "/EHsc", "/O2"] if msvc else ["-std=c++17", "-O2"]
    try:
        objects = compiler.compile(["cpp/sample.cpp"], str(folder), extra_postargs=flags)
        compiler.link_executable(objects, "sample", str(folder), target_lang="c++")
    except (CCompilerError, DistutilsPlatformError) as error:
        pytest.skip(f"no C++ compiler: {error}")
    return str(next(p for p in folder.iterdir() if p.stem == "sample"))


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("name", [n for n in SEEDS if n.endswith("scale3")][::3])
def test_values_and_gradients(sample, tmp_path, name):
    path = tmp_path / "field.ngac"
    path.write_bytes(SEEDS[name])
    field = ac.AdaptiveField(SEEDS[name])
    p = torch.rand(100, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    p[:8] = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * 3)
    p[8:16] = torch.round(p[8:16] * 8) / 8  # on faces between leaves
    lines = run(sample, path, *(f"{v:.9g}" for v in p.flatten().tolist())).stdout
    found = np.array(re.findall(r"[-+.\de]+", lines.replace("gradient", "")), float).reshape(-1, 4)
    leaf = field.locate((p.numpy().astype(float) + 1) / 2)
    margin = ac.AdaptiveBounds(field).margin[leaf]
    exact, slope = polynomial(field, leaf, p.numpy().astype(float))
    assert (np.abs(found[:, 0] - field(p)[:, 0].numpy()) <= 2 * margin).all()
    assert (np.abs(found[:, 0] - exact) <= margin).all()
    size = np.abs(field.coeff[leaf]).sum(1) * 2.0 ** field.depth[leaf] * field.degree**2
    assert (np.abs(found[:, 1:] - slope) <= 1e-5 * size[:, None]).all()


def polynomial(field, leaf, p):
    """Value and gradient in float64."""
    scale = 2.0 ** field.depth[leaf][:, None]
    x = p * scale - (2 * field.cell[leaf] + 1 - scale)
    e, c = ac.exponents(field.degree), field.coeff[leaf].astype(float)
    t = ac.basis(x, field.degree)
    d = np.stack([np.polynomial.Chebyshev.basis(k).deriv()(x) for k in range(field.degree + 1)], -1)
    parts = lambda use: np.prod([use[a][:, a, e[:, a]] for a in range(3)], 0)
    slope = [(c * parts([d if a == b else t for b in range(3)])).sum(1) for a in range(3)]
    return (c * parts([t, t, t])).sum(1), np.stack(slope, 1) * scale


def test_example_program(sample, tmp_path):
    name = "degree5-depth3-scale3"
    path, picture = tmp_path / "field.ngac", tmp_path / "slice.pgm"
    path.write_bytes(SEEDS[name])
    field = ac.AdaptiveField(SEEDS[name])
    text = run(sample, path).stdout
    assert f"{len(SEEDS[name])} bytes, degree 5, {field.leaves} leaves" in text
    assert run(sample, path, picture, 0.25, 32).returncode == 0
    data = picture.read_bytes()
    assert data.startswith(b"P5\n32 32\n255\n")
    axis = (torch.arange(32) * 2 + 1) / 32 - 1
    y, x = torch.meshgrid(-axis, axis, indexing="ij")
    value = field(torch.stack((x, y, torch.full_like(x, 0.25)), -1).reshape(-1, 3))[:, 0].numpy()
    grey = np.frombuffer(data[-32 * 32 :], np.uint8)
    clear = np.abs(value) > 1e-5
    assert ((grey > 127) == (value > 0))[clear].all()
    path.write_bytes(SEEDS[name][:-1])
    refused = run(sample, path)
    assert refused.returncode == 1 and "wrong checksum" in refused.stderr


def test_leaf_immediately_below_zero(sample, tmp_path, monkeypatch):
    children = np.zeros((8, 4), dtype=np.int64)
    children[:, 0] = [-1] * 4 + [1] * 4
    levels = [
        (np.zeros((1, 4), dtype=np.int64), np.array([True]), np.array([0])),
        (children, np.zeros(8, bool), np.zeros(8, np.int64)),
    ]
    blob = ac.encode(levels, 1, 1.0, 0.0)
    path = tmp_path / "jump.ngac"
    path.write_bytes(blob)
    x = -(2.0**-55)
    p = torch.tensor([[x, 0, 0], [0, 0, 0]], dtype=torch.float32)
    native = ac.AdaptiveField(blob)(p)
    monkeypatch.setattr(ac, "_native", None)
    plain = ac.AdaptiveField(blob)(p)
    standalone = run(sample, path, x, 0, 0, 0, 0, 0)
    assert [float(s.split()[0]) for s in standalone.stdout.splitlines()] == [-1, 1]
    assert native[:, 0].tolist() == plain[:, 0].tolist() == [-1, 1]
