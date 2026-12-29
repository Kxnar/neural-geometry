"""A second reader, written from docs/adaptive-format.md alone, must agree with decode."""

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from neural_geometry import adaptive_chebyshev as ac

THRESHOLDS = (1, 2, 3, 5, 8, 13, 21, 34, 60, 120, 400)


def activity(a):
    return sum(t <= a for t in THRESHOLDS)


def statistics(z, o, t):
    count = [1] * 63
    rest = 2**14 - 63
    first = rest * z >> 8
    rest -= first
    for m in range(1, 32):
        share = rest * (o if m == 1 else t) >> 9
        count[31 + m] += share
        count[31 - m] += share
        rest -= 2 * share
    count[31] += first + rest
    assert sum(count) == 2**14
    return count


def read(blob):
    """Per depth: (coefficients, flags, fine) as nested lists, and the header values."""
    magic, degree, lanes, zero, step, growth, escaped, streamed, crc = struct.unpack_from("<BBBBffIII", blob)
    assert (magic, zero) == (0xAC, 0) and crc == zlib.crc32(blob[24:], zlib.crc32(blob[:20]))
    contexts = 12 * (degree + 2) + 8
    at = 24 + (contexts + 7) // 8
    tables = {}
    for c in range(contexts):
        if blob[24 + c // 8] >> (7 - c % 8) & 1:
            count = statistics(*blob[at : at + 3])
            slots = [s for s, n in enumerate(count) for _ in range(n)]
            tables[c] = count, np.cumsum([0, *count]).tolist(), slots
            at += 3
    escapes = iter(blob[at : at + escaped])
    at += escaped
    assert at + streamed == len(blob)
    state = list(struct.unpack_from(f"<{lanes}I", blob, at))
    words = iter(np.frombuffer(blob, "<u2", offset=at + 4 * lanes).tolist())

    def symbol(i, context):
        count, start, slots = tables[context]
        s = state[i % lanes]
        slot = s % 2**14
        k = slots[slot]
        s = count[k] * (s >> 14) + slot - start[k]
        state[i % lanes] = s if s >= 2**16 else s * 2**16 + next(words)
        return k - 31

    def value(i, context):
        k = symbol(i, context)
        if abs(k) < 31:
            return k
        excess = shift = 0
        while True:
            byte = next(escapes)
            excess += (byte & 127) << shift
            shift += 7
            if byte < 128:
                return k + excess if k > 0 else k - excess

    of_degree = [
        [(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)] for n in range(degree + 1)
    ]
    levels, nodes = [], [(2**20, 0)]
    for depth in range(11):
        fine = [value(i, 12 * (degree + 2) + f) for i, (_, f) in enumerate(nodes)]
        parent = [min(a << new >> old, 2**20) for (a, old), new in zip(nodes, fine, strict=True)]
        own, rows = [0] * len(nodes), [[] for _ in nodes]
        for n, terms in enumerate(of_degree):
            number = 0
            # The context of a node is fixed before its coefficients of this degree are read.
            for m in range(len(nodes)):
                a = parent[m] if n == 0 else (parent[m] + 3 * own[m]) // 2
                context = 12 * (1 + n) + activity(a)
                for _ in terms:
                    rows[m].append(value(number, context))
                    number += 1
                own[m] += sum(map(abs, rows[m][-len(terms) :]))
        flags = [symbol(i, activity(a)) for i, a in enumerate(own)] if depth < 10 else [0] * len(nodes)
        levels.append((rows, flags, fine))
        nodes = [(a, f) for a, f, split in zip(own, fine, flags, strict=True) if split for _ in range(8)]
        if not nodes:
            break
    assert set(state) == {2**16} and next(words, None) is None and next(escapes, None) is None
    return levels, degree, step, growth


@pytest.mark.parametrize("degree, scale", [(1, 3), (5, 3), (5, 400), (8, 2)])
def test_specification_is_complete(degree, scale):
    rng = np.random.default_rng(degree)
    width, levels, n = len(ac.exponents(degree)), [], 1
    for depth in range(4):
        values = np.rint(rng.laplace(0, scale / (1 + depth), (n, width))).astype(np.int64)
        split = rng.random(n) < (0.4 if depth < 3 else 0)
        split[0] |= depth < 2
        levels.append((values, split, rng.integers(0, 8, n)))
        n = 8 * int(split.sum())
        if not n:
            break
    blob = ac.encode(levels, degree, 0.01, 1.5)
    found, *header = read(blob)
    assert header == [degree, struct.unpack("<f", struct.pack("<f", 0.01))[0], 1.5]
    for ours, theirs, written in zip(found, ac.decode(blob)[0], levels, strict=True):
        for a, b, c in zip(ours, theirs, written, strict=True):
            assert np.array_equal(a, b) and np.array_equal(a, c)


@pytest.mark.parametrize("name", ["narrow", "narrow-repaired", "spheres"])
def test_proof_files_match_independent_reader(name):
    blob = (Path(__file__).resolve().parents[1] / "demo" / "proofs" / f"{name}.ngac").read_bytes()
    levels, *header = read(blob)
    decoded, *actual = ac.decode(blob)
    assert header == actual
    for expected, found in zip(levels, decoded, strict=True):
        for a, b in zip(expected, found, strict=True):
            np.testing.assert_array_equal(a, b)
    # Exact sign certificates also need identical expanded binary coefficients.
    field = ac.AdaptiveField(blob)
    degree, link, coeff = ac.expand(blob)
    assert degree == field.degree and link.tobytes() == field.link.tobytes()
    assert coeff.tobytes() == field.coeff.tobytes()
