"""Adaptive piecewise Chebyshev fields, quantised and entropy coded.

The cube [-1,1]^3 is split by an octree. Every node carries a polynomial of
bounded total degree in local coordinates, stored as the quantised difference
to its parent's polynomial. The field on a leaf is the leaf's polynomial, so it
may jump by about the fitting error across leaf faces.

Splits, step sizes and byte count follow from one Lagrange multiplier: a node is
split when that lowers (weighted squared error) + multiplier * (bits). The
multiplier is searched until the encoded field just fits its budget.

The byte format uses integer arithmetic only up to the final scaling, so symbol
decoding cannot depend on floating-point rounding.
"""

import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch


def _load_native():
    try:
        from . import _adaptive
    except ImportError:
        return None
    # Editable installs can retain an older binary with only the query kernel.
    required = ("decode", "symbols", "check", "evaluate")
    return _adaptive if all(callable(getattr(_adaptive, name, None)) for name in required) else None


_native = _load_native()

MAGIC = 0xAC
PRECISION = 14
MASS = 1 << PRECISION
LIMIT = 31  # magnitudes from here on are escaped to a byte stream
ACTIVITY = np.array([1, 2, 3, 5, 8, 13, 21, 34, 60, 120, 400])
CLASSES = len(ACTIVITY) + 1
MAX_DEPTH = 10
MAX_DEGREE = 12
DENSITY = 16  # most coefficients per byte that a blob may claim to hold
ROOT_ACTIVITY = 1 << 20
TOP = 4  # levels skipped by a dense table at query time
BLOCK = 1024  # cells per step when the encoder measures errors
CHUNK = 8192  # points per query block, to stay in cache
FINE = 8  # a node's step is divided by 2**fine, 0 <= fine < FINE
FINEST = 2.0**-27  # root steps below float32 label rounding would store noise


@dataclass(frozen=True)
class Settings:
    """Encoder choices. Only degree, step and growth are visible to the decoder."""

    degree: int = 5
    samples: int = 7  # Gauss points per axis and node, at least degree + 2
    growth: float = 1.5  # step grows by 2**growth per level
    step: float = 8.0  # root step relative to sqrt(multiplier)
    rounding: float = 0.4  # added before truncation; 0.5 rounds to nearest
    weight: float = 0.2  # distance below which errors weigh more
    floor: float = 0.01  # distance at which the extra weight saturates
    border: float = 0.1  # share of the error weight on corners, edges and faces
    min_depth: int = 2  # always look this deep: coarse samples can alias
    max_depth: int = 8
    audits: int = 3  # rounds of sign checks near the decoded surface
    spacing: float = 0.01  # of the points used for that
    max_labels: int = 0  # stop splitting when this many are spent; 0 for no limit
    patience: float = 200.0  # bits an error must be worth before a split is tried


# Polynomial spaces


def basis(x, degree):
    """T_0..T_degree at x, along a new last axis."""
    t = [np.ones_like(x), x]
    for _ in range(degree - 1):
        t.append(2 * x * t[-1] - t[-2])
    return np.stack(t[: degree + 1], -1)


@lru_cache
def exponents(degree):
    """Index triples of total degree at most degree, lowest total degree first."""
    axis = range(degree + 1)
    triples = [(i, j, k) for i in axis for j in axis for k in axis if i + j + k <= degree]
    return np.array(sorted(triples, key=lambda t: (sum(t), t)))


def design(points, degree):
    e = exponents(degree)
    b = basis(points, degree)
    return b[..., 0, e[:, 0]] * b[..., 1, e[:, 1]] * b[..., 2, e[:, 2]]


OCTANTS = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)


def cube(axis):
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)


@lru_cache
def restriction(degree):
    """R[k]: parent coefficients @ R[k] = the same polynomial on octant k.

    The entries are fractions with a power of two below the line and are exact in
    float64. Decoded coefficients therefore do not depend on a linear algebra library.
    """
    e = exponents(degree)
    half = np.zeros((2, degree + 1, degree + 2))
    for m, side in zip(half, (-1, 1)):
        # T_k((t + side) / 2) = sum of m[k, l] T_l(t), from 2 t T_l = T_(l+1) + T_|l-1|
        m[0, 0], m[1, 0], m[1, 1] = 1, side / 2, 1 / 2
        for k in range(2, degree + 1):
            m[k] = side * m[k - 1] - m[k - 2]
            m[k, 1:] += m[k - 1, :-1] / 2
            m[k, :-1] += m[k - 1, 1:] / 2
            m[k, 1] += m[k - 1, 0] / 2
    x, y, z = (half[:, e[:, a][:, None], e[:, a]] for a in range(3))
    return np.stack([x[i] * y[j] * z[k] for i, j, k in OCTANTS])


# Entropy coding


def frequencies(model):
    """Integer symbol counts for (zero, one, tail) bytes; symbols are value + LIMIT."""
    zero, one, tail = (int(v) for v in model)
    f = np.ones(2 * LIMIT + 1, np.int64)
    rest = MASS - len(f)
    first = rest * zero >> 8
    rest -= first
    for m in range(1, LIMIT + 1):
        share = rest * (one if m == 1 else tail) >> 9
        f[LIMIT + m] += share
        f[LIMIT - m] += share
        rest -= 2 * share
    f[LIMIT] += first + rest
    return f


def fit_model(count):
    """Bytes describing the histogram of value + LIMIT."""
    n = count.sum()
    size = count[LIMIT:] + count[LIMIT::-1]
    size[0] = count[LIMIT]
    nonzero, more = n - size[0], n - size[0] - size[1]
    excess = (size[2:] * np.arange(LIMIT - 1)).sum()
    model = (
        256 * (size[0] + 0.05) / (n + 0.1),
        256 * (size[1] + 0.1) / (nonzero + 0.2),
        256 * (more + 0.1) / (more + excess + 0.2),
    )
    return np.clip(np.rint(model), 0, 255).astype(np.uint8)


def varint_bytes(v):
    out = bytearray()
    while v > 127:
        out.append(v & 127 | 128)
        v >>= 7
    out.append(v)
    return bytes(out)


def rans_encode(batches, freq, lanes):
    """batches: (context, symbol) array pairs in decoding order."""
    start = np.concatenate((np.zeros((len(freq), 1), np.int64), freq.cumsum(1)[:, :-1]), 1)
    state = np.full(lanes, 1 << 16, np.uint64)
    words = []
    for context, symbol in reversed(batches):
        f = freq[context, symbol].astype(np.uint64)
        c = start[context, symbol].astype(np.uint64)
        for at in range((len(f) - 1) // lanes * lanes, -1, -lanes):
            fs, cs = f[at : at + lanes], c[at : at + lanes]
            x = state[: len(fs)]
            full = x >= fs << np.uint64(32 - PRECISION)
            if full.any():
                words.append((x[full] & np.uint64(0xFFFF)).astype("<u2"))
                x = np.where(full, x >> np.uint64(16), x)
            q, r = np.divmod(x, fs)
            state[: len(fs)] = (q << np.uint64(PRECISION)) + r + cs
    body = np.concatenate(words[::-1]) if words else np.empty(0, "<u2")
    return state.astype("<u4").tobytes() + body.tobytes()


class Decoder:
    def __init__(self, freq, lanes, data, escapes):
        if len(data) < 4 * lanes or (len(data) - 4 * lanes) % 2:
            raise ValueError("truncated symbol stream")
        self.state = np.frombuffer(data, "<u4", lanes).astype(np.uint64)
        self.words = np.frombuffer(data, "<u2", offset=4 * lanes)
        self.lanes, self.at = lanes, 0
        self.escapes, self.escape_at = escapes, 0
        used = len(freq)
        start = freq.cumsum(1) - freq
        symbols = np.tile(np.arange(freq.shape[1]), used)
        slot = np.repeat(symbols, freq.ravel()).reshape(used, MASS)
        self.symbol = slot.astype(np.uint8)
        self.freq = freq.astype(np.uint64)
        self.start = start.astype(np.uint64)

    def __call__(self, context):
        """Decode one value per context entry."""
        out = np.empty(len(context), np.int64)
        if _native is not None:
            tables = (self.symbol, self.freq, self.start)
            self.at = _native.symbols(self.state, self.words, self.at, context, *tables, out)
            if self.at < 0:
                raise ValueError("truncated symbol stream")
            return self._values(out)
        for at in range(0, len(context), self.lanes):
            c = context[at : at + self.lanes]
            x = self.state[: len(c)]
            slot = x & np.uint64(MASS - 1)
            s = self.symbol[c, slot]
            x = self.freq[c, s] * (x >> np.uint64(PRECISION)) + slot - self.start[c, s]
            low = np.flatnonzero(x < 1 << 16)
            if len(low):
                fresh = self.words[self.at : self.at + len(low)].astype(np.uint64)
                if len(fresh) < len(low):
                    raise ValueError("truncated symbol stream")
                x[low] = x[low] << np.uint64(16) | fresh
                self.at += len(low)
            self.state[: len(c)] = x
            out[at : at + self.lanes] = s
        return self._values(out)

    def _values(self, out):
        """Symbols to signed values, reading escapes in order."""
        out -= LIMIT
        for i in np.flatnonzero(np.abs(out) == LIMIT):
            out[i] += np.sign(out[i]) * self._varint()
        return out

    def _varint(self):
        value = shift = 0
        while True:
            if self.escape_at >= len(self.escapes) or shift > 35:
                raise ValueError("bad escape")
            byte = self.escapes[self.escape_at]
            self.escape_at += 1
            value |= (byte & 127) << shift  # below 2**42 in all
            shift += 7
            if byte < 128:
                return value

    def finish(self):
        if (
            self.at != len(self.words)
            or self.escape_at != len(self.escapes)
            or (self.state != 1 << 16).any()
        ):
            raise ValueError("symbol stream does not end where it should")


# Contexts: activity classes of what the decoder already knows


def activity(total):
    return np.searchsorted(ACTIVITY, total, side="right")


def split_context(own):
    return activity(own)


def shell_context(degree, parent, own):
    """Context of the coefficients of one total degree. Zero is for split flags."""
    return CLASSES * (1 + degree) + activity(parent if degree == 0 else (parent + 3 * own) // 2)


def shells(degree):
    total = exponents(degree).sum(1)
    return [np.flatnonzero(total == d) for d in range(degree + 1)]


def fine_context(degree, inherited):
    return CLASSES * (degree + 2) + inherited


def contexts(degree):
    return CLASSES * (degree + 2) + FINE


def rescaled(own, inherited, fine):
    """Parent activity in units of the child's step."""
    return np.minimum(own << fine >> inherited, ROOT_ACTIVITY)


def contexts_of(values, parent, degree):
    """Context of every coefficient, computed the way the decoder sees them."""
    out = np.empty(values.shape, np.int64)
    own = np.zeros(len(values), np.int64)
    size = np.abs(values)
    for d, shell in enumerate(shells(degree)):
        out[:, shell] = shell_context(d, parent, own)[:, None]
        own += size[:, shell].sum(1)
    return out, own


HEADER = struct.Struct("<BBBBffII")  # followed by the CRC-32 of all else


def encode(levels, degree, step, growth, models=None):
    """levels: per depth (values, split, fine) in breadth-first order. Returns the blob."""
    batches, escapes = [], bytearray()
    above, inherited = np.array([ROOT_ACTIVITY]), np.zeros(1, np.int64)

    def push(context, value):
        symbol = np.clip(value, -LIMIT, LIMIT)
        for i in np.flatnonzero(np.abs(symbol) == LIMIT):
            escapes.extend(varint_bytes(int(abs(value[i])) - LIMIT))
        batches.append((context, symbol + LIMIT))

    for depth, (values, split, fine) in enumerate(levels):
        push(fine_context(degree, inherited), fine)
        context, own = contexts_of(values, rescaled(above, inherited, fine), degree)
        for shell in shells(degree):
            push(context[:, shell].ravel(), values[:, shell].ravel())
        if depth < MAX_DEPTH:
            push(split_context(own), split.astype(np.int64))
        above, inherited = np.repeat(own[split], 8), np.repeat(fine[split], 8)
    total = contexts(degree)
    count = np.zeros((total, 2 * LIMIT + 1), np.int64)
    for context, symbol in batches:
        np.add.at(count, (context, symbol), 1)
    used = count.any(1)
    models = np.stack([fit_model(c) for c in count[used]])
    freq = np.ones((total, 2 * LIMIT + 1), np.int64)
    freq[used] = [frequencies(m) for m in models]
    lanes = int(np.clip(sum(len(c) for c, _ in batches) // 2000, 2, 64))
    data = rans_encode(batches, freq, lanes)
    header = HEADER.pack(MAGIC, degree, lanes, 0, step, growth, len(escapes), len(data))
    body = np.packbits(used).tobytes() + models.tobytes() + bytes(escapes) + data
    return header + struct.pack("<I", zlib.crc32(header + body)) + body


def crowded(coefficients, length):
    """Whether a blob of this length holds implausibly many coefficients.

    Skewed models make symbols nearly free, so without a limit a few hostile
    bytes could describe 8**MAX_DEPTH nodes. Real fields stay far below it; the
    root and its children are always allowed.
    """
    return coefficients > DENSITY * length + 9 * 455


def decode(blob):
    """Inverse of encode: levels, degree, step, growth.

    Anything but the output of encode raises ValueError, with memory and time
    bounded by the length of the blob.
    """
    if len(blob) < HEADER.size + 4:
        raise ValueError("truncated header")
    magic, degree, lanes, spare, step, growth, escapes, size = HEADER.unpack_from(blob)
    if magic != MAGIC or spare or not 1 <= degree <= MAX_DEGREE or not lanes:
        raise ValueError("not an adaptive Chebyshev field")
    if not (0 < step < 1e6 and 0 <= growth <= 8):
        raise ValueError("bad step")
    start = HEADER.size + 4
    if struct.pack("<I", zlib.crc32(blob[start:], zlib.crc32(blob[: HEADER.size]))) != (
        blob[HEADER.size : start]
    ):
        raise ValueError("wrong checksum")
    total = contexts(degree)
    at = start
    if len(blob) < at + (total + 7) // 8:
        raise ValueError("truncated models")
    mask = np.frombuffer(blob, np.uint8, (total + 7) // 8, at)
    used = np.unpackbits(mask)[:total].astype(bool)
    at += len(mask)
    if len(blob) != at + 3 * int(used.sum()) + escapes + size or not used.any():
        raise ValueError("wrong length")
    models = np.frombuffer(blob, np.uint8, 3 * used.sum(), at).reshape(-1, 3)
    at += models.size
    row = np.where(used, used.cumsum() - 1, -1)
    freq = np.stack([frequencies(m) for m in models])
    read = Decoder(freq, lanes, blob[at + escapes :], blob[at : at + escapes])

    def pull(context):
        rows = row[context]
        if (rows < 0).any():
            raise ValueError("symbol without a model")
        return read(rows)

    held = 0
    levels, above, inherited = [], np.array([ROOT_ACTIVITY]), np.zeros(1, np.int64)
    for depth in range(MAX_DEPTH + 1):
        n = len(above)
        held += n * len(exponents(degree))
        if crowded(held, len(blob)):
            raise ValueError("more nodes than the blob can hold")
        fine = pull(fine_context(degree, inherited))
        if n and (fine.min() < 0 or fine.max() >= FINE):
            raise ValueError("bad step")
        parent = rescaled(above, inherited, fine)
        values = np.empty((n, len(exponents(degree))), np.int64)
        own = np.zeros(n, np.int64)
        for d, shell in enumerate(shells(degree)):
            context = np.repeat(shell_context(d, parent, own), len(shell))
            values[:, shell] = pull(context).reshape(n, -1)
            own += np.abs(values[:, shell]).sum(1)
        split = np.zeros(n, bool)
        if depth < MAX_DEPTH:
            flags = pull(split_context(own))
            split = flags == 1
            if (split != flags).any():
                raise ValueError("bad split flag")
        levels.append((values, split, fine))
        if not split.any():
            break
        above, inherited = np.repeat(own[split], 8), np.repeat(fine[split], 8)
    read.finish()
    return levels, degree, step, growth


# Encoder


class Tree:
    """Candidate octree with cached labels; grows on demand and is shared by all trials."""

    def __init__(self, labels, settings):
        if settings.degree > MAX_DEGREE or settings.max_depth > MAX_DEPTH:
            raise ValueError("beyond the byte format")
        if settings.samples < settings.degree + 2:
            raise ValueError("need more samples than an interpolant, or errors are invisible")
        self.labels, self.s = labels, settings
        x, w = np.polynomial.legendre.leggauss(settings.samples)
        mass = (w[:, None, None] * w[:, None] * w).ravel() / 8
        # The fit uses Gauss points. Gauss points miss a feature that clips a
        # corner of the cell, so errors are also checked on its border.
        rim = cube(np.array([-1.0, 0, 1]))
        rim = rim[np.abs(rim).max(1) == 1]
        self.points = np.concatenate((cube(x), rim))
        self.design = design(self.points, settings.degree)
        root = np.sqrt(mass)[:, None]
        project = (np.linalg.pinv(root * self.design[: len(mass)]) * root.T).T
        self.project = np.concatenate((project, np.zeros((len(rim), project.shape[1]))))
        share = np.full(len(rim), settings.border / len(rim))
        self.mass = np.concatenate((mass * (1 - settings.border), share))
        self.levels = []
        self._add(np.zeros((1, 3), np.int64))

    def emphasis(self, label):
        """How much more an error counts where the distance is small."""
        return 1 + (self.s.weight / (np.abs(label) + self.s.floor)) ** 2

    def errors(self, level, index, built):
        """Weighted squared error of coefficients built for the given cells.

        Works in blocks: at 1 MiB a level holds hundreds of megabytes of labels.
        """
        label, out = self.levels[level]["label"], np.empty(len(index))
        for at in range(0, len(index), BLOCK):
            part = slice(at, at + BLOCK)
            truth = label[index[part]]
            miss = truth - (built[part] @ self.design.T).astype(np.float32)
            weight = (self.emphasis(truth) * self.mass).astype(np.float32)
            out[part] = 0.125**level * np.einsum("ij,ij,ij->i", miss, miss, weight)
        return out

    def _add(self, cells):
        """Label new cells of one level; returns the index of the first."""
        depth = len(self.levels) if len(cells) == 1 and not self.levels else None
        level = 0 if depth == 0 else self._target
        half = 0.5**level
        if level == len(self.levels):
            self.levels.append(
                {
                    "cells": np.empty((0, 3), np.int64),
                    "label": np.empty((0, len(self.points)), np.float32),
                    "exact": np.empty((0, self.design.shape[1])),
                    "child": np.empty(0, np.int64),
                    "fine": np.empty(0, np.int64),
                    "force": np.empty(0, bool),
                }
            )
        store = self.levels[level]
        fresh = []
        for part in np.split(cells, range(BLOCK, len(cells), BLOCK)):
            p = ((2 * part + 1) * half - 1)[:, None] + half * self.points
            value = self.labels(torch.from_numpy(p.reshape(-1, 3).astype(np.float32)))
            value = value.numpy().reshape(len(part), -1)
            fine = np.rint(0.5 * np.log2(self.emphasis(value) @ self.mass))
            fresh.append(
                {
                    "cells": part,
                    "label": value,
                    "exact": value.astype(float) @ self.project,
                    "child": np.full(len(part), -1),
                    "force": np.zeros(len(part), bool),
                    "fine": np.clip(fine.astype(np.int64), 0, FINE - 1),
                }
            )
        first = len(store["cells"])
        for k in store:
            store[k] = np.concatenate((store[k], *(new.pop(k) for new in fresh)))
        return first

    def affordable(self):
        """Number of further splits that the label limit allows."""
        spent = sum(len(store["cells"]) for store in self.levels) * len(self.points)
        return max(0, self.s.max_labels - spent) // (8 * len(self.points))

    def children(self, level, index):
        """Index of the first child in the next level, labelling where needed."""
        store = self.levels[level]
        missing = index[store["child"][index] < 0]
        if len(missing):
            self._target = level + 1
            cells = (2 * store["cells"][missing][:, None] + OCTANTS).reshape(-1, 3)
            store["child"][missing] = self._add(cells) + 8 * np.arange(len(missing))
        return store["child"][index]


def bit_costs(freq):
    bits = PRECISION - np.log2(freq)
    bits[:, [0, -1]] += 10  # typical escape
    return bits


def initial_costs(degree):
    model = [150, 128, 128]
    return bit_costs(np.tile(frequencies(model), (contexts(degree), 1)))


def trial(tree, multiplier, bits, crowd):
    """Best levels, step, weighted squared error and tree nodes for one multiplier.

    Returns None as soon as more than crowd nodes of one level want to split.
    """
    s = tree.s
    step = s.step * multiplier**0.5
    restrict = restriction(s.degree)
    index, predicted = np.zeros(1, np.int64), np.zeros((1, tree.design.shape[1]))
    above, inherited = np.array([ROOT_ACTIVITY]), np.zeros(1, np.int64)
    passes = []
    for depth in range(s.max_depth + 1):
        store = tree.levels[depth]
        fine = store["fine"][index]
        scale = (step * 2 ** (s.growth * depth) * 0.5**fine)[:, None]
        offset = (store["exact"][index] - predicted) / scale
        values = (np.sign(offset) * np.floor(np.abs(offset) + s.rounding)).astype(np.int64)
        built = predicted + values * scale
        distortion = tree.errors(depth, index, built)
        if passes:
            # The children's labels also show what their parents miss.
            seen = tree.errors(depth, index, predicted).reshape(-1, 8).sum(1)
            passes[-1][2][passes[-1][5]] = seen
        context, own = contexts_of(values, rescaled(above, inherited, fine), s.degree)
        rate = bits[context, np.clip(values, -LIMIT, LIMIT) + LIMIT].sum(1)
        rate += bits[fine_context(s.degree, inherited), fine + LIMIT]
        flag = bits[split_context(own)][:, [LIMIT, LIMIT + 1]]
        if depth == s.max_depth:
            grow = np.zeros(len(index), bool)
        else:
            # Eight children cost at least a few bits, so small errors stay.
            forced = store["force"][index]
            grow = (distortion > multiplier * s.patience) | forced
            if depth < s.min_depth:
                grow[:] = True
            if grow.sum() > crowd:
                return None
            if s.max_labels:
                afford = tree.affordable()
                new = np.flatnonzero(grow & (store["child"][index] < 0))
                grow[new[np.argsort(-distortion[new], kind="stable")[afford:]]] = False
        known = np.where(grow, 0, distortion)  # grown nodes: see above
        passes.append([values, fine, known, rate, flag, grow, index])
        if not grow.any():
            break
        first = tree.children(depth, index[grow])
        index = (first[:, None] + np.arange(8)).ravel()
        predicted = np.einsum("ni,kij->nkj", built[grow], restrict).reshape(-1, built.shape[1])
        above, inherited = np.repeat(own[grow], 8), np.repeat(fine[grow], 8)
    splits, best = [], None
    for depth, (_, _, known, rate, flag, grow, index) in reversed([*enumerate(passes)]):
        leaf = known / multiplier + flag[:, 0]
        leaf[tree.levels[depth]["force"][index] & grow] = np.inf
        total, split = leaf.copy(), np.zeros(len(leaf), bool)
        if best is not None:
            divided = best.reshape(-1, 8).sum(1) + flag[grow, 1]
            split[grow] = divided < leaf[grow]
            total[split] = divided[split[grow]]
        best = total + rate
        splits.append(split)
    levels, keep, error, nodes = [], np.ones(1, bool), 0.0, []
    for (values, fine, known, _, _, grow, index), split in zip(passes, reversed(splits)):
        split = split & keep
        levels.append((values[keep], split[keep], fine[keep]))
        error += known[keep & ~split].sum()
        nodes.append(index[keep])
        if not split.any():
            break
        keep = np.repeat(split[grow], 8)
    return levels, step, error, nodes


def recost(levels, degree):
    """Symbol costs and coded size implied by the statistics of a trial."""
    count = np.zeros((contexts(degree), 2 * LIMIT + 1), np.int64)
    above, inherited, escape = np.array([ROOT_ACTIVITY]), np.zeros(1, np.int64), 0
    for values, split, fine in levels:
        context, own = contexts_of(values, rescaled(above, inherited, fine), degree)
        np.add.at(count, (fine_context(degree, inherited), fine + LIMIT), 1)
        clipped = np.clip(values, -LIMIT, LIMIT) + LIMIT
        np.add.at(count, (context, clipped), 1)
        np.add.at(count, (split_context(own), LIMIT + split), 1)
        escape += 1.3 * (np.abs(values) >= LIMIT).sum()
        above, inherited = np.repeat(own[split], 8), np.repeat(fine[split], 8)
    freq = np.stack([frequencies(fit_model(c)) for c in count])
    size = (count * (PRECISION - np.log2(freq))).sum() / 8 + escape
    return bit_costs(freq), size + 3 * count.any(1).sum() + HEADER.size + 154


@dataclass
class Found:
    blob: bytes
    error: float
    nodes: list  # per level, tree index of every coded node
    log: float  # logarithm of the multiplier
    bits: np.ndarray  # symbol costs


def search(tree, available, rounds=16, close=0.997, start=None):
    """Largest encoding found that fits in available bytes, or None.

    Size falls roughly as a power of the multiplier, so the search extrapolates
    in log-log until it brackets the budget and then interpolates, halving the
    bracket whenever interpolation keeps hitting the same side.
    """
    settings = tree.s
    bits = start.bits if start else initial_costs(settings.degree)
    best, low, high = None, None, None  # low: too large, high: fits
    goal, side = np.log((1 + close) / 2 * available), 0
    log, bottom = start.log if start else np.log(1e-2 / available), 2 * np.log(FINEST / settings.step)
    crowd = max(64, available // 25)  # an encoded node takes about 20 bytes
    for _ in range(rounds):
        for _ in range(2):
            found = trial(tree, np.exp(log), bits, crowd)
            if found is None:
                size = 4 * available
                break
            levels, step, error, nodes = found
            bits, size = recost(levels, settings.degree)
        if size < 1.1 * available and (best is None or size > 0.98 * len(best.blob)) or log <= bottom:
            blob = encode(levels, settings.degree, step, settings.growth)
            held = sum(values.size for values, _, _ in levels)
            size = 4 * available if crowded(held, len(blob)) else len(blob)
            if size <= available and (best is None or size > len(best.blob)):
                best = Found(blob, error, nodes, log, bits)
        fits = size <= available
        if fits and (size >= close * available or log <= bottom):
            break
        here = (log, np.log(size))
        repeated, side = side == fits, fits
        if fits:
            high = here
        else:
            low = here
        if low is None or high is None:
            # Approach from the coarse side: trials far below the budget are cheap,
            # trials far above it label many cells that are never used.
            log = max(bottom, log + np.clip(2 * (here[1] - goal), -4, 6))
        elif abs(low[0] - high[0]) < 1e-4:
            break
        else:
            share = 0.5
            if not repeated and low[1] > high[1]:
                share = np.clip((goal - high[1]) / (low[1] - high[1]), 0.05, 0.95)
            log = high[0] + share * (low[0] - high[0])
    return best


def audit(labels, blob, s):
    """Leaves with a wrong sign near the decoded surface, and the number of misses.

    A gap that clips a small part of a large leaf can fall between all labels of
    that leaf. Where the decoded field closes such a gap it is close to zero, so
    it is sampled densely, which needs no labels, and only points with small
    values are labelled. Nothing here depends on the kind of shape.
    """
    field = AdaptiveField(blob)
    leaves = np.flatnonzero(field.link < 0)
    wrong = np.zeros(len(field.link), np.int64)
    rng = np.random.default_rng(0)
    for depth in np.unique(field.depth[leaves]):
        chosen = leaves[field.depth[leaves] == depth]
        side = 2.0 ** (1 - int(depth))
        n = int(np.clip(np.ceil(side / s.spacing), 2, 32))
        lattice = cube(np.arange(n))
        for part in np.array_split(chosen, max(1, len(chosen) * n**3 // 200_000)):
            shift = rng.random((len(part), len(lattice), 3))
            p = (field.cell[part][:, None] + (lattice + shift) / n) * side - 1
            p = torch.from_numpy(p.reshape(-1, 3).astype(np.float32))
            value = field(p)[:, 0]
            near = torch.nonzero(value.abs() < 1.5 * s.spacing)[:, 0]
            if len(near):
                truth = labels(p[near])[:, 0]
                miss = ((truth < 0) != (value[near] < 0)) & (truth.abs() > s.spacing / 10)
                owner = part[near.numpy()[miss.numpy()] // len(lattice)]
                np.add.at(wrong, owner, 1)
    return wrong


def repair(tree, found, available):
    """Split leaves that fail the audit while that reduces the number of misses.

    Many failing leaves mean that the budget is too small for the feature, which
    further splits cannot change, so those fields are left alone.
    """
    s = tree.s
    wrong = audit(tree.labels, found.blob, s)
    for _ in range(s.audits):
        if not 0 < (wrong > 0).sum() <= max(8, len(wrong) // 20):
            break
        ends = np.cumsum([len(n) for n in found.nodes])[:-1]
        for store, nodes, w in zip(tree.levels[: s.max_depth], found.nodes, np.split(wrong, ends)):
            store["force"][nodes[w > 0]] = True
        fresh = search(tree, available, 8, 0.99, found)
        if fresh is None:
            break
        after = audit(tree.labels, fresh.blob, s)
        if after.sum() >= wrong.sum():
            break
        found, wrong = fresh, after
    return found


KINKED = Settings()
SMOOTH = Settings(degree=8, samples=10)


def compress(labels, available, settings=None):
    """Encode the field behind labels in at most available bytes, or return None.

    Distances have kinks, where low degrees win. Smooth fields want a higher
    degree. Unless settings are given, both are tried on a small part of the budget
    and the one with the smaller error at its labels gets the full budget.
    """
    tree = Tree(labels, settings or KINKED)
    probe = min(available // 8, 8192)
    if settings is None and probe >= 1000:
        smooth = Tree(labels, SMOOTH)
        first, second = (search(t, probe, 8, 0.9) for t in (tree, smooth))
        if first and second and second.error < first.error:
            tree = smooth
        del smooth
    found = search(tree, available)
    if found and tree.s.audits and not tree.s.max_labels:
        found = repair(tree, found, available)
    return found and found.blob


# Decoded field


@lru_cache
def _restriction_entries(degree):
    # Parent index first, so repeated destinations accumulate in file order.
    matrix = restriction(degree).transpose(1, 0, 2)
    source, child, dest = np.nonzero(matrix)
    return source, child * len(matrix) + dest, matrix[source, child, dest]


def _expand_children(parents, degree):
    # einsum can fuse multiply-add on some CPUs. The format requires two
    # roundings. Materialize only nonzero products, one parent at a time.
    source, dest, factor = _restriction_entries(degree)
    children = np.zeros((len(parents), 8 * parents.shape[1]))
    for row, parent in zip(children, parents):
        np.add.at(row, dest, parent[source] * factor)
    return children.reshape(-1, parents.shape[1])


def expand(blob):
    """Degree, first child of each node (or -1), and coefficients, one row per node."""
    levels, degree, step, growth = decode(blob)
    built = np.zeros((1, len(exponents(degree))))
    coeff, link, end = [], [], 1
    for d, (values, split, fine) in enumerate(levels):
        built = built + values * (step * 2.0 ** (growth * d) * 0.5**fine)[:, None]
        with np.errstate(over="ignore"):
            coeff.append(built.astype(np.float32))
        child = np.full(len(split), -1, np.int32)
        child[split] = end + 8 * np.arange(split.sum())
        link.append(child)
        end += 8 * split.sum()
        if split.any():
            built = _expand_children(built[split], degree)
    coeff = np.concatenate(coeff)
    if not np.isfinite(coeff).all():
        raise ValueError("coefficients out of range")
    return degree, np.concatenate(link), coeff


class AdaptiveField:
    """Field decoded from bytes. Leaves are half open, closed at the cube's far side."""

    def __init__(self, blob):
        # columns: one contiguous row per coefficient, because queries read them in turn.
        if _native is not None:
            self.degree, link, coeff = _native.decode(blob)
            self.link = np.frombuffer(link, np.int32)
            nested = np.frombuffer(coeff, np.float32).reshape(len(self.link), -1)
            self.columns = np.empty(nested.shape[::-1], np.float32)
            self.order = np.lexsort(exponents(self.degree).T[::-1])
            self.columns[self.order] = nested.T
        else:
            self.degree, self.link, coeff = expand(blob)
            self.columns = coeff.T.copy()
            self.order = np.lexsort(exponents(self.degree).T[::-1])
        depth, corner = [], []
        cells, at = np.zeros((1, 3), np.int64), 0
        while len(cells):  # level by level
            depth.append(np.full(len(cells), len(depth), np.uint8))
            corner.append(cells.astype(np.int16))
            split = self.link[at : at + len(cells)] >= 0
            at += len(cells)
            cells = (2 * cells[split][:, None] + OCTANTS).reshape(-1, 3)
        self.depth, self.cell = np.concatenate(depth), np.concatenate(corner)
        self.top = np.zeros(1, np.int32)  # node of every cell TOP levels down
        axis = np.arange(2**TOP)
        fine = cube(axis) << (MAX_DEPTH - TOP)
        self.top = self._descend(np.zeros(len(fine), np.int64), fine, 0, TOP).astype(np.int32)
        self.rows, self.simd = None, True
        if _native is not None:
            # Per node: center, inverse half side, coefficients in nested order.
            _native.check(self.link, self.top)
            width = 4 + len(self.columns)
            self.rows = np.zeros((len(self.link), -(-width // 8) * 8), np.float32)
            scale = 2.0 ** self.depth[:, None]
            self.rows[:, :3] = (2 * self.cell + 1) / scale - 1
            self.rows[:, 3:4] = scale
            self.rows[:, 4:width] = self.coeff[:, self.order]

    @property
    def coeff(self):
        """Coefficients by node, a view."""
        return self.columns.T

    @property
    def leaves(self):
        return int((self.link < 0).sum())

    @property
    def resident_bytes(self):
        """Everything this object holds, both layouts of the coefficients included."""
        arrays = (self.columns, self.link, self.depth, self.cell, self.top, self.rows)
        return sum(a.nbytes for a in arrays if a is not None)

    def _descend(self, index, fine, start, stop):
        """Follow the bits of integer coordinates from level start to stop or a leaf."""
        active = np.flatnonzero(self.link[index] >= 0)
        for level in range(start, stop):
            if not len(active):
                break
            node, bit = index[active], fine[active] >> (MAX_DEPTH - 1 - level) & 1
            node = self.link[node] + (bit[:, 0] * 4 + bit[:, 1] * 2 + bit[:, 2])
            index[active] = node
            active = active[self.link[node] >= 0]
        return index

    def locate(self, unit):
        """Leaf index for points given in [0,1]^3."""
        return self._locate_cells(unit * 2**MAX_DEPTH)

    def _locate_cells(self, fine):
        # As in the C++ grid lookup, use cell zero for a NaN coordinate.
        # The original coordinate still propagates NaN through the polynomial.
        fine = np.fmax(0, np.minimum(fine, 2**MAX_DEPTH - 1)).astype(np.int32)
        block = fine >> (MAX_DEPTH - TOP)
        first = ((block[:, 0] << TOP) + block[:, 1] << TOP) + block[:, 2]
        return self._descend(self.top[first].astype(np.int64), fine, TOP, MAX_DEPTH)

    def _evaluate(self, leaf, local):
        """Nested sums over the total-degree space, one coefficient column at a time."""
        x, y, z = basis(local.T, self.degree).transpose(0, 2, 1)
        column = iter([self.columns[k] for k in self.order])
        out = 0
        for i in range(self.degree + 1):
            plane = 0
            for j in range(self.degree + 1 - i):
                row = next(column).take(leaf)
                for k in range(1, self.degree + 1 - i - j):
                    row += next(column).take(leaf) * z[k]
                plane = plane + row * y[j]
            out = out + plane * x[i]
        return out

    def __call__(self, x):
        out = np.empty(len(x), np.float32)
        if self.rows is not None and x.dtype == torch.float32:
            points = np.ascontiguousarray(x.numpy())
            tree = (self.rows, self.link, self.top, self.degree, TOP, MAX_DEPTH)
            _native.evaluate(*tree, points, out, self.simd)
            return torch.from_numpy(out)[:, None]
        points = x.numpy().astype(np.float64)
        for at in range(0, len(x), CHUNK):
            xyz = points[at : at + CHUNK]
            half = 2 ** (MAX_DEPTH - 1)
            leaf = self._locate_cells(np.floor(xyz * half) + half)
            scale = 2.0 ** self.depth[leaf][:, None]
            local = xyz * scale + (scale - 2 * self.cell[leaf] - 1)
            out[at : at + CHUNK] = self._evaluate(leaf, local.astype(np.float32))
        return torch.from_numpy(out)[:, None]


def leaves_touching(link, cell, depth, low, high):
    """Pairs (cube, leaf) of an octree on [-1, 1]^3 whose closed boxes intersect."""
    cube, node = np.arange(len(low)), np.zeros(len(low), np.int64)
    cubes, leaves = [], []
    while len(cube):
        done = link[node] < 0
        cubes.append(cube[done])
        leaves.append(node[done])
        cube, node = cube[~done], node[~done]
        middle = (2 * cell[node] + 1) * 0.5 ** depth[node][:, None] - 1
        side = np.stack((low[cube] <= middle, high[cube] >= middle), -1)
        hit = side[:, 0, OCTANTS[:, 0]] & side[:, 1, OCTANTS[:, 1]]
        pair, child = np.nonzero(hit & side[:, 2, OCTANTS[:, 2]])
        cube, node = cube[pair], link[node[pair]] + child
    return np.concatenate(cubes), np.concatenate(leaves)


class AdaptiveBounds:
    """Bounds of an AdaptiveField on closed cubes, for thin_features.merge_level.

    Every leaf whose closed box touches the cube contributes the range of its
    polynomial over the intersection. This covers cubes that contain several
    leaves, and points on leaf faces, whichever side owns them. On a sub-box the
    polynomial is re-expanded in Chebyshev polynomials of the sub-box; these are
    at most 1 in size, so c0 +- sum |c_i| encloses it.
    """

    def __init__(self, field):
        self.field = field
        # Rounding of the float32 evaluation, in units u = 2**-24 per coefficient.
        # Rounding t moves T_k(t) by at most k^2 u, since |T_k'| <= k^2. Each step of
        # the recurrence adds at most 3 u, amplified by at most the steps left, so
        # 1.5 k (k + 1) u in all. The nested sums round at most 3 (degree + 2) times.
        # Twice the total covers the products of these small terms.
        e = exponents(field.degree)
        units = 2.5 * (e**2).sum(1) + 1.5 * e.sum(1) + 3 * (field.degree + 2)
        self.margin = np.abs(field.coeff).astype(float) @ (2 * units * 2.0**-24)

    def _rescale(self, middle, reach):
        """M[k, l]: T_k(middle + reach t) = sum of M[k, l] T_l(t), for arrays."""
        n = self.field.degree + 1
        m = np.zeros((n, n + 1, len(middle)))
        m[0, 0], m[1, 0], m[1, 1] = 1, middle, reach
        for k in range(2, n):
            # 2 t T_l = T_(l+1) + T_|l-1|
            m[k] = 2 * middle * m[k - 1] - m[k - 2]
            m[k, 1:] += reach * m[k - 1, :-1]
            m[k, :-1] += reach * m[k - 1, 1:]
            m[k, 1] += reach * m[k - 1, 0]
        return m[:, :n]

    def _range(self, leaf, low, high):
        """Range of leaf polynomials over the parts of the boxes inside the leaves."""
        scale = 2.0 ** self.field.depth[leaf][:, None]
        corner = 2 * self.field.cell[leaf] + 1
        low = np.clip((low + 1) * scale - corner, -1, 1)
        high = np.clip((high + 1) * scale - corner, -1, 1)
        n = self.field.degree + 1
        c = np.zeros((n, n, n, len(leaf)))
        for (i, j, k), column in zip(exponents(n - 1), self.field.columns):
            c[i, j, k] = column[leaf]
        # Every pass rewrites one axis and moves it to the front. Rescaling never
        # raises a degree, so the total degree bound holds throughout.
        for axis in (2, 1, 0):
            change = self._rescale(
                (low[:, axis] + high[:, axis]) / 2, (high[:, axis] - low[:, axis]) / 2
            )
            moved = np.zeros_like(c)
            for i in range(n):
                for j in range(n - i):
                    m = n - i - j
                    moved[:m, i, j] = np.einsum("kn,kln->ln", c[i, j, :m], change[:m, :m])
            c = moved
        reach = np.abs(c).sum((0, 1, 2)) - np.abs(c[0, 0, 0]) + self.margin[leaf]
        return c[0, 0, 0] - reach, c[0, 0, 0] + reach

    def __call__(self, centers, half):
        lows, highs = [], []
        tiny = 1e-12
        for c in np.array_split(centers, max(1, len(centers) // 8192)):
            f = self.field
            cube, leaf = leaves_touching(f.link, f.cell, f.depth, c - half - tiny, c + half + tiny)
            low, high = np.full(len(c), np.inf), np.full(len(c), -np.inf)
            for at in range(0, len(cube), 2048):
                k, j = cube[at : at + 2048], leaf[at : at + 2048]
                below, above = self._range(j, c[k] - half - tiny, c[k] + half + tiny)
                np.minimum.at(low, k, below)
                np.maximum.at(high, k, above)
            lows.append(low)
            highs.append(high)
        return np.concatenate(lows), np.concatenate(highs)
