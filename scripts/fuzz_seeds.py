"""Write small valid files as a seed corpus for tests/fuzz_adaptive.cpp."""

import argparse
from pathlib import Path

import numpy as np

from neural_geometry import adaptive_chebyshev as ac


def random_levels(rng, degree, depth, scale, chance=0.3):
    """Levels for encode: a random tree that reaches exactly this depth."""
    levels, n = [], 1
    for d in range(depth + 1):
        values = np.rint(rng.laplace(0, scale / (1 + d), (n, len(ac.exponents(degree)))))
        split = (rng.random(n) < chance / (1 + d)) & (d < depth)
        split[0] |= d < depth
        levels.append((values.astype(np.int64), split, rng.integers(0, ac.FINE, n)))
        n = 8 * int(split.sum())
    return levels


def seeds():
    """(name, bytes) for every degree and depth class, with and without escapes."""
    rng = np.random.default_rng(0)
    for degree in (1, 2, 5, 8, ac.MAX_DEGREE):
        for depth in (0, 1, 3, ac.MAX_DEPTH):
            for scale in (1, 3, 300):
                blob = ac.encode(random_levels(rng, degree, depth, scale), degree, 1e-3, 1.5)
                yield f"degree{degree}-depth{depth}-scale{scale}", blob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    for name, blob in seeds():
        (folder / name).write_bytes(blob)
