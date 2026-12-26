"""Independent interval checks for continuous and discontinuous stored fields."""

import numpy as np
import pytest

from neural_geometry import adaptive_chebyshev as ac
from neural_geometry import recheck as rc
from neural_geometry import thin_features as tf


def test_tensor_encloses_the_stored_polynomial():
    rng = np.random.default_rng(33)
    coeff = rng.normal(size=(5, 4, 6)).astype(np.float32)
    lo, hi = rc.tensor(coeff)
    for offsets in [np.zeros(3), np.ones(3), rng.random(3)]:
        xyz = [(np.arange(rc.GRID) + off) * 2 / rc.GRID - 1 for off in offsets]
        exact = np.polynomial.chebyshev.chebgrid3d(*xyz, coeff.astype(float))
        assert ((lo <= exact) & (exact <= hi)).all()


def test_jump_on_leaf_face_encloses_both_sides():
    children = np.zeros((8, 4), np.int64)
    children[:4, 0], children[4:, 0] = -1, 1
    blob = ac.encode(
        [
            (np.zeros((1, 4), np.int64), np.array([True]), np.zeros(1, np.int64)),
            (children, np.zeros(8, bool), np.zeros(8, np.int64)),
        ],
        1,
        1.0,
        0.0,
    )
    lo, hi = rc.adaptive(ac.AdaptiveField(blob))
    assert (hi[0] < 0).all() and (lo[-1] > 0).all()
    for at in [rc.GRID // 2 - 1, rc.GRID // 2]:
        assert (lo[at] <= -1).all() and (hi[at] >= 1).all()


@pytest.mark.parametrize("rod", [False, True])
def test_paths_cuts_and_missing_anchors(rod):
    g = tf.thin_case(1004, "rod_straight" if rod else "gap_balls", 0, 0.05)
    g.update(center=[0, 0, 0], rotation=[1, 0, 0, 0])
    values = np.full((17,) * 3, -1.0)
    assert rc.decision(*rc.trilinear(values), g) == ("survived" if rod else "lost", "path")
    values[8, :, :] = 1
    assert rc.decision(*rc.trilinear(values), g) == ("lost" if rod else "survived", "cut")
    values.fill(1)
    assert rc.decision(*rc.trilinear(values), g) == ("lost", "anchor")
    assert rc.decision(-values, values, g) == (None, None)
