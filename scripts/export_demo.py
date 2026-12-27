"""Rebuild demo/fields.js from three fixed development examples, on CPU."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label

from neural_geometry import thin_features as tf
from neural_geometry.adaptive_chebyshev import AdaptiveBounds
from neural_geometry.baselines import fit
from neural_geometry.witness import prove

# The exact path example in test_gap_witness, then two rows of results/codecs/zfp.csv.
CASES = [
    ("gap_plates", 1002, 2, 0.05),
    ("gap_plates", 1000, 0, None),
    ("gap_balls", 1002, 0, None),
]
STEPS = 10000
BAND = 0.018


def train(model, labels):
    """Give the baseline sine network a decaying learning rate on all three shapes."""
    points = torch.Generator().manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=0.0003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    model.train()
    for _ in range(STEPS):
        x = torch.rand(512, 3, generator=points) * 2 - 1
        opt.zero_grad(set_to_none=True)
        (model(x) - labels(x)).square().mean().backward()
        opt.step()
        schedule.step()
    model.eval()


def volume(query, shape, half, size):
    """Sample the decoder in shape coordinates. WebGL expects x to vary fastest."""
    turn = tf.rotation_matrix(shape["rotation"])
    axes = [np.linspace(-h, h, n) for h, n in zip(half, size)]
    y, x = np.meshgrid(axes[1], axes[0], indexing="ij")
    grid = np.empty(size[::-1], np.float32)
    for plane, z in zip(grid, axes[2]):
        local = np.stack((x, y, np.full_like(x, z)), -1).reshape(-1, 3)
        world = local @ turn.T + shape["center"]
        assert np.max(np.abs(world)) <= 1
        plane[:] = (
            query(torch.tensor(world, dtype=torch.float32)).numpy().reshape(x.shape)
        )
    return grid


def grid_gap(grid, shape, half):
    """Six-neighbour test between the two body centres on the display lattice."""
    anchors = np.vstack(tf.anchors(shape))
    local = (anchors - shape["center"]) @ tf.rotation_matrix(shape["rotation"])
    xyz = np.rint((local / half + 1) * (np.array(grid.shape[::-1]) - 1) / 2).astype(int)
    parts, _ = label(grid < 0)
    a, b = parts[tuple(xyz[:, ::-1].T)]
    assert a and b
    return "closed" if a == b else "open"


def example(family, seed, index, width):
    shape = tf.thin_case(seed, family, index, width)
    dims = tf._dimensions(shape)
    if family == "gap_plates":
        a, b, h, w = dims
        extent = [a, b, 2 * h + w / 2]
        size = [101, 89, 97]
    else:
        a, b, w = dims
        extent = [2 * max(a, b) + w / 2, max(a, b), max(a, b)]
        size = [129, 65, 65]
    half = np.array(extent) + 0.055
    test = torch.rand(65536, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    truth = tf.thin_sdf(test.double(), shape)
    models = []
    labels = lambda p: tf.thin_sdf(p.double(), shape).float()
    for method in ("chebyshev", "adaptive", "siren"):
        field = fit(method, labels, 65536, 0, steps=0)
        if method == "siren":
            train(field.query, labels)
        with torch.no_grad():
            errors = (
                torch.cat([field.query(p) for p in test.split(4096)]).double() - truth
            )
            rms = errors.square().mean().sqrt().item()
            grid = volume(field.query, shape, half, size)
        gap = grid_gap(grid, shape, half)
        if method == "chebyshev" and index == 2:
            a, b = tf.anchors(shape)
            bend = [-0.23787993285145945, -0.22997112186479496, 0.05709093643979676]
            assert (
                gap == "closed"
                and prove(field.query.coeff, np.array([a[0], bend, b[0]])) < 0
            )
        # The bounds test may leave a gap undecided even if a slice looks clear.
        if method == "adaptive":
            result = tf.survival(
                AdaptiveBounds(field.query), 16, shape, max_cells=150000
            )
            print(result, flush=True)
            gap = {"survived": "open", "lost": "closed", "undecided": "undecided"}[
                result["verdict"]
            ]
        values = np.rint(np.clip(grid / BAND, -1, 1) * 127).astype(np.int16)
        values[values == 0] = np.where(grid[values == 0] < 0, -1, 1)
        packed = (values + 128).astype("u1")
        assert np.array_equal(packed < 128, grid < 0)
        data = base64.b64encode(gzip.compress(packed.tobytes(), mtime=0)).decode(
            "ascii"
        )
        info = dict(
            method=method, rms=rms, gap=gap, bytes=field.storage()["total_bytes"]
        )
        print(family, seed, info, len(data), flush=True)
        models.append(dict(**info, data=data))
    return dict(dims=dims, half=half.tolist(), size=size, models=models)


if __name__ == "__main__":
    torch.set_num_threads(1)
    examples = [example(*case) for case in CASES]
    data = dict(band=BAND, examples=examples)
    path = Path(__file__).resolve().parents[1] / "demo" / "fields.js"
    path.write_text(
        "const fields = " + json.dumps(data, indent=2) + ";\n", encoding="ascii"
    )
