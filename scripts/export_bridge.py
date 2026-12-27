"""Export the exact two-segment witness and the plane through it for the demo."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from neural_geometry import thin_features as tf
from neural_geometry.adaptive_chebyshev import AdaptiveField, compress
from neural_geometry.baselines import fit
from neural_geometry.chebyshev import ChebyshevField, evaluate_reference_f64
from neural_geometry.witness import prove
from scripts.export_demo import BAND, CASES, volume

DEMO = Path(__file__).resolve().parents[1] / "demo"
# Same dyadic world-space vertices as test_gap_witness. Do not round the bend.
BEND = [-0.23787993285145945, -0.22997112186479496, 0.05709093643979676]
STEPS = 512  # per segment
SPAN = 0.72  # width and height of the local y,z section


def path(shape):
    a, b = tf.anchors(shape)
    return np.array([a[0], BEND, b[0]])


def positions(vertices):
    return np.vstack(
        [
            np.linspace(vertices[0], vertices[1], STEPS, endpoint=False),
            np.linspace(vertices[1], vertices[2], STEPS + 1),
        ]
    )


def check_display(query, shape, example, index):
    """Refuse to mix a different fit into the published comparison."""
    grid = volume(query, shape, example["half"], example["size"])
    model = example["models"][index]
    stored = gzip.decompress(base64.b64decode(model["data"]))
    shown = np.frombuffer(stored, np.uint8).reshape(grid.shape)
    values = np.rint(np.clip(grid / BAND, -1, 1) * 127)
    values[values == 0] = np.where(grid[values == 0] < 0, -1, 1)
    np.testing.assert_array_equal(values + 128, shown)


def section(query, shape, name):
    """Orthographic x=0 cut. Thin contour lines follow decoded field levels."""
    n = 1152
    axis = ((np.arange(n) + 0.5) / n - 0.5) * SPAN
    turn = tf.rotation_matrix(shape["rotation"])
    values = np.empty((n, n), dtype=np.float32)
    for i in range(0, n, 8):
        y, z = np.meshgrid(axis, -axis[i : i + 8])
        local = np.stack((np.zeros_like(y), y, z), -1).reshape(-1, 3)
        world = local @ turn.T + shape["center"]
        values[i : i + 8] = (
            query(torch.tensor(world, dtype=torch.float32)).numpy().reshape(y.shape)
        )

    # One shared palette for both panels. The transparent region is outside.
    depth = np.maximum(-values, 0)
    blue = np.array([51, 122, 205]) - np.minimum(depth[..., None] / 0.12, 1) * [
        40,
        78,
        105,
    ]
    contour = np.abs(depth / 0.0125 - np.rint(depth / 0.0125))
    blue += np.maximum(0, 1 - contour[..., None] * 13) * [27, 34, 39]
    image = Image.fromarray(blue.astype(np.uint8)).quantize(
        127, dither=Image.Dither.NONE
    )
    pixels = np.asarray(image).copy()
    pixels[values >= 0] = 127
    result = Image.fromarray(pixels)
    result.putpalette(image.getpalette() + [0, 0, 0])
    result.save(DEMO / f"{name}-section.png", transparency=127)


def export(shape, coeff, blob):
    display = json.loads(
        (DEMO / "fields.js")
        .read_text(encoding="ascii")
        .removeprefix("const fields = ")
        .strip()
        .removesuffix(";")
    )
    example = display["examples"][0]
    np.testing.assert_allclose(example["dims"], tf._dimensions(shape))
    vertices = path(shape)
    bound = prove(coeff, vertices)
    if bound >= 0:
        raise ValueError("The entire path must be strictly inside")
    polynomial, adaptive = ChebyshevField(coeff), AdaptiveField(blob)
    check_display(polynomial, shape, example, 0)
    check_display(adaptive, shape, example, 1)
    samples = positions(vertices)
    values = evaluate_reference_f64(coeff, samples)
    other = adaptive(torch.tensor(samples, dtype=torch.float32)).numpy().ravel()
    outside = int(np.flatnonzero(other >= 0)[0])
    local = (vertices - shape["center"]) @ tf.rotation_matrix(shape["rotation"])
    np.testing.assert_allclose(local[:, 0], 0, atol=1e-14)
    data = dict(
        world=vertices.tolist(),
        section=local[:, 1:].tolist(),
        span=SPAN,
        bound=bound,
        steps=STEPS,
        globalValues=values.round(8).tolist(),
        adaptiveValues=other[: outside + 1].astype(float).round(8).tolist(),
        coefficients=base64.b64encode(coeff.astype("<f4").tobytes()).decode("ascii"),
        adaptive=base64.b64encode(blob).decode("ascii"),
    )
    section(polynomial, shape, "global")
    section(adaptive, shape, "adaptive")
    (DEMO / "bridge-data.js").write_text(
        "const bridge = " + json.dumps(data) + ";\n", encoding="ascii"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    family, seed, index, width = CASES[0]
    shape = tf.thin_case(seed, family, index, width)
    labels = lambda p: tf.thin_sdf(p.double(), shape).float()
    global_fit = fit("chebyshev", labels, 65536, 0)
    export(shape, global_fit.query.coeff, compress(labels, 65536 - 128))
