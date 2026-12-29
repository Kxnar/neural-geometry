"""Check the actual browser data and every possible prefix of the certified path."""

import base64
import gzip
import json
import shutil
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

from neural_geometry import thin_features as tf
from neural_geometry.adaptive_chebyshev import AdaptiveField
from neural_geometry.chebyshev import ChebyshevField, evaluate_reference_f64
from neural_geometry.witness import prove
from scripts.export_bridge import BEND, DEMO, STEPS, positions
from scripts.verify_clearance import PROOFS, shape_at, stored


def read_data(file, name):
    text = (DEMO / file).read_text(encoding="ascii")
    return json.loads(text.removeprefix(f"const {name} = ").strip().removesuffix(";"))


def test_displayed_witness_and_fields():
    data = read_data("bridge-data.js", "bridge")
    shape = tf.thin_case(1002, "gap_plates", 2, 0.05)
    a, b = tf.anchors(shape)
    world = np.array(data["world"])
    np.testing.assert_allclose(world, [a[0], BEND, b[0]], rtol=0, atol=1e-15)
    turn = tf.rotation_matrix(shape["rotation"])
    local = (world - shape["center"]) @ turn
    np.testing.assert_allclose(local[:, 0], 0, atol=1e-14)
    np.testing.assert_allclose(local[:, 1:], data["section"], rtol=0, atol=1e-14)

    # Prove the two segments for the published binary32 coefficients themselves.
    # Refitting on the test machine could give slightly different coefficients.
    coeff = np.frombuffer(base64.b64decode(data["coefficients"]), "<f4").reshape(
        (25,) * 3
    )
    assert prove(coeff, world) == data["bound"] < 0
    assert data["steps"] == STEPS
    samples = positions(world)
    values = evaluate_reference_f64(coeff, samples)
    np.testing.assert_allclose(values, data["globalValues"], rtol=0, atol=6e-9)
    assert max(data["globalValues"]) < 0

    adaptive = AdaptiveField(base64.b64decode(data["adaptive"]))
    contrast = adaptive(torch.tensor(samples, dtype=torch.float32)).numpy().ravel()
    stop = len(data["adaptiveValues"]) - 2
    assert 0 < stop < STEPS
    assert np.all(contrast[: stop + 1] < 0) and contrast[stop + 1] > 0
    np.testing.assert_allclose(
        contrast[: stop + 2], data["adaptiveValues"], rtol=0, atol=1e-6
    )

    # Check the same fits back the four-way view, independently of the path.
    check_lattice(0, shape, coeff, adaptive)

    for name in ("global", "adaptive"):
        image = Image.open(DEMO / f"{name}-section.png").convert("RGBA")
        assert image.getpixel((0, 0))[-1] == 0
        y, z = np.array(data["section"][1]) / data["span"]
        pixel = (int((0.5 + y) * image.width), int((0.5 - z) * image.height))
        assert bool(image.getpixel(pixel)[-1]) == (name == "global")


@pytest.mark.skipif(
    not shutil.which("node"), reason="JavaScript route check needs Node"
)
def test_every_drawn_segment_is_a_witness_prefix():
    # Run the very function used to draw both strokes and place the marker.
    script = """
    for (let k=0; k<=2*bridge.steps; k++) {
        for (const adaptive of [false,true]) {
            console.log(JSON.stringify(route(bridge,k,adaptive)));
        }
    }
    """
    result = subprocess.run(
        ["node", "-"],
        cwd=DEMO,
        input=(DEMO / "bridge-data.js").read_text(encoding="utf-8")
        + (DEMO / "bridge.js").read_text(encoding="utf-8")
        + script,
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    )
    data = read_data("bridge-data.js", "bridge")
    coordinates = np.array(data["section"])
    samples = positions(coordinates)
    lines = result.stdout.splitlines()
    assert len(lines) == 2 * len(samples)
    for n, line in enumerate(lines):
        k, adaptive = divmod(n, 2)
        frame = json.loads(line)
        values = data["adaptiveValues" if adaptive else "globalValues"]
        i = min(k, len(values) - 2) if adaptive else k
        # Preserve the bend even when a frame jumps straight from start to end.
        prefix = coordinates[: 2 if i > STEPS else 1]
        expected = np.vstack([prefix, samples[i]])
        np.testing.assert_allclose(frame["path"], expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(frame["point"], samples[i], rtol=0, atol=1e-15)
        assert frame["value"] == values[i] < 0
        assert frame["stopped"] == (k > i)


def check_lattice(index, shape, coeff, adaptive):
    fields = read_data("fields.js", "fields")
    example = fields["examples"][index]
    turn = tf.rotation_matrix(shape["rotation"])
    size = np.array(example["size"])
    xyz = np.random.default_rng(13).integers(size, size=(4096, 3))
    lattice = (xyz / (size - 1) * 2 - 1) * example["half"]
    points = torch.tensor(lattice @ turn.T + shape["center"], dtype=torch.float32)
    for i, query in enumerate((ChebyshevField(coeff), adaptive)):
        raw = gzip.decompress(base64.b64decode(example["models"][i]["data"]))
        codes = np.frombuffer(raw, "u1").reshape(size[::-1])[tuple(xyz[:, ::-1].T)]
        decoded = query(points).numpy().ravel()
        packed = (codes.astype(float) - 128) * fields["band"] / 127
        np.testing.assert_allclose(
            packed,
            np.clip(decoded, -fields["band"], fields["band"]),
            rtol=0,
            atol=fields["band"] / 127 + 1e-6,
        )


@pytest.mark.parametrize("index,name", [(1, "narrow"), (2, "spheres")])
def test_remaining_display_fields(index, name):
    coeff, blob = stored(name)
    check_lattice(index, shape_at(index), coeff, AdaptiveField(blob))


def test_cut_overlays_match_the_proved_geometry():
    from scripts.verify_clearance import BENDS, NARROW_SLAB, RADIUS

    # At a common pixel the grid shows empty, the stored fit shows solid,
    # and the repaired field is in the separating slab.
    z, y = np.mgrid[0.111:0.045:440j, 0.201:0.289:586j]
    x = BENDS[0][0]
    (nx, ny, nz), lo, hi = NARROW_SLAB
    projection = nx * x + ny * y + nz * z
    band = (lo <= projection) & (projection <= hi)
    tube = (
        (abs(y - BENDS[0][1]) <= float(RADIUS))
        & (BENDS[1][2] <= z)
        & (z <= BENDS[0][2])
    )

    def image(name):
        return np.array(Image.open(PROOFS / f"{name}.png").convert("RGB"))

    assert (tube & band).any()
    assert np.all(image("grid")[tube & band] == [242, 244, 246])
    np.testing.assert_array_equal((image("stored") == [247, 151, 36]).all(axis=2), tube)
    np.testing.assert_array_equal(
        (image("repaired") == [150, 211, 187]).all(axis=2), band
    )
