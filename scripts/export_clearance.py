"""Rebuild the narrow and sphere proof inputs and close-ups from public recipes."""

import base64
import gzip

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

from neural_geometry import thin_features as tf
from neural_geometry.adaptive_chebyshev import AdaptiveField, compress
from neural_geometry.baselines import fit
from scripts.export_bridge import check_display
from scripts.verify_clearance import (
    BENDS,
    HEADER,
    NARROW_SLAB,
    PROOFS,
    RADIUS,
    read,
    repair,
    shape_at,
)


def cuts(shape, display, before, after):
    """Three world-space y,z slices through the middle leg of the solid tube."""
    example = display["examples"][1]
    raw = gzip.decompress(base64.b64decode(example["models"][1]["data"]))
    grid = np.frombuffer(raw, "u1").reshape(example["size"][::-1]).astype(float)
    z, y = np.mgrid[0.111:0.045:440j, 0.201:0.289:586j]
    p = np.stack([np.full_like(y, BENDS[0][0]), y, z], axis=2)
    local = (p - shape["center"]) @ tf.rotation_matrix(shape["rotation"])
    xyz = (local / example["half"] + 1) * ((np.array(example["size"]) - 1) / 2)
    # Interpolate the actual 8-bit texture, including clipping and sign rounding.
    texels = map_coordinates(grid, xyz[..., ::-1].transpose(2, 0, 1), order=1)
    sampled = (texels - 128) * display["band"] / 127
    points = torch.tensor(p.reshape(-1, 3), dtype=torch.float32)
    values = [f(points).numpy().reshape(z.shape) for f in (before, after)]
    tube = (
        (np.abs(y - BENDS[0][1]) <= float(RADIUS))
        & (z <= BENDS[0][2])
        & (z >= BENDS[1][2])
    )
    normal, low, high = NARROW_SLAB
    proj = p @ normal
    band = (proj >= low) & (proj <= high)
    if not (values[0][tube] < 0).all() or not (values[1][band] > 0).all():
        raise ValueError("A proof overlay disagrees with the rendered field")
    for name, field in zip(("grid", "stored", "repaired"), [sampled, *values]):
        depth = np.clip(-field[..., None] / 0.02, 0, 1)
        color = [51, 122, 205] - depth * [40, 78, 105]
        color[field >= 0] = [242, 244, 246]
        if name == "stored":
            color[tube] = [247, 151, 36]
        if name == "repaired":
            color[band] = [150, 211, 187]
        image = Image.fromarray(color.astype(np.uint8))
        image.quantize(128, dither=Image.Dither.NONE).save(PROOFS / f"{name}.png")


def export():
    display = read("fields.js", "fields")
    PROOFS.mkdir(exist_ok=True)
    for i, name in enumerate(("narrow", "spheres"), 1):
        shape = shape_at(i)
        labels = lambda p: tf.thin_sdf(p.double(), shape).float()
        example = display["examples"][i]
        global_fit = fit("chebyshev", labels, 65536, 0)
        blob = compress(labels, 65536 - 128)
        if len(blob) + HEADER != example["models"][1]["bytes"]:
            raise ValueError("Rebuilt fit has a different size")
        adaptive = AdaptiveField(blob)
        check_display(global_fit.query, shape, example, 0)
        check_display(adaptive, shape, example, 1)
        if name == "narrow":
            fixed, _ = repair(blob, np.vstack(tf.anchors(shape)))
            cuts(shape, display, adaptive, AdaptiveField(fixed))
            (PROOFS / "narrow-repaired.ngac").write_bytes(fixed)
        (PROOFS / f"{name}.ngac").write_bytes(blob)
        (PROOFS / f"{name}.f32").write_bytes(
            global_fit.query.coeff.astype("<f4").tobytes()
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    export()
