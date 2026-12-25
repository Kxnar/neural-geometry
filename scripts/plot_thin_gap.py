"""Draw two plates and the gap between them, as stored by several 64 KiB fits."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_geometry import thin_features as tf
from neural_geometry.baselines import fit
from neural_geometry.survival import Source

SOLID, INK, MUTED = "#257de0", "#191919", "#666666"
NAMES = {
    "exact": "Exact shape",
    "chebyshev": "Global Chebyshev (earlier winner)",
    "adaptive": "Adaptive Chebyshev (new)",
}


@torch.no_grad()
def sample(query, points):
    p = torch.from_numpy(points.astype(np.float32))
    return torch.cat([query(c) for c in p.split(8192)]).numpy()[:, 0]


def draw(shape, fields, out):
    """fields: name -> (query, stored bytes or None). Fits see labels only."""
    a, b, h, w = tf._dimensions(shape)
    turn, center = tf.rotation_matrix(shape["rotation"]), np.array(shape["center"])
    world = lambda x, y, z: np.stack((x, y, z), -1).reshape(-1, 3) @ turn.T + center
    x = np.linspace(-1.08 * a, 1.08 * a, 641)
    z = np.linspace(-(w / 2 + 2 * h) - 0.03, w / 2 + 2 * h + 0.03, 401)
    across, up = np.meshgrid(x, z)
    u, v = np.meshgrid(np.linspace(-a, a, 201), np.linspace(-b, b, 201))
    test = torch.rand(65536, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    truth = tf.thin_sdf(test.double(), shape).numpy()[:, 0]
    figure, axes = plt.subplots(
        1, len(fields), figsize=(3.4 * len(fields), 2.75),
        gridspec_kw={"wspace": 0.08, "left": 0.01, "right": 0.99, "top": 0.8, "bottom": 0.02},
    )
    for axis, (name, (query, size)) in zip(axes, fields.items(), strict=True):
        cut = sample(query, world(across, 0 * across, up)).reshape(across.shape)
        axis.contourf(x, z, cut, levels=[-9, 0], colors=[SOLID])
        axis.set(aspect="equal", xticks=[], yticks=[])
        axis.spines[:].set_color("#d0d0d0")
        detail = f"cut through two plates, {w:g} apart"
        if size is not None:
            rms = np.sqrt(np.mean((sample(query, test.numpy()) - truth) ** 2))
            closed = (sample(query, world(u, v, 0 * u)) < 0).mean()
            detail = f"{size / 1024:.1f} KiB, RMS error {rms:.4f}"
            print(f"{name}: {size} bytes, RMS {rms:.3e}, {closed:.1%} of the mid-gap plane filled")
        axis.set_title(NAMES.get(name, name), color=INK, fontsize=11, loc="left", pad=19)
        axis.text(0, 1.03, detail, transform=axis.transAxes, color=MUTED, fontsize=9, va="bottom")
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, facecolor="white")
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--methods", nargs="+", default=["chebyshev", "adaptive"])
    parser.add_argument("--width", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1002)
    parser.add_argument("--index", type=int, default=2)
    args = parser.parse_args(argv)
    shape = tf.thin_case(args.seed, "gap_plates", args.index, args.width)
    fields = {"exact": (Source(shape), None)}
    for method in args.methods:
        field = fit(method, Source(shape), 65536, 0)
        fields[method] = field.query, field.storage()["total_bytes"]
    draw(shape, fields, args.out)


if __name__ == "__main__":
    main()
