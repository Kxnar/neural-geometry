"""Compare certified edits on three archived fits and two small CPU examples."""

import argparse
import base64
from fractions import Fraction
from math import ceil, floor, sqrt

import numpy as np
import torch

from neural_geometry import thin_features as tf
from neural_geometry.adaptive_chebyshev import AdaptiveField, Settings, compress
from neural_geometry.repair import mean_square_change, repair_slab
from neural_geometry.separation import certify_slab, certify_tube
from scripts.verify_clearance import BENDS, HEADER, RADIUS, read, shape_at, stored


def band(anchors, center, target):
    """Integer planes, rounded outward along the line joining the anchors."""
    axis = anchors[1] - anchors[0]
    normal = tuple(map(int, np.rint(1e9 * axis / np.linalg.norm(axis))))
    middle = np.dot(center, normal)
    half = target * np.linalg.norm(normal) / 2
    low, high = floor(middle - half), ceil(middle + half)
    if (
        Fraction((high - low) ** 2, sum(n * n for n in normal))
        < Fraction(str(target)) ** 2
    ):
        raise ValueError("Target rounded down")
    return normal, low, high


def examples():
    blob = base64.b64decode(read("bridge-data.js", "bridge")["adaptive"])
    yield "plates", shape_at(0), blob, 0.040, 65536
    yield "narrow", shape_at(1), stored("narrow")[1], 0.009, 65536
    spheres = shape_at(2)
    yield "spheres", spheres, stored("spheres")[1], spheres["width"], 65536
    for seed in (1001, 1002):
        shape = tf.thin_case(seed, "gap_plates", 0, 0.010)
        labels = lambda p: tf.thin_sdf(p.double(), shape).float()
        blob = compress(labels, 7680, Settings(max_depth=3, audits=0))
        yield f"small {seed}", shape, blob, 0.006, 8192


def crossing(blob, anchors):
    """Select one bent path by sampling, then prove it on the original bytes."""
    axis = anchors[1] - anchors[0]
    u = np.cross(axis, np.eye(3)[np.abs(axis).argmin()])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    v /= np.linalg.norm(v)
    grid = np.linspace(-0.2, 0.2, 9)
    offsets = (grid[:, None, None] * u + grid[None, :, None] * v).reshape(-1, 3)
    a, b = np.broadcast_to(anchors[:, None, :], (2, len(offsets), 3))
    paths = np.stack([a, a + offsets, b + offsets, b], axis=1)
    points = np.linspace(paths[:, :-1], paths[:, 1:], 33, axis=2)
    values = AdaptiveField(blob)(
        torch.tensor(points.reshape(-1, 3), dtype=torch.float32)
    )
    path = paths[values.reshape(len(paths), -1).amax(1).argmin().item()]
    return certify_tube(blob, path, Fraction(1, 2000))


def compare(name, shape, blob, target, budget, *, compare_budget=False):
    anchors = np.vstack(tf.anchors(shape))
    slab = band(anchors, shape["center"], target)
    print(name, slab, flush=True)
    if blob is None or len(blob) + HEADER > budget:
        print("Input unavailable or too large")
        return
    if name == "narrow":
        tube = certify_tube(blob, [anchors[0], *BENDS, anchors[1]], RADIUS)
        print("Published tube:", tube or "unproved")
    elif budget == 8192:
        tube = certify_tube(blob, anchors, Fraction(1, 2000))
        print("Initial straight tube:", tube or "unproved", flush=True)
        bent = crossing(blob, anchors)
        print("Bent tube:", bent or "unproved", flush=True)
    if certify_slab(blob, anchors, *slab) is not None:
        print("Already certified")
        return
    modes = (
        ("project", "project_budget")
        if compare_budget
        else ("constant", "refine", "project_fine", "project")
    )
    attempts = {
        mode: repair_slab(
            blob, anchors, *slab, budget=budget - HEADER, max_lift=4096, strategy=mode
        )
        for mode in modes
    }

    points = torch.rand(65536, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    truth = tf.thin_sdf(points.double(), shape)
    original = AdaptiveField(blob)
    before = original(points)
    reference = (before.double() - truth).square().mean().sqrt().item()
    print(
        f"original: {len(blob) + HEADER} bytes, {original.leaves} leaves, RMS error {reference:.12g}"
    )
    changes = {}
    for mode, attempt in attempts.items():
        if attempt is None:
            print(mode, "failed")
            continue
        fixed, proof = attempt
        field = AdaptiveField(fixed)
        changed = np.flatnonzero((field.coeff != original.coeff).any(axis=1))
        if len(fixed) + HEADER > budget or (field.link[changed] >= 0).any():
            raise ValueError("Invalid repair")
        after = field(points)
        rms = (after.double() - truth).square().mean().sqrt().item()
        changes[mode] = mean_square_change(blob, fixed)
        print(
            f"{mode}: {len(fixed) + HEADER} bytes, {len(changed)} edits, "
            f"{int((before != after).sum())} changed queries, "
            f"change {sqrt(changes[mode]):.10g}, RMS error {rms:.12g} "
            f"({100 * (rms / reference - 1):+.6g}%), {proof}",
            flush=True,
        )
        if compare_budget:
            shifts = changed[
                (field.coeff[changed, 1:] == original.coeff[changed, 1:]).all(axis=1)
            ]
            # A constant change c contributes exactly c^2 times the volume fraction.
            cost = sum(
                (
                    Fraction(float(field.coeff[j, 0]))
                    - Fraction(float(original.coeff[j, 0]))
                )
                ** 2
                / 8 ** int(field.depth[j])
                for j in shifts
            )
            share = float(cost / changes[mode]) if changes[mode] else 0.0
            print(
                f"  Constant-only edits: {len(shifts)} ({share:.2%} of squared change)"
            )
    if compare_budget and all(attempts.values()):
        same = attempts["project"][0] == attempts["project_budget"][0]
        print(f"Identical repaired bytes: {same}")
    if "project" in changes and "refine" in changes:
        print(
            f"Refined constant / projected RMS change: {sqrt(changes['refine'] / changes['project']):.6g}x"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-budget",
        action="store_true",
        help="Compare project with project_budget on the same five cases.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for example in examples():
        compare(*example, compare_budget=args.compare_budget)
