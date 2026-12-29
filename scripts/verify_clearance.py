"""Check six public polynomial fits and two repairs on CPU without refitting."""

import base64
import gzip
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from neural_geometry import thin_features as tf
from neural_geometry.adaptive_chebyshev import AdaptiveField
from neural_geometry.local_encoding import canonical_metadata
from neural_geometry.repair import mean_square_change, repair_slab
from neural_geometry.separation import (
    certify_global_slab,
    certify_slab,
    certify_tube,
    global_width_ceiling_squared,
    width_ceiling_squared,
)
from neural_geometry.witness import prove
from scripts.export_demo import CASES, grid_gap

DEMO = Path(__file__).resolve().parents[1] / "demo"
PROOFS = DEMO / "proofs"
HEADER = len(canonical_metadata({"method": "adaptive"}))
NARROW_SLAB = ([-420436179, 493392533, -761444172], -45732516, -37732515)
# The failed slab crosses a coarse leaf near the edge x=y=1/4. Local
# (-1,-1,-3/8) is world (1/4,1/4,5/64). Lift by 0.006 before quantising.
CORRECTION = (495, [-1, -1, -0.375], 0.006, 5)
BENDS = [[0.25121, 0.25121, 0.094], [0.25121, 0.25121, 0.060]]
RADIUS = Fraction(3, 2500)


def read(filename, name):
    text = (DEMO / filename).read_text(encoding="ascii")
    return json.loads(text.removeprefix(f"const {name} = ").strip().removesuffix(";"))


def verify():
    bridge = read("bridge-data.js", "bridge")
    slab = read("clearance.js", "clearance")
    points = np.array(bridge["world"])
    coefficients = np.frombuffer(base64.b64decode(bridge["coefficients"]), "<f4")
    bound = prove(coefficients.reshape((25,) * 3), points)
    if not bound == bridge["bound"] < 0:
        raise ValueError("Could not prove the global bridge")
    blob = base64.b64decode(bridge["adaptive"])
    anchors = points[::2]
    normal, low, high = slab["normal"], slab["low"], slab["high"]
    report = certify_slab(blob, anchors, normal, low, high)
    if report is None:
        raise ValueError("Could not prove the adaptive gap")
    lower = Fraction((high - low) ** 2, sum(n * n for n in normal))
    upper = width_ceiling_squared(
        blob, anchors, slab["supports"], slab["weights"], steps=slab["steps"]
    )
    if not Fraction("0.037003") ** 2 < lower <= upper < Fraction("0.037004") ** 2:
        raise ValueError("Clearance does not meet the published bounds")
    print(f"Global bridge: field <= {bound / 1e12:.12f} along both segments")
    print(
        f"Adaptive gap: {report.intersecting} of {report.leaves} leaves meet the slab"
    )
    print(f"Checked {report.boxes} boxes with {report.splits} splits")
    print("0.037003 < widest separating slab < 0.037004")
    return report


def shape_at(i):
    family, seed, index, width = CASES[i]
    return tf.thin_case(seed, family, index, width)


def stored(name):
    coeff = np.frombuffer((PROOFS / f"{name}.f32").read_bytes(), "<f4")
    return coeff.reshape((25,) * 3), (PROOFS / f"{name}.ngac").read_bytes()


def repair(blob, anchors, *, constant_only=False):
    result = repair_slab(
        blob,
        anchors,
        *NARROW_SLAB,
        budget=65536 - HEADER,
        max_lift=64,
        corrections=[] if constant_only else [CORRECTION],
    )
    if result is None:
        raise ValueError("Repair exceeded the budget or the proof failed")
    return result


def verify_repaired_width(fixed, anchors):
    """Bound the best orientation independently of the repair's target slab."""
    normal = [-420770929, 493434164, -761232363]
    low, high = -45921811, -37673201
    proof = certify_slab(fixed, anchors, normal, low, high)
    supports = [
        [0.43750000000156253, 0.0624999999984375, -0.1409895455198144],
        [-0.18750000000312503, 0.2291465234606191, 0.312500000003125],
        [0.09689734358981797, 0.34375000000156253, 0.2187499999984375],
        [-0.06250000000312501, -0.3224855737627547, -0.125000000003125],
    ]
    # Approach from inside the corresponding plate. A straight chain to
    # the support itself crosses positive values near the last leaf face.
    offset = np.array(NARROW_SLAB[0]) * 7.9e-12
    approaches = np.array(supports) + np.array([[-1], [-1], [1], [1]]) * offset
    upper = width_ceiling_squared(
        fixed,
        anchors,
        supports,
        ["6068061/10000000", "2642574/10000000"],
        steps=64,
        approaches=approaches,
    )
    lower = Fraction((high - low) ** 2, sum(x * x for x in normal))
    if (
        proof is None
        or not Fraction("0.008248") ** 2 < lower <= upper < Fraction("0.008249") ** 2
    ):
        raise ValueError("Repaired gap outside published bounds")
    print("Targeted repair: 0.008248 < widest separating slab < 0.008249")
    return proof


def verify_narrow():
    shape = shape_at(1)
    anchors = np.vstack(tf.anchors(shape))
    coeff, blob = stored("narrow")
    example = read("fields.js", "fields")["examples"][1]
    display = example["models"][1]
    raw = gzip.decompress(base64.b64decode(display["data"]))
    grid = np.frombuffer(raw, "u1").reshape(example["size"][::-1]).astype(int) - 128
    if (
        grid_gap(grid, shape, example["half"]) != "open"
        or display["gap"] != "undecided"
    ):
        raise ValueError("Expected an open grid and an inconclusive cell test")
    ceiling = prove(coeff, anchors)
    tube = certify_tube(blob, [anchors[0], *BENDS, anchors[1]], RADIUS)
    if ceiling >= 0 or tube is None:
        raise ValueError("Could not prove both narrow bridges")
    print(f"Narrow global bridge: field <= {ceiling / 1e12:.12f} between centres")
    print(
        f"Narrow adaptive bridge: grid misses a {2 * float(RADIUS):g}-wide swept cube"
    )
    print(
        f"Checked {tube.intersecting} leaves, {tube.boxes} boxes, {tube.splits} splits"
    )

    normal, low, high = NARROW_SLAB
    if (
        Fraction((high - low) ** 2, sum(x * x for x in normal))
        <= Fraction("0.008") ** 2
    ):
        raise ValueError("Target band too narrow")
    plain, _ = repair(blob, anchors, constant_only=True)
    fixed, proof = repair(blob, anchors)
    sizes = [len(data) + HEADER for data in (blob, plain, fixed)]
    if sizes != [65270, 65285, 65353] or sizes[0] != display["bytes"]:
        raise ValueError("Storage differs from published comparison")
    if fixed != (PROOFS / "narrow-repaired.ngac").read_bytes():
        raise ValueError("Stored repair differs from replay")
    print(f"Both repairs: width > 0.008. Targeted proof: {proof}")
    optimum = verify_repaired_width(fixed, anchors)
    # Only now score the three stored fields, on the demo's original points.
    points = torch.rand(65536, 3, generator=torch.Generator().manual_seed(1)) * 2 - 1
    truth = tf.thin_sdf(points.double(), shape)
    scores = []
    original = AdaptiveField(blob)
    reference = original(points)
    for name, data in [("original", blob), ("constant", plain), ("targeted", fixed)]:
        field = AdaptiveField(data)
        edits = np.flatnonzero((field.coeff != original.coeff).any(axis=1))
        if name != "original" and (len(edits) != 13 or (field.link[edits] >= 0).any()):
            raise ValueError("Expected changes to 13 leaves only")
        values = field(points)
        changed = int((values != reference).sum())
        errors = values.double() - truth
        rms = errors.square().mean().sqrt().item()
        scores.append(rms)
        print(
            f"{name}: {len(data) + HEADER} bytes, {len(edits)} edited leaves, "
            f"{changed} changed queries, sampled RMS {rms:.12g}, "
            f"{100 * (rms / scores[0] - 1):+.3f}%"
        )
    if not (
        1.229 < scores[1] / scores[0] < 1.230
        and 1.0016 < scores[2] / scores[0] < 1.0017
    ):
        raise ValueError("Sampled RMS changes outside reported ranges")
    constant_change = mean_square_change(blob, plain)
    targeted_change = mean_square_change(blob, fixed)
    if not 0 < targeted_change * Fraction("15.9") ** 2 < constant_change:
        raise ValueError("Change in the stored field exceeds the reported ratio")
    print(
        f"Whole-volume RMS change from original: {float(constant_change) ** 0.5:.9g} "
        f"vs {float(targeted_change) ** 0.5:.9g} ({float(constant_change / targeted_change) ** 0.5:.4g}x)"
    )
    return tube, proof, optimum, scores


def verify_spheres():
    anchors = np.vstack(tf.anchors(shape_at(2)))
    coeff, blob = stored("spheres")
    global_slab = ([-449905853, 402390962, 797286797], -105977093, 12594130)
    global_supports = [
        [-0.022663488051669307, -0.06429704876212491, -0.11326040779737771],
        [-0.07600942047972477, -0.016585019861812905, -0.01872505711277942],
    ]
    adaptive_slab = ([-452808216, 433891130, 779057660], -106917265, 11886025)
    p = [-0.03883120252407125, -0.0624999999984375, -0.1249999999984375]
    q = [-0.09261411401541948, -0.010963991817308508, -0.03246637419663757]
    global_proof = certify_global_slab(coeff, anchors, *global_slab)
    adaptive_proof = certify_slab(blob, anchors, *adaptive_slab)
    if global_proof is None or adaptive_proof is None:
        raise ValueError("Could not prove both sphere gaps")
    global_upper = global_width_ceiling_squared(coeff, anchors, global_supports)
    adaptive_upper = width_ceiling_squared(blob, anchors, [p, p, q, q], [0, 0], steps=3)
    for name, slab, upper, start in [
        ("global", global_slab, global_upper, 118571),
        ("adaptive", adaptive_slab, adaptive_upper, 118789),
    ]:
        normal, low, high = slab
        lower = Fraction((high - low) ** 2, sum(x * x for x in normal))
        if (
            not Fraction(start, 10**6) ** 2
            < lower
            <= upper
            < Fraction(start + 1, 10**6) ** 2
        ):
            raise ValueError("Sphere clearance outside published bounds")
        print(
            f"Spheres, {name}: {start / 1e6:.6f} < widest slab < {(start + 1) / 1e6:.6f}"
        )
    return global_proof, adaptive_proof


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
    verify_narrow()
    verify_spheres()
