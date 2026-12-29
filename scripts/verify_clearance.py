"""Replay both clearance bounds and the bridge using only the published demo fits."""

import base64
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from neural_geometry.separation import certify_slab, width_ceiling_squared
from neural_geometry.witness import prove

DEMO = Path(__file__).resolve().parents[1] / "demo"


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


if __name__ == "__main__":
    verify()
