"""Check that a reported grid score belongs to the bytes under the ceiling."""

import numpy as np
import pytest

from scripts import compare_codecs as cc


def sphere(n):
    axis = np.linspace(-1, 1, n, dtype=np.float32)
    return np.linalg.norm(np.stack(np.meshgrid(axis, axis, axis), -1), axis=-1) - 0.75


@pytest.mark.parametrize("method", [m for m in ("dct3d", "zfp", "sz3") if cc.available_codecs()[m]])
def test_grid_winner_reproduces_from_bytes(method):
    points = np.random.default_rng(22).uniform(-1, 1, (300, 3)).astype(np.float32)
    truth = np.linalg.norm(points, axis=1) - 0.75
    mask = np.abs(truth) < 0.05
    search = getattr(cc, "search_" + method)
    result = search(sphere, points, truth, mask, 8192, (17, 33))
    blob = result["_blob"]
    assert len(blob) == result["bytes"] <= 8192
    volume, order = cc.decode_codec_blob(method, blob)
    assert order == result["interp_order"]
    assert volume.size == result["fit_labels"] == result["n"] ** 3
    pred = cc.GridInterpolator(volume, order)(points).numpy()[:, 0]
    err = pred.astype(float) - truth
    assert np.sqrt(np.mean(err**2)) == result["rms"]
    assert np.sqrt(np.mean(err[mask] ** 2)) == result["near_rms"]


def test_zfp_keeps_searching_when_a_coarser_grid_does_not_fit(monkeypatch):
    # The second grid has 125 blocks but a sparse stream can fit in 100 bytes.
    def encode(volume, mode, param, interp_order):
        size = 110 if len(volume) == 9 else 90
        return cc.ZFP_HEADER_STRUCT.pack(b"ZFP1", interp_order) + bytes(size)

    monkeypatch.setattr(cc, "zfpy", object())
    monkeypatch.setattr(cc, "encode_zfp", encode)
    monkeypatch.setattr(cc, "decode_zfp", lambda blob: (sphere(17), 1))
    result = cc.search_zfp(sphere, np.zeros((1, 3)), np.zeros(1), np.ones(1, bool), 100, (9, 17))
    assert result["n"] == 17
    assert result["bytes"] == 95


def test_summary_requires_matched_shapes_and_settings():
    row = dict(method="adaptive", seed=1000, family="torus", budget=65536, eval_points=50000)
    other = dict(row, method="sz3")
    cc._check_panel([row, other])
    for change in (dict(seed=1001), dict(budget=16384), dict(eval_points=10), dict(method="adaptive")):
        with pytest.raises(ValueError):
            cc._check_panel([row, {**other, **change}])


def test_published_zfp_summary_matches_all_development_rows():
    import csv
    import statistics
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    with (root / "results/codecs/zfp.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cases = [(r["family"], int(r["seed"])) for r in rows]
    assert cases == [(f, s) for f in cc.DEFAULT_FAMILIES for s in cc.DEFAULT_SEEDS]
    for row in rows:
        assert int(row["bytes"]) <= int(row["budget"]) == 65536
        assert int(row["eval_points"]) == 50000
        assert int(row["n"]) in cc.ZFP_GRIDS
        assert int(row["fit_labels"]) == int(row["n"]) ** 3
        assert len(bytes.fromhex(row["sha256"])) == 32

    def displayed(x):
        return f"{x:.2e}".replace("e-0", "e-")

    table = (root / "docs/real-data.md").read_text(encoding="utf8").splitlines()
    for family in cc.DEFAULT_FAMILIES:
        rms = statistics.mean(float(r["rms"]) for r in rows if r["family"] == family)
        line = next(s for s in table if s.startswith(f"| `{family}` |"))
        assert line.split("|")[3].strip() == displayed(rms)
    errors = [statistics.geometric_mean(float(r[k]) for r in rows) for k in ("rms", "near_rms", "max")]
    median = statistics.median(int(r["bytes"]) for r in rows)
    summary = " | ".join(map(displayed, errors))
    assert f"| `zfp` | {summary} | {median:,g} |" in table
