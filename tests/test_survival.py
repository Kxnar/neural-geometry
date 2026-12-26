import json

import numpy as np
import pytest
import torch

from neural_geometry import survival as sv
from neural_geometry import thin_features as tf
from scripts import plot_survival


def config(**changes):
    base = {
        "families": ["gap_balls"],
        "methods": ["trilinear", "siren"],
        "widths": [0.04, 0.3],
        "budgets": [4096],
        "seeds": [0],
        "seed": 1000,
        "spread": False,
        "threshold": 0.05,
        "shapes": 1,
        "points": 512,
        "steps": 2,
        "batch": 16,
        "max_cells": 60_000,
    }
    return {**base, **changes}


def test_confirmation_shapes_need_a_freeze():
    for changes in ({"families": ["gap_links"]}, {"seed": 9001}, {"seed": 1020}):
        with pytest.raises(ValueError, match="frozen"):
            sv.register(config(**changes))
    assert sv.register(config(seed=1001), {"methods": []})["frozen"] is not None


def test_run_resume_and_report(tmp_path):
    study = tmp_path / "study"
    sv.main([
        "register", str(study), "--families", "gap_balls", "--methods", "trilinear", "siren",
        "--widths", "0.04", "0.3", "--budgets", "64", "4096", "--shapes", "1", "--points", "512",
        "--steps", "2", "--batch", "16", "--max-cells", "60000",
    ])
    plan = json.loads((study / "manifest.json").read_text())
    jobs = [(g, m, b, 0, plan["config"], plan["sha256"])
            for g in plan["cases"] for m in ("trilinear", "siren") for b in (64, 4096)]
    rows = [sv.attempt(job) for job in jobs]
    (study / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sv.main(["run", str(study), "--processes", "1"])  # nothing left to do
    kept = [json.loads(x) for x in (study / "attempts.jsonl").read_text().splitlines()]
    assert len(kept) == 8 and len({sv.key(r) for r in kept}) == 8
    for r in kept:
        if r["budget_bytes"] == 64:
            assert r["status"] == "infeasible" and r["verdict"] == "lost"
        elif r["method"] == "siren":
            assert r["certified"] and r["verdict"] in ("survived", "lost", "undecided")
            if r["verdict"] == "undecided":
                assert r["estimate"] in ("survived", "lost")
        else:
            assert r["verdict"] == ("survived" if r["width"] == 0.3 else "lost")
    groups = json.loads((study / "summary.json").read_text())["groups"]
    assert sum(g["n"] for g in groups) == 8


def test_nearest_bounds_are_exact():
    g = tf.thin_case(1000, "wall_sphere", 0, 0.1)
    field = sv.fit("nearest", sv.Source(g), 4096, 0)
    bounds, base = sv.BOUNDS["nearest"](field)
    # Cells strictly inside one voxel are exact constants (zero width).
    n = field.metadata["resolution"]
    voxel_centers = np.linspace(-1, 1, n)
    centers = np.stack(
        np.meshgrid(voxel_centers, voxel_centers, voxel_centers, indexing="ij"), -1
    ).reshape(-1, 3)
    low, high = bounds(centers, 0.25 / base)
    assert np.max(high - low) == 0.0
    # Cells touching a voxel boundary include both adjacent voxels so float32
    # points 1 ulp from the border remain contained.
    c = np.array([[0.0625, 0.0625, 0.0625]])
    lo_b, hi_b = bounds(c, 1 / base)
    x_in = np.nextafter(np.float32(0.125), np.float32(0.0))
    val = field.query(
        sv.torch.tensor([[x_in, np.float32(0.0625), np.float32(0.0625)]])
    ).item()
    assert lo_b[0] - tf.SLACK <= val <= hi_b[0] + tf.SLACK


def test_every_method_has_bounds():
    assert set(sv.BOUNDS) == set(sv.TIERS) - {"oracle"}


def test_half_width_recovers_a_known_curve():
    rng = np.random.default_rng(3)
    w = np.exp(rng.uniform(np.log(0.01), np.log(0.16), 4000))
    p = 1 / (1 + np.exp(-4 * np.log(w / 0.05)))
    assert sv.half_width(w, rng.random(4000) < p) == pytest.approx(0.05, rel=0.08)
    assert sv.half_width([0.01, 0.1], [1, 1]) is None
    assert sv.half_width([0.01, 0.1, 0.01, 0.1], [1, 0, 1, 0]) is None
    assert sv.wilson(0, 10)[0] == pytest.approx(0, abs=1e-12)
    assert sv.wilson(10, 10)[1] == pytest.approx(1)


def test_report_errors_and_figure(tmp_path):
    plan = sv.register(
        config(
            methods=["nearest", "trilinear", "chebyshev"],
            widths=[0.02, 0.08, 0.16],
            shapes=2,
        )
    )
    rows = []
    for idx, g in enumerate(plan["cases"]):
        for m, rms, near, mx, surv_w in (
            ("nearest", 0.04, 0.06, 0.25, 0.16),
            ("trilinear", 0.02, 0.03, 0.12, 0.08),
            ("chebyshev", 0.005, 0.008, 0.04, 0.02),
        ):
            rows.append(
                {
                    "geometry_id": g["geometry_id"],
                    "family": g["family"],
                    "kind": g["kind"],
                    "width": g["width"],
                    "manifest": plan["sha256"],
                    "method": m,
                    "budget_bytes": 4096,
                    "seed": 0,
                    "status": "ok",
                    "certified": True,
                    "verdict": "survived" if g["width"] >= surv_w else "lost",
                    "rms": rms + 1e-4 * idx,
                    "near_rms": near + 1e-4 * idx,
                    "max_error": mx + 1e-3 * idx,
                }
            )
    summary = sv.report(plan, rows, draws=50)
    assert summary["rms_survival_spearman"] == pytest.approx(-1.0)
    assert summary["near_rms_survival_spearman"] == pytest.approx(-1.0)
    assert summary["max_error_survival_spearman"] == pytest.approx(-1.0)
    by_m = {g["method"]: g for g in summary["groups"]}
    assert by_m["nearest"]["mean_near_rms"] == pytest.approx(0.06, abs=1e-2)
    assert by_m["nearest"]["worst_max_error"] >= 0.25
    assert by_m["nearest"]["passed_rms_lost_share"] == pytest.approx(2 / 3)
    assert by_m["chebyshev"]["passed_rms_lost_share"] == 0.0

    study = tmp_path / "cli_rep"
    study.mkdir()
    (study / "manifest.json").write_text(json.dumps(plan), encoding="utf8")
    (study / "attempts.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
    )
    sv.main(["report", str(study)])
    assert (study / "summary.json").exists()
    plot_survival.main([str(study), str(study / "survival.png")])
    assert (study / "survival.png").stat().st_size > 1000


@pytest.mark.parametrize("family", tf.DEVELOPMENT_FAMILIES)
def test_sampled_verdict_matches_the_graph_search(family):
    seen = set()
    for ripple in (0, 0.02, 0.06, 0.12):
        g = tf.thin_case(1001, family, 1, 0.08)

        def query(p):
            wave = torch.sin(40 * p[:, :1]) * torch.cos(31 * p[:, 1:2])
            return tf.thin_sdf(p.double(), g).float() + ripple * wave

        def values(centers, _):
            v = query(torch.from_numpy(centers.astype(np.float32))).numpy()[:, 0]
            return v, v

        bounds = tf.negated(values) if g["kind"] == "wall" else values
        level = tf.merge_level(bounds, 48, *tf.anchors(g), max_depth=0).lower
        kept = level + tf.SLACK < 0 if g["kind"] == "rod" else level + tf.SLACK >= 0
        side = -1 if g["kind"] == "wall" else 1
        ends = torch.from_numpy(np.concatenate(tf.anchors(g))).float()
        kept &= bool((side * query(ends) < 0).all())
        assert sv.sampled_verdict(query, g, 48)["estimate"] == ("survived" if kept else "lost")
        seen.add(kept)
    assert seen == {True, False}


@pytest.mark.parametrize("family", tf.DEVELOPMENT_FAMILIES)
def test_sampled_verdict_keeps_thin_features_of_exact_fields(family):
    for index in range(3):
        g = tf.thin_case(1001, family, index, 0.02)
        assert sv.sampled_verdict(sv.Source(g), g)["estimate"] == "survived"


def test_sampled_verdict_notices_a_missing_part():
    g = tf.thin_case(1001, "gap_balls", 1, 0.08)
    # Everything outside: nothing joins the balls, but there are no balls either.
    empty = sv.sampled_verdict(lambda p: torch.full((len(p), 1), 0.1), g, 48)
    assert empty["estimate"] == "lost"


def test_memory_shortage_is_retried_and_never_recorded(monkeypatch):
    g = tf.thin_case(1000, "gap_balls", 0, 0.1)
    config = {"points": 256, "steps": 1, "batch": 8, "max_cells": 40_000}
    job = (g, "trilinear", 4096, 0, config, "digest")
    failures = [MemoryError(), RuntimeError("not enough memory: you tried to allocate 8 bytes")]
    real = sv.fit

    def short(*args):
        if failures:
            raise failures.pop()
        return real(*args)

    monkeypatch.setattr(sv, "fit", short)
    monkeypatch.setattr(sv, "sleep", lambda _: None)
    assert sv.guarded(job, 0)["status"] == "ok" and not failures

    def broken(*args):
        raise RuntimeError("a real defect")

    monkeypatch.setattr(sv, "fit", broken)
    row = sv.guarded(job, 0)
    assert row["status"] == "error" and row["verdict"] == "lost"
