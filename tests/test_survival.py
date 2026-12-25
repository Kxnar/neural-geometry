import json

import numpy as np
import pytest
import torch

from neural_geometry import survival as sv
from neural_geometry import thin_features as tf


def config(**changes):
    base = dict(
        families=["gap_balls"], methods=["trilinear", "siren"], widths=[0.04, 0.3],
        budgets=[4096], seeds=[0], seed=1000, spread=False, threshold=0.05, shapes=1,
        points=512, steps=2, batch=16, max_cells=60_000,
    )
    return {**base, **changes}


def test_confirmation_shapes_need_a_freeze():
    for changes in ({"families": ["gap_links"]}, {"seed": 9001}, {"seed": 1020}):
        with pytest.raises(ValueError, match="frozen"):
            sv.register(config(**changes))
    assert sv.register(config(seed=9001), {"methods": []})["frozen"] is not None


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
            assert r["verdict"] == "undecided" and not r["certified"]
        else:
            assert r["verdict"] == ("survived" if r["width"] == 0.3 else "lost")
    groups = json.loads((study / "summary.json").read_text())["groups"]
    assert sum(g["n"] for g in groups) == 8


def test_nearest_bounds_are_exact():
    g = tf.thin_case(1000, "wall_sphere", 0, 0.1)
    field = sv.fit("nearest", sv.Source(g), 4096, 0)
    bounds, base = sv.BOUNDS["nearest"](field)
    axis = (2 * np.arange(base) + 1) / base - 1
    centers = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    low, high = bounds(centers, 1 / base)
    assert np.max(high - low) <= 2.1e-5


def test_half_width_recovers_a_known_curve():
    rng = np.random.default_rng(3)
    w = np.exp(rng.uniform(np.log(0.01), np.log(0.16), 4000))
    p = 1 / (1 + np.exp(-4 * np.log(w / 0.05)))
    assert sv.half_width(w, rng.random(4000) < p) == pytest.approx(0.05, rel=0.08)
    assert sv.half_width([0.01, 0.1], [1, 1]) is None
    assert sv.half_width([0.01, 0.1, 0.01, 0.1], [1, 0, 1, 0]) is None
    assert sv.wilson(0, 10)[0] == pytest.approx(0, abs=1e-12)
    assert sv.wilson(10, 10)[1] == pytest.approx(1)


@pytest.mark.parametrize("family", tf.DEVELOPMENT_FAMILIES)
def test_sampled_level_matches_the_graph_search(family):
    g = tf.thin_case(1001, family, 1, 0.08)

    def query(p):
        ripple = torch.sin(40 * p[:, :1]) * torch.cos(31 * p[:, 1:2])
        return tf.thin_sdf(p.double(), g).float() + 0.01 * ripple

    def values(centers, _):
        v = query(torch.from_numpy(centers.astype(np.float32))).numpy()[:, 0]
        return v, v

    bounds = tf.negated(values) if g["kind"] == "wall" else values
    expected = tf.merge_level(bounds, 24, *tf.anchors(g), max_depth=0).lower
    assert sv.sampled_level(query, g, 24) == expected


def test_sampled_verdict_notices_a_missing_part():
    g = tf.thin_case(1001, "gap_balls", 1, 0.08)
    assert sv.sampled_verdict(lambda p: tf.thin_sdf(p.double(), g).float(), g, 48)["estimate"] == "survived"
    # Everything outside: nothing joins the balls, but there are no balls either.
    empty = sv.sampled_verdict(lambda p: torch.full((len(p), 1), 0.1), g, 48)
    assert empty["estimate"] == "lost" and empty["sampled_level"] > 0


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
