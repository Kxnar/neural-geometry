import json
import math

import pytest
import torch

from neural_geometry import allocation as a
from neural_geometry import benchmark as b


@pytest.fixture
def pilot(tmp_path):
    root = tmp_path / "pilot"
    b.main(
        [
            "register",
            str(root),
            *(
                "--size 1 --points 32 --draws 12 --budgets 64 4096 --seed 9100382".split()
            ),
        ]
    )
    b.main(["run", str(root)])
    return root


def test_search_and_frozen_fixture(pilot, tmp_path, monkeypatch, capsys):
    out = tmp_path / "pick"

    def sealed(*args):
        pytest.fail("search evaluated a field")

    monkeypatch.setattr(b, "field", sealed)
    a.main(
        [
            "search",
            str(pilot),
            str(out),
            "--kind",
            "exact_sdf",
            "--strategy",
            "grid",
            "--seconds",
            "10",
            "--storage-bytes",
            "4096",
        ]
    )
    digest = capsys.readouterr().out.strip()
    path = out / "allocation.json"
    d = json.loads(path.read_text())
    assert b.fingerprint(d) == digest
    assert d["selected"][1] == 4096
    assert {r["split"] for r in d["attempts"]} == {"validation"}
    assert {r["access_tier"] for r in d["attempts"]} == {"point_sdf"}
    assert any(r["status"] == "infeasible" for r in d["attempts"])
    assert any(s["pareto"] and s["ci95"]["rms"] for s in d["validation"])
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "PAYLOAD" not in html
    assert "✓" in html and "◆" in html
    assert [r["strategy"] for r in d["runs"]] == list(a.STRATEGIES)
    for run in d["runs"]:
        assert run["total_ns"] == run["replay_ns"] + run["overhead_ns"] <= 10**10
        assert run["replay_ns"] == sum(t["cost_ns"] for t in run["trace"])
        assert len(
            set((tuple(t["config"]), t["geometry"]) for t in run["trace"])
        ) == len(run["trace"])
        if run["winner"]:
            assert sum(list(t["config"]) == run["winner"] for t in run["trace"]) == 3
    dest = tmp_path / "fixture"
    cmd = ["confirm", str(pilot), str(dest), "--freeze", str(path), "--sha256"]
    with pytest.raises(ValueError, match="freeze"):
        a.main(cmd + ["wrong"])
    # No real final labels, even in this disposable registration.
    monkeypatch.setattr(b, "field", lambda p, g: torch.zeros_like(p[:, :1]))
    a.main(cmd + [digest])
    rows = [
        json.loads(line)
        for line in (dest / "confirmation.jsonl").read_text().splitlines()
    ]
    assert {r["split"] for r in rows} == {"final_instance", "final_family"}
    assert len(rows) == 8
    assert all(
        [r["method"], r["budget_bytes"]] == d["selected"] and r["freeze"] == digest
        for r in rows
    )
    with pytest.raises(FileExistsError):
        a.main(cmd + [digest])


def test_panel_integrity(pilot):
    plan = a.read_plan(pilot)
    path = pilot / "attempts.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(a.panel(pilot, plan, "implicit")) == 4
    r = next(
        r for r in rows if r["split"] == "validation" and r["label_kind"] == "implicit"
    )
    for change in (
        {"access_tier": "analytic_program"},
        {"label_kind": "exact_sdf"},
        {"split": "final_instance"},
        {"manifest": "other"},
        {"attempt_ns": -1},
    ):
        path.write_text(json.dumps(r | change) + "\n")
        with pytest.raises(ValueError, match="mismatch|invalid cost"):
            a.panel(pilot, plan, "implicit")
    path.write_text(json.dumps(r) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        a.panel(pilot, plan, "implicit")


def test_limits_and_overhead(monkeypatch):
    row = dict(
        rms=0.2,
        failed=True,
        status="ok",
        process_peak_rss_bytes=12,
        build_ns=6,
        attempt_ns=10,
        geometry_id="one",
        storage={"total_bytes": 5},
        query_batch_ns=[1, 3, 2],
    )
    stats = a.summarize([[row]])
    assert a.score(stats, {k: stats[k] for k in a.METRICS}) == 0.2
    for key in a.METRICS:
        assert math.isinf(a.score(stats, {key: stats[key] / 2}))
    assert math.isinf(a.score(stats | {"peak_bytes": None}, {"peak_bytes": 100}))
    worse = stats | {"rms": 0.3}
    a.frontier([stats, worse])
    assert stats["pareto"] and not worse["pareto"]
    data = {("nearest", 64): [[row], [row | {"geometry_id": "two"}]]}
    for cap, blocks in [(10, 0), (20, 1), (40, 2)]:
        monkeypatch.setattr(a, "perf_counter_ns", iter(range(100)).__next__)
        run = a.replay(data, "grid", cap, {}, 42)
        assert len(run["trace"]) == blocks
        assert bool(run["winner"]) == (blocks == 2)
