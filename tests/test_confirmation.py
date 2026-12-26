import json

import numpy as np
import pytest
from scipy.stats import binom

from neural_geometry import confirmation as cf
from neural_geometry import thin_features as tf


def plans():
    thin = {
        "sha256": "t",
        "cases": [
            {"geometry_id": f"{f}{i}", "family": f, "width": float(w)}
            for f in tf.FAMILIES
            for i, w in enumerate(np.geomspace(*tf.WIDTHS, 6))
        ],
    }
    rms = {
        "sha256": "r",
        "cases": [{"geometry_id": f"{f}{i}", "family": f} for f in cf.benchmark.FAMILIES for i in range(2)],
    }
    return thin, rms


def rows(plan, verdict=lambda g, m: "survived", rms=lambda m: 0.01):
    return [
        {
            "geometry_id": g["geometry_id"],
            "method": m,
            "verdict": verdict(g, m),
            "rms": rms(m),
            "near_rms": rms(m),
        }
        for g in plan["cases"]
        for m in cf.METHODS
    ]


def test_exact_test_matches_the_binomial_tail():
    found = cf.mcnemar([True] * 9 + [False], [False] * 9 + [True])
    assert (found["only_new"], found["only_old"]) == (9, 1)
    assert found["p"] == pytest.approx(2 * binom.cdf(1, 10, 0.5))
    assert cf.mcnemar([True, False], [True, False])["p"] == 1


def test_holm_steps_down_and_stays_monotone():
    assert cf.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert cf.holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])


def test_doubt_counts_against_the_new_method():
    assert not cf.kept({"method": cf.NEW, "verdict": "undecided"})
    assert cf.kept({"method": cf.OLD, "verdict": "undecided"})
    assert not cf.kept({"method": cf.OLD, "verdict": "lost"})


def test_claim_needs_both_groups():
    thin, rms = plans()
    better = lambda g, m: "lost" if m == cf.OLD else "survived"
    good = cf._summarise(
        thin, rows(thin, better), rms, rows(rms, rms=lambda m: {cf.NEW: 0.001}.get(m, 0.01))
    )
    assert good["claim_holds"]
    assert good["earlier_families"]["error_ratio"]["rms"]["all"]["ratio"] == pytest.approx(0.1)
    assert good["passed_rms_but_lost"][cf.OLD] == {"passed": 42, "of_these_lost": 42}
    only_old_families = lambda g, m: better(g, m) if g["family"] in tf.DEVELOPMENT_FAMILIES else "survived"
    assert not cf._summarise(thin, rows(thin, only_old_families), rms, rows(rms))["claim_holds"]
    worse = lambda g, m: "lost" if m == cf.NEW else "survived"
    assert not cf._summarise(thin, rows(thin, worse), rms, rows(rms))["claim_holds"]
    assert sum(len(g) for g in cf.thirds(thin["cases"]).values()) == len(thin["cases"])


def test_network_is_compared_by_shape():
    thin, rms = plans()
    verdict = lambda g, m: "undecided" if g["family"] == "gap_balls" else "survived"
    network = [
        {"geometry_id": g["geometry_id"], "rms": 0.02, "near_rms": 0.04, "estimate": e}
        for g, e in zip(thin["cases"], ["survived"] * 9 + ["lost"] * 33, strict=True)
    ]
    plain = [
        {k: r[k] for k in ("rms", "near_rms")} | {"geometry_id": g["geometry_id"]}
        for r, g in zip(network, rms["cases"], strict=False)
    ]
    found = cf._summarise(thin, rows(thin, verdict), rms, rows(rms), network, plain)["against_siren"]
    assert found["thin"]["rms"]["ratio"] == pytest.approx(0.5)
    assert found["thin"]["near_rms"]["ratio"] == pytest.approx(0.25)
    # Six undecided shapes count against the new method; it keeps the 33 that the network lost.
    assert (found["thin"]["only_new"], found["thin"]["only_network"]) == (33, 6)
    assert "only_new" not in found["earlier_families"]


def test_missing_and_repeated_attempts_are_refused():
    thin, rms = plans()
    complete = rows(thin)
    for broken in (complete[:-1], complete + complete[:1]):
        with pytest.raises(ValueError, match="incomplete"):
            cf._summarise(thin, broken, rms, rows(rms))


def test_register_needs_the_frozen_sources(monkeypatch):
    # Exercise the same validation and case counts on development fixtures.
    assert cf.CONFIG["shapes"] * len(cf.CONFIG["families"]) == 280
    monkeypatch.setattr(
        cf, "CONFIG", dict(cf.CONFIG, families=list(tf.DEVELOPMENT_FAMILIES), seed=1016, shapes=70)
    )
    monkeypatch.setattr(cf, "RMS_SEED", 1017)
    frozen = json.loads(json.dumps(cf.frozen_methods()))
    thin, rms = cf.register(frozen)
    assert len(thin["cases"]) == 280 and len(rms["cases"]) == 160
    assert len({g["geometry_id"] for g in thin["cases"] + rms["cases"]}) == 440
    with pytest.raises(ValueError, match="sources"):
        cf.register({**frozen, "sources": {}})
    with pytest.raises(ValueError, match="settings"):
        cf.register({**frozen, "adaptive_settings": {}})


def test_zero_discordance_and_unavailable_ratios():
    assert cf.mcnemar([True, False], [True, False])["p"] == 1
    assert cf.paired_ratio([(0, 0), (None, 1), (2, 1)]) == {
        "n": 1,
        "excluded": 2,
        "ratio": None,
        "ci95": None,
    }
    assert cf.paired_ratio([(0, 1), (1, 2), (1, 2)])["ratio"] == pytest.approx(0.5)


def test_development_never_invokes_registration(monkeypatch):
    def forbidden(*args):
        pytest.fail("production registration called")

    monkeypatch.setattr(cf, "register", forbidden)
    monkeypatch.setattr(cf.survival, "register", forbidden)
    thin, rms = cf.development()
    assert len(thin["cases"]) == 12 and len(rms["cases"]) == 8
    assert {g["family"] for g in thin["cases"]} == set(tf.DEVELOPMENT_FAMILIES)
    assert {g["width"] for g in thin["cases"]} == {0.01, 0.05, 0.16}
    assert thin["config"]["max_cells"] == 3_000_000
    assert thin["frozen"] is rms["frozen"] is None


def test_no_freeze_without_selection(tmp_path):
    with pytest.raises(SystemExit):
        cf.main(["freeze", str(tmp_path / "blocked")])
    assert not list(tmp_path.iterdir())


def fixture_panels():
    from neural_geometry import study_contract as contract

    thin, rms = cf.development()
    cpu, gpu = [], []
    for plan in (thin, rms):
        plan["frozen"] = {"siren": contract.SIREN}
        plan.pop("sha256")
        plan.update(contract.seal(plan))
        c, s = [], []
        for g in plan["cases"]:
            common = {k: g[k] for k in ("family", "geometry_id", "kind", "width") if k in g}
            common.update(
                status="ok",
                rms=0.1,
                near_rms=0.02,
                max_error=1.0,
                storage=62000,
                budget_bytes=65536,
                manifest=plan["sha256"],
                seed=0,
            )
            network = dict(
                common,
                method="siren",
                train_s=1,
                settings=contract.SIREN,
                evidence="sampled",
                group=contract.group_id(plan["cases"], contract.SIREN),
                fit_labels=1_000_000,
            )
            if "width" in g:
                network.update(estimate="lost")
                common.update(
                    verdict="survived",
                    evidence="conditional",
                    certified=False,
                    cells=100,
                    recheck="inconclusive",
                    sign_error=0.1,
                    query_1024_ns=1,
                    certify_ns=1,
                )
            s.append(network)
            c.extend(dict(common, method=m, fit_labels=1, build_ns=1) for m in cf.METHODS)
        cpu.append(c)
        gpu.append(s)
    return thin, cpu[0], rms, cpu[1], *gpu


@pytest.mark.parametrize("panel", [1, 3, 4, 5])
def test_publication_requires_complete_valid_panels(panel, monkeypatch):
    data = fixture_panels()
    monkeypatch.setattr(cf, "CONFIG", data[0]["config"])
    monkeypatch.setattr(cf, "RMS_SHAPES", 1)
    result = cf.analyse(*data)
    assert result["rechecks"]["adaptive"] == {"inconclusive": 12}
    records = data[panel]
    for replacement in ([], records[:-1], records + records[:1]):
        args = list(data)
        args[panel] = replacement
        with pytest.raises(ValueError):
            cf.analyse(*args)
    first = records[0]
    for changes in (
        {"manifest": "stale"},
        {"budget_bytes": 100},
        {"status": "invalid"},
        {"storage": 65537},
        {"rms": float("nan")},
        {"seed": 5},
        {"family": "other"},
        {"near_rms": -1},
    ):
        records[0] = {**first, **changes}
        with pytest.raises(ValueError):
            cf.analyse(*data)
    records[0] = first
    data[0]["cases"][0]["width"] = 0.2
    with pytest.raises(ValueError, match="digest"):
        cf.analyse(*data)


def test_network_and_interval_evidence_cannot_be_relabelled():
    data = fixture_panels()
    for i, changes in [
        (4, dict(settings=dict(cf.SIREN, together=1))),
        (5, dict(group="wrong")),
        (4, dict(verdict="survived")),
        (1, dict(recheck="conflict")),
        (1, dict(certified=True)),
        (1, dict(recheck="not_decisive")),
    ]:
        saved = data[i][0]
        data[i][0] = {**saved, **changes}
        with pytest.raises(ValueError):
            cf.analyse(*data)
        data[i][0] = saved


def test_development_receipt_replays_both_panels(tmp_path):
    from neural_geometry import select_siren as select
    from neural_geometry import study_contract as contract

    def write_rows(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    def sampled(plan, settings):
        for batch in contract.groups(plan["cases"], settings):
            for case in batch:
                identity = {k: case[k] for k in ("family", "geometry_id", "width", "kind") if k in case}
                if "width" in case:
                    identity["estimate"] = "survived"
                yield dict(
                    **identity,
                    method="siren",
                    manifest=plan["sha256"],
                    seed=0,
                    settings=settings,
                    group=contract.group_id(batch, settings),
                    status="ok",
                    evidence="sampled",
                    storage=65000,
                    budget_bytes=65536,
                    fit_labels=settings["pool"],
                    train_s=2,
                    rms=0.001,
                    near_rms=0.002,
                    max_error=0.01,
                )

    roster = dict(
        cases=[
            dict(seed=1010, family=f, index=i, width=None)
            for f in tf.DEVELOPMENT_FAMILIES
            for i in range(12)
        ],
        candidates=[
            dict(variant="int16-depth2", steps=steps, lr=lr, near=0.5, frequency=30.0)
            for steps, lr in [(20000, 0.001), (60000, 0.00025)]
        ],
    )
    plan, specs = select.panel(roster)
    (tmp_path / "manifest.json").write_text(json.dumps(plan), encoding="utf8")
    rows = [list(sampled(plan, spec)) for spec in specs]
    for i, panel in enumerate(rows):
        write_rows(tmp_path / f"candidate-{i}.jsonl", panel)
    decision = select.rank(plan, specs, rows)
    (tmp_path / "selection.json").write_text(json.dumps(decision), encoding="utf8")
    spec = decision["winner"]
    panels = cf.development(spec)
    root = tmp_path / "rehearsal"
    cf.write_plans(root, panels)
    _, thin, _, rms, *_ = fixture_panels()
    for name, data, cpu in zip(("thin", "rms"), panels, (thin, rms), strict=True):
        write_rows(root / name / "attempts.jsonl", [dict(r, manifest=data["sha256"]) for r in cpu])
        write_rows(root / name / "siren-sampled.jsonl", sampled(data, spec))
    report = select.rehearsal_report(root, spec)
    assert "claim_holds" not in report
    (tmp_path / "rehearsal.json").write_text(json.dumps(report), encoding="utf8")
    assert select.receipt(tmp_path, require_rehearsal=True)["winner"] == cf.SIREN
    write_rows(root / "thin/siren-sampled.jsonl", [])
    with pytest.raises(ValueError, match="incomplete"):
        select.receipt(tmp_path, require_rehearsal=True)
    rows[0][0]["rms"] = 0.25
    write_rows(tmp_path / "candidate-0.jsonl", rows[0])
    with pytest.raises(ValueError, match="selection does not match"):
        select.receipt(tmp_path)
