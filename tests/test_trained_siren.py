import pytest
import torch

from neural_geometry import thin_features as tf
from neural_geometry import trained_siren as ts
from neural_geometry.models import Field


@pytest.mark.parametrize("variant", ts.VARIANTS)
def test_widest_network_fills_but_never_exceeds_the_budget(variant):
    depth, quantised = ts.VARIANTS[variant]
    width = ts.widest(65536, depth, quantised)
    assert ts.stored_bytes(width, depth, quantised) <= 65536 < ts.stored_bytes(width + 1, depth, quantised)
    if not quantised:
        model = Field("siren", width, depth)
        payload = sum(p.numel() * 4 for p in model.parameters())
        assert payload == ts.stored_bytes(width, depth, False) - len(
            ts.canonical(ts.metadata(width, depth, False))
        )


def test_stacked_forward_matches_the_single_model():
    models = [Field("siren", 9, 3) for _ in range(2)]
    layers = [[m.net[i].linear for i in range(3)] + [m.net[3]] for m in models]
    weights = [torch.stack([m[i].weight.detach().T for m in layers]) for i in range(4)]
    biases = [torch.stack([m[i].bias.detach()[None] for m in layers]) for i in range(4)]
    x = torch.rand(2, 50, 3) * 2 - 1
    expected = torch.stack([m(p)[:, 0] for m, p in zip(models, x, strict=True)])
    torch.testing.assert_close(ts.forward(weights, biases, x), expected, atol=2e-6, rtol=0)


def test_networks_train_independently_and_rounding_is_small():
    shapes = [tf.thin_case(1000, f, 0, 0.1) for f in ("gap_balls", "rod_straight")]
    labels = [lambda p, g=g: tf.thin_sdf(p.double(), g).float() for g in shapes]
    options = dict(width=16, depth=2, steps=300, batch=256, pool=4000, device="cpu")
    weights, biases = ts.train(labels, quantised=False, **options)
    rounded, _ = ts.train(labels, quantised=True, **options)
    x = torch.rand(1, 500, 3).expand(2, -1, -1) * 2 - 1
    exact = torch.stack([f(x[0])[:, 0] for f in labels])
    error = (ts.forward(weights, biases, x) - exact).square().mean(1).sqrt()
    assert (error < 0.3 * exact.square().mean(1).sqrt()).all()
    assert (ts.forward(weights, biases, x) - ts.forward(rounded, biases, x)).abs().max() < 1e-2
    field = ts.single(weights, biases, 1, 16, 2, False)
    torch.testing.assert_close(field.query(x[0])[:, 0], ts.forward(weights, biases, x)[1])


def test_selection_checks_roster_before_drawing(monkeypatch):
    from neural_geometry import select_siren as select
    from neural_geometry.study_contract import SIREN

    cases = [
        dict(family=f, seed=1010, index=i, width=None) for f in tf.DEVELOPMENT_FAMILIES for i in range(12)
    ]
    preferred = {k: SIREN[k] for k in ("variant", "steps", "near", "lr", "frequency")}
    roster = dict(cases=cases, candidates=[preferred, dict(preferred, steps=20000, lr=0.001)])
    plan, specs = select.panel(roster)
    assert len(plan["cases"]) == 48 and specs[0] == SIREN
    monkeypatch.setattr(tf, "thin_case", lambda **kw: pytest.fail("drew before checking roster"))
    cases[-1]["seed"] = 1020
    with pytest.raises(ValueError, match="descriptor"):
        select.panel(roster)


def test_restarts_preserve_ordered_groups(tmp_path, monkeypatch):
    from neural_geometry import study_contract as contract

    spec = dict(contract.SIREN, together=2, pool=32, steps=1, batch=4)
    cases = [tf.thin_case(1000, "gap_balls", i, 0.1) for i in range(4)]
    plan = contract.seal(dict(cases=cases))
    out = tmp_path / "rows.jsonl"
    seen = []
    real = ts.train_group

    def failing_once(group, *args):
        seen.append(group)
        if len(seen) == 2:
            raise RuntimeError("simulated crash")
        return real(group, *args)

    monkeypatch.setattr(ts, "train_group", failing_once)
    with pytest.raises(RuntimeError, match="simulated crash"):
        ts.run_groups(plan, spec, out, resume=True, device="cpu")
    assert seen == [cases[:2], cases[2:]]
    rows = ts.run_groups(plan, spec, out, resume=True, device="cpu")
    assert seen[-1] == seen[-2] and len(rows) == 4
    with pytest.raises(FileExistsError):
        ts.run_groups(plan, spec, out, device="cpu")
    out.write_text(out.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="incomplete training group"):
        ts.run_groups(plan, spec, out, resume=True, device="cpu")


def test_development_survival_can_overturn_preference():
    from neural_geometry import select_siren as select
    from neural_geometry import study_contract as contract

    specs = [contract.SIREN, dict(contract.SIREN, steps=20000, lr=0.001)]
    cases = [tf.thin_case(1012, "gap_plates", 0, w) for w in (0.02, 0.1)]
    plan = contract.seal(dict(cases=cases))

    def panel(spec):
        rows = []
        for g in cases:
            row = {k: g[k] for k in ("family", "geometry_id", "kind", "width")}
            row.update(
                method="siren",
                manifest=plan["sha256"],
                status="ok",
                evidence="sampled",
                budget_bytes=65536,
                storage=65000,
                seed=0,
                settings=spec,
                train_s=1,
                group=contract.group_id(cases, spec),
                fit_labels=spec["pool"],
                estimate="survived",
                rms=0.001,
                near_rms=0.002,
                max_error=0.01,
            )
            rows.append(row)
        return rows

    runs = [panel(s) for s in specs]
    assert select.rank(plan, specs, runs)["winner"] == specs[0]
    runs[0][0]["estimate"] = "lost"
    assert select.rank(plan, specs, runs)["winner"] == specs[1]
    runs[1].pop()
    with pytest.raises(ValueError, match="incomplete"):
        select.rank(plan, specs, runs)
