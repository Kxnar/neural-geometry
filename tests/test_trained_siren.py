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
        assert payload == ts.stored_bytes(width, depth, False) - len(ts.canonical(ts.metadata(width, depth, False)))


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
