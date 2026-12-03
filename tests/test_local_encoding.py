"""CPU checks for mathematical behavior, inference accounting and replay."""
import copy
import io
import json

import pytest
import torch

from neural_geometry.local_encoding import (LOCAL_CONFIGS, LocalEncodedField,
                                            canonical_metadata, inference_storage)
from neural_geometry.models import Field


@pytest.mark.parametrize("config", LOCAL_CONFIGS)
def test_frozen_candidates_fit_complete_storage_ceiling(config):
    model = LocalEncodedField(**config)
    counted = inference_storage(model)
    assert counted["total_bytes"] <= 136 * 1024
    assert counted["encoding_table_bytes"] > counted["weight_bytes"]
    assert counted["buffer_bytes"] == sum(t.numel() * t.element_size()
                                           for t in model.buffers())
    assert counted["metadata_bytes"] == len(canonical_metadata(model.inference_metadata()))
    assert counted["parameter_bytes"] + counted["buffer_bytes"] + counted["metadata_bytes"] == counted["total_bytes"]
    baseline = Field("siren", width=128, depth=3)
    assert sum(t.numel() * t.element_size() for t in baseline.parameters()) == 134660


def test_dense_trilinear_matches_independent_linear_function_including_boundary():
    model = LocalEncodedField(resolutions=[2], table_size=27, features_per_level=1,
                              width=2, depth=1)
    axis = torch.arange(3, dtype=torch.float32)
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    values = x + 2 * y - 3 * z + 4
    with torch.no_grad():
        model.table.copy_(values.reshape(-1, 1))
    p = torch.tensor([[-1., -1., -1.], [1., 1., 1.], [.21, -.36, .58],
                      [1., -1., 0.], [-1., .2, 1.]])
    unit = (p + 1) / 2
    expected = 2 * unit[:, 0] + 4 * unit[:, 1] - 6 * unit[:, 2] + 4
    assert torch.allclose(model.encode(p).flatten(), expected, atol=1e-6)
    # Out-of-domain extension is explicitly the declared boundary clamp.
    assert torch.equal(model.encode(torch.tensor([[2., -2., 0.]])),
                       model.encode(torch.tensor([[1., -1., 0.]])))


def test_hash_continuity_across_cell_boundary_and_nonzero_input_gradient():
    torch.manual_seed(11)
    model = LocalEncodedField(resolutions=[4, 8], table_size=7, features_per_level=2,
                              width=4, depth=1)
    p = torch.tensor([[-1e-7, .19, -.32], [1e-7, .19, -.32]], requires_grad=True)
    encoded = model.encode(p)
    assert torch.allclose(encoded[0], encoded[1], atol=2e-9)
    encoded.sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_encoding_only_changes_eight_vertices_in_each_local_cell():
    model = LocalEncodedField(resolutions=[2], table_size=27, features_per_level=1,
                              width=2, depth=1)
    p = torch.tensor([[-.65, -.55, -.45]])
    model.encode(p).sum().backward()
    selected = (model.table.grad[:, 0] != 0).nonzero().flatten().tolist()
    assert selected == [0, 1, 3, 4, 9, 10, 12, 13]
    assert model.table.grad.sum() == pytest.approx(1., abs=1e-7)


def test_hashed_index_collisions_accumulate_the_correct_gradient():
    model = LocalEncodedField(resolutions=[2], table_size=1, features_per_level=1,
                              width=2, depth=1)
    model.encode(torch.tensor([[-.65, -.55, -.45], [.63, .47, .19]])).sum().backward()
    assert model.table.grad.item() == pytest.approx(2., abs=1e-6)


def test_reconstruction_from_metadata_checkpoint_and_exact_adam_resume():
    torch.manual_seed(9)
    model = LocalEncodedField(resolutions=[2, 4], table_size=32, features_per_level=2,
                              width=4, depth=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    p = torch.rand(21, 3) * 2 - 1
    target = p.norm(dim=-1, keepdim=True) - .6
    def update(m, optimizer):
        optimizer.zero_grad(set_to_none=True)
        (m(p) - target).square().mean().backward()
        optimizer.step()
    for _ in range(3):
        update(model, opt)
    metadata = json.loads(canonical_metadata(model.inference_metadata()))
    state = copy.deepcopy(dict(model=model.state_dict(), optimizer=opt.state_dict()))
    stream = io.BytesIO()
    torch.save(state, stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)
    resumed = LocalEncodedField.from_metadata(metadata)
    resumed.load_state_dict(saved["model"])
    opt2 = torch.optim.Adam(resumed.parameters(), lr=1e-4)
    opt2.load_state_dict(saved["optimizer"])
    assert torch.equal(model(p), resumed(p))
    for _ in range(2):
        update(model, opt)
        update(resumed, opt2)
    for name, value in model.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[name])


@pytest.mark.parametrize("kwargs", [dict(resolutions=[]), dict(resolutions=[2, 2]),
                                    dict(resolutions=[2.5]), dict(table_size=0),
                                    dict(domain=[[0, 0, 0], [0, 1, 1]])])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        LocalEncodedField(**kwargs)


def test_nd_shape_and_empty_input():
    model = LocalEncodedField(resolutions=[2], table_size=27, width=2, depth=1)
    assert model(torch.zeros(2, 4, 3)).shape == (2, 4, 1)
    assert model(torch.empty(0, 3)).shape == (0, 1)

