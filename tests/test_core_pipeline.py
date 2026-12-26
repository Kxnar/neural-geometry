import csv
import json
import re

import numpy as np
import pytest
import torch

from neural_geometry.adaptive import ErrorReplay
from neural_geometry.evaluation import evaluate_checkpoint, geometry_metrics
from neural_geometry.geometry import SHAPES, feature_probes, sample, sdf, surface_points
from neural_geometry.metrics import (
    analytic_surface_samples,
    mesh_components,
    mesh_from_volume,
    mesh_surface_samples,
    symmetric_chamfer,
)
from neural_geometry.models import Field
from neural_geometry.provenance import source_hashes
from neural_geometry.run import parser, run_experiment


CPU = torch.device("cpu")
FEATURE = 0.12


@pytest.mark.parametrize(
    "shape, interior, exterior, surface",
    [
        ("sphere", (0, 0, 0), (0.8, 0, 0), (0.55, 0, 0)),
        ("torus", (0.55, 0, 0), (0, 0, 0), (0.55, 0, FEATURE)),
        ("thin_box", (0, 0, 0), (0, 0, 0.2), (0, 0, FEATURE)),
        ("double_sphere", (0.36, 0, 0), (0, 0, 0), (0.36, 0.3, 0)),
    ],
)
def test_sdf_signs(shape, interior, exterior, surface):
    points = torch.tensor([interior, exterior, surface], device=CPU)
    distances = sdf(points, shape, FEATURE)
    assert distances.shape == (3, 1)
    assert distances[0, 0] < 0
    assert distances[1, 0] > 0
    assert distances[2, 0].item() == pytest.approx(0, abs=1e-6)


def test_sdf_rejects_unknown_shape():
    with pytest.raises(ValueError, match="Unknown shape"):
        sdf(torch.zeros((1, 3), device=CPU), "unknown", FEATURE)


@pytest.mark.parametrize("feature", [0.004, 0.251])
def test_sdf_rejects_out_of_range_feature(feature):
    with pytest.raises(ValueError, match="feature must be"):
        sdf(torch.zeros((1, 3), device=CPU), "torus", feature)


@pytest.mark.parametrize("shape", SHAPES)
def test_surface_points_lie_on_zero_level_set(shape):
    points = surface_points(64, shape, FEATURE, torch.Generator(device=CPU).manual_seed(9), CPU)
    assert points.shape == (64, 3)
    assert torch.all(sdf(points, shape, FEATURE).abs() < 1e-4)


@pytest.mark.parametrize("shape", SHAPES)
def test_feature_probes_have_expected_signs(shape):
    inside, outside = feature_probes(shape, FEATURE, CPU)
    for points in (inside, outside):
        assert points.ndim == 2 and points.shape[1] == 3 and len(points) > 0
    assert torch.all(sdf(inside, shape, FEATURE) < 0)
    assert torch.all(sdf(outside, shape, FEATURE) > 0)


def test_sample_modes_are_seeded_and_bounded():
    n = 65
    samples = {}
    for mode in ("uniform", "mixed"):
        points, targets = sample(n, "torus", FEATURE, mode, torch.Generator(device=CPU).manual_seed(13), CPU)
        repeated_points, repeated_targets = sample(
            n, "torus", FEATURE, mode, torch.Generator(device=CPU).manual_seed(13), CPU
        )
        assert points.shape == (n, 3)
        assert targets.shape == (n, 1)
        assert torch.all((points >= -1) & (points <= 1))
        assert torch.equal(points, repeated_points)
        assert torch.equal(targets, repeated_targets)
        torch.testing.assert_close(targets, sdf(points, "torus", FEATURE))
        samples[mode] = points

    midpoint = n // 2
    assert torch.equal(samples["uniform"][midpoint:], samples["mixed"][midpoint:])
    assert not torch.equal(samples["uniform"][:midpoint], samples["mixed"][:midpoint])


def test_sample_rejects_invalid_mode():
    with pytest.raises(ValueError, match="invalid"):
        sample(8, "torus", FEATURE, "invalid", torch.Generator(device=CPU), CPU)


@pytest.mark.parametrize("kind", ["siren", "fourier"])
def test_field_forward_is_finite(kind):
    model = Field(kind=kind, width=16, depth=2).to(CPU)
    points = torch.linspace(-1, 1, 21, device=CPU).reshape(7, 3)
    with torch.no_grad():
        predictions = model(points)
    assert predictions.shape == (7, 1)
    assert torch.isfinite(predictions).all()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"kind": "unknown"}, "unknown"),
        ({"width": 0}, "positive"),
        ({"width": -1}, "positive"),
        ({"depth": 0}, "positive"),
        ({"depth": -1}, "positive"),
    ],
)
def test_field_rejects_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Field(**kwargs)


def _analytic_mesh(shape):
    resolution = 24
    axis = torch.linspace(-1, 1, resolution, device=CPU)
    points = torch.cartesian_prod(axis, axis, axis)
    volume = sdf(points, shape, FEATURE).reshape((resolution,) * 3).numpy()
    return mesh_from_volume(volume)


@pytest.fixture(scope="module")
def sphere_mesh():
    return _analytic_mesh("sphere")


def test_sphere_mesh_extraction_and_components(sphere_mesh):
    vertices, faces = sphere_mesh
    assert len(vertices) > 0 and vertices.shape[1] == 3
    assert len(faces) > 0 and faces.shape[1] == 3
    assert np.all((vertices >= -1) & (vertices <= 1))
    assert np.all((faces >= 0) & (faces < len(vertices)))
    assert mesh_components(faces) == 1


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0])
def test_mesh_with_no_crossing_is_empty(value):
    vertices, faces = mesh_from_volume(np.full((4, 4, 4), value))
    assert vertices.shape == faces.shape == (0, 3)
    assert np.issubdtype(faces.dtype, np.integer)
    assert mesh_components(faces) == 0


def test_double_sphere_mesh_has_two_components():
    _, faces = _analytic_mesh("double_sphere")
    assert mesh_components(faces) == 2


def test_mesh_surface_samples_and_chamfer(sphere_mesh):
    vertices, faces = sphere_mesh
    samples = mesh_surface_samples(vertices, faces, 512, np.random.default_rng(17))
    assert samples.shape == (512, 3)
    assert np.isfinite(samples).all()
    assert np.max(np.abs(np.linalg.norm(samples, axis=1) - 0.55)) < 0.02
    reference = analytic_surface_samples(512, "sphere", FEATURE, seed=19)
    assert symmetric_chamfer(samples, samples.copy()) == 0
    distance = symmetric_chamfer(samples, reference)
    assert 0 < distance < 0.09
    assert distance == pytest.approx(symmetric_chamfer(reference, samples))


def test_chamfer_is_unsquared_and_averages_both_directions():
    a = np.array([[0.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert symmetric_chamfer(a, b) == pytest.approx(0.5)
    empty = np.empty((0, 3))
    assert symmetric_chamfer(empty, b) is None
    assert symmetric_chamfer(a, empty) is None
    assert symmetric_chamfer(empty, empty) is None


@pytest.mark.parametrize("shape", SHAPES)
def test_analytic_surface_samples_lie_on_zero_level_set(shape):
    points = analytic_surface_samples(64, shape, FEATURE, seed=23)
    assert points.shape == (64, 3)
    assert np.all((points >= -1) & (points <= 1))
    assert torch.all(sdf(torch.from_numpy(points), shape, FEATURE).abs() < 1e-4)
    assert analytic_surface_samples(0, shape, FEATURE, seed=23).shape == (0, 3)


def test_error_replay_counts_queries_scoring_and_replayed_points():
    n = 12
    capacity = 8
    fraction = 0.5
    replay = ErrorReplay(
        "torus", FEATURE, torch.Generator(device=CPU).manual_seed(29), CPU,
        fraction=fraction, capacity=capacity, refresh=2,
    )

    def model(points):
        return torch.zeros_like(points[:, :1])

    expected_counters = [(12, 12, 0), (24, 12, 6), (36, 32, 12), (48, 32, 18)]
    for step, expected in enumerate(expected_counters, start=1):
        previous_points = replay.points
        points, targets = replay.batch(model, n, step)
        assert (replay.label_queries, replay.scoring_points, replay.replayed_points) == expected
        assert points.shape == (n, 3)
        assert targets.shape == (n, 1)
        assert torch.isfinite(targets).all()
        torch.testing.assert_close(targets, sdf(points, "torus", FEATURE))
        assert len(replay.points) == capacity
        if previous_points is not None:
            in_memory = (points[:, None] == previous_points[None, :]).all(dim=2).any(dim=1)
            assert in_memory.sum().item() == int(n * fraction)

    # Small batch where int(n * fraction) == 0 should still succeed without replay.
    small = ErrorReplay("torus", FEATURE, torch.Generator(device=CPU).manual_seed(31), CPU)
    small.batch(model, 3, step=1)
    pts, tgts = small.batch(model, 3, step=2)
    assert pts.shape == (3, 3) and tgts.shape == (3, 1) and small.replayed_points == 0


def test_source_hashes_use_relative_python_paths_and_sha256():
    hashes = source_hashes()
    assert isinstance(hashes, dict)
    assert "neural_geometry/geometry.py" in hashes
    assert "neural_geometry/_chebyshev.cpp" in hashes
    for path, digest in hashes.items():
        assert re.fullmatch(r"neural_geometry/[^/\\]+\.(?:py|cpp)", path)
        assert re.fullmatch(r"[0-9a-f]{64}", digest)


@pytest.fixture
def run_args(tmp_path):
    return parser().parse_args([
        "--width", "16", "--depth", "2", "--steps", "4", "--batch-size", "64",
        "--eval-points", "128", "--resolution", "12", "--surface-samples", "128",
        "--no-plots", "--device", "cpu", "--out", str(tmp_path / "run"),
    ])


def test_exported_volume_uses_xyz_axis_order(run_args):
    def plane(points):
        x, y, z = points.unbind(dim=-1)
        return (x + 2 * y + 4 * z).unsqueeze(-1)

    run_args.out.mkdir()
    geometry_metrics(plane, run_args, CPU)
    axis = torch.linspace(-1, 1, run_args.resolution)
    expected = plane(torch.cartesian_prod(axis, axis, axis)).reshape((len(axis),) * 3)
    with np.load(run_args.out / "field.npz") as field:
        np.testing.assert_array_equal(field["values"], expected.numpy())


def test_adaptive_run_records_sampler_settings_and_counts(run_args, monkeypatch):
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    run_args.sampling = "adaptive"

    # Use non-default settings to detect stale constants in the run metadata.
    def replay(*args):
        return ErrorReplay(*args, fraction=0.5, capacity=8, refresh=2)

    monkeypatch.setattr("neural_geometry.run.ErrorReplay", replay)
    metrics = run_experiment(run_args)
    config = json.loads((run_args.out / "config.json").read_text(encoding="utf-8"))
    assert config["adaptive_config"] == {"fraction": 0.5, "capacity": 8, "refresh_steps": 2}
    batch = run_args.batch_size
    assert metrics["label_queries"] == metrics["gradient_examples"] == run_args.steps * batch
    assert metrics["adaptive_scoring_points"] == batch + (8 + batch)
    assert metrics["replayed_gradient_examples"] == (run_args.steps - 1) * (batch // 2)


def test_run_experiment_and_checkpoint_evaluation(run_args, tmp_path, monkeypatch):
    # Keep run_experiment from changing the test process's OpenMP settings.
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    metrics = run_experiment(run_args)
    for filename in ("config.json", "training.csv", "checkpoint.pt", "metrics.json", "field.npz"):
        assert (run_args.out / filename).stat().st_size > 0

    config = json.loads((run_args.out / "config.json").read_text(encoding="utf-8"))
    assert config["device"] == "cpu"
    assert config["adaptive_config"] is None
    with (run_args.out / "training.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in rows] == [1, run_args.steps]
    assert all(np.isfinite(float(row["mse"])) for row in rows)
    assert metrics["initial_batch_mse"] == float(rows[0]["mse"])
    assert metrics["final_batch_mse"] == float(rows[-1]["mse"])
    assert metrics["label_queries"] == run_args.steps * run_args.batch_size
    assert json.loads((run_args.out / "metrics.json").read_text(encoding="utf-8")) == metrics

    checkpoint = run_args.out / "checkpoint.pt"
    out = tmp_path / "eval"
    options = dict(resolution=12, surface_samples=128, device="cpu")
    evaluated = evaluate_checkpoint(checkpoint, out, **options)
    assert evaluated["uniform_sdf_mae"] == pytest.approx(metrics["uniform_sdf_mae"])
    assert evaluated["extraction_resolution"] == 12
    assert (out / "config.json").is_file()
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8")) == evaluated
    with np.load(run_args.out / "field.npz") as original, np.load(out / "field.npz") as restored:
        assert restored["values"].shape == (12, 12, 12)
        assert np.isfinite(restored["values"]).all()
        np.testing.assert_array_equal(restored["bounds"], [-1, 1])
        np.testing.assert_allclose(restored["values"], original["values"], rtol=0, atol=1e-7)

    with pytest.raises(FileExistsError):
        evaluate_checkpoint(checkpoint, out, **options)


def test_run_experiment_rejects_equal_seeds_before_writing(run_args):
    run_args.eval_seed = run_args.seed
    with pytest.raises(ValueError, match="different training and evaluation seeds"):
        run_experiment(run_args)
    assert not run_args.out.exists()
