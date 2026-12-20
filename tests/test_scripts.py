import json
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest
import torch

from neural_geometry.models import Field
from scripts import export_compact
from scripts.benchmark_v4 import benchmark_modes


REPO_ROOT = Path(__file__).resolve().parents[1]


def write_checkpoint(path, *, wrapped=False, seed=7):
    config = {"kind": "siren", "width": 128, "depth": 3}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        state = Field(**config).state_dict()
    if wrapped:
        # Older runs saved a TorchVersion instance in the training config.
        config["torch"] = torch.torch_version.TorchVersion("2.7.1")
        torch.save({"model": state, "config": config}, path)
    else:
        torch.save(state, path)


def assert_export_report(report):
    assert report["deployed_bytes"] == 71304
    assert report["saving_percent"] > 47.0
    assert report["max_abs_decoded_diff"] < 1e-6
    assert report["max_abs_forward_diff"] < 1e-3


@pytest.fixture
def export_checkpoint(tmp_path, monkeypatch):
    def export(*, wrapped=False):
        checkpoint = tmp_path / "field.pt"
        prefix = tmp_path / "deployment" / "field"
        write_checkpoint(checkpoint, wrapped=wrapped)
        monkeypatch.setattr(sys, "argv", [
            "export_compact", "--checkpoint", str(checkpoint), "--out", str(prefix),
        ])
        export_compact.main()
        return prefix, checkpoint

    return export


@pytest.mark.parametrize("wrapped", [False, True], ids=["raw", "wrapped"])
def test_export_and_verify_checkpoint_formats(export_checkpoint, wrapped):
    prefix, checkpoint = export_checkpoint(wrapped=wrapped)
    assert_export_report(export_compact.verify_export(prefix, checkpoint))


@pytest.mark.parametrize("tampering", ["payload", "metadata", "checkpoint"])
def test_verify_export_rejects_tampering(export_checkpoint, tmp_path, tampering):
    prefix, checkpoint = export_checkpoint()

    if tampering == "payload":
        path = prefix.with_suffix(".bin")
        payload = bytearray(path.read_bytes())
        payload[100] ^= 1
        path.write_bytes(payload)
        error = "checksum"
    elif tampering == "metadata":
        path = prefix.with_suffix(".json")
        metadata = json.loads(path.read_bytes())
        metadata["omega"] = 15.0
        path.write_bytes(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())
        error = "metadata"
    else:
        checkpoint = tmp_path / "different.pt"
        write_checkpoint(checkpoint, seed=8)
        error = "differs from independent checkpoint conversion"

    with pytest.raises(ValueError, match=error):
        export_compact.verify_export(prefix, checkpoint)


def test_export_cli_with_verification(tmp_path):
    checkpoint = tmp_path / "field.pt"
    prefix = tmp_path / "deployment" / "field"
    write_checkpoint(checkpoint, wrapped=True)

    process = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.export_compact", "--checkpoint",
         str(checkpoint), "--out", str(prefix), "--verify"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
    )

    assert process.returncode == 0, process.stderr
    assert_export_report(json.loads(process.stdout))
    assert prefix.with_suffix(".bin").stat().st_size == 70148
    assert prefix.with_suffix(".json").stat().st_size == 1156


def test_benchmark_reports_all_v4_and_native_modes():
    report = benchmark_modes(points=512, warmup=1, repeats=2, device="cpu")
    modes = report["modes"]
    assert modes.keys() == {
        "native", "native_streamed", "native_inplace", "native_inplace_streamed", "v4",
    }
    assert report["device"] == "cpu"
    assert (report["points"], report["warmup"], report["repeats"]) == (512, 1, 2)

    for name, stats in modes.items():
        assert len(stats["samples_ms"]) == 2
        if name == "v4":
            assert stats["deployed_bytes"] == 71304
            assert stats["persistent_tensor_bytes"] == 70148
            assert stats["max_abs_diff"] < 1e-3
        else:
            assert stats["deployed_bytes"] == 134811
            assert stats["persistent_tensor_bytes"] == 134660
            assert stats["max_abs_diff"] == 0.0


@pytest.mark.parametrize("invalid", [
    pytest.param({"points": 0}, id="zero-points"),
    pytest.param({"repeats": 0}, id="zero-repeats"),
    pytest.param({"warmup": -1}, id="negative-warmup"),
])
def test_benchmark_rejects_invalid_arguments(invalid):
    with pytest.raises(ValueError, match="points/repeats"):
        benchmark_modes(device="cpu", **invalid)


def test_serve_demo_exits_when_index_is_missing(tmp_path):
    process = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.serve_demo", "--directory", str(tmp_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=15,
    )

    assert process.returncode == 1
    assert not process.stdout
    assert "Missing demo entry point" in process.stderr
    assert "index.html" in process.stderr
    assert "Traceback" not in process.stderr


def test_serve_demo_serves_index_on_ephemeral_port(tmp_path):
    demo = tmp_path / "demo"
    dist = demo / "dist"
    dist.mkdir(parents=True)
    content = b"<!doctype html><title>V4 demo</title>"
    (dist / "index.html").write_bytes(content)
    stdout_path = tmp_path / "server.stdout"
    stderr_path = tmp_path / "server.stderr"

    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "scripts.serve_demo", "--directory", str(demo),
             "--port", "0"],
            cwd=REPO_ROOT, stdout=stdout, stderr=stderr,
        )
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and process.poll() is None:
                announced = stdout_path.read_text(encoding="utf-8")
                if announced.endswith("\n"):
                    break
                time.sleep(0.02)
            else:
                pytest.fail(f"Demo did not announce a URL: {stderr_path.read_text(encoding='utf-8')}")

            url = announced.strip()
            assert url.startswith("http://127.0.0.1:")
            assert url.endswith("/dist/")
            with urlopen(url, timeout=5) as response:
                assert response.status == 200
                assert response.read() == content
            assert process.poll() is None
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                raise

    assert process.returncode == (1 if sys.platform == "win32" else -signal.SIGTERM)
    assert "Traceback" not in stderr_path.read_text(encoding="utf-8")
