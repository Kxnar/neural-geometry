import hashlib
import json

import pytest
import torch

from neural_geometry.compact_field import POINT_CHUNK, CompactSiren, CompactSirenV4
from neural_geometry.models import Field
from neural_geometry.streamed_native_field import StreamedNativeField


@pytest.fixture(scope="module")
def native():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(123)
        return Field("siren", width=128, depth=3).eval()


@pytest.fixture(scope="module")
def compact(native):
    return CompactSiren.from_field(native).eval()


def test_v4_alias():
    assert CompactSirenV4 is CompactSiren


def test_compact_field_roundtrip_and_deployed_inventory(tmp_path, native, compact):
    points = torch.rand(257, 3, generator=torch.Generator().manual_seed(17)) * 2 - 1
    prefix = tmp_path / "field"
    footprint = compact.save(prefix)
    loaded = CompactSiren.load(prefix).eval()

    assert footprint["payload_bytes"] == prefix.with_suffix(".bin").stat().st_size == 70148
    assert footprint["metadata_bytes"] == prefix.with_suffix(".json").stat().st_size == 1156
    assert footprint["total_bytes"] == 71304
    assert footprint["persistent_tensor_bytes"] == loaded.persistent_tensor_bytes == 70148
    assert footprint["explicit_decode_scratch_peak_bytes"] == loaded.explicit_decode_scratch_peak_bytes == 65536
    assert not list(loaded.parameters())
    assert all(not value.requires_grad for value in loaded.buffers())
    assert not any(value.shape == (128, 128) and value.dtype == torch.float32
                   for value in loaded.buffers())
    before = {name: value.clone() for name, value in loaded.named_buffers()}

    with torch.inference_mode():
        reference = native(points)
        reconstructed = loaded(points)
        assert reconstructed.shape == reference.shape
        assert torch.isfinite(reconstructed).all()
        assert (reconstructed - reference).abs().max().item() < 2e-3
        assert torch.equal(compact(points), reconstructed)
        assert torch.equal(loaded(points.flip(0)), compact(points.flip(0)))

    after = dict(loaded.named_buffers())
    assert before.keys() == after.keys()
    for name, value in before.items():
        assert torch.equal(value, after[name]), name


@pytest.mark.parametrize("count", [0, 1, 32767, POINT_CHUNK, POINT_CHUNK + 1, 65543])
def test_compact_field_chunk_boundaries(compact, count):
    points = torch.rand(count, 3, generator=torch.Generator().manual_seed(17))
    before = points.clone()

    output = compact(points)

    assert output.shape == (count, 1)
    assert torch.isfinite(output).all()
    assert torch.equal(points, before)


def test_compact_field_accepts_noncontiguous_and_single_points(compact):
    points = torch.rand(3, 11, 6, generator=torch.Generator().manual_seed(17))[..., ::2]
    assert not points.is_contiguous()
    before = points.clone()

    output = compact(points)

    assert output.shape == (3, 11, 1)
    assert torch.equal(output, compact(points.contiguous()))
    assert torch.equal(points, before)
    single = compact(points[0, 0])
    assert single.shape == (1,)
    assert torch.isfinite(single).all()


@pytest.mark.parametrize("points", [
    pytest.param(torch.zeros(2, 3, dtype=torch.float64), id="float64"),
    pytest.param(torch.zeros(2, 4), id="wrong-coordinate-count"),
    pytest.param(torch.tensor(0.0), id="scalar"),
])
def test_compact_field_rejects_invalid_points(compact, points):
    with pytest.raises(ValueError, match="float32 points"):
        compact(points)


def test_compact_field_rejects_invalid_row_chunk(native):
    with pytest.raises(ValueError, match="128-row"):
        CompactSiren.from_field(native, row_chunk=16)


@pytest.mark.parametrize(("kind", "width", "depth"), [
    ("fourier", 128, 3),
    ("siren", 64, 3),
    ("siren", 128, 2),
])
def test_compact_field_rejects_unsupported_field(kind, width, depth):
    with torch.random.fork_rng(devices=[]):
        field = Field(kind, width=width, depth=depth)
    with pytest.raises(ValueError):
        CompactSiren.from_field(field)


def test_compact_field_rejects_payload_bit_flip(tmp_path, compact):
    prefix = tmp_path / "field"
    compact.save(prefix)
    blob = prefix.with_suffix(".bin")
    data = bytearray(blob.read_bytes())
    data[100] ^= 1
    blob.write_bytes(data)

    with pytest.raises(ValueError, match="checksum"):
        CompactSiren.load(prefix)


@pytest.mark.parametrize(("key", "value"), [
    ("omega", 15.0),
    ("row_chunk", 16),
    ("decoder", "unknown"),
    ("unexpected", True),
])
def test_compact_field_rejects_metadata_changes(tmp_path, compact, key, value):
    prefix = tmp_path / "field"
    compact.save(prefix)
    header = prefix.with_suffix(".json")
    metadata = json.loads(header.read_bytes())
    metadata[key] = value
    header.write_bytes(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())

    with pytest.raises(ValueError, match="metadata"):
        CompactSiren.load(prefix)


def test_compact_field_rejects_trailing_payload_bytes(tmp_path, compact):
    prefix = tmp_path / "field"
    compact.save(prefix)
    blob = prefix.with_suffix(".bin")
    header = prefix.with_suffix(".json")
    payload = blob.read_bytes() + b"\x00"
    blob.write_bytes(payload)
    metadata = json.loads(header.read_bytes())
    metadata["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    header.write_bytes(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode())

    with pytest.raises(ValueError, match="payload length"):
        CompactSiren.load(prefix)


def test_compact_field_rolls_back_when_header_exists(tmp_path, compact):
    prefix = tmp_path / "field"
    header = prefix.with_suffix(".json")
    existing = b'{"existing":true}'
    header.write_bytes(existing)

    with pytest.raises(FileExistsError):
        compact.save(prefix)

    assert not prefix.with_suffix(".bin").exists()
    assert header.read_bytes() == existing


@pytest.mark.parametrize("shape", [(32769, 3), (3, 11, 3)], ids=["chunk-tail", "nd"])
def test_streamed_native_field_matches_native(native, shape):
    points = torch.rand(shape, generator=torch.Generator().manual_seed(17))
    before = points.clone()

    with torch.inference_mode():
        reference = native(points)
        streamed = StreamedNativeField(native)(points)
        flat = points.reshape(-1, 3)
        chunked = torch.cat(
            [native(flat[i:i + POINT_CHUNK]) for i in range(0, len(flat), POINT_CHUNK)]
        ).reshape(*shape[:-1], 1)

    assert torch.equal(points, before)
    torch.testing.assert_close(streamed, chunked, rtol=0, atol=0)
    torch.testing.assert_close(streamed, reference, rtol=0, atol=1e-6)
