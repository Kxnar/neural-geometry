"""Export a width-128 SIREN and independently verify its V4 deployment bytes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from neural_geometry import CompactSiren, Field


LAYOUT = (
    ("input_weight", "<f4", (128, 3), "net.0.linear.weight"),
    ("input_bias", "<f4", (128,), "net.0.linear.bias"),
    ("hidden0_q", "<i2", (128, 128), "net.1.linear.weight"),
    ("hidden0_scale", "<f4", (128,), "net.1.linear.weight"),
    ("hidden0_bias", "<f4", (128,), "net.1.linear.bias"),
    ("hidden1_q", "<i2", (128, 128), "net.2.linear.weight"),
    ("hidden1_scale", "<f4", (128,), "net.2.linear.weight"),
    ("hidden1_bias", "<f4", (128,), "net.2.linear.bias"),
    ("output_weight", "<f4", (1, 128), "net.3.weight"),
    ("output_bias", "<f4", (1,), "net.3.bias"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def array(tensor):
    return tensor.detach().cpu().contiguous().numpy().astype("<f4", copy=False)


def expected_quantization(weight):
    weight = np.asarray(weight, dtype=np.float32)
    maxima = np.max(np.abs(weight), axis=1)
    scale = np.where(maxima > 0, maxima / np.float32(32767), np.float32(1)).astype("<f4")
    q = np.clip(np.rint(weight / scale[:, None]), -32767, 32767).astype("<i2")
    return q, scale


def load_field(checkpoint):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        data = torch.load(checkpoint, weights_only=True, map_location="cpu")
    state = data.get("model", data)
    field = Field("siren", width=128, depth=3)
    field.load_state_dict(state, strict=True)
    return field.eval()


# The native format contains a 134,660-byte fp32 payload and 151-byte JSON header.
NATIVE_BYTES = 134811


@torch.inference_mode()
def verify_export(prefix, checkpoint=None, *, device="cpu"):
    """Audit the wire format, optionally checking every byte against a checkpoint."""
    prefix = Path(prefix)
    payload = prefix.with_suffix(".bin").read_bytes()
    header = prefix.with_suffix(".json").read_bytes()
    if len(payload) != 70148:
        raise ValueError("Invalid V4 payload size")
    descriptors = []
    arrays = {}
    offset = 0
    for name, dtype, shape, _ in LAYOUT:
        count = math.prod(shape)
        value = np.frombuffer(payload, dtype=dtype, count=count, offset=offset).reshape(shape)
        descriptors.append(dict(name=name, dtype=dtype, shape=list(shape), offset=offset,
                                length=value.nbytes))
        if not np.isfinite(value).all() or (name.endswith("_scale") and np.any(value <= 0)):
            raise ValueError(f"Invalid floating-point values in {name}")
        if name.endswith("_q") and np.any(value < -32767):
            raise ValueError(f"Invalid quantized weights in {name}")
        arrays[name] = value
        offset += value.nbytes
    expected = dict(schema=1, kind="siren", width=128, depth=3, omega=30.0, domain=[-1, 1],
                    output="signed_distance_negative_inside", decoder="transient_full_v4",
                    quantization="symmetric_int16_per_output_row_hidden_weights",
                    internal_point_chunk=32768, row_chunk=128, tensors=descriptors,
                    payload_sha256=digest(payload))
    if offset != len(payload) or header != json.dumps(expected, sort_keys=True, separators=(",", ":")).encode():
        raise ValueError("Invalid V4 descriptors, metadata, or checksum")
    total = len(payload) + len(header)
    report = dict(payload_bytes=len(payload), metadata_bytes=len(header), deployed_bytes=total,
                  native_bytes=NATIVE_BYTES, saving_percent=100 * (1 - total / NATIVE_BYTES),
                  payload_sha256=digest(payload), metadata_sha256=digest(header))
    if checkpoint is None:
        return report

    native = load_field(checkpoint)
    state = native.state_dict()
    for name, _, _, key in LAYOUT:
        source = array(state[key])
        if name.endswith(("_q", "_scale")):
            q, scale = expected_quantization(source)
            source = q if name.endswith("_q") else scale
        if source.tobytes() != arrays[name].tobytes():
            raise ValueError(f"Serialized {name} differs from independent checkpoint conversion")

    points = torch.rand((257, 3), generator=torch.Generator().manual_seed(17)) * 2 - 1
    native.to(device)
    points = points.to(device)
    actual = CompactSiren.load(prefix, device=device)(points)
    report["max_abs_forward_diff"] = (actual - native(points)).abs().max().item()
    # Compare against the native implementation using independently decoded weights.
    for i in range(2):
        decoded = arrays[f"hidden{i}_q"].astype(np.float32) * arrays[f"hidden{i}_scale"][:, None]
        native.net[i + 1].linear.weight.copy_(torch.from_numpy(decoded))
    reference = native(points)
    torch.testing.assert_close(actual, reference, equal_nan=False)
    report["max_abs_decoded_diff"] = (actual - reference).abs().max().item()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested via --device cuda, but no CUDA device is available.")
    field = load_field(args.checkpoint)
    compact = CompactSiren.from_field(field).to(args.device)
    try:
        report = compact.save(args.out)
    except FileExistsError as exc:
        parser.error(f"Refusing to overwrite existing output: {exc}")
    report.update(deployed_bytes=report["total_bytes"], native_bytes=NATIVE_BYTES,
                  saving_percent=100 * (1 - report["total_bytes"] / NATIVE_BYTES))
    if args.verify:
        report.update(verify_export(args.out, args.checkpoint, device=args.device))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
