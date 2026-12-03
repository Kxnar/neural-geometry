"""Reloadable row-quantized SIREN inference field with no retained fp32 weight shadow.

Only the two 128x128 hidden matrices are quantized. Every row uses a symmetric
int16 scale; input/output weights, biases, activations and sine stay float32.
The serialized payload is raw little-endian tensor bytes plus canonical JSON.
"""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = 1
DECODER = "transient_full_v4"
POINT_CHUNK = 32768
ROW_CHUNK = 128
LAYOUT = (
    ("input_weight", "<f4", (128, 3)),
    ("input_bias", "<f4", (128,)),
    ("hidden0_q", "<i2", (128, 128)),
    ("hidden0_scale", "<f4", (128,)),
    ("hidden0_bias", "<f4", (128,)),
    ("hidden1_q", "<i2", (128, 128)),
    ("hidden1_scale", "<f4", (128,)),
    ("hidden1_bias", "<f4", (128,)),
    ("output_weight", "<f4", (1, 128)),
    ("output_bias", "<f4", (1,)),
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _metadata(digest):
    descriptors = []
    offset = 0
    for name, dtype, shape in LAYOUT:
        length = math.prod(shape) * np.dtype(dtype).itemsize
        descriptors.append({"name": name, "dtype": dtype, "shape": list(shape),
                            "offset": offset, "length": length})
        offset += length
    return {"schema": SCHEMA, "kind": "siren", "width": 128, "depth": 3,
            "omega": 30.0, "domain": [-1, 1], "output": "signed_distance_negative_inside",
            "quantization": "symmetric_int16_per_output_row_hidden_weights",
            "decoder": DECODER, "internal_point_chunk": POINT_CHUNK, "row_chunk": ROW_CHUNK,
            "tensors": descriptors, "payload_sha256": digest}


def _quantize_rows(weight):
    weight = weight.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite hidden weights")
    maximum = weight.abs().amax(dim=1)
    scale = torch.where(maximum > 0, maximum / 32767.0, torch.ones_like(maximum))
    q = torch.round(weight / scale[:, None]).clamp(-32767, 32767).to(torch.int16)
    return q.contiguous(), scale.contiguous()


class CompactSiren(nn.Module):
    """Deployed field whose persistent tensors are exactly the payload tensors."""

    def __init__(self, tensors, row_chunk=ROW_CHUNK):
        super().__init__()
        if not isinstance(row_chunk, int) or row_chunk != ROW_CHUNK:
            raise ValueError("V4 requires full 128-row decoding")
        self.row_chunk = row_chunk
        expected = {name for name, _, _ in LAYOUT}
        if set(tensors) != expected:
            raise ValueError("Tensor inventory mismatch")
        for name, dtype, shape in LAYOUT:
            tensor = tensors[name]
            expected_torch_dtype = torch.int16 if dtype == "<i2" else torch.float32
            if tuple(tensor.shape) != shape or tensor.dtype != expected_torch_dtype:
                raise ValueError("Tensor shape/dtype mismatch: " + name)
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise ValueError("Nonfinite tensor: " + name)
            if name.endswith("_scale") and not bool((tensor > 0).all()):
                raise ValueError("Invalid quantization scale: " + name)
            if name.endswith("_q") and not bool((tensor >= -32767).all()):
                raise ValueError("Out-of-range quantized weight: " + name)
            self.register_buffer(name, tensor.detach().contiguous())

    @classmethod
    def from_field(cls, field, row_chunk=ROW_CHUNK):
        if field.kind != "siren":
            raise ValueError("Only SIREN fields are supported")
        state = field.state_dict()
        expected = {"net.0.linear.weight", "net.0.linear.bias", "net.1.linear.weight",
                    "net.1.linear.bias", "net.2.linear.weight", "net.2.linear.bias",
                    "net.3.weight", "net.3.bias"}
        if set(state) != expected:
            raise ValueError("Expected width-128 depth-3 SIREN state")
        q0, s0 = _quantize_rows(state["net.1.linear.weight"])
        q1, s1 = _quantize_rows(state["net.2.linear.weight"])
        tensors = {
            "input_weight": state["net.0.linear.weight"].detach().cpu().float().clone(),
            "input_bias": state["net.0.linear.bias"].detach().cpu().float().clone(),
            "hidden0_q": q0, "hidden0_scale": s0,
            "hidden0_bias": state["net.1.linear.bias"].detach().cpu().float().clone(),
            "hidden1_q": q1, "hidden1_scale": s1,
            "hidden1_bias": state["net.2.linear.bias"].detach().cpu().float().clone(),
            "output_weight": state["net.3.weight"].detach().cpu().float().clone(),
            "output_bias": state["net.3.bias"].detach().cpu().float().clone(),
        }
        return cls(tensors, row_chunk=row_chunk)

    @property
    def persistent_tensor_bytes(self):
        return sum(v.numel() * v.element_size() for v in self.buffers())

    @property
    def explicit_decode_scratch_peak_bytes(self):
        return ROW_CHUNK * 128 * 4

    def _hidden(self, x, q, scale, bias):
        decoded = q.to(dtype=torch.float32)
        decoded.mul_(scale[:, None])
        output = F.linear(x, decoded, bias)
        del decoded
        return output.mul_(30.0).sin_()

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.float32 or x.ndim < 1 or x.shape[-1] != 3:
            raise ValueError("Expected float32 points with three coordinates")
        leading = x.shape[:-1]
        flat = x.reshape(-1, 3)
        output = torch.empty((*leading, 1), dtype=x.dtype, device=x.device)
        output_flat = output.reshape(-1, 1)
        for start in range(0, len(flat), POINT_CHUNK):
            stop = min(start + POINT_CHUNK, len(flat))
            hidden = F.linear(flat[start:stop], self.input_weight, self.input_bias)
            hidden.mul_(30.0).sin_()
            hidden = self._hidden(hidden, self.hidden0_q, self.hidden0_scale, self.hidden0_bias)
            hidden = self._hidden(hidden, self.hidden1_q, self.hidden1_scale, self.hidden1_bias)
            block = F.linear(hidden, self.output_weight, self.output_bias)
            output_flat[start:stop].copy_(block)
            del hidden, block
        return output

    def save(self, prefix):
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        payload = b"".join(
            getattr(self, name).detach().cpu().numpy().astype(dtype, copy=False).tobytes()
            for name, dtype, _ in LAYOUT
        )
        digest = hashlib.sha256(payload).hexdigest()
        header = canonical(_metadata(digest))
        blob_path = prefix.with_suffix(".bin")
        header_path = prefix.with_suffix(".json")
        # Publish the header last. Roll back only files created by this writer.
        with ExitStack() as rollback:
            with blob_path.open("xb") as blob:
                rollback.callback(blob_path.unlink)
                blob.write(payload)
            with header_path.open("xb") as file:
                rollback.callback(header_path.unlink)
                file.write(header)
            rollback.pop_all()
        return {
            "payload_bytes": len(payload), "metadata_bytes": len(header),
            "total_bytes": len(payload) + len(header),
            "persistent_tensor_bytes": self.persistent_tensor_bytes,
            "explicit_decode_scratch_peak_bytes": self.explicit_decode_scratch_peak_bytes,
            "payload_sha256": digest, "metadata_sha256": hashlib.sha256(header).hexdigest(),
        }

    @classmethod
    def load(cls, prefix, device="cpu"):
        prefix = Path(prefix)
        payload = prefix.with_suffix(".bin").read_bytes()
        metadata = _metadata(hashlib.sha256(payload).hexdigest())
        if prefix.with_suffix(".json").read_bytes() != canonical(metadata):
            raise ValueError("Invalid V4 metadata or payload checksum")
        descriptors = metadata["tensors"]
        if len(payload) != descriptors[-1]["offset"] + descriptors[-1]["length"]:
            raise ValueError("Incorrect compact field payload length")
        tensors = {}
        for descriptor in descriptors:
            array = np.frombuffer(payload, dtype=descriptor["dtype"],
                                  count=math.prod(descriptor["shape"]), offset=descriptor["offset"])
            tensors[descriptor["name"]] = torch.from_numpy(array.copy().reshape(descriptor["shape"]))
        return cls(tensors, row_chunk=ROW_CHUNK).to(device)


CompactSirenV4 = CompactSiren
