"""Compact, trilinear multiresolution hash features feeding a small MLP.

This is a plain PyTorch implementation of established local-feature ideas from
Instant-NGP and NGLOD, not their optimized CUDA kernels or an algorithmic novelty
claim. It consumes only coordinates: no analytic scene or evaluation data.
"""
from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence

import torch
from torch import nn


LOCAL_CONFIGS = (
    dict(resolutions=[8, 16, 32, 64, 128, 256], table_size=2048,
         features_per_level=2, width=32, depth=2),
    dict(resolutions=[8, 24, 72, 216, 648, 1944], table_size=3072,
         features_per_level=2, width=32, depth=2),
)
HASH_PRIMES = (1, 2654435761, 805459861)


def canonical_metadata(metadata: Mapping) -> bytes:
    """The exact UTF-8 sidecar required to reconstruct an inference model."""
    return json.dumps(metadata, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def inference_storage(model: nn.Module, metadata: Mapping | None = None) -> dict:
    """Count weights, encodings, all registered buffers and canonical metadata.

    Optimizer state and training datasets are not inference storage; callers must
    charge their storage separately. This count is logical payload, excluding the
    serialization container overhead, which callers can also report separately.
    """
    if metadata is None:
        metadata = model.inference_metadata()
    parameters = {name: value.numel() * value.element_size()
                  for name, value in model.named_parameters()}
    buffers = {name: value.numel() * value.element_size()
               for name, value in model.named_buffers()}
    metadata_bytes = len(canonical_metadata(metadata))
    return dict(parameters=sum(value.numel() for value in model.parameters()),
                parameter_bytes=sum(parameters.values()),
                encoding_table_bytes=parameters.get("table", 0),
                weight_bytes=sum(value for name, value in parameters.items()
                                 if name != "table"),
                buffer_bytes=sum(buffers.values()), metadata_bytes=metadata_bytes,
                total_bytes=sum(parameters.values()) + sum(buffers.values()) + metadata_bytes,
                parameter_breakdown=parameters, buffer_breakdown=buffers,
                payload_definition="tensor payload plus canonical inference JSON; optimizer/datasets excluded")


class LocalEncodedField(nn.Module):
    """SDF scalar regressor on a fixed, declared axis-aligned domain.

    ``resolutions`` counts cells, so a dense level has ``(r+1)^3`` vertices.
    Dense levels use an injective x-major index; larger grids hash into the fixed
    table capacity. Levels are packed into one trainable table and queried together
    to reduce Python/device launch overhead. Trilinear interpolation gives a
    continuous encoding even when remote grid vertices collide.
    """
    def __init__(self, resolutions: Sequence[int] = (8, 16, 32, 64, 128, 256),
                 table_size: int = 2048, features_per_level: int = 2,
                 width: int = 32, depth: int = 2,
                 domain: Sequence[Sequence[float]] = ((-1., -1., -1.), (1., 1., 1.))):
        super().__init__()
        resolutions = tuple(resolutions)
        if (not resolutions or any(isinstance(r, bool) or not isinstance(r, int) or r < 1
                                   for r in resolutions)
                or any(a >= b for a, b in zip(resolutions, resolutions[1:]))):
            raise ValueError("resolutions must be strictly increasing positive integers")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (table_size, features_per_level, width, depth)):
            raise ValueError("table_size, features_per_level, width and depth must be positive integers")
        bounds = torch.tensor(domain, dtype=torch.float32)
        if (bounds.shape != (2, 3) or not bool(torch.isfinite(bounds).all())
                or not bool((bounds[1] > bounds[0]).all())):
            raise ValueError("domain must contain finite increasing 3D lower/upper bounds")
        sizes = [min((r + 1) ** 3, table_size) for r in resolutions]
        offsets = list(itertools.accumulate([0] + sizes[:-1]))
        self.config = dict(resolutions=list(resolutions), table_size=table_size,
                           features_per_level=features_per_level, width=width, depth=depth,
                           domain=bounds.tolist())
        self.register_buffer("resolutions", torch.tensor(resolutions, dtype=torch.int64))
        self.register_buffer("table_sizes", torch.tensor(sizes, dtype=torch.int64))
        self.register_buffer("table_offsets", torch.tensor(offsets, dtype=torch.int64))
        self.register_buffer("dense_levels", torch.tensor([(r + 1) ** 3 <= table_size
                                                          for r in resolutions], dtype=torch.bool))
        self.register_buffer("corners", torch.tensor(list(itertools.product((0, 1), repeat=3)),
                                                     dtype=torch.int64))
        self.register_buffer("hash_primes", torch.tensor(HASH_PRIMES, dtype=torch.int64))
        self.register_buffer("domain_bounds", bounds)
        self.table = nn.Parameter(torch.empty(sum(sizes), features_per_level))
        nn.init.uniform_(self.table, -1e-4, 1e-4)
        input_dim = len(resolutions) * features_per_level + 3
        layers = []
        for _ in range(depth):
            layer = nn.Linear(input_dim, width)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.extend((layer, nn.ReLU()))
            input_dim = width
        output = nn.Linear(width, 1)
        nn.init.xavier_uniform_(output.weight)
        nn.init.zeros_(output.bias)
        self.net = nn.Sequential(*layers, output)

    def inference_metadata(self) -> dict:
        return dict(schema="neural-geometry-local-field-v1", model="multiresolution_hash_mlp",
                    config=self.config, dtype=str(self.table.dtype).removeprefix("torch."),
                    encoding=dict(interpolation="trilinear", boundary="clamp",
                                  dense_index="x+(r+1)*y+(r+1)^2*z",
                                  hash="xor_integer_products_mod_table_size",
                                  hash_primes=list(HASH_PRIMES), table_init_uniform=1e-4,
                                  raw_normalized_xyz=True),
                    mlp=dict(hidden_activation="relu", output_activation="identity",
                             weight_init="xavier_uniform", bias_init=0))

    @classmethod
    def from_metadata(cls, metadata: Mapping) -> LocalEncodedField:
        if metadata.get("schema") != "neural-geometry-local-field-v1":
            raise ValueError("unknown local-field metadata schema")
        model = cls(**metadata["config"])
        dtype = getattr(torch, metadata.get("dtype", "float32"), None)
        if dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
            raise ValueError("unsupported inference dtype")
        return model.to(dtype=dtype)

    def _unit_coordinates(self, points: torch.Tensor) -> torch.Tensor:
        return ((points - self.domain_bounds[0]) /
                (self.domain_bounds[1] - self.domain_bounds[0])).clamp(0., 1.)

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        """Return only the interpolated local features (excluding raw xyz)."""
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError("points must have final dimension 3")
        original_shape = points.shape[:-1]
        unit = self._unit_coordinates(points.reshape(-1, 3))
        scaled = unit[:, None, :] * self.resolutions[None, :, None]
        base = torch.minimum(scaled.floor().to(torch.int64),
                             self.resolutions[None, :, None] - 1)
        fraction = scaled - base
        vertices = base[:, :, None, :] + self.corners[None, None, :, :]
        products = vertices * self.hash_primes
        hashed = (products[..., 0] ^ products[..., 1] ^ products[..., 2]) % self.table_sizes[None, :, None]
        side = self.resolutions[None, :, None] + 1
        dense = vertices[..., 0] + side * vertices[..., 1] + side.square() * vertices[..., 2]
        indices = torch.where(self.dense_levels[None, :, None], dense, hashed)
        indices = indices + self.table_offsets[None, :, None]
        weight = torch.where(self.corners[None, None, :, :].bool(), fraction[:, :, None, :],
                             1. - fraction[:, :, None, :]).prod(dim=-1)
        features = (self.table[indices] * weight[..., None]).sum(dim=2)
        return features.reshape(*original_shape,
                                len(self.config["resolutions"]) * self.config["features_per_level"])

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        encoded = self.encode(points)
        unit_xyz = self._unit_coordinates(points) * 2. - 1.
        return self.net(torch.cat((encoded, unit_xyz), dim=-1))

