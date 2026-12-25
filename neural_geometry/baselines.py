"""Budgeted CPU fits. Queries take float32 (N,3) tensors in [-1,1]^3."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from scipy.fft import dctn
from scipy.ndimage import map_coordinates

from .adaptive_chebyshev import AdaptiveField, compress
from .chebyshev import ChebyshevField
from .geometry import sdf
from .local_encoding import LocalEncodedField, canonical_metadata, inference_storage
from .metrics import mesh_from_volume
from .models import Field
from .triangle_field import TriangleField

TIERS = {
    "oracle": "analytic_program",
    **dict.fromkeys(
        (
            "nearest",
            "trilinear",
            "octree",
            "chebyshev",
            "adaptive",
            "rbf",
            "mesh",
            "siren",
            "fourier",
            "hash_grid",
        ),
        "point_sdf",
    ),
}
BUDGETS = tuple(2**i for i in range(12, 23))
CORNERS = torch.cartesian_prod(*[torch.arange(2)] * 3)


class Infeasible(ValueError):
    pass


@dataclass
class Fitted:
    query: Callable
    metadata: dict
    payload_bytes: int

    def storage(self):
        header = len(canonical_metadata(self.metadata))
        return {
            "payload_bytes": self.payload_bytes,
            "metadata_bytes": header,
            "total_bytes": self.payload_bytes + header,
        }


@dataclass
class Labels:
    shape: str
    feature: float
    count: int = 0

    def __call__(self, points):
        self.count += len(points)
        return sdf(points, self.shape, self.feature)


def lattice(axis):
    return torch.cartesian_prod(axis, axis, axis)


def grid_query(values, order, x):
    coords = (x.numpy().T + 1) * ((len(values) - 1) / 2)
    return torch.from_numpy(
        map_coordinates(values, coords, order=order, mode="nearest")
    )[:, None]


def polynomial(coeff, x):
    # Bound the first Clenshaw reduction's n*n*batch workspace.
    chunks = x.split(max(1, 1000000 // len(coeff) ** 2))
    return torch.from_numpy(
        np.concatenate(
            [
                np.polynomial.chebyshev.chebval3d(*chunk.numpy().T, coeff)
                for chunk in chunks
            ]
        )
    ).float()[:, None]


def octree_query(values, links, x):
    index = torch.zeros(len(x), dtype=torch.long)
    local = (x + 1) / 2
    while True:
        base = links[index]
        active = base >= 0
        if not active.any():
            break
        scaled = local[active] * 2
        bits = (scaled >= 1).long()
        local[active] = scaled - bits
        index[active] = (
            base[active].long() + bits[:, 0] * 4 + bits[:, 1] * 2 + bits[:, 2]
        )
    weights = torch.where(
        CORNERS.bool(), local[:, None, :], 1 - local[:, None, :]
    ).prod(-1)
    return (values[index] * weights).sum(1, keepdim=True)


def octree(labels, capacity):
    # Breadth-first subdivision, closest center first on the last partial level.
    links = torch.full((capacity,), -1, dtype=torch.int32)
    values = torch.empty(capacity, 8)
    origins, size, start = torch.full((1, 3), -1.0), 2.0, 0
    while True:
        end = start + len(origins)
        corners = origins[:, None, :] + size * CORNERS
        values[start:end] = labels(corners.reshape(-1, 3)).reshape(-1, 8)
        slots = (capacity - end) // 8
        if not slots:
            break
        distance = labels(origins + size / 2).abs().flatten()
        order = distance.argsort(stable=True)
        split = order[distance[order] <= size * 3**0.5 / 2][:slots]
        if not len(split):
            break
        links[start + split] = torch.arange(len(split), dtype=torch.int32) * 8 + end
        size /= 2
        origins = (origins[split, None, :] + size * CORNERS).reshape(-1, 3)
        start = end
    return Fitted(
        partial(octree_query, values[:end].clone(), links[:end].clone()),
        {"method": "octree", "nodes": end},
        36 * end,
    )


def radial(centers, weights, x):
    return torch.cat([torch.cdist(chunk, centers) @ weights for chunk in x.split(2048)])


def neural(method, labels, available, generator, steps, batch):
    if method == "hash_grid":
        model = LocalEncodedField(
            resolutions=(4, 8, 16, 32),
            table_size=max(1, (available - 1600) // 32),
            width=8,
            depth=2,
        )
        metadata = model.inference_metadata()
    else:
        # Depth two, including Fourier basis and biases.
        width = int((available / 4) ** 0.5)
        overhead = 6 if method == "siren" else 35
        fixed = 1 if method == "siren" else 49
        while width and 4 * (width**2 + overhead * width + fixed) > available:
            width -= 1
        if not width:
            raise Infeasible("no hidden unit fits")
        metadata = {"kind": method, "width": width, "depth": 2}
        model = Field(**metadata)
    storage = inference_storage(model, metadata)
    if storage["total_bytes"] > available + 128:
        raise Infeasible("network and metadata exceed budget")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(steps):
        points = torch.rand(batch, 3, generator=generator) * 2 - 1
        optimizer.zero_grad(set_to_none=True)
        loss = (model(points) - labels(points)).square().mean()
        loss.backward()
        optimizer.step()
    model.zero_grad(set_to_none=True)
    return Fitted(
        model.eval(), metadata, storage["parameter_bytes"] + storage["buffer_bytes"]
    )


def mesh(labels, available):
    n = min(129, max(3, 2 * int((available / 64) ** 0.5 / 2) + 1))
    while n >= 3:
        volume = labels(lattice(torch.linspace(-1, 1, n))).reshape(n, n, n)
        vertices, faces = mesh_from_volume(volume.numpy())
        if len(faces):
            field = TriangleField(vertices, faces)
            size = sum(a.nbytes for a in vars(field).values())
            if size <= available:
                return Fitted(
                    field,
                    {
                        "method": "mesh",
                        "resolution": n,
                        "vertices": len(vertices),
                        "faces": len(faces),
                        "nodes": len(field.links),
                    },
                    size,
                )
        n -= 2
    raise Infeasible("no extracted mesh with BVH fits candidate resolutions")


def fit(method, labels, budget, seed, steps=100, batch=512):
    """Fit one field. Labels is a fresh counting source for each attempt."""
    if method not in TIERS:
        raise ValueError(method)
    available = budget - 128
    if method == "oracle":
        config = {"shape": labels.shape, "feature": labels.feature}
        result = Fitted(partial(sdf, **config), dict(method=method, **config), 0)
    elif available < 36:
        raise Infeasible("insufficient payload after header reserve")
    elif method in ("nearest", "trilinear", "chebyshev"):
        n = int(np.cbrt(available // 4))
        axis = torch.linspace(-1, 1, n)
        if method == "chebyshev":
            axis = torch.cos(torch.pi * (torch.arange(n) + 0.5) / n)
        values = labels(lattice(axis)).reshape(n, n, n).numpy()
        if method == "chebyshev":
            coeff = dctn(values, type=2) / n**3
            coeff[0] /= 2
            coeff[:, 0] /= 2
            coeff[:, :, 0] /= 2
            query = ChebyshevField(coeff)
        else:
            query = partial(grid_query, values, int(method == "trilinear"))
        result = Fitted(query, {"method": method, "resolution": n}, values.nbytes)
    elif method == "octree":
        result = octree(labels, available // 36)
    elif method == "adaptive":
        blob = compress(labels, available)
        if blob is None:
            raise Infeasible("no adaptive field fits")
        result = Fitted(AdaptiveField(blob), {"method": method}, len(blob))
    elif method == "mesh":
        result = mesh(labels, available)
    else:
        generator = torch.Generator().manual_seed(seed)
        if method == "rbf":
            n = min(512, available // 16)
            centers = torch.rand(n, 3, generator=generator) * 2 - 1
            weights = torch.linalg.solve(
                torch.cdist(centers.double(), centers.double()),
                labels(centers).double(),
            ).float()
            result = Fitted(
                partial(radial, centers, weights),
                {"method": method, "centers": n},
                16 * n,
            )
        else:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                result = neural(method, labels, available, generator, steps, batch)
    if result.storage()["total_bytes"] > budget:
        raise Infeasible("payload and metadata exceed budget")
    return result
