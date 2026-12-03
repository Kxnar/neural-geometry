"""Measure forward inference for V4 and four native SIREN controls."""
import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

from neural_geometry import CompactSiren, Field, StreamedNativeField
from .export_compact import NATIVE_BYTES, load_field


class NativeInplace(nn.Module):
    def __init__(self, field):
        super().__init__()
        self.hidden = field.net[:-1]
        self.output = field.net[-1]

    def forward(self, x):
        for layer in self.hidden:
            x = layer.linear(x).mul_(layer.omega).sin_()
        return self.output(x)


def _measure(model, points, reference, warmup, repeats):
    device = points.device
    for _ in range(warmup):
        model(points)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = model(points)
        if cuda:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
        del output
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    diff = (model(points).cpu() - reference).abs().max().item()
    return dict(median_ms=statistics.median(samples), samples_ms=samples,
                max_abs_diff=diff, peak_cuda_allocated_bytes=peak)


@torch.inference_mode()
def benchmark_modes(checkpoint=None, points=65536, warmup=5, repeats=20, device="auto", prefix=None):
    """Time each model independently using identical inputs and a native reference."""
    if points < 1 or repeats < 1 or warmup < 0:
        raise ValueError("points/repeats must be positive and warmup must be nonnegative")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if checkpoint is None:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(7)
            field = Field("siren", width=128, depth=3).eval()
    else:
        field = load_field(checkpoint)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "field" if prefix is None else Path(prefix)
        footprint = CompactSiren.from_field(field).save(prefix)
        compact = CompactSiren.load(prefix)
    xyz = (2 * torch.rand(points, 3, generator=torch.Generator().manual_seed(17)) - 1).to(device)
    reference = field.to(device)(xyz).cpu()
    field.cpu()
    inplace = NativeInplace(field)
    modes = {"native": field, "native_streamed": StreamedNativeField(field),
             "native_inplace": inplace, "native_inplace_streamed": StreamedNativeField(inplace),
             "v4": compact}
    results = {}
    for name, model in modes.items():
        model.to(device)
        stats = _measure(model, xyz, reference, warmup, repeats)
        stats["persistent_tensor_bytes"] = sum(t.numel() * t.element_size()
                                              for t in model.state_dict().values())
        stats["deployed_bytes"] = footprint["total_bytes"] if name == "v4" else NATIVE_BYTES
        results[name] = stats
        model.cpu()
    return dict(device=str(device), points=points, warmup=warmup, repeats=repeats, modes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--points", type=int, default=65536)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--prefix", type=Path, help="Keep the V4 export at this prefix")
    parser.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    if args["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested via --device cuda, but no CUDA device is available.")
    out = args.pop("out")
    try:
        report = json.dumps(benchmark_modes(**args), indent=2, allow_nan=False)
    except FileExistsError as exc:
        parser.error(f"Refusing to overwrite existing export prefix: {exc}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
