"""Train one field, evaluate independent samples, export slices and a mesh."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .adaptive import ErrorReplay
from .evaluation import evaluate, geometry_metrics, predict
from .geometry import SHAPES, sample, sdf, xy_plane
from .models import Field
from .provenance import git_revision, source_hashes


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["siren", "fourier"], default="siren")
    p.add_argument("--shape", choices=SHAPES, default="torus")
    p.add_argument("--feature", type=float, default=0.08)
    p.add_argument("--sampling", choices=["uniform", "mixed", "adaptive"], default="mixed")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--frequencies", type=int, default=16)
    p.add_argument("--frequency-scale", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-seed", type=int, default=10000)
    p.add_argument("--eval-points", type=int, default=32768)
    p.add_argument("--resolution", type=int, default=96)
    p.add_argument("--surface-samples", type=int, default=32768)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--out", type=Path, required=True)
    return p


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def export_visuals(model, args, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axis = torch.linspace(-1, 1, args.resolution, device=device)
    points = xy_plane(axis)
    shape = (args.resolution, args.resolution)
    target = sdf(points, args.shape, args.feature).reshape(shape).cpu().numpy()
    result = predict(model, points).reshape(shape).cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    limit = float(abs(target).max())
    coordinates = axis.cpu().numpy()
    panels = [(target, "Ground truth", False), (result, "Prediction", False),
              (abs(target - result), "Absolute field error", True)]
    for ax, (field, title, is_error) in zip(axes, panels):
        im = ax.imshow(field.T, origin="lower", extent=(-1, 1, -1, 1),
                       cmap="magma" if is_error else "coolwarm",
                       vmin=0 if is_error else -limit, vmax=None if is_error else limit)
        if not is_error and field.min() < 0 < field.max():
            ax.contour(coordinates, coordinates, field.T, levels=[0], colors="black", linewidths=1)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.75)
    fig.suptitle(f"{args.model} | {args.shape} | feature={args.feature} | z=0 slice")
    fig.savefig(args.out / "slice.png", dpi=150)
    plt.close(fig)
    return {}


def run_experiment(args):
    if min(args.steps, args.batch_size, args.eval_points, args.surface_samples) < 1 or args.resolution < 8:
        raise ValueError("Positive steps/batch/eval size and resolution >=8 required")
    if args.seed == args.eval_seed:
        raise ValueError("Use different training and evaluation seeds")
    # Never overwrite an existing experiment.
    args.out.mkdir(parents=True, exist_ok=False)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    g = torch.Generator(device=device).manual_seed(args.seed)
    model = Field(args.model, args.width, args.depth, args.frequencies, args.frequency_scale).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    replay = None
    if args.sampling == "adaptive":
        replay = ErrorReplay(args.shape, args.feature, g, device)
    metadata = {**vars(args), "out": str(args.out), "device": str(device),
                "torch": str(torch.__version__), "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "parameters": sum(p.numel() for p in model.parameters()),
                "model_tensor_bytes": sum(t.numel()*t.element_size() for t in model.state_dict().values()),
                "source": git_revision(), "source_hashes": source_hashes(),
                "adaptive_config": {"fraction": replay.fraction, "capacity": replay.capacity,
                                    "refresh_steps": replay.refresh} if replay is not None else None,
                "scope": "Supervised analytic-SDF baseline; not full SIREN paper reproduction."}
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = time.perf_counter()
    with (args.out / "training.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "mse"])
        model.train()
        for step in range(1, args.steps + 1):
            points, target = (replay.batch(model, args.batch_size, step) if replay is not None else
                             sample(args.batch_size, args.shape, args.feature, args.sampling, g, device))
            optimizer.zero_grad(set_to_none=True)
            loss = (model(points) - target).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                last_loss = loss.item()
                if step == 1:
                    initial_loss = last_loss
                writer.writerow([step, last_loss])
                f.flush()
                print(f"step={step} mse={last_loss:.7f}", flush=True)
    sync(device)
    train_seconds = time.perf_counter() - start
    model.eval()
    evaluation_start = time.perf_counter()
    metrics = evaluate(model, args, device)
    metrics.update({"train_seconds": train_seconds, "initial_batch_mse": initial_loss,
                    "final_batch_mse": last_loss,
                    "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None})
    torch.save({"model": model.state_dict(), "config": metadata}, args.out / "checkpoint.pt")
    if not args.no_plots:
        export_visuals(model, args, device)
    metrics.update(geometry_metrics(model, args, device))
    examples = args.steps * args.batch_size
    metrics.update({"label_queries": replay.label_queries if replay is not None else examples,
                    "gradient_examples": examples,
                    "adaptive_scoring_points": replay.scoring_points if replay is not None else 0,
                    "replayed_gradient_examples": replay.replayed_points if replay is not None else 0,
                    "evaluation_seconds": time.perf_counter() - evaluation_start})
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    run_experiment(parser().parse_args())


if __name__ == "__main__":
    main()
