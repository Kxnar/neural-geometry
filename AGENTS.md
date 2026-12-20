# Repository Guardrails for Agents & Contributors

This repository was cleaned up from an earlier 65 GB / 71,700-file sprawl. Follow these rules on every change.

## GPU Workloads

- Use T3 remote work on **KenarAlienware** for all GPU-intensive work, including training, sweeps, large evaluations, and GPU benchmarks. Verify the remote host and GPU before starting.
- Keep local checks CPU-only. If KenarAlienware is unavailable, report the blocker and continue CPU-only work without running the GPU workload locally.

## Where Code Lives

- `neural_geometry/` — importable library code and package CLIs (`run.py`, `evaluation.py`, `sweep.py`).
- `scripts/` — standalone helper CLIs (`export_compact.py`, `benchmark_v4.py`, `serve_demo.py`).
- `tests/` — unit, integration, and repository-hygiene tests.
- Never put `.py` files, tests, or prototypes inside `results/` or `runs/`.

## Edit in Place, Use Git

- Edit existing modules in place and rely on Git commits and branches for history.
- Never create append-only version-suffixed files (`*_v1.py`, `*_v2.py`, `batch2`, etc.); `scripts/benchmark_v4.py` is the sole existing exception.
- Never add scratch, staging, or nested snapshot directories at the repo root (`release_tools/`, `inputs/`, `restart-*`, or `replay-*` such as `replay-verified/`).

## Keep Heavy Artifacts Out of Git

- Put training outputs, checkpoints (`.pt`, `.pth`, `.ckpt`), archives (`.zip`, `.tar.gz`), and logs only under `runs/` (gitignored) or OS temp directories.
- Do not track files larger than **5 MiB** outside `results/v4/dist/assets/`.
- Treat `results/v4/` and `results/history/` as archival evidence; do not drop generated outputs or scratch files into them.

## Automated Enforcement

- **Test suite**: `pytest` runs [`tests/test_repo_hygiene.py`](tests/test_repo_hygiene.py), enforcing file locations, naming, tracked artifact extensions/sizes, `.gitignore` rules, and `README.md` relative links.
- **Git hook**: [`.githooks/pre-commit`](.githooks/pre-commit) blocks disallowed paths, extensions, and oversized staged files at commit time. Enable once per clone:

```bash
git config core.hooksPath .githooks
```

## Before Committing

1. Run `pytest` and confirm all functional and repository-hygiene tests pass.
2. Keep `README.md` links and CLI documentation accurate whenever paths or flags change.
3. Check `git status` to ensure the working tree is clean of stray outputs or temporary files.
