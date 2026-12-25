"""Automated repository-hygiene guardrails to prevent research sprawl."""
from pathlib import Path
import re
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_TRACKED_BYTES = 5 * 1024 * 1024
ALLOWED_LARGE_PREFIX = "results/v4/dist/assets/"
FORBIDDEN_SUFFIXES = (".pt", ".pth", ".ckpt", ".zip", ".log")
FORBIDDEN_ROOT_PREFIXES = ("replay-", "restart-")
FORBIDDEN_ROOT_DIRS = ("release_tools", "inputs")


def _tracked_files():
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def test_no_python_files_under_results():
    results_dir = REPO_ROOT / "results"
    py_files = [p.relative_to(REPO_ROOT).as_posix() for p in results_dir.rglob("*.py")]
    assert py_files == [], f"Python code must live in neural_geometry/, scripts/, or tests/, not results/: {py_files}"


def test_no_disallowed_sprawl_directories_at_root():
    bad = []
    for entry in REPO_ROOT.iterdir():
        if not entry.is_dir():
            continue
        if entry.name in FORBIDDEN_ROOT_DIRS or entry.name.startswith(FORBIDDEN_ROOT_PREFIXES):
            bad.append(entry.name)
    assert bad == [], f"Disallowed sprawl directories at repo root: {bad}"


def test_no_version_suffix_sprawl_in_code():
    # Allow benchmark_v4.py (the canonical V4 decoder benchmark), forbid *_v1.py, *_v2.py, etc.
    allowed = {"scripts/benchmark_v4.py"}
    offenders = []
    for folder in ("neural_geometry", "scripts"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel in allowed:
                continue
            if re.search(r"_v\d+\.py$", path.name):
                offenders.append(rel)
    assert offenders == [], f"Edit modules in place with Git history instead of creating version-suffixed files: {offenders}"


def test_no_forbidden_artifacts_or_oversized_files_tracked():
    tracked = _tracked_files()
    if not tracked:
        return
    bad_ext = [p for p in tracked if p.endswith(FORBIDDEN_SUFFIXES) or p.endswith(".tar.gz")]
    assert bad_ext == [], f"Forbidden artifact files tracked in Git: {bad_ext}"

    oversized = []
    for rel in tracked:
        if rel.startswith(ALLOWED_LARGE_PREFIX):
            continue
        path = REPO_ROOT / rel
        if path.is_file() and path.stat().st_size > MAX_TRACKED_BYTES:
            oversized.append((rel, path.stat().st_size))
    assert oversized == [], f"Tracked files exceeding 5 MiB outside {ALLOWED_LARGE_PREFIX}: {oversized}"


def test_relative_links_exist():
    missing = []
    for page in (REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))):
        text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            if link.startswith(("http://", "https://", "#", "mailto:")):
                continue
            if not (page.parent / link.split("#")[0]).exists():
                missing.append(f"{page.name}: {link}")
    assert missing == [], f"Broken relative links: {missing}"


def test_gitignore_covers_critical_patterns():
    patterns = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in ("__pycache__/", ".pytest_cache/", "/runs/", "*.pt", "*.zip"):
        assert required in patterns, f"Missing required .gitignore rule: {required}"
