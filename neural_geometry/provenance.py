"""Content hashes capture uncommitted experiment code as well as Git revision."""
import hashlib
from pathlib import Path
import subprocess


def git_revision():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"commit": sha, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def source_hashes():
    root = Path(__file__).resolve().parent
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".cpp")
    )
    return {
        p.relative_to(root.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
