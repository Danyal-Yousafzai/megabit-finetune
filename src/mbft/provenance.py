"""Run provenance: versions, git state, platform, and optional GPU details."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_versions(names: list[str]) -> dict[str, str | None]:
    return {name: package_version(name) for name in names}


def git_commit(root: str | Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    value = proc.stdout.strip()
    return value or None


def git_dirty(root: str | Path) -> bool | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return bool(proc.stdout.strip())


def git_diff_sha256(root: str | Path) -> str | None:
    from .hashing import sha256_text

    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "diff", "HEAD", "--binary"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return sha256_text(proc.stdout)


def git_refusal(git: dict[str, Any] | None, *, allow_dirty: bool) -> str | None:
    """Return why a dirty tree must stop a real run, or None when it may go."""
    git = git or {}
    if git.get("dirty") is True or not git.get("commit"):
        if not allow_dirty:
            return (
                "working tree is dirty or the git commit is unknown: the "
                "record would not describe the code that produced it "
                "(commit it, or pass --allow-dirty to record the waiver)"
            )
    return None


def revision_refusal(
    model_id: str, revision: str | None, *, allow_unpinned: bool
) -> str | None:
    """Return why an unpinned hub model must stop a real run, or None."""
    if revision is None and not Path(model_id).exists() and not allow_unpinned:
        return (
            f"--revision is required for hub model {model_id!r} "
            "(pass a pinned commit, or --allow-unpinned to record the waiver)"
        )
    return None


def platform_info() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def gpu_info() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "reason": f"torch unavailable: {exc}"}
    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
    if not available:
        return {"available": False, "reason": "cuda unavailable"}
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": props.name,
                "total_memory": props.total_memory,
            }
        )
    return {"available": True, "devices": devices}


def environment(root: str | Path) -> dict[str, Any]:
    return {
        "platform": platform_info(),
        "gpu": gpu_info(),
        "packages": package_versions(
            [
                "mbft",
                "torch",
                "transformers",
                "peft",
                "accelerate",
                "datasets",
                "evalplus",
                "lcb_runner",
            ]
        ),
        "git": {
            "commit": git_commit(root),
            "dirty": git_dirty(root),
            "diff_sha256": git_diff_sha256(root),
        },
        "docker": shutil.which("docker"),
    }
