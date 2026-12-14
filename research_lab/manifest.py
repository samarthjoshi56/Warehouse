"""Build and persist reproducible experiment manifests."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping


TRACKED_PACKAGES = (
    "numpy",
    "gymnasium",
    "torch",
    "gradio",
    "scipy",
    "scikit-learn",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    """Return stable JSON for hashing experiment configurations."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def config_sha256(config: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(config).encode("utf-8")).hexdigest()


def current_git_commit(cwd: str | Path | None = None) -> str | None:
    """Return the checked-out commit, or None outside a Git worktree."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_worktree_dirty(cwd: str | Path | None = None) -> bool | None:
    """Return whether tracked or staged changes exist, or None outside Git."""
    if current_git_commit(cwd) is None:
        return None
    try:
        tracked = subprocess.run(
            ["git", "diff", "--quiet"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        staged = subprocess.run(
            ["git", "diff", "--cached", "--quiet"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return tracked.returncode != 0 or staged.returncode != 0
    except OSError:
        return None


def cpu_description() -> str:
    """Return a useful CPU model name across Linux and non-Linux hosts."""
    for candidate in (platform.processor(), platform.uname().processor):
        if candidate and candidate.strip():
            return candidate.strip()
    cpuinfo = Path("/proc/cpuinfo")
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip().lower() in {"model name", "hardware"} and value.strip():
                return value.strip()
    except OSError:
        pass
    return "unknown"


def installed_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def build_manifest(
    run_id: str,
    config: Mapping[str, Any],
    *,
    command: list[str] | None = None,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Build a run manifest before execution begins."""
    config_copy = json.loads(canonical_json(config))
    return {
        "schema_version": 2,
        "run_id": run_id,
        "created_at_utc": utc_now(),
        "completed_at_utc": None,
        "total_wall_seconds": None,
        "status": "running",
        "git_commit": current_git_commit(cwd),
        "git_worktree_dirty": git_worktree_dirty(cwd),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu": cpu_description(),
        "logical_cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "packages": installed_versions(),
        "command": command or sys.argv,
        "config": config_copy,
        "config_sha256": config_sha256(config_copy),
        "artifacts": {},
        "error": None,
    }


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Write a manifest atomically so interrupted runs do not leave partial JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)
