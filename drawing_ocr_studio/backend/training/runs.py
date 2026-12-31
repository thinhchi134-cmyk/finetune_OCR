"""Phase 05A — training run directory scaffold.

Layout is PROVISIONAL (mirrors the validated 05B smoke layout) until spec
§4 is reconciled during 05C. Real runs reference an exported dataset version
instead of bundling data; ``output/`` holds checkpoints and run artifacts.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class RunIdError(ValueError):
    pass


def sanitize_run_id(run_id: str) -> str:
    """Accept only a single safe path segment (no separators, no traversal)."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        raise RunIdError(f"invalid run id: {run_id!r}")
    if run_id in {".", ".."} or run_id.endswith("."):
        raise RunIdError(f"invalid run id: {run_id!r}")
    return run_id


def create_run_dir(settings: Settings, run_id: str) -> Path:
    safe = sanitize_run_id(run_id)
    root = settings.training_runs_dir / safe
    if root.exists() and any(root.iterdir()):
        raise RunIdError(f"run directory already exists and is not empty: {root}")
    (root / "output").mkdir(parents=True, exist_ok=True)
    return root


def new_run_id(prefix: str = "run") -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def list_runs(settings: Settings) -> list[dict]:
    """List run directories under workspace/training_runs (excludes the
    reserved ``_base_models`` directory)."""
    runs = []
    for p in sorted(settings.training_runs_dir.iterdir()):
        if not p.is_dir() or p.name == settings.training.base_models_dirname:
            continue
        runs.append(
            {
                "run_id": p.name,
                "path": str(p),
                "has_output": (p / "output").is_dir(),
                "mtime": p.stat().st_mtime,
            }
        )
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs