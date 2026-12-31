"""Phase 05A — training environment report.

Every interpreter/GPU/repo probe runs through SUBPROCESSES:

  * the backend venv has no paddle (isolated by design), and
  * importing paddle in the server process risks the known torch/paddle
    Windows DLL import-order conflicts.

Package versions are read with ``importlib.metadata`` (no heavy imports);
GPU info comes from ``nvidia-smi``; repo provenance from ``git``.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings

#: Packages the official PaddleOCR v3.8.0 det training path needs (or that
#: matter for compatibility). paddlepaddle OR paddlepaddle-gpu satisfies the
#: paddle requirement.
REQUIRED_PACKAGES = [
    "paddlepaddle",
    "paddlepaddle-gpu",
    "numpy",
    "opencv-contrib-python",
    "scipy",
    "pyyaml",
    "pillow",
    "pydantic",
    "lmdb",
    "rapidfuzz",
    "albumentations",
    "albucore",
    "stringzilla",
    "simsimd",
    "shapely",
    "pyclipper",
    "scikit-image",
    "tqdm",
    "requests",
    "packaging",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], timeout: float, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, cwd=str(cwd) if cwd else None
    )


def probe_python(python: str, packages: list[str], timeout: float) -> dict:
    """Probe an interpreter via subprocess (fast, metadata-only)."""
    code = (
        "import sys, json, platform\n"
        "from importlib import metadata\n"
        f"pkgs = {packages!r}\n"
        "out = {'python': sys.version.split()[0], 'executable': sys.executable,\n"
        "       'platform': platform.platform()}\n"
        "vers = {}\n"
        "for name in pkgs:\n"
        "    try:\n"
        "        vers[name] = metadata.version(name)\n"
        "    except metadata.PackageNotFoundError:\n"
        "        vers[name] = None\n"
        "out['packages'] = vers\n"
        "print(json.dumps(out))\n"
    )
    try:
        r = _run([python, "-X", "utf8", "-c", code], timeout)
    except FileNotFoundError:
        return {"error": f"interpreter not found: {python}"}
    except subprocess.TimeoutExpired:
        return {"error": f"probe timeout after {timeout}s"}
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout).strip()[-2000:]}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"error": f"unparseable probe output: {r.stdout.strip()[-500:]}"}


def probe_gpu() -> dict | None:
    """GPU inventory via nvidia-smi; None when unavailable."""
    try:
        r = _run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    gpus = []
    for line in r.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "mem_total_mib": int(parts[2]),
                    "mem_used_mib": int(parts[3]),
                    "mem_free_mib": int(parts[4]),
                    "compute_cap": parts[5],
                }
            )
    return {"gpus": gpus} if gpus else None


def probe_repo(repo: Path, base_config_rel: str, timeout: float) -> dict:
    """Pinned-repo provenance: URL, commit, tag, base config hash."""

    def git(*args: str) -> str | None:
        try:
            r = _run(["git", *args], timeout, cwd=repo)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    info: dict = {"repo": str(repo), "exists": repo.is_dir()}
    if not repo.is_dir():
        info["error"] = "repo directory not found"
        return info
    info["url"] = git("remote", "get-url", "origin")
    info["commit"] = git("rev-parse", "HEAD")
    info["tag"] = git("describe", "--tags", "--always")
    info["commit_date"] = git("log", "-1", "--format=%cd", "--date=iso-strict")
    cfg = repo / base_config_rel
    info["base_config"] = str(cfg)
    info["base_config_exists"] = cfg.is_file()
    if cfg.is_file():
        info["base_config_sha256"] = sha256_file(cfg)
    return info


def collect_environment(settings: Settings) -> dict:
    """Full 05A environment report. Never raises: probe failures are recorded."""
    python = settings.training_python
    report: dict = {
        "collected_utc": _now(),
        "backend_python": sys.version.split()[0],
        "platform": platform.platform(),
        "training_python": None,
        "gpu": None,
        "repo": None,
        "disk": None,
        "warnings": [],
    }
    if python:
        report["training_python"] = probe_python(
            python, REQUIRED_PACKAGES, settings.training.probe_timeout_s
        )
        if "error" in report["training_python"]:
            report["warnings"].append(
                f"training python probe failed: {report['training_python']['error']}"
            )
    else:
        report["warnings"].append("no training python configured (ocr.worker_python empty)")

    report["gpu"] = probe_gpu()
    if not report["gpu"]:
        report["warnings"].append("nvidia-smi unavailable or no GPU reported")

    report["repo"] = probe_repo(
        settings.training_repo_path,
        settings.training.base_config_rel,
        settings.training.git_timeout_s,
    )
    if report["repo"].get("error") or not report["repo"].get("base_config_exists"):
        report["warnings"].append("training repo or base config not usable")

    try:
        usage = shutil.disk_usage(settings.workspace)
        report["disk"] = {
            "path": str(settings.workspace),
            "total_bytes": usage.total,
            "free_bytes": usage.free,
        }
    except OSError as e:  # pragma: no cover - workspace always exists
        report["disk"] = {"error": str(e)}

    pkgs = (report["training_python"] or {}).get("packages") or {}
    if not (pkgs.get("paddlepaddle") or pkgs.get("paddlepaddle-gpu")):
        report["warnings"].append("paddlepaddle not installed in training python")
    for name in ("lmdb", "rapidfuzz", "albumentations", "albucore"):
        if pkgs.get(name) is None:
            report["warnings"].append(f"missing training dependency: {name}")
    return report