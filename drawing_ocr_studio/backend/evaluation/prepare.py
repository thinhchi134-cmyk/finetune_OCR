"""Phase 06D — model preparation (prepare-export) for evaluation.

The evaluation worker consumes INFERENCE models only (``inference.json`` +
``inference.pdiparams``).  Phase 05 exports are already in inference form;
the official pretrained base is checkpoint-only, so this module runs the
official ``tools/export_model.py`` once and caches the result under
``workspace/evaluation_runs/_models/<safe model_id>/``, keyed by the source
checkpoint sha256 (a stale cache is re-exported automatically).

The backend NEVER imports paddle: the export runs as an isolated subprocess
with the approved global interpreter (same rule as Phase 05 training/export).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from ..training.environment import sha256_file
from .models_registry import prepared_inference_dir

#: Generous timeout: export is a single forward pass through the predictor.
PREPARE_TIMEOUT_S = 1200.0


class PrepareError(RuntimeError):
    """User-facing preparation failure."""


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _artifacts_ok(directory: Path) -> bool:
    inf_json = directory / "inference.json"
    inf_params = directory / "inference.pdiparams"
    return (
        inf_json.is_file()
        and inf_json.stat().st_size > 0
        and inf_params.is_file()
        and inf_params.stat().st_size > 0
    )


def ensure_inference_model(settings: Settings, model: dict, force: bool = False) -> dict:
    """Guarantee a usable inference model for ``model`` (a registry entry).

    Returns ``{status, inference_dir, exported, reused, sha256, seconds, log,
    error}``.  ``status`` is ``"ok"`` or ``"error"``; on error the caller must
    block the evaluation run (never fall back to fabricated artifacts).
    """
    model_id = model.get("model_id", "?")

    # --- Phase 05 export: already an inference model, verify only.
    if model.get("kind") == "phase05_export_inference":
        paths = model.get("inference_artifact_paths") or {}
        inf_json = Path(paths.get("inference_json") or "")
        inf_params = Path(paths.get("inference_pdiparams") or "")
        if not (_artifacts_ok(inf_json.parent) and inf_params.is_file()):
            return {
                "status": "error",
                "model_id": model_id,
                "inference_dir": "",
                "error": f"inference model incomplete for {model_id}: "
                f"{inf_json} / {inf_params}",
            }
        return {
            "status": "ok",
            "model_id": model_id,
            "inference_dir": str(inf_json.parent),
            "exported": False,
            "reused": True,
            "sha256": model.get("source_sha256", ""),
        }

    # --- checkpoint-only model: official prepare-export, cached by sha256.
    ckpt = model.get("source_checkpoint") or ""
    if not ckpt or not Path(ckpt).is_file():
        return {
            "status": "error",
            "model_id": model_id,
            "inference_dir": "",
            "error": f"source checkpoint missing for {model_id}: {ckpt!r}",
        }
    src_sha = model.get("source_sha256") or ""
    if not src_sha:
        try:
            src_sha = sha256_file(Path(ckpt))
        except OSError as e:
            return {
                "status": "error",
                "model_id": model_id,
                "inference_dir": "",
                "error": f"cannot hash checkpoint for {model_id}: {e}",
            }

    prepared = prepared_inference_dir(settings, model_id)
    marker = prepared / "prepared.json"
    if not force and marker.is_file() and _artifacts_ok(prepared):
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if data.get("source_sha256") == src_sha:
            return {
                "status": "ok",
                "model_id": model_id,
                "inference_dir": str(prepared),
                "exported": False,
                "reused": True,
                "sha256": src_sha,
            }

    repo = settings.training_repo_path
    prepared.mkdir(parents=True, exist_ok=True)
    log_path = prepared / "export.log"
    cmd = [
        settings.training_python,
        str(repo / "tools" / "export_model.py"),
        "-c",
        str(settings.base_config_path),
        # NOTE: the official ArgsParser declares -o with nargs="+"; passing
        # TWO separate -o flags makes argparse keep only the LAST one
        # (silently dropping save_inference_dir → export crashes with
        # save_path=None). All overrides must go under a single -o.
        "-o",
        f"Global.save_inference_dir={prepared}",
        f"Global.pretrained_model={ckpt}",
    ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.run(
                cmd,
                cwd=str(repo),
                stdout=lf,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                timeout=PREPARE_TIMEOUT_S,
            )
        rc: int | None = proc.returncode
    except subprocess.TimeoutExpired:
        rc = None
    except OSError as e:
        return {
            "status": "error",
            "model_id": model_id,
            "inference_dir": str(prepared),
            "error": f"prepare-export launch failed for {model_id}: {e}",
        }
    seconds = round(time.time() - t0, 1)

    if rc != 0 or not _artifacts_ok(prepared):
        return {
            "status": "error",
            "model_id": model_id,
            "inference_dir": str(prepared),
            "seconds": seconds,
            "error": (
                f"prepare-export failed for {model_id} "
                f"(export_model.py exit={rc}; see {log_path})"
            ),
        }

    marker.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "kind": model.get("kind"),
                "source_checkpoint": ckpt,
                "source_sha256": src_sha,
                "base_config": str(settings.base_config_path),
                "exported_utc": _utcnow_iso(),
                "seconds": seconds,
                "command": cmd,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "status": "ok",
        "model_id": model_id,
        "inference_dir": str(prepared),
        "exported": True,
        "reused": False,
        "sha256": src_sha,
        "seconds": seconds,
        "log": str(log_path),
    }