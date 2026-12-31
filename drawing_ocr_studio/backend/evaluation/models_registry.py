"""Phase 06A — detector model discovery, provenance, contamination (spec §7).

Models are discovered from existing artifacts only (Phase 05 training runs
and their 05D inference exports, plus the verified official pretrained base
checkpoint).  No full production model registry is implemented in this phase.
Every discovered model carries provenance (source checkpoint, training run,
training dataset version, file hashes, TEST-ONLY status); compatibility is
verified by actually loading the model in the evaluation worker, never from
filenames.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..config import Settings
from ..database.models import TrainingRun
from ..training import base_models as base_mod
from ..training.environment import sha256_file

ARCHITECTURE = "PP-OCRv5_server_det"


def _hashes(paths: dict[str, Path]) -> dict[str, str]:
    out = {}
    for key, p in paths.items():
        out[key] = sha256_file(p) if p.is_file() else ""
    return out


def _read_inference_config(inference_yml: Path) -> dict:
    """Minimal record of inference.yml (no yaml dependency in backend venv)."""
    out: dict[str, Any] = {"path": str(inference_yml) if inference_yml.is_file() else ""}
    if not inference_yml.is_file():
        return out
    text = inference_yml.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^model_name:\s*(.+)$", text, re.M)
    if m:
        out["model_name"] = m.group(1).strip().strip("'\"")
    pp = re.search(r"^PostProcess:\s*$(.*?)(?=^\S|\Z)", text, re.M | re.S)
    if pp:
        params = {}
        for line in pp.group(1).splitlines():
            km = re.match(r"\s+(\w+):\s*(.+?)\s*$", line)
            if km:
                params[km.group(1)] = km.group(2)
        out["postprocess"] = params
    return out


def discover_models(session, settings: Settings) -> list[dict]:
    """All detector models available for evaluation, with provenance."""
    models: list[dict] = []
    runs_root = settings.training_runs_dir

    # Phase 05 exported inference models (one per run with a 05D export)
    if runs_root.is_dir():
        for run_dir in sorted(p for p in runs_root.iterdir()
                              if p.is_dir() and not p.name.startswith("_")):
            inf_dir = run_dir / "export" / "inference_model"
            if not inf_dir.is_dir():
                continue
            report_path = run_dir / "export" / "export_report.json"
            report = {}
            if report_path.is_file():
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    report = {}
            run_row = (
                session.query(TrainingRun)
                .filter(TrainingRun.run_id == run_dir.name)
                .one_or_none()
            )
            test_only = bool(run_row.test_only) if run_row is not None else True
            ckpt = (report.get("checkpoint") or {})
            artifacts = {
                "inference_json": inf_dir / "inference.json",
                "inference_pdiparams": inf_dir / "inference.pdiparams",
                "inference_yml": inf_dir / "inference.yml",
            }
            models.append({
                "model_id": f"ft:{run_dir.name}",
                "kind": "phase05_export_inference",
                "architecture": ARCHITECTURE,
                "model_type": "det",
                "source_checkpoint": ckpt.get("path", ""),
                "source_sha256": ckpt.get("sha256", ""),
                "training_run_id": run_dir.name,
                "training_kind": run_row.kind if run_row is not None else None,
                "training_dataset_id": run_row.dataset_id if run_row is not None else None,
                "training_dataset_version": run_row.dataset_version if run_row is not None else None,
                "inference_artifact_paths": {k: str(p) for k, p in artifacts.items()},
                "inference_artifact_hashes": _hashes(artifacts),
                "inference_config": _read_inference_config(artifacts["inference_yml"]),
                "test_only": test_only,
                "production_candidate": (not test_only),
                "needs_prepare_export": False,
                "run_dir": str(run_dir),
            })

    # Verified official pretrained base checkpoint (checkpoint-only)
    for ref in base_mod.BASE_MODELS:
        verified = base_mod.verify_base_model(settings, ref, compute_sha=True)
        if verified.get("status") != "ok":
            continue
        models.append({
            "model_id": f"pretrained:{ref['name']}",
            "kind": "official_pretrained_checkpoint",
            "architecture": ARCHITECTURE,
            "model_type": "det",
            "source_checkpoint": verified["path"],
            "source_sha256": verified.get("sha256", ref.get("expected_sha256", "")),
            "training_run_id": None,
            "training_kind": None,
            "training_dataset_id": None,
            "training_dataset_version": None,
            "inference_artifact_paths": {},
            "inference_artifact_hashes": {},
            "inference_config": {},
            "test_only": False,
            "production_candidate": True,
            "needs_prepare_export": True,  # export to inference model before use
            "base_model_ref": ref["name"],
        })
    return models


def contamination_report(
    session, settings: Settings, models: list[dict], dataset_id: str, version_label: str
) -> list[dict]:
    """Held-out independence / contamination checks (spec §8).

    * model trained on the very dataset version being evaluated  -> contaminated
    * model training provenance unavailable                      -> independence unknown
    """
    out: list[dict] = []
    for m in models:
        entry: dict[str, Any] = {"model_id": m["model_id"], "contaminated": False,
                                 "independence": "established"}
        run_id = m.get("training_run_id")
        if run_id:
            run_row = (
                session.query(TrainingRun).filter(TrainingRun.run_id == run_id).one_or_none()
            )
            ds_id = getattr(run_row, "dataset_id", None) if run_row is not None else None
            ds_ver = getattr(run_row, "dataset_version", None) if run_row is not None else None
            if ds_id and ds_ver and ds_id == dataset_id and ds_ver == version_label:
                entry["contaminated"] = True
                entry["independence"] = "contaminated"
            elif not ds_id or not ds_ver:
                entry["independence"] = "unknown"
        else:
            # pretrained official weights: no fine-tuning provenance to check
            entry["independence"] = "established_official_pretrained"
        out.append(entry)
    return out


def prepared_inference_dir(settings: Settings, model_id: str) -> Path:
    """Cache directory for a model's exported inference model (06B prepare step)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)
    return settings.evaluation_models_dir / safe