"""Phase 05C/05D endpoints — PP-OCRv5_server_det fine-tuning training runs.

All identifiers go through strict validation; filesystem access is confined
to run directories under ``workspace/training_runs``. Training itself always
runs as an isolated subprocess (see ``backend/training/orchestrator.py``);
this module never imports paddle.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import FileResponse

from ..config import Settings
from ..database.models import TrainingRun
from ..training import base_models, config_gen, export as exportmod, orchestrator
from .deps import get_db, get_settings, get_training_manager

router = APIRouter(tags=["training"])

#: UI schema for the whitelisted training knobs (mirrors config_gen).
#: ``system`` keys are injected by the orchestrator and disabled in the UI;
#: ``unsupported`` keys are official-only and can never be changed.
TRAINING_UI_SCHEMA: dict = {
    "editable": [
        {"key": "Global.epoch_num", "type": "int", "min": 1, "max": 100000,
         "label": "Epochs", "smoke_default": 1},
        {"key": "Global.save_epoch_step", "type": "int", "min": 1, "max": 100000,
         "label": "Save checkpoint every N epochs", "smoke_default": 1},
        {"key": "Global.eval_batch_step", "type": "pair", "min": 0,
         "label": "Eval [start, step]", "smoke_default": [0, 2]},
        {"key": "Global.print_batch_step", "type": "int", "min": 1, "max": 10000,
         "label": "Print every N steps", "smoke_default": 1},
        {"key": "Train.loader.batch_size_per_card", "type": "int", "min": 1,
         "max": 64, "label": "Batch size per card", "smoke_default": 1,
         "safe_max_8gb_gpu": orchestrator.SAFE_BATCH_8GB},
        {"key": "Train.loader.num_workers", "type": "int", "min": 0, "max": 64,
         "label": "Dataloader workers", "smoke_default": 0},
        {"key": "Train.loader.shuffle", "type": "bool", "label": "Shuffle"},
        {"key": "Train.loader.drop_last", "type": "bool", "label": "Drop last"},
        {"key": "Global.use_gpu", "type": "bool", "label": "Use GPU",
         "smoke_default": True},
        {"key": "Global.debug", "type": "bool", "label": "Debug mode",
         "smoke_default": False},
        # rec-only (Phase 06 B2): with Train.sampler present, the loader
        # batch_size_per_card is IGNORED — first_bs controls GPU memory.
        {"key": "Train.sampler.first_bs", "type": "int", "min": 1, "max": 128,
         "label": "Rec first-scale batch size (Train.sampler.first_bs)",
         "tasks": ["rec"]},
    ],
    "system": [
        "Train.dataset.data_dir", "Train.dataset.label_file_list",
        "Eval.dataset.data_dir", "Eval.dataset.label_file_list",
        "Global.save_model_dir", "Global.save_res_path",
        "Global.pretrained_model",
        # rec: injected per run from the dataset version's own dictionary.
        "Global.character_dict_path",
        "Global.max_text_length",
    ],
    "unsupported": [
        {"key": "Global.distributed",
         "reason": "single-GPU local training; forced to False"},
        {"key": "Architecture.*",
         "reason": "official architecture — fixed (PP-OCRv5_server_det / "
                   "PP-OCRv5_server_rec)"},
        {"key": "Loss.*",
         "reason": "official loss (DBLoss det / MultiLoss rec) — fixed"},
        {"key": "Optimizer.*", "reason": "official optimizer/schedule — fixed"},
        {"key": "Train.dataset.transforms / Eval.dataset.transforms",
         "reason": "official transforms — fixed"},
    ],
}


def _orch_error(e: Exception) -> HTTPException:
    if isinstance(e, orchestrator.OrchestratorError):
        return HTTPException(400, str(e))
    if isinstance(e, exportmod.ExportError):
        return HTTPException(409, str(e))
    raise e


def _load_run(orch, run_id: str) -> TrainingRun:
    run = orch.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"run not found: {run_id}")
    return run


def _run_dir_checked(settings: Settings, run: TrainingRun) -> Path:
    base = Path(settings.training_runs_dir).resolve()
    run_dir = Path(run.run_dir).resolve()
    if not str(run_dir).startswith(str(base)) or not run_dir.is_dir():
        raise HTTPException(400, "run directory is outside the training workspace")
    return run_dir


# ------------------------------------------------------------- environment


@router.get("/api/training/environment")
def training_environment(
    force: bool = False,
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
):
    return orch.environment_report(force=force)


@router.get("/api/training/base-models")
def training_base_models(
    verify: bool = False,
    settings: Settings = Depends(get_settings),
):
    return base_models.verify_all(settings, compute_sha=verify)


@router.get("/api/training/dataset-options")
def training_dataset_options(orch=Depends(get_training_manager)):
    return orch.dataset_options()


@router.get("/api/training/presets")
def training_presets():
    return TRAINING_UI_SCHEMA


@router.post("/api/training/preflight")
def training_preflight(
    payload: dict = Body(default={}),
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
):
    """Dry-run safety/Readiness checks; creates nothing.

    ``task="both"`` preflights the det and the rec pseudo-run and merges the
    check lists (names prefixed ``det:``/``rec:``); ``ok`` is true only when
    both pass.
    """
    kind = payload.get("kind") or "smoke"
    if kind not in ("smoke", "real"):
        raise HTTPException(400, f"kind must be 'smoke' or 'real', got {kind!r}")
    task = str(payload.get("task") or "det")
    if task not in ("det", "rec", "both"):
        raise HTTPException(400, f"task must be 'det', 'rec' or 'both', got {task!r}")
    if kind == "smoke" and task in ("rec", "both"):
        raise HTTPException(400, "rec/both smoke runs are not supported "
                                 "(synthetic dataset is det-only)")
    index = int(payload.get("base_model_index") or 0)

    def _pseudo(for_task: str) -> TrainingRun:
        refs = base_models.refs_for_task(for_task)
        if not (0 <= index < len(refs)):
            raise HTTPException(
                400,
                f"base_model_index out of range for task {for_task}: {index}",
            )
        return TrainingRun(
            run_id="__preflight__",
            kind=kind,
            task=for_task,
            status="created",
            test_only=(kind == "smoke"),
            dataset_id=str(payload.get("dataset_id") or ""),
            dataset_version=str(payload.get("dataset_version") or ""),
            base_model_name=refs[index]["name"],
            run_dir="",
            overrides=json.dumps(payload.get("overrides") or {}),
            authorization=json.dumps(payload.get("authorization") or {}),
        )

    try:
        if task != "both":
            return orch.preflight(_pseudo(task))
        results = {t: orch.preflight(_pseudo(t)) for t in ("det", "rec")}
        checks = [
            {**c, "name": f"{t}:{c['name']}"}
            for t in ("det", "rec")
            for c in results[t].get("checks", [])
        ]
        warnings = [w for t in ("det", "rec") for w in results[t].get("warnings", [])]
        return {
            "ok": all(r.get("ok") for r in results.values()),
            "checks": checks,
            "warnings": warnings,
            "error": "; ".join(
                r["error"] for r in results.values() if r.get("error")
            ),
        }
    except HTTPException:
        raise
    except Exception as e:  # probe failures must not 500 the dry run
        return {"ok": False, "checks": [], "warnings": [str(e)],
                "error": str(e)}


# ------------------------------------------------------------------- runs


@router.post("/api/training/runs")
def create_run(
    payload: dict = Body(...),
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
):
    """Create one real/smoke run — or, with ``task="both"``, a det + rec pair.

    The pair shares dataset/authorization; rec-only override keys go to the
    rec run, everything else to both. Both runs are created and **started**:
    the orchestrator queue is strictly sequential (one GPU trainer), so det
    trains first and rec follows automatically. Response shape differs:
    single task → run summary; ``both`` → ``{"runs": [det, rec], ...}``.
    """
    kind = payload.get("kind") or "real"
    task = str(payload.get("task") or "det")
    overrides = dict(payload.get("overrides") or {})
    common = dict(
        kind=kind,
        dataset_id=str(payload.get("dataset_id") or ""),
        dataset_version=str(payload.get("dataset_version") or ""),
        authorization=payload.get("authorization"),
        base_model_index=int(payload.get("base_model_index") or 0),
        resumed_from=str(payload.get("resumed_from") or ""),
    )
    try:
        if task != "both":
            run = orch.create_run(overrides=overrides, task=task, **common)
            return orch.run_summary(run)
        if kind != "real":
            raise orchestrator.OrchestratorError(
                "task 'both' requires kind='real' (smoke is det-only)"
            )
        if common["resumed_from"]:
            raise orchestrator.OrchestratorError(
                "task 'both' does not support resume (resume is per-run)"
            )
        det_overrides = {
            k: v for k, v in overrides.items()
            if k not in config_gen.REC_ONLY_OVERRIDES
        }
        # det first: if its creation fails the rec run is never created.
        det_run = orch.create_run(overrides=det_overrides, task="det", **common)
        rec_run = orch.create_run(overrides=overrides, task="rec", **common)
        det_run = orch.start_run(det_run.run_id)
        rec_run = orch.start_run(rec_run.run_id)
        return {"runs": [orch.run_summary(det_run), orch.run_summary(rec_run)],
                "started": True}
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e


@router.post("/api/training/smoke")
def create_smoke_run(
    payload: dict = Body(default={}),
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
):
    """Create (and by default start) a synthetic TEST-ONLY smoke run."""
    try:
        run = orch.create_run(kind="smoke", overrides=payload.get("overrides") or {})
        if payload.get("start", True):
            run = orch.start_run(run.run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e
    return orch.run_summary(run)


@router.get("/api/training/runs")
def list_runs(orch=Depends(get_training_manager)):
    return orch.list_runs()


@router.get("/api/training/runs/{run_id}")
def get_run(run_id: str, orch=Depends(get_training_manager)):
    try:
        return orch.run_detail(run_id)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.post("/api/training/runs/{run_id}/start")
def start_run(run_id: str, orch=Depends(get_training_manager)):
    try:
        run = orch.start_run(run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e
    return orch.run_summary(run)


@router.post("/api/training/runs/{run_id}/stop")
def stop_run(run_id: str, orch=Depends(get_training_manager)):
    try:
        orch.stop_run(run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e
    return orch.run_summary(_load_run(orch, run_id))


@router.post("/api/training/runs/{run_id}/resume")
def resume_run(run_id: str, orch=Depends(get_training_manager)):
    try:
        run = orch.resume_run(run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e
    return orch.run_summary(run)


# ------------------------------------------------------- logs / files


@router.get("/api/training/runs/{run_id}/logs")
def run_logs(
    run_id: str,
    offset: int = 0,
    limit: int = 200,
    orch=Depends(get_training_manager),
):
    try:
        return orch.logs_tail(run_id, offset=max(0, offset),
                              limit=min(max(1, limit), 2000))
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/api/training/runs/{run_id}/files")
def run_file(
    run_id: str,
    rel: str = "",
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
):
    run = _load_run(orch, run_id)
    run_dir = _run_dir_checked(settings, run)
    if not rel:
        raise HTTPException(400, "rel is required")
    target = (run_dir / rel).resolve()
    if not str(target).startswith(str(run_dir)) or not target.is_file():
        raise HTTPException(404, f"file not found in run directory: {rel!r}")
    return FileResponse(str(target))


@router.post("/api/training/runs/{run_id}/open-folder")
def open_folder(
    run_id: str,
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
):
    run = _load_run(orch, run_id)
    run_dir = _run_dir_checked(settings, run)
    if sys.platform.startswith("win"):
        subprocess.Popen(["explorer", str(run_dir)])  # noqa: S603
        return {"opened": str(run_dir)}
    return {"opened": str(run_dir), "detail": "explorer launch is Windows-only"}


# ------------------------------------------------------------ 05D export


@router.post("/api/training/runs/{run_id}/export-inference")
def export_inference(
    run_id: str,
    payload: dict = Body(default={}),
    settings: Settings = Depends(get_settings),
    orch=Depends(get_training_manager),
    db=Depends(get_db),
):
    """Start (background) the official inference export + verification.

    Poll ``GET /api/training/runs/{run_id}`` → ``export_info.status``.
    """
    run = _load_run(orch, run_id)
    info = {}
    try:
        info = json.loads(run.export_info or "{}")
    except ValueError:
        pass
    if info.get("status") == "running":
        raise HTTPException(409, "export already running for this run")

    checkpoint = str(payload.get("checkpoint") or "")
    fixture_ids = payload.get("fixture_image_ids") or None
    if fixture_ids is not None and not isinstance(fixture_ids, list):
        raise HTTPException(400, "fixture_image_ids must be a list of image ids")
    if fixture_ids and (run.task or "det") == "rec":
        raise HTTPException(
            400, "rec runs do not support fixture inference verification "
            "(MVP): export validates artifacts only; verify reading quality "
            "with the evaluation pipeline"
        )

    # Resolve fixtures eagerly (needs the request DB session) so bad ids 400.
    fixtures: list[str] | None = None
    if fixture_ids:
        try:
            fixtures = exportmod.resolve_fixtures(db, run, fixture_ids)
        except exportmod.ExportError as e:
            raise HTTPException(400, str(e)) from e

    run_dir = _run_dir_checked(settings, run)
    session_factory = orch.session_factory

    def _worker() -> None:
        from sqlalchemy import select

        session = session_factory()
        try:
            row = session.scalars(
                select(TrainingRun).where(TrainingRun.run_id == run_id)
            ).one()
            row.export_info = json.dumps(
                {"status": "running",
                 "started_utc": datetime.now(timezone.utc).isoformat(
                     timespec="seconds")},
                ensure_ascii=False,
            )
            session.commit()
            try:
                report = exportmod.export_and_verify(
                    settings, row, session,
                    checkpoint_path=checkpoint, fixtures=fixtures,
                )
                row.export_info = json.dumps(report, ensure_ascii=False, default=str)
            except exportmod.ExportError as e:
                row.export_info = json.dumps(
                    {"status": "failed", "error": str(e)}, ensure_ascii=False
                )
            except Exception as e:  # pragma: no cover — defensive
                row.export_info = json.dumps(
                    {"status": "failed", "error": f"export error: {e}"},
                    ensure_ascii=False,
                )
            session.commit()
        finally:
            session.close()

    threading.Thread(target=_worker, name=f"export-{run_id}", daemon=True).start()
    return {"started": True, "run_id": run_id, "run_dir": str(run_dir)}