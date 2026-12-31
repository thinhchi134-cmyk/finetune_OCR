"""Phase 06D endpoints — detection evaluation runs (spec PHASE_06).

All heavy work runs in an isolated subprocess (``backend/evaluation/
orchestrator.py``); this module never imports paddle and exposes only
whitelisted parameters (spec §20).  Filesystem access is confined to run
directories under ``workspace/evaluation_runs`` via the orchestrator's
traversal guard.
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import FileResponse

from ..evaluation import contracts, orchestrator
from .deps import get_evaluation_manager

router = APIRouter(tags=["evaluation"])


def _orch_error(e: Exception) -> HTTPException:
    if isinstance(e, orchestrator.OrchestratorError):
        return HTTPException(400, str(e))
    if isinstance(e, (ValueError, TypeError)):
        return HTTPException(400, str(e))
    raise e


def _build_config(payload: dict) -> contracts.EvalConfig:
    """Whitelisted payload → frozen EvalConfig (unsupported keys ignored)."""
    models = [
        contracts.ModelSelection(model_id=str(m.get("model_id") or ""),
                                 config=dict(m.get("config") or {}))
        for m in (payload.get("models") or []) if isinstance(m, dict)
    ]
    rb = payload.get("resolution_benchmark") or {}
    return contracts.EvalConfig(
        run_name=str(payload.get("run_name") or ""),
        dataset_id=str(payload.get("dataset_id") or ""),
        dataset_version=str(payload.get("dataset_version") or ""),
        partition=str(payload.get("partition") or "val"),
        mode=str(payload.get("mode") or "A"),
        models=models,
        baseline_model_id=str(payload.get("baseline_model_id") or ""),
        resolution=payload.get("resolution", 1920),
        resize_policy=str(payload.get("resize_policy") or "min"),
        box_type=str(payload.get("box_type") or "quad"),
        thresh=float(payload.get("thresh", 0.3)),
        box_thresh=float(payload.get("box_thresh", 0.6)),
        unclip_ratio=float(payload.get("unclip_ratio", 1.5)),
        warmup=int(payload.get("warmup", 2)),
        repeats=int(payload.get("repeats", 1)),
        diag_thresholds=dict(payload.get("diag_thresholds") or {}),
        text_size_bins=[int(b) for b in
                        (payload.get("text_size_bins")
                         or contracts.DEFAULT_TEXT_SIZE_BINS)],
        category_filters=list(payload.get("category_filters") or []),
        seed=int(payload.get("seed", 20261230)),
        resolution_benchmark={"enabled": bool(rb.get("enabled", False)),
                              "candidates": list(rb.get("candidates") or [])},
        performance_repeats=int(payload.get("performance_repeats", 1)),
        test_authorization=dict(payload.get("test_authorization") or {}),
    )


# ------------------------------------------------------------- catalog


@router.get("/api/evaluation/capabilities")
def capabilities(orch=Depends(get_evaluation_manager)):
    return orch.capabilities()


@router.get("/api/evaluation/environment")
def environment(force: bool = False,
                orch=Depends(get_evaluation_manager)):
    return orch.environment_report(force=force)


@router.get("/api/evaluation/datasets")
def list_datasets(orch=Depends(get_evaluation_manager)):
    return orch.list_datasets()


@router.get("/api/evaluation/models")
def list_models(dataset_id: str = "", version_label: str = "",
                orch=Depends(get_evaluation_manager)):
    try:
        return orch.list_models(dataset_id=dataset_id,
                                version_label=version_label)
    except orchestrator.OrchestratorError as e:
        raise _orch_error(e) from e


# ----------------------------------------------------------- run CRUD


@router.post("/api/evaluation/runs")
def create_run(payload: dict = Body(...),
               orch=Depends(get_evaluation_manager)):
    try:
        cfg = _build_config(payload)
        return orch.create_run(cfg)
    except Exception as e:  # noqa: BLE001 — mapped to 4xx below
        raise _orch_error(e) from e


@router.get("/api/evaluation/runs")
def list_runs(orch=Depends(get_evaluation_manager)):
    return orch.list_runs()


@router.get("/api/evaluation/runs/{run_id}")
def get_run(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.run_detail(run_id)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.post("/api/evaluation/runs/{run_id}/start")
def start_run(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.start_run(run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e


@router.post("/api/evaluation/runs/{run_id}/cancel")
def cancel_run(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.cancel(run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e


# ------------------------------------------------- progress / logs


@router.get("/api/evaluation/runs/{run_id}/progress")
def run_progress(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.progress_snapshot(run_id)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/api/evaluation/runs/{run_id}/logs")
def run_logs(run_id: str, offset: int = 0, limit: int = 200,
             orch=Depends(get_evaluation_manager)):
    try:
        return orch.logs_tail(run_id, offset=max(0, offset),
                              limit=min(max(1, limit), 2000))
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


# ------------------------------------------------------ results


@router.get("/api/evaluation/runs/{run_id}/metrics")
def run_metrics(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.run_metrics(run_id)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/api/evaluation/runs/{run_id}/images")
def run_images(run_id: str, model_id: str = "",
               orch=Depends(get_evaluation_manager)):
    try:
        return orch.run_images(run_id, model_id=model_id)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/api/evaluation/runs/{run_id}/errors")
def run_errors(run_id: str, model_id: str = "", image_id: str = "",
               category: str = "", orch=Depends(get_evaluation_manager)):
    try:
        return orch.run_errors(run_id, model_id=model_id, image_id=image_id,
                               category=category)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.post("/api/evaluation/runs/{run_id}/errors/review")
def review_error(run_id: str, payload: dict = Body(...),
                 orch=Depends(get_evaluation_manager)):
    try:
        return orch.review_error(
            run_id,
            model_id=str(payload.get("model_id") or ""),
            error_id=str(payload.get("error_id") or ""),
            labels=[str(x) for x in (payload.get("labels") or [])],
            note=str(payload.get("note") or ""),
        )
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e


@router.post("/api/evaluation/runs/{run_id}/export-hard-cases")
def export_hard_cases(run_id: str, payload: dict = Body(default={}),
                      orch=Depends(get_evaluation_manager)):
    try:
        return orch.export_hard_cases(
            run_id, fmt=str(payload.get("format") or "json"))
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e


# ------------------------------------------------- artifacts / files


@router.get("/api/evaluation/runs/{run_id}/artifacts")
def run_artifacts(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.run_artifacts(run_id)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e


@router.get("/api/evaluation/runs/{run_id}/file")
def run_file(run_id: str, rel: str = "",
             orch=Depends(get_evaluation_manager)):
    if not rel:
        raise HTTPException(400, "rel is required")
    try:
        target = orch.run_file(run_id, rel)
    except orchestrator.OrchestratorError as e:
        raise HTTPException(404, str(e)) from e
    return FileResponse(str(target))


@router.post("/api/evaluation/runs/{run_id}/open-folder")
def open_folder(run_id: str, orch=Depends(get_evaluation_manager)):
    try:
        return orch.open_folder(run_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e


# ------------------------------------------------------- comparison


@router.get("/api/evaluation/runs/{run_id}/compare/{other_id}")
def compare_runs(run_id: str, other_id: str,
                 orch=Depends(get_evaluation_manager)):
    try:
        return orch.compare_runs(run_id, other_id)
    except (orchestrator.OrchestratorError, ValueError) as e:
        raise _orch_error(e) from e