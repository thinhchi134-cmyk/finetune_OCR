"""Phase 03 endpoints: OCR capabilities, auto-annotation jobs, review workflow.

The worker subprocess never touches the database; every persistence step
happens here or in ``services/ocr_jobs.py``. Reviewed annotations are never
modified by OCR flows (enforced in the job manager's persistence step).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database.models import Annotation, Image, OcrJob
from ..schemas.schemas import (
    AnnotationOut,
    AnnotationReviewIn,
    AutoAnnotateIn,
    CompleteReviewIn,
    OcrJobOut,
    RecognizeOneIn,
)
from ..services.annotations import (
    annotation_to_out,
    find_annotations,
    refresh_image_status,
)
from ..services.ocr_jobs import OcrJobManager, pick_suggestion
from .deps import get_db, get_ocr_manager

router = APIRouter(tags=["ocr"])

PENDING_JOB_STATES = ("queued", "initializing", "detecting", "cropping",
                      "recognizing", "saving")


def _load_image(db: Session, image_id: str) -> Image:
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    return image


def _load_annotation(db: Session, annotation_id: str) -> Annotation:
    """Resolve by internal id first, then by ann_code.

    ann_code is unique per project only — an ambiguous match (duplicate
    across projects) is a hard 409, never an arbitrary pick.
    """
    matches = find_annotations(db, annotation_id)
    if len(matches) > 1:
        raise HTTPException(
            409,
            f"annotation_id '{annotation_id}' matches multiple annotations "
            "(ann_code is unique per project only); use the internal id",
        )
    if not matches:
        raise HTTPException(404, "Annotation not found")
    return matches[0]


def _job_out(job: OcrJob) -> OcrJobOut:
    return OcrJobOut(
        id=job.id,
        project_id=job.project_id,
        image_id=job.image_id,
        status=job.status,
        mode=job.mode,
        detections_count=job.detections_count,
        proposed_count=job.proposed_count,
        duplicates_skipped=job.duplicates_skipped,
        reviewed_untouched=job.reviewed_untouched,
        cancel_requested=job.cancel_requested,
        error=job.error,
        run_dir=job.run_dir,
        device=job.device,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


def _load_annotation_by_id(db: Session, job_id: str) -> OcrJob:
    job = db.get(OcrJob, job_id)
    if not job:
        raise HTTPException(404, "OCR job not found")
    return job


# ---------------------------------------------------------------- capabilities

@router.get("/api/ocr/capabilities")
def get_capabilities(manager: OcrJobManager = Depends(get_ocr_manager)):
    """Static availability report for the OCR engines (no model loading)."""
    return manager.capabilities()


# --------------------------------------------------------------- auto-annotate

@router.post(
    "/api/images/{image_id}/auto-annotate",
    response_model=OcrJobOut,
    status_code=202,
)
def auto_annotate(
    image_id: str,
    payload: AutoAnnotateIn,
    db: Session = Depends(get_db),
    manager: OcrJobManager = Depends(get_ocr_manager),
):
    """Queue an automatic-annotation job for one image. Returns 202 + job."""
    image = _load_image(db, image_id)
    caps = manager.capabilities()
    if not caps["modes"].get(payload.mode):
        raise HTTPException(
            409,
            f"mode '{payload.mode}' unavailable: "
            + "; ".join(caps["warnings"] or ["see /api/ocr/capabilities"]),
        )
    rois = None
    if payload.rois:
        rois = []
        for i, roi in enumerate(payload.rois):
            x0, y0, x1, y1 = roi.bbox
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise HTTPException(
                    400,
                    f"ROI {i} bbox {roi.bbox} outside image "
                    f"{image.width}x{image.height}",
                )
            rois.append({"name": roi.name or f"roi-{i:02d}",
                         "bbox": [x0, y0, x1, y1]})
    resolution_mode = payload.resolution_mode
    if resolution_mode is None and rois:
        resolution_mode = "roi"  # ROIs given explicitly -> ROI-only policy
    if resolution_mode == "roi" and not rois:
        raise HTTPException(400, "resolution_mode 'roi' requires rois")
    try:
        job = manager.submit_job(
            image,
            payload.mode,
            resolution_mode=resolution_mode,
            limit_side_len=payload.limit_side_len,
            rois=rois,
            det_model=payload.det_model,
        )
    except ValueError as exc:
        # Unknown / inference-unusable detection model ref (Phase 06G).
        raise HTTPException(400, str(exc)) from exc
    # Re-read the row in this session: submit_job persists run_dir in a
    # separate (manager) session after the initial commit.
    fresh = db.get(OcrJob, job.id)
    return _job_out(fresh or job)


@router.get("/api/images/{image_id}/ocr-jobs", response_model=list[OcrJobOut])
def list_image_jobs(image_id: str, db: Session = Depends(get_db)):
    _load_image(db, image_id)
    jobs = db.scalars(
        select(OcrJob)
        .where(OcrJob.image_id == image_id)
        .order_by(OcrJob.created_at.desc())
    ).all()
    return [_job_out(j) for j in jobs]


@router.get("/api/ocr/jobs/{job_id}", response_model=OcrJobOut)
def get_job(job_id: str, db: Session = Depends(get_db)):
    return _job_out(_load_annotation_by_id(db, job_id))


@router.post("/api/ocr/jobs/{job_id}/cancel")
def cancel_job(job_id: str, db: Session = Depends(get_db),
               manager: OcrJobManager = Depends(get_ocr_manager)):
    job = _load_annotation_by_id(db, job_id)
    if job.status in ("completed", "cancelled", "failed"):
        return {"cancelled": False, "status": job.status,
                "detail": "job already finished"}
    ok = manager.cancel_job(job_id)
    db.refresh(job)
    return {"cancelled": ok or job.status == "cancelled", "status": job.status}


# ------------------------------------------------- clear Auto-OCR annotations

def _ocr_ann_touched(a: Annotation) -> bool:
    """True when a human explicitly acted on this OCR proposal — such rows are
    protected from the clear endpoint unless include_reviewed is set."""
    return (
        a.status in ("reviewed", "rejected", "ignored")
        or a.geometry_status in ("reviewed", "rejected", "ignored")
        or a.transcription_status in ("reviewed", "unreadable")
        or (a.text_presence or "unknown") != "unknown"
        or bool((a.transcription or "").strip())
    )


@router.delete("/api/images/{image_id}/ocr-annotations")
def clear_ocr_annotations(image_id: str, include_reviewed: bool = False,
                          dry_run: bool = False, db: Session = Depends(get_db)):
    """Delete Auto-OCR proposals for one image so the user can re-run with a
    different detection model.

    Safety: only ``source='ocr'`` rows are candidates. Human annotations are
    never touched. OCR rows the user acted on (reviewed / rejected / ignored
    geometry, reviewed or unreadable transcription, any presence choice, or a
    typed transcription) are kept unless ``include_reviewed=true``. An image
    with an active OCR job is rejected (409) — cancel the job first.
    """
    image = _load_image(db, image_id)
    active = db.scalars(
        select(OcrJob).where(
            OcrJob.image_id == image.id,
            OcrJob.status.in_(PENDING_JOB_STATES),
        )
    ).first()
    if active is not None:
        raise HTTPException(
            409,
            f"OCR job {active.id} is still {active.status}; cancel it first",
        )
    anns = db.scalars(
        select(Annotation).where(Annotation.image_id == image.id)
    ).all()
    ocr_anns = [a for a in anns if a.source == "ocr"]
    protected = [a for a in ocr_anns if _ocr_ann_touched(a)]
    to_delete = (
        ocr_anns if include_reviewed
        else [a for a in ocr_anns if not _ocr_ann_touched(a)]
    )
    kept_human = len(anns) - len(ocr_anns)
    by_detector: dict[str, int] = {}
    for a in to_delete:
        try:
            det = (json.loads(a.provenance or "{}") or {}).get("detector") or "?"
        except ValueError:
            det = "?"
        by_detector[det] = by_detector.get(det, 0) + 1
    result = {
        "dry_run": dry_run,
        "deleted": 0 if dry_run else len(to_delete),
        "will_delete": len(to_delete),
        "kept_ocr_reviewed": 0 if include_reviewed else len(protected),
        "kept_human": kept_human,
        "by_detector": by_detector,
    }
    if dry_run:
        return result
    for a in to_delete:
        db.delete(a)
    db.commit()
    # selectin-loaded collections survive commit (expire_on_commit=False), so
    # force a reload before refreshing the image status.
    db.refresh(image)
    refresh_image_status(db, image)
    db.commit()
    return result


# --------------------------------------------------------------------- review

def _compute_review(image: Image, anns: list[Annotation],
                    pending_jobs: list[OcrJob]) -> dict:
    geometry = {k: 0 for k in ("proposed", "reviewed", "rejected", "ignored")}
    transcription = {k: 0 for k in ("missing", "proposed", "reviewed",
                                    "unreadable")}
    presence = {k: 0 for k in ("unknown", "text", "non_text", "ambiguous")}
    unresolved_geometry: list[str] = []
    unresolved_transcription: list[str] = []
    for a in anns:
        gs = a.geometry_status or "proposed"
        ts = a.transcription_status or "missing"
        tp = a.text_presence or "unknown"
        if gs in geometry:
            geometry[gs] += 1
        if ts in transcription:
            transcription[ts] += 1
        if tp in presence:
            presence[tp] += 1
        if gs == "proposed":
            unresolved_geometry.append(a.ann_code)
        if (
            not a.ignore
            and gs not in ("rejected", "ignored")
            and ts in ("missing", "proposed")
        ):
            unresolved_transcription.append(a.ann_code)
    if image.transcription_complete:
        state = "transcription_complete"
    elif image.geometry_complete:
        state = "geometry_complete"
    elif anns or pending_jobs:
        state = "in_progress"
    else:
        state = "not_started"
    return {
        "image_id": image.id,
        "total_annotations": len(anns),
        "geometry": geometry,
        "transcription": transcription,
        "text_presence": presence,
        "ignored_count": sum(1 for a in anns if a.ignore),
        "geometry_complete": bool(image.geometry_complete),
        "transcription_complete": bool(image.transcription_complete),
        "review_state": state,
        "pending_jobs": [_job_out(j) for j in pending_jobs],
        "unresolved_geometry": unresolved_geometry,
        "unresolved_transcription": unresolved_transcription,
    }


def _image_review_context(db: Session, image: Image):
    anns = list(image.annotations or [])
    pending = db.scalars(
        select(OcrJob).where(
            OcrJob.image_id == image.id,
            OcrJob.status.in_(PENDING_JOB_STATES),
        )
    ).all()
    return anns, list(pending)


@router.get("/api/images/{image_id}/review-summary")
def review_summary(image_id: str, db: Session = Depends(get_db)):
    image = _load_image(db, image_id)
    anns, pending = _image_review_context(db, image)
    return _compute_review(image, anns, pending)


@router.post("/api/images/{image_id}/complete-review")
def complete_review(
    image_id: str,
    payload: CompleteReviewIn,
    db: Session = Depends(get_db),
):
    """Explicitly confirm completion. Geometry first, then transcription.

    Refuses (409) while regions are unresolved or OCR jobs are pending, and
    reports exactly which annotations block completion.
    """
    image = _load_image(db, image_id)
    if not (payload.confirm_geometry or payload.confirm_transcription):
        raise HTTPException(
            400, "explicit confirmation required "
                 "(confirm_geometry and/or confirm_transcription)"
        )
    anns, pending = _image_review_context(db, image)
    summary = _compute_review(image, anns, pending)

    if payload.confirm_geometry:
        if pending:
            raise HTTPException(
                409,
                detail={
                    "message": "OCR jobs still pending: "
                    + ", ".join(j.id for j in pending),
                    "unresolved_geometry": summary["unresolved_geometry"],
                    "pending_jobs": [j.id for j in pending],
                },
            )
        if summary["unresolved_geometry"]:
            raise HTTPException(
                409,
                detail={
                    "message": "unresolved geometry regions: "
                    + ", ".join(summary["unresolved_geometry"]),
                    "unresolved_geometry": summary["unresolved_geometry"],
                },
            )
        image.geometry_complete = True

    if payload.confirm_transcription:
        if not image.geometry_complete:
            raise HTTPException(
                409,
                detail={
                    "message": "geometry completion is required before "
                    "transcription completion (confirm geometry first)",
                    "unresolved_transcription": [],
                },
            )
        if summary["unresolved_transcription"]:
            raise HTTPException(
                409,
                detail={
                    "message": "unresolved transcription regions: "
                    + ", ".join(summary["unresolved_transcription"]),
                    "unresolved_transcription":
                        summary["unresolved_transcription"],
                },
            )
        image.transcription_complete = True

    image.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(image)
    anns, pending = _image_review_context(db, image)
    return _compute_review(image, anns, pending)


# ------------------------------------------------- per-annotation review flow

def _sync_legacy_status(ann: Annotation) -> None:
    """Keep the Phase 01-02 ``status`` field consistent with the new ones."""
    if ann.ignore or ann.geometry_status == "ignored":
        ann.status = "ignored"
    elif ann.geometry_status == "rejected":
        ann.status = "rejected"
    elif (
        ann.geometry_status == "reviewed"
        and ann.transcription_status == "reviewed"
    ):
        ann.status = "reviewed"
    else:
        ann.status = "proposed"


@router.post(
    "/api/annotations/{annotation_id}/review", response_model=AnnotationOut
)
def review_annotation(
    annotation_id: str,
    payload: AnnotationReviewIn,
    db: Session = Depends(get_db),
):
    """Human review action on ONE annotation (geometry / transcription)."""
    ann = _load_annotation(db, annotation_id)
    image = db.get(Image, ann.image_id)
    action = payload.action

    if action == "accept_geometry":
        ann.geometry_status = "reviewed"
    elif action == "reject_geometry":
        ann.geometry_status = "rejected"
    elif action == "accept_transcription":
        source = ann.suggested_transcription or ann.transcription
        if not (source or "").strip():
            raise HTTPException(
                400, "nothing to accept: no suggested or existing "
                     "transcription; use set_transcription to type one"
            )
        ann.transcription = source
        ann.transcription_status = "reviewed"
    elif action == "set_transcription":
        text = (payload.transcription or "").strip()
        if not text:
            raise HTTPException(400, "transcription must be non-empty")
        ann.transcription = text
        ann.transcription_status = "reviewed"
    elif action == "mark_unreadable":
        ann.transcription_status = "unreadable"
    elif action == "mark_ambiguous":
        ann.text_presence = "ambiguous"
    elif action == "set_presence":
        if payload.text_presence is None:
            raise HTTPException(400, "text_presence is required")
        ann.text_presence = payload.text_presence
    elif action == "ignore":
        ann.ignore = True
        ann.geometry_status = "ignored"
    elif action == "restore":
        ann.ignore = False
        ann.geometry_status = "proposed"
    else:  # pragma: no cover - Literal guards this
        raise HTTPException(400, f"unknown action {action}")

    _sync_legacy_status(ann)
    ann.updated_at = datetime.now(timezone.utc)
    if image is not None:
        refresh_image_status(db, image)
    db.commit()
    db.refresh(ann)
    return annotation_to_out(ann)


@router.post(
    "/api/annotations/{annotation_id}/recognize", response_model=AnnotationOut
)
def recognize_annotation(
    annotation_id: str,
    payload: RecognizeOneIn,
    db: Session = Depends(get_db),
    manager: OcrJobManager = Depends(get_ocr_manager),
):
    """Re-run recognition on ONE existing polygon and append hypotheses.

    Never overwrites a human-reviewed transcription.
    """
    ann = _load_annotation(db, annotation_id)
    image = db.get(Image, ann.image_id)
    if image is None:
        raise HTTPException(404, "Annotation image not found")
    caps = manager.capabilities()
    if not caps["modes"].get(payload.mode):
        raise HTTPException(
            409, f"mode '{payload.mode}' unavailable: "
                 + "; ".join(caps["warnings"] or ["see /api/ocr/capabilities"])
        )
    holder = manager.submit_recognize_one(ann, image, payload.mode)
    if holder.get("status") != "completed":
        raise HTTPException(
            502, holder.get("error") or "recognition failed",
        )
    hypotheses = holder.get("hypotheses") or []
    try:
        existing = json.loads(ann.ocr_hypotheses or "[]")
    except json.JSONDecodeError:
        existing = []
    ann.ocr_hypotheses = json.dumps(existing + hypotheses, ensure_ascii=False)
    if ann.transcription_status != "reviewed":
        # Human-confirmed text is never replaced by a re-run suggestion.
        suggestion = pick_suggestion(existing + hypotheses)
        if suggestion:
            ann.suggested_transcription = suggestion
            ann.transcription_status = "proposed"
    ann.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(ann)
    return annotation_to_out(ann)