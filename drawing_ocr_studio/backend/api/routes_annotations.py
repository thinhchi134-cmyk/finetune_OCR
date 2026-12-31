"""Annotation CRUD, rectified crop preview and master-JSON export endpoints."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import cv2
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from ..database.models import Annotation, Image, Project
from ..schemas.schemas import (
    AnnotationIn,
    AnnotationOut,
    AnnotationUpdate,
    ImageAnnotationDoc,
    ProjectExportDoc,
)
from ..services import crop as crop_service
from ..services.annotations import (
    find_annotations,
    image_doc,
    next_ann_code,
    refresh_image_status,
)
from .deps import get_db

router = APIRouter(tags=["annotations"])


def _resolve_annotation(
    db: Session, annotation_id: str, *, image_id: str | None = None
) -> Annotation:
    """Resolve by internal id, then ann_code (image-scoped when known).

    An ann_code that matches several annotations (duplicated across projects)
    is a hard 409 — silently picking one would write to the wrong project.
    """
    matches = find_annotations(db, annotation_id, image_id=image_id)
    if len(matches) > 1:
        raise HTTPException(
            409,
            f"annotation_id '{annotation_id}' matches multiple annotations "
            "(ann_code is unique per project only); use the internal id",
        )
    if not matches:
        raise HTTPException(404, "Annotation not found")
    return matches[0]


def _load_image(db: Session, image_id: str) -> Image:
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    return image


@router.get("/api/images/{image_id}/annotations", response_model=ImageAnnotationDoc)
def get_image_annotations(image_id: str, db: Session = Depends(get_db)):
    """Master annotation document (schema 1.0) for one image."""
    image = _load_image(db, image_id)
    return image_doc(db, image)


@router.post(
    "/api/images/{image_id}/annotations", response_model=AnnotationOut, status_code=201
)
def create_annotation(
    image_id: str, payload: AnnotationIn, db: Session = Depends(get_db)
):
    image = _load_image(db, image_id)
    has_text = bool((payload.transcription or "").strip())
    # Phase 03: keep the new verification fields consistent with the legacy
    # status at creation time (manual annotations default to reviewed).
    if payload.status == "reviewed":
        geometry_status = "reviewed"
        transcription_status = "reviewed" if has_text else "missing"
    elif payload.status == "ignored":
        geometry_status = "ignored"
        transcription_status = "missing"
    elif payload.status == "rejected":
        geometry_status = "rejected"
        transcription_status = "missing"
    else:
        geometry_status = "proposed"
        transcription_status = "proposed" if has_text else "missing"
    ann = Annotation(
        project_id=image.project_id,
        image_id=image.id,
        ann_code=next_ann_code(db, image.project_id),
        polygon=json.dumps([[float(x), float(y)] for x, y in payload.polygon]),
        transcription=payload.transcription,
        orientation=payload.orientation,
        ignore=payload.ignore,
        status=payload.status,
        source=payload.source,
        ocr_hypotheses=json.dumps(payload.ocr_hypotheses),
        geometry_status=geometry_status,
        transcription_status=transcription_status,
        text_presence="text" if has_text else "unknown",
    )
    db.add(ann)
    db.flush()
    refresh_image_status(db, image)
    db.commit()
    db.refresh(ann)
    from ..services.annotations import annotation_to_out

    return annotation_to_out(ann)


@router.put("/api/annotations/{annotation_id}", response_model=AnnotationOut)
def update_annotation(
    annotation_id: str, payload: AnnotationUpdate, db: Session = Depends(get_db)
):
    ann = _resolve_annotation(db, annotation_id)
    image = db.get(Image, ann.image_id)
    if payload.polygon is not None:
        ann.polygon = json.dumps([[float(x), float(y)] for x, y in payload.polygon])
    if payload.transcription is not None:
        ann.transcription = payload.transcription
    if payload.orientation is not None:
        ann.orientation = payload.orientation
    if payload.ignore is not None:
        ann.ignore = payload.ignore
    if payload.status is not None:
        ann.status = payload.status
    if payload.source is not None:
        ann.source = payload.source
    if payload.ocr_hypotheses is not None:
        ann.ocr_hypotheses = json.dumps(payload.ocr_hypotheses)
    ann.updated_at = datetime.now(timezone.utc)
    if image:
        refresh_image_status(db, image)
    db.commit()
    db.refresh(ann)
    from ..services.annotations import annotation_to_out

    return annotation_to_out(ann)


@router.delete("/api/annotations/{annotation_id}", status_code=204)
def delete_annotation(annotation_id: str, db: Session = Depends(get_db)):
    ann = _resolve_annotation(db, annotation_id)
    image = db.get(Image, ann.image_id)
    db.delete(ann)
    if image:
        db.flush()
        refresh_image_status(db, image)
    db.commit()
    return Response(status_code=204)


@router.post("/api/projects/{project_id}/confirm-presence")
def confirm_presence_batch(project_id: str, db: Session = Depends(get_db)):
    """Batch-confirm text presence for human-reviewed annotations (06G+).

    One human action declaring that every annotation of the project with
    reviewed geometry AND reviewed non-empty transcription does contain
    text. Never touches rejected/ignored/unreviewed annotations and never
    overwrites an explicit presence choice (text/non_text/ambiguous) —
    only "unknown" is filled in. Unblocks REC eligibility, which requires
    text_presence == "text" regardless of the character dictionary.
    """
    from collections import Counter

    from sqlalchemy import select

    from ..services.annotations import presence_confirm_skip_reason

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    anns = list(db.scalars(
        select(Annotation).where(Annotation.project_id == project_id)
    ).all())
    skipped: Counter = Counter()
    updated = 0
    for ann in anns:
        reason = presence_confirm_skip_reason(ann)
        if reason:
            skipped[reason] += 1
            continue
        ann.text_presence = "text"
        ann.updated_at = datetime.now(timezone.utc)
        updated += 1
    db.commit()
    return {
        "project_id": project_id,
        "updated": updated,
        "skipped": dict(skipped),
        "note": "Presence confirmed for human-reviewed annotations only; "
                "explicit choices were never overwritten.",
    }


@router.post("/api/projects/{project_id}/repair-polygons")
def repair_polygons_batch(project_id: str, db: Session = Depends(get_db)):
    """Auto-repair export-blocking polygon geometry (Phase 06G+).

    Targets only ``polygon_self_intersection`` and ``polygon_out_of_bounds``
    (services/polygon_repair.py): vertices are reordered into their convex
    hull or clamped/refit inside the image bounds — never beyond the
    original extent. Statuses, review flags and transcriptions are never
    touched; each repair is recorded in the annotation provenance and
    reported back as a before/after list. Annotations carrying OTHER
    geometry errors (zero area, too few vertices, ...) are reported but
    left for manual fixing.
    """
    from collections import Counter

    from sqlalchemy import select

    from ..services.polygon_repair import (
        REPAIRABLE_REASONS,
        bad_polygon_reasons,
        repair_polygon,
    )

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    images = {i.id: i for i in db.scalars(
        select(Image).where(Image.project_id == project_id)
    ).all()}
    anns = list(db.scalars(
        select(Annotation).where(Annotation.project_id == project_id)
    ).all())
    now = datetime.now(timezone.utc)
    by_reason: Counter = Counter()
    other_errors: Counter = Counter()
    repaired: list[dict] = []
    unrepairable: list[dict] = []
    for ann in anns:
        img = images.get(ann.image_id)
        if img is None:
            continue
        reasons = bad_polygon_reasons(ann, img.width, img.height)
        if not reasons:
            continue
        for r in reasons:
            by_reason[r] += 1
        repairable = [r for r in reasons if r in REPAIRABLE_REASONS]
        if not repairable:
            for r in reasons:
                other_errors[r] += 1
            continue
        old_poly = json.loads(ann.polygon)
        new_poly, strategy = repair_polygon(old_poly, img.width, img.height)
        item: dict = {
            "annotation_id": ann.ann_code, "internal_id": ann.id,
            "image_id": img.id, "filename": img.filename,
            "status": ann.status, "reasons": repairable,
            "old_polygon": old_poly,
        }
        if new_poly is None:
            item["note"] = ("no valid refit inside the original extent; "
                            "fix the vertices manually in the inspector")
            unrepairable.append(item)
            continue
        item["new_polygon"] = new_poly
        item["strategy"] = strategy
        repaired.append(item)
        try:
            prov = json.loads(ann.provenance) if ann.provenance else {}
            if not isinstance(prov, dict):
                prov = {}
        except json.JSONDecodeError:
            prov = {}
        prov["polygon_repair"] = {
            "at": now.isoformat(), "reasons": repairable,
            "strategy": strategy, "old_polygon": old_poly,
        }
        ann.provenance = json.dumps(prov)
        ann.polygon = json.dumps(new_poly)
        ann.updated_at = now
    db.commit()
    return {
        "project_id": project_id,
        "checked": len(anns),
        "bad_found": len(repaired) + len(unrepairable),
        "repaired": len(repaired),
        "unrepairable": len(unrepairable),
        "by_reason": dict(by_reason),
        "other_geometry_errors_untouched": dict(other_errors),
        "repaired_items": repaired,
        "unrepairable_items": unrepairable,
        "note": "Only self-intersecting / out-of-bounds polygons were refit "
                "within their original extent; statuses and review flags "
                "were not changed.",
    }


@router.get("/api/images/{image_id}/crop")
def get_annotation_crop(
    image_id: str,
    annotation_id: str = Query(..., description="Stable ann_code or internal id"),
    orientation: int = Query(-1, description="Override orientation; -1 uses stored value"),
    db: Session = Depends(get_db),
):
    """Rectified text crop at original available resolution (PNG)."""
    image = _load_image(db, image_id)
    # Image-scoped resolution: ann_code alone can be ambiguous across
    # projects, but never within one image.
    ann = _resolve_annotation(db, annotation_id, image_id=image.id)
    polygon = json.loads(ann.polygon)
    rot = ann.orientation if orientation < 0 else orientation
    from pathlib import Path

    image_path = Path(image.stored_path)
    data = image_path.read_bytes()
    arr = cv2.imdecode(_np_frombytes(data), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise HTTPException(500, "Failed to decode stored image")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    try:
        cropped = crop_service.extract_crop(arr, polygon, rot)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    png = crop_service.encode_png(cropped)
    return Response(content=png, media_type="image/png")


def _np_frombytes(data: bytes):
    import numpy as np

    return np.frombuffer(data, dtype=np.uint8)


@router.get(
    "/api/projects/{project_id}/export/master_annotations.json",
    response_model=ProjectExportDoc,
)
def export_master_annotations(project_id: str, db: Session = Depends(get_db)):
    """Master annotation JSON export for a whole project (schema 1.0)."""
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    images = sorted(project.images, key=lambda im: im.filename)
    docs = [image_doc(db, im) for im in images]
    return ProjectExportDoc(
        project_id=project.id,
        project_name=project.name,
        exported_at=datetime.now(timezone.utc),
        images=docs,
    )