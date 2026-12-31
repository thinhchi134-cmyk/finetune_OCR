"""Annotation service helpers: master document building, code assignment, status tracking."""
from __future__ import annotations

import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database.models import Annotation, Image, Project
from ..schemas.schemas import AnnotationOut, ImageAnnotationDoc

SCHEMA_VERSION = "2.0"


def _iso(dt) -> str | None:
    return dt.isoformat() if dt else None


def _load_json(text: str | None, default):
    if not text:
        return default
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


def annotation_to_out(ann: Annotation) -> AnnotationOut:
    return AnnotationOut(
        id=ann.id,
        annotation_id=ann.ann_code,
        polygon=json.loads(ann.polygon),
        transcription=ann.transcription,
        orientation=ann.orientation,
        ignore=ann.ignore,
        status=ann.status,
        source=ann.source,
        ocr_hypotheses=_load_json(ann.ocr_hypotheses, []),
        suggested_transcription=ann.suggested_transcription or "",
        geometry_status=ann.geometry_status or "proposed",
        transcription_status=ann.transcription_status or "missing",
        text_presence=ann.text_presence or "unknown",
        provenance=_load_json(ann.provenance, {}),
        created_at=ann.created_at,
        updated_at=ann.updated_at,
    )


def image_doc(db: Session, image: Image) -> ImageAnnotationDoc:
    anns = sorted(image.annotations, key=lambda a: a.ann_code)
    return ImageAnnotationDoc(
        schema_version=SCHEMA_VERSION,
        image_id=image.id,
        image_path=f"images/{image.filename}",
        width=image.width,
        height=image.height,
        annotations=[annotation_to_out(a) for a in anns],
    )


def next_ann_code(db: Session, project_id: str) -> str:
    """Project-scoped stable code ann-000001, ann-000002, ... (never reused)."""
    count = db.scalar(
        select(func.count()).select_from(Annotation).where(
            Annotation.project_id == project_id
        )
    )
    # Find max existing sequence to stay stable across deletes.
    codes = db.scalars(
        select(Annotation.ann_code).where(Annotation.project_id == project_id)
    ).all()
    max_seq = 0
    for code in codes:
        try:
            max_seq = max(max_seq, int(code.split("-")[1]))
        except (IndexError, ValueError):
            continue
    seq = max(max_seq + 1, (count or 0) + 1)
    return f"ann-{seq:06d}"


def find_annotations(
    db: Session, annotation_id: str, *, image_id: str | None = None
) -> list[Annotation]:
    """Resolve an annotation reference to zero, one or many rows.

    Resolution order (Phase 06F bugfix — ann_code is unique WITHIN a project
    only, so two projects can hold the same code):

    1. exact internal primary key (``Annotation.id``);
    2. ``ann_code`` match, optionally scoped to one image.

    Callers must treat ``len(result) > 1`` as AMBIGUOUS (409) — never pick an
    arbitrary match, or a write can land on another project's annotation.
    """
    ann = db.get(Annotation, annotation_id)
    if ann is not None and (image_id is None or ann.image_id == image_id):
        return [ann]
    stmt = select(Annotation).where(Annotation.ann_code == annotation_id)
    if image_id is not None:
        stmt = stmt.where(Annotation.image_id == image_id)
    return list(db.scalars(stmt).all())


def refresh_image_status(db: Session, image: Image) -> None:
    anns = image.annotations
    if not anns:
        image.annotation_status = "not_annotated"
        return
    final_states = {"reviewed", "ignored", "rejected"}
    if all(a.status in final_states for a in anns):
        image.annotation_status = "complete"
    else:
        image.annotation_status = "in_progress"


def presence_confirm_skip_reason(ann: Annotation) -> str | None:
    """Why an annotation must NOT receive a batch text-presence confirmation.

    Returns ``None`` when the annotation is eligible: human-reviewed geometry
    AND reviewed non-empty transcription, with presence still unconfirmed.
    Explicit human presence choices (text / non_text / ambiguous) are never
    overwritten — batch confirm only fills in "unknown".
    """
    if ann.status == "rejected":
        return "rejected"
    if ann.ignore:
        return "ignored"
    if (ann.geometry_status or "proposed") != "reviewed":
        return "geometry_not_reviewed"
    if (ann.transcription_status or "missing") != "reviewed":
        return "transcription_not_reviewed"
    if not (ann.transcription or "").strip():
        return "empty_transcription"
    presence = (ann.text_presence or "unknown").strip()
    if presence == "text":
        return "presence_already_text"
    if presence not in ("unknown", ""):
        return "presence_explicit_other"
    return None