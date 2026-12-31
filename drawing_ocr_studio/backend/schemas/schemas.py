"""Pydantic schemas for the Studio API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Point = list[float]
Polygon = list[Point]

VALID_STATUSES = {"proposed", "reviewed", "ignored", "rejected"}
VALID_SPLITS = {"unassigned", "train", "validation", "test"}


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str = ""


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    archived: bool | None = None


class ProjectOut(BaseModel):
    id: str
    name: str
    description: str
    archived: bool
    created_at: datetime
    image_count: int = 0
    annotated_image_count: int = 0


class ImageUpdate(BaseModel):
    category: str | None = None
    split: Literal["unassigned", "train", "validation", "test"] | None = None


class ImageOut(BaseModel):
    id: str
    project_id: str
    filename: str
    sha256: str
    width: int
    height: int
    category: str
    split: str
    annotation_status: str
    annotation_count: int = 0
    reviewed_count: int = 0
    # Phase 03 review completion
    geometry_complete: bool = False
    transcription_complete: bool = False
    review_state: str = "not_started"
    created_at: datetime


class AnnotationIn(BaseModel):
    """Payload for creating an annotation (client-generated polygon, original image coords)."""

    polygon: Polygon
    transcription: str = ""
    orientation: int = 0
    ignore: bool = False
    status: Literal["proposed", "reviewed", "ignored", "rejected"] = "reviewed"
    source: str = "human"
    ocr_hypotheses: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("orientation")
    @classmethod
    def check_orientation(cls, v: int) -> int:
        if v not in (0, 90, 180, 270):
            raise ValueError("orientation must be 0, 90, 180 or 270")
        return v

    @field_validator("polygon")
    @classmethod
    def check_polygon(cls, v: Polygon) -> Polygon:
        if len(v) < 3:
            raise ValueError("polygon needs at least 3 points")
        for p in v:
            if len(p) != 2:
                raise ValueError("each polygon point must be [x, y]")
        return v


class AnnotationUpdate(BaseModel):
    polygon: Polygon | None = None
    transcription: str | None = None
    orientation: int | None = None
    ignore: bool | None = None
    status: Literal["proposed", "reviewed", "ignored", "rejected"] | None = None
    source: str | None = None
    ocr_hypotheses: list[dict[str, Any]] | None = None

    @field_validator("orientation")
    @classmethod
    def check_orientation(cls, v: int | None) -> int | None:
        if v is not None and v not in (0, 90, 180, 270):
            raise ValueError("orientation must be 0, 90, 180 or 270")
        return v


class AnnotationOut(BaseModel):
    # Internal primary key — the unambiguous identifier for CRUD calls
    # (ann_code is only unique WITHIN a project; two projects can share it).
    id: str = ""
    annotation_id: str
    polygon: Polygon
    transcription: str
    orientation: int
    ignore: bool
    status: str
    source: str
    ocr_hypotheses: list[dict[str, Any]]
    # --- Phase 03 (schema 2.0): separated verification ---
    suggested_transcription: str = ""
    geometry_status: str = "proposed"
    transcription_status: str = "missing"
    text_presence: str = "unknown"
    provenance: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ImageAnnotationDoc(BaseModel):
    """Master annotation document, schema version 2.0 (per image)."""

    schema_version: str = "2.0"
    image_id: str
    image_path: str
    width: int
    height: int
    annotations: list[AnnotationOut]


class ProjectExportDoc(BaseModel):
    schema_version: str = "2.0"
    project_id: str
    project_name: str
    exported_at: datetime
    images: list[ImageAnnotationDoc]


class HealthOut(BaseModel):
    status: str = "ok"
    version: str = "0.3.0"
    phase: str = "phase-03"


# ---------------------------------------------------------------- Phase 03

OCR_MODES = ("det_only", "det_paddle", "det_paddle_tesseract")


class RoiIn(BaseModel):
    name: str = ""
    bbox: list[float] = Field(min_length=4, max_length=4)

    @field_validator("bbox")
    @classmethod
    def check_bbox(cls, v: list[float]) -> list[float]:
        x0, y0, x1, y1 = (float(t) for t in v)
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError("bbox must satisfy 0 <= x0 < x1 and 0 <= y0 < y1")
        return [x0, y0, x1, y1]


class AutoAnnotateIn(BaseModel):
    mode: Literal["det_only", "det_paddle", "det_paddle_tesseract"]
    resolution_mode: Literal["fixed", "native", "roi"] | None = None
    limit_side_len: int | None = Field(default=None, gt=0, le=16384)
    rois: list[RoiIn] | None = None
    # Phase 06G: registry model_id of a detection model (e.g. "ft:<run_id>"
    # for a Phase 05D inference export). Empty/omitted -> the configured
    # official model (ocr.det_model under ocr.model_root).
    det_model: str | None = None


class OcrJobOut(BaseModel):
    id: str
    project_id: str
    image_id: str
    status: str
    mode: str
    detections_count: int
    proposed_count: int
    duplicates_skipped: int
    reviewed_untouched: int
    cancel_requested: bool
    error: str
    run_dir: str
    device: str
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class CompleteReviewIn(BaseModel):
    confirm_geometry: bool = False
    confirm_transcription: bool = False


class AnnotationReviewIn(BaseModel):
    action: Literal[
        "accept_geometry",
        "reject_geometry",
        "accept_transcription",
        "set_transcription",
        "mark_unreadable",
        "mark_ambiguous",
        "set_presence",
        "ignore",
        "restore",
    ]
    text_presence: (
        Literal["unknown", "text", "non_text", "ambiguous"] | None
    ) = None
    transcription: str | None = None


class RecognizeOneIn(BaseModel):
    mode: Literal["det_paddle", "det_paddle_tesseract"] = "det_paddle"