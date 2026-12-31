"""SQLAlchemy models: Project, Image, Annotation."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    images: Mapped[list["Image"]] = relationship(
        back_populates="project", cascade="all, delete-orphan", lazy="selectin"
    )


class Image(Base):
    __tablename__ = "images"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    category: Mapped[str] = mapped_column(String(128), default="")
    split: Mapped[str] = mapped_column(String(32), default="unassigned")
    annotation_status: Mapped[str] = mapped_column(String(32), default="not_annotated")
    # Phase 03 review completion (separate geometry vs transcription).
    geometry_complete: Mapped[bool] = mapped_column(Boolean, default=False)
    transcription_complete: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(
        back_populates="image", cascade="all, delete-orphan", lazy="selectin"
    )
    ocr_jobs: Mapped[list["OcrJob"]] = relationship(back_populates="image")


class Annotation(Base):
    __tablename__ = "annotations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    image_id: Mapped[str] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True
    )
    ann_code: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    polygon: Mapped[str] = mapped_column(Text, nullable=False)  # JSON [[x,y],...]
    transcription: Mapped[str] = mapped_column(Text, default="")
    orientation: Mapped[int] = mapped_column(Integer, default=0)  # degrees 0/90/180/270
    ignore: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(16), default="reviewed")
    source: Mapped[str] = mapped_column(String(32), default="human")
    ocr_hypotheses: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    # --- Phase 03: verification separated from geometry ---
    suggested_transcription: Mapped[str] = mapped_column(Text, default="")
    geometry_status: Mapped[str] = mapped_column(String(16), default="proposed")
    # missing | proposed | reviewed | unreadable
    transcription_status: Mapped[str] = mapped_column(String(16), default="missing")
    # unknown | text | non_text | ambiguous
    text_presence: Mapped[str] = mapped_column(String(16), default="unknown")
    provenance: Mapped[str] = mapped_column(Text, default="{}")  # JSON object
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    image: Mapped[Image] = relationship(back_populates="annotations")


class Dataset(Base):
    """A logical dataset (Phase 04). Versions are immutable exports."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    jobs: Mapped[list["DatasetJob"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", lazy="selectin"
    )
    versions: Mapped[list["DatasetVersion"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", lazy="selectin"
    )


class DatasetJob(Base):
    """One dataset export run (Phase 04).

    The export worker never writes here; only the backend service persists job
    state. A ``DatasetVersion`` row is created only when an export publishes
    successfully, so failed/cancelled runs never appear as valid datasets.
    """

    __tablename__ = "dataset_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    # queued | validating | splitting | exporting_detection |
    # exporting_recognition | generating_previews | verifying | completed |
    # cancelled | failed
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    version_label: Mapped[str] = mapped_column(String(64), default="v1")
    config: Mapped[str] = mapped_column(Text, default="{}")  # JSON export config
    snapshot: Mapped[str] = mapped_column(Text, default="{}")  # frozen source data
    split_manifest: Mapped[str] = mapped_column(Text, default="{}")
    statistics: Mapped[str] = mapped_column(Text, default="{}")
    validation_report: Mapped[str] = mapped_column(Text, default="{}")
    export_report: Mapped[str] = mapped_column(Text, default="")
    images_processed: Mapped[int] = mapped_column(Integer, default=0)
    annotations_processed: Mapped[int] = mapped_column(Integer, default=0)
    crops_generated: Mapped[int] = mapped_column(Integer, default=0)
    progress_message: Mapped[str] = mapped_column(Text, default="")
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str] = mapped_column(Text, default="")
    staging_dir: Mapped[str] = mapped_column(String(1024), default="")
    dataset_dir: Mapped[str] = mapped_column(String(1024), default="")
    dictionary_hash: Mapped[str] = mapped_column(String(64), default="")
    label_format_version: Mapped[str] = mapped_column(String(32), default="")
    model_family: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    dataset: Mapped["Dataset"] = relationship(back_populates="jobs")


class DatasetVersion(Base):
    """Immutable published export (frozen snapshot + config + artifacts)."""

    __tablename__ = "dataset_versions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    job_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_jobs.id", ondelete="SET NULL"), nullable=True, index=True
    )
    version_label: Mapped[str] = mapped_column(String(64), nullable=False)
    dataset_dir: Mapped[str] = mapped_column(String(1024), nullable=False)
    config: Mapped[str] = mapped_column(Text, default="{}")
    snapshot: Mapped[str] = mapped_column(Text, default="{}")
    split_manifest: Mapped[str] = mapped_column(Text, default="{}")
    statistics: Mapped[str] = mapped_column(Text, default="{}")
    validation_report: Mapped[str] = mapped_column(Text, default="{}")
    export_report: Mapped[str] = mapped_column(Text, default="{}")
    dictionary_hash: Mapped[str] = mapped_column(String(64), default="")
    label_format_version: Mapped[str] = mapped_column(String(32), default="")
    model_family: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    dataset: Mapped["Dataset"] = relationship(back_populates="versions")


class TrainingRun(Base):
    """One PP-OCRv5 fine-tuning run (Phase 05 det, Phase 06 B2 rec).

    The training subprocess (official PaddleOCR ``tools/train.py`` in the
    approved global interpreter) never writes here; only the backend
    orchestrator persists run state. ``run_id`` is the human-readable run
    directory name under ``workspace/training_runs``; ``kind="smoke"`` runs
    are synthetic and always ``test_only`` (never export candidates).
    ``task`` selects the fine-tuning target: ``det`` (PP-OCRv5_server_det)
    or ``rec`` (PP-OCRv5_server_rec, derived CTC-compatible base config).
    """

    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    # Directory name under workspace/training_runs (unique, path-safe).
    run_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    # smoke | real
    kind: Mapped[str] = mapped_column(String(16), default="smoke", index=True)
    # det | rec — which PP-OCRv5 task this run fine-tunes (Phase 06 B2).
    task: Mapped[str] = mapped_column(String(16), default="det", index=True)
    # created | queued | running | completed | failed | cancelled
    status: Mapped[str] = mapped_column(String(24), default="created", index=True)
    # Synthetic runs are TEST-ONLY forever; real runs are export candidates
    # (after 05D verification).
    test_only: Mapped[bool] = mapped_column(Boolean, default=True)

    # Real runs reference an exported (published) dataset version.
    dataset_id: Mapped[str] = mapped_column(String(32), default="")
    dataset_version: Mapped[str] = mapped_column(String(64), default="")

    base_model_name: Mapped[str] = mapped_column(String(128), default="")
    base_model_path: Mapped[str] = mapped_column(String(1024), default="")
    base_model_sha256: Mapped[str] = mapped_column(String(64), default="")

    run_dir: Mapped[str] = mapped_column(String(1024), default="")
    overrides: Mapped[str] = mapped_column(Text, default="{}")  # JSON validated
    config_info: Mapped[str] = mapped_column(Text, default="{}")  # JSON audit
    process_info: Mapped[str] = mapped_column(Text, default="{}")  # JSON pid/cmd

    progress_message: Mapped[str] = mapped_column(Text, default="")
    epoch: Mapped[int] = mapped_column(Integer, default=0)
    total_epochs: Mapped[int] = mapped_column(Integer, default=0)
    global_step: Mapped[int] = mapped_column(Integer, default=0)
    batch_size: Mapped[int] = mapped_column(Integer, default=0)
    lr: Mapped[float] = mapped_column(Float, default=0.0)
    loss: Mapped[float] = mapped_column(Float, default=0.0)
    ips: Mapped[float] = mapped_column(Float, default=0.0)
    eta: Mapped[str] = mapped_column(String(32), default="")

    metrics_latest: Mapped[str] = mapped_column(Text, default="{}")  # JSON
    metrics_history: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    best_checkpoint: Mapped[str] = mapped_column(Text, default="{}")  # JSON
    checkpoints: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    gpu_stats: Mapped[str] = mapped_column(Text, default="{}")  # JSON

    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str] = mapped_column(Text, default="")

    # Explicit user authorization record for real fine-tuning (safety gate).
    authorization: Mapped[str] = mapped_column(Text, default="{}")  # JSON
    resumed_from: Mapped[str] = mapped_column(String(128), default="")
    export_info: Mapped[str] = mapped_column(Text, default="{}")  # JSON (05D)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class TrainingEvent(Base):
    """Structured lifecycle event for a training run (Phase 05).

    ``run_id`` here is the FK to ``training_runs.id`` (uuid), NOT the
    directory name stored in ``TrainingRun.run_id``. Raw log lines live in
    ``<run_dir>/train.log``; this table holds bounded lifecycle events
    (state changes, checkpoints, metrics, errors) for the UI timeline.
    """

    __tablename__ = "training_events"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("training_runs.id", ondelete="CASCADE"), index=True
    )
    # info | warn | error
    level: Mapped[str] = mapped_column(String(8), default="info")
    message: Mapped[str] = mapped_column(Text, default="")
    ts: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, index=True)


class EvaluationRun(Base):
    """One detection-evaluation run (Phase 06).

    The evaluation subprocess (``scripts/phase06_eval_worker.py`` in the
    approved global interpreter) never writes here; only the backend
    orchestrator persists run state.  ``run_id`` is the human-readable run
    directory name under ``workspace/evaluation_runs``.  Metrics shown in the
    UI always come from the official PaddleOCR evaluator artifacts written by
    the worker — the backend never computes detection metrics itself.
    """

    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    # Directory name under workspace/evaluation_runs (unique, path-safe).
    run_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    # created | preflight | blocked | queued | initializing | warming_up |
    # evaluating | matching | analyzing | generating_artifacts | verifying |
    # cancelling | cancelled | completed | failed
    status: Mapped[str] = mapped_column(String(24), default="created", index=True)

    # Source dataset (published version only) and evaluation partition.
    dataset_id: Mapped[str] = mapped_column(String(32), default="", index=True)
    dataset_version: Mapped[str] = mapped_column(String(64), default="")
    # val | test (test requires explicit user authorization, spec §16).
    partition: Mapped[str] = mapped_column(String(16), default="val", index=True)
    # A = controlled configuration, B = deployment configuration.
    mode: Mapped[str] = mapped_column(String(8), default="A")

    # JSON list of selected model dicts (id/name/kind/test_only/...).
    models: Mapped[str] = mapped_column(Text, default="[]")
    baseline_model_id: Mapped[str] = mapped_column(String(128), default="")

    # Frozen evaluation configuration (eval_config.json content) + hash.
    config: Mapped[str] = mapped_column(Text, default="{}")
    config_hash: Mapped[str] = mapped_column(String(64), default="")
    run_dir: Mapped[str] = mapped_column(String(1024), default="")
    process_info: Mapped[str] = mapped_column(Text, default="{}")  # JSON pid/cmd

    progress_message: Mapped[str] = mapped_column(Text, default="")
    current_model: Mapped[str] = mapped_column(String(128), default="")
    processed_images: Mapped[int] = mapped_column(Integer, default=0)
    total_images: Mapped[int] = mapped_column(Integer, default=0)
    failed_images: Mapped[int] = mapped_column(Integer, default=0)

    # JSON metrics_summary copied from evaluation_report.json on completion.
    metrics_summary: Mapped[str] = mapped_column(Text, default="{}")
    # Explicit user authorization record for held-out test evaluation.
    authorization: Mapped[str] = mapped_column(Text, default="{}")  # JSON
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str] = mapped_column(Text, default="")
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class EvaluationEvent(Base):
    """Structured lifecycle event for an evaluation run (Phase 06).

    ``run_id`` here is the FK to ``evaluation_runs.id`` (uuid), NOT the
    directory name. Raw log lines live in ``<run_dir>/evaluation.log``; this
    table holds bounded lifecycle events (state changes, progress, errors)
    for the UI timeline.
    """

    __tablename__ = "evaluation_events"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True
    )
    # info | warn | error
    level: Mapped[str] = mapped_column(String(8), default="info")
    message: Mapped[str] = mapped_column(Text, default="")
    ts: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, index=True)


class OcrJob(Base):
    """One automatic-annotation run (Phase 03). The worker never writes here;
    only the backend service persists job state and resulting annotations."""

    __tablename__ = "ocr_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_new_id)
    project_id: Mapped[str] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    image_id: Mapped[str] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), index=True
    )
    # queued | initializing | detecting | cropping | recognizing | saving |
    # completed | cancelled | failed
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    # det_only | det_paddle | det_paddle_tesseract
    mode: Mapped[str] = mapped_column(String(32), default="det_only")
    config: Mapped[str] = mapped_column(Text, default="{}")  # JSON job config
    detections_count: Mapped[int] = mapped_column(Integer, default=0)
    proposed_count: Mapped[int] = mapped_column(Integer, default=0)
    duplicates_skipped: Mapped[int] = mapped_column(Integer, default=0)
    reviewed_untouched: Mapped[int] = mapped_column(Integer, default=0)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str] = mapped_column(Text, default="")
    run_dir: Mapped[str] = mapped_column(String(1024), default="")
    device: Mapped[str] = mapped_column(String(32), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    image: Mapped[Image] = relationship(back_populates="ocr_jobs")