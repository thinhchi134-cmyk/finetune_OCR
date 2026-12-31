"""Phase 04 endpoints: dataset validation, split preview, export jobs,
character dictionary and exported-file inspection.

Dataset ids/versions/paths are validated against a strict charset and
resolved inside the dataset directory only — no arbitrary filesystem access
is exposed through the browser.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import Settings
from ..database.models import Annotation, Dataset, DatasetJob, DatasetVersion, Image
from ..datasets import dictionary as dictmod
from ..datasets import exporter
from ..datasets.eligibility import recognition_eligible
from ..datasets.splitting import assign_splits
from ..datasets.validation import validate_dataset
from .deps import get_dataset_manager, get_db, get_settings

router = APIRouter(tags=["datasets"])

DEFAULT_RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _safe_id(value: str, what: str) -> str:
    if not SAFE_ID_RE.match(value or ""):
        raise HTTPException(400, f"invalid {what}: {value!r}")
    return value


def _load_dataset(db: Session, dataset_id: str) -> Dataset:
    dataset = db.get(Dataset, _safe_id(dataset_id, "dataset_id"))
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    return dataset


def _load_version(db: Session, dataset: Dataset, version: str) -> DatasetVersion:
    ver = db.scalars(
        select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset.id,
            DatasetVersion.version_label == _safe_id(version, "version"),
        )
    ).first()
    if not ver:
        raise HTTPException(404, "Dataset version not found")
    return ver


def _safe_version_path(settings: Settings, dataset_id: str, version: str,
                       rel: str = "") -> Path:
    dataset_id = _safe_id(dataset_id, "dataset_id")
    version = _safe_id(version, "version")
    base = (settings.workspace / "datasets" / dataset_id / version).resolve()
    if not base.is_dir():
        raise HTTPException(404, "Dataset version directory not found")
    target = (base / rel).resolve() if rel else base
    if target != base and not str(target).startswith(str(base) + os.sep):
        raise HTTPException(400, "path escapes the dataset directory")
    return target


def _snapshot_for(db: Session, cfg: dict) -> dict:
    project_ids = cfg.get("project_ids") or []
    image_ids = cfg.get("image_ids") or []
    categories = cfg.get("categories") or []
    stmt = select(Image)
    if project_ids:
        stmt = stmt.where(Image.project_id.in_(project_ids))
    images = list(db.scalars(stmt).all())
    if image_ids:
        images = [i for i in images if i.id in image_ids]
    if categories:
        images = [i for i in images if i.category in categories]
    ids = [i.id for i in images]
    anns = list(db.scalars(
        select(Annotation).where(Annotation.image_id.in_(ids))
    ).all()) if ids else []
    return exporter.build_snapshot(images, anns)


def _active_dictionary(settings: Settings, cfg: dict) -> list[str]:
    dict_cfg = cfg.get("dictionary") or {}
    try:
        if dict_cfg.get("mode") == "imported" and dict_cfg.get("path"):
            safe = dictmod.resolve_dictionary_path(settings.workspace,
                                                   dict_cfg["path"])
            return dictmod.load_imported_dictionary(str(safe))
        return dictmod.load_pretrained_dictionary(
            settings.ocr.model_root, settings.ocr.rec_model)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, f"character dictionary unavailable: {exc}")


def _full_cfg(payload: dict) -> dict:
    cfg = dict(payload or {})
    cfg.setdefault("ratios", DEFAULT_RATIOS)
    cfg.setdefault("types", ["det", "rec"])
    cfg.setdefault("split_strategy", "drawing_group")
    cfg.setdefault("seed", 42)
    return cfg


# ------------------------------------------------------------------ summary


@router.get("/api/projects/{project_id}/dataset-summary")
def dataset_summary(project_id: str, dictionary_path: str = "",
                    db: Session = Depends(get_db),
                    settings: Settings = Depends(get_settings)):
    from ..database.models import Project

    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    images = list(db.scalars(select(Image).where(Image.project_id == project_id)).all())
    ids = [i.id for i in images]
    anns = list(db.scalars(
        select(Annotation).where(Annotation.image_id.in_(ids))
    ).all()) if ids else []
    snapshot = exporter.build_snapshot(images, anns)
    cfg = {"dictionary": {"mode": "imported", "path": dictionary_path}} \
        if dictionary_path else {}
    dictionary = _active_dictionary(settings, cfg)
    validation = validate_dataset(snapshot["images"], snapshot["annotations_by_image"],
                                  project_id, set(dictionary))
    dict_set = set(dictionary)

    reviewed_geometry = sum(
        1 for anns_ in snapshot["annotations_by_image"].values() for a in anns_
        if a["geometry_status"] == "reviewed")
    reviewed_transcription = sum(
        1 for anns_ in snapshot["annotations_by_image"].values() for a in anns_
        if a["transcription_status"] == "reviewed")
    proposed = sum(
        1 for anns_ in snapshot["annotations_by_image"].values() for a in anns_
        if a["geometry_status"] == "proposed")
    rejected = sum(
        1 for anns_ in snapshot["annotations_by_image"].values() for a in anns_
        if a["status"] == "rejected")
    ignored = sum(
        1 for anns_ in snapshot["annotations_by_image"].values() for a in anns_
        if a["ignore"])
    unreadable = sum(
        1 for anns_ in snapshot["annotations_by_image"].values() for a in anns_
        if a["transcription_status"] == "unreadable")
    from ..services.annotations import presence_confirm_skip_reason
    presence_unconfirmed = sum(
        1 for a in anns if presence_confirm_skip_reason(a) is None)

    from ..services.polygon_repair import REPAIRABLE_REASONS, bad_polygon_reasons
    bad_polygon = 0
    for img in snapshot["images"]:
        for a in snapshot["annotations_by_image"].get(img["id"], []):
            if any(r in REPAIRABLE_REASONS for r in
                   bad_polygon_reasons(a, img["width"], img["height"])):
                bad_polygon += 1

    eligible_det_images = sum(
        1 for img in snapshot["images"]
        if img["geometry_complete"]
        and validation["images"].get(img["id"], {}).get("blocked") is False)
    eligible_rec = 0
    for img in snapshot["images"]:
        for a in snapshot["annotations_by_image"].get(img["id"], []):
            ok, _ = recognition_eligible(a, dict_set)
            if ok:
                eligible_rec += 1
    return {
        "project_id": project_id,
        "total_drawings": len(images),
        "geometry_complete_drawings": sum(1 for i in images if i.geometry_complete),
        "transcription_complete_drawings": sum(
            1 for i in images if i.transcription_complete),
        "reviewed_geometry_count": reviewed_geometry,
        "reviewed_transcription_count": reviewed_transcription,
        "proposed_annotation_count": proposed,
        "rejected_annotation_count": rejected,
        "ignored_annotation_count": ignored,
        "unreadable_annotation_count": unreadable,
        "presence_unconfirmed_count": presence_unconfirmed,
        "bad_polygon_count": bad_polygon,
        "eligible_detection_images": eligible_det_images,
        "eligible_recognition_samples": eligible_rec,
        "excluded_images": validation["excluded_images"],
        "excluded_annotations_count": len(validation["excluded_annotations"]),
        "validation_status": validation["status"],
        "blocking_errors": validation["blocking_errors"][:20],
        "dictionary": {
            "source": "imported" if dictionary_path else "pretrained",
            "path": dictionary_path or None,
            "size": len(dictionary),
            "hash": dictmod.dictionary_hash(dictionary),
        },
        "note": "Annotation counts describe dataset readiness, not OCR accuracy.",
    }


# ------------------------------------------------- validate / preview split


@router.post("/api/datasets/validate")
def validate_endpoint(payload: dict = Body(...), db: Session = Depends(get_db),
                      settings: Settings = Depends(get_settings)):
    cfg = _full_cfg(payload)
    snapshot = _snapshot_for(db, cfg)
    dictionary = _active_dictionary(settings, cfg)
    use_dict = "rec" in cfg["types"]
    validation = validate_dataset(
        snapshot["images"], snapshot["annotations_by_image"],
        (cfg.get("project_ids") or [None])[0],
        set(dictionary) if use_dict else None,
    )
    return validation


@router.post("/api/datasets/preview-split")
def preview_split(payload: dict = Body(...), db: Session = Depends(get_db)):
    cfg = _full_cfg(payload)
    snapshot = _snapshot_for(db, cfg)
    plan = assign_splits(snapshot["images"], cfg["split_strategy"], cfg["ratios"],
                         int(cfg["seed"]))
    return plan


# ------------------------------------------------------------------- export


@router.post("/api/datasets/export")
def export_endpoint(payload: dict = Body(...), db: Session = Depends(get_db),
                    settings: Settings = Depends(get_settings),
                    manager=Depends(get_dataset_manager)):
    cfg = _full_cfg(payload)
    name = (cfg.get("dataset_name") or "").strip()
    version = (cfg.get("version") or "").strip()
    if not name:
        raise HTTPException(400, "dataset_name is required")
    if not version:
        raise HTTPException(400, "version is required")
    _safe_id(version, "version")
    if not cfg.get("project_ids"):
        raise HTTPException(400, "at least one source project is required")

    dataset = db.scalars(select(Dataset).where(Dataset.name == name)).first()
    if not dataset:
        dataset = Dataset(name=name)
        db.add(dataset)
        db.flush()
        db.commit()  # release the write lock before the manager thread writes
    existing = db.scalars(
        select(DatasetVersion).where(
            DatasetVersion.dataset_id == dataset.id,
            DatasetVersion.version_label == version,
        )
    ).first()
    if existing:
        raise HTTPException(409, f"version {version!r} already exists for this dataset")
    final = settings.workspace / "datasets" / dataset.id / version
    if final.exists():
        raise HTTPException(409, f"dataset directory already exists: {final}")

    snapshot = _snapshot_for(db, cfg)
    job = manager.submit(dataset, version, cfg, snapshot)
    return {"job_id": job.id, "dataset_id": dataset.id, "version": version}


@router.get("/api/datasets")
def list_datasets(db: Session = Depends(get_db)):
    out = []
    for dataset in db.scalars(select(Dataset).order_by(Dataset.created_at)).all():
        versions = db.scalars(
            select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id)
        ).all()
        jobs = db.scalars(
            select(DatasetJob).where(DatasetJob.dataset_id == dataset.id)
            .order_by(DatasetJob.created_at.desc()).limit(1)
        ).all()
        out.append({
            "id": dataset.id,
            "name": dataset.name,
            "created_at": dataset.created_at.isoformat(),
            "updated_at": dataset.updated_at.isoformat(),
            "versions": [
                {"version": v.version_label, "created_at": v.created_at.isoformat(),
                 "dataset_dir": v.dataset_dir} for v in versions
            ],
            "latest_job": jobs[0].status if jobs else None,
        })
    return out


# -------------------------------------------------------------- dictionary
# Static routes are registered BEFORE the parameterised /{dataset_id} route:
# otherwise "dictionary" is captured as a dataset_id and 404s (Phase 06F item 2).


@router.get("/api/datasets/dictionary")
def get_dictionary(settings: Settings = Depends(get_settings)):
    chars = _active_dictionary(settings, {})
    return {
        "source": "pretrained",
        "model": settings.ocr.rec_model,
        "size": len(chars),
        "hash": dictmod.dictionary_hash(chars),
        "characters": chars,
    }


@router.get("/api/datasets/dictionary/compatibility")
def dictionary_compatibility(project_id: str = "", db: Session = Depends(get_db),
                             settings: Settings = Depends(get_settings)):
    snapshot = _snapshot_for(db, {"project_ids": [project_id]} if project_id else {})
    transcriptions = [a["transcription"]
                      for anns in snapshot["annotations_by_image"].values()
                      for a in anns if a.get("transcription")]
    pretrained = _active_dictionary(settings, {})
    return dictmod.compatibility_report(transcriptions, pretrained)


@router.post("/api/datasets/dictionary/materialize")
def materialize_dictionary(payload: dict = Body(...), db: Session = Depends(get_db),
                           settings: Settings = Depends(get_settings)):
    """Materialize the append-only extended dictionary (Phase 06G+).

    Builds ``pretrained + sorted(unsupported chars)`` from the selected
    projects' transcriptions and writes it into ``workspace/dictionaries``
    so validate/preview/export can reference it via
    ``dictionary: {mode: "imported", path}``. Never applied automatically.
    """
    project_ids = payload.get("project_ids") or []
    if not isinstance(project_ids, list):
        raise HTTPException(400, "project_ids must be a list")
    project_ids = [str(p) for p in project_ids if str(p).strip()]
    single = (payload.get("project_id") or "").strip()
    if single and single not in project_ids:
        project_ids.append(single)
    snapshot = _snapshot_for(db, {"project_ids": project_ids} if project_ids else {})
    transcriptions = [a["transcription"]
                      for anns in snapshot["annotations_by_image"].values()
                      for a in anns if a.get("transcription")]
    pretrained = _active_dictionary(settings, {})
    report = dictmod.compatibility_report(transcriptions, pretrained)
    proposed = report["proposed_extension"]
    added = proposed[len(pretrained):]
    unrepresentable = report.get("unrepresentable_characters") or {}
    if not added:
        hint = ""
        if unrepresentable:
            hint = (" (only unrepresentable control characters were found: "
                    + ", ".join(info["codepoint"]
                                for info in unrepresentable.values())
                    + " — clean those transcriptions instead)")
        raise HTTPException(
            409, f"no extendable characters in this dataset — nothing to "
                 f"materialize{hint}")
    digest = dictmod.dictionary_hash(proposed)[:12]
    out = settings.dictionaries_dir / f"vn_extended_{digest}.txt"
    dictmod.write_extended_dictionary(out, proposed)
    return {
        "path": str(out),
        "name": out.name,
        "size": len(proposed),
        "hash": dictmod.dictionary_hash(proposed),
        "pretrained_size": len(pretrained),
        "added_characters": added,
        "unrepresentable_characters": unrepresentable,
        "append_only": True,
        "note": "Extended dictionary requires a recognition model trained on it "
                "(the pretrained head cannot emit the new characters).",
    }


@router.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    dataset = _load_dataset(db, dataset_id)
    versions = db.scalars(
        select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id)
    ).all()
    return {
        "id": dataset.id, "name": dataset.name,
        "created_at": dataset.created_at.isoformat(),
        "versions": [
            {"id": v.id, "version": v.version_label,
             "created_at": v.created_at.isoformat(), "dataset_dir": v.dataset_dir,
             "dictionary_hash": v.dictionary_hash,
             "label_format_version": v.label_format_version,
             "model_family": v.model_family} for v in versions
        ],
    }


@router.get("/api/datasets/{dataset_id}/versions")
def list_versions(dataset_id: str, db: Session = Depends(get_db)):
    dataset = _load_dataset(db, dataset_id)
    return [
        {"id": v.id, "version": v.version_label,
         "created_at": v.created_at.isoformat(), "dataset_dir": v.dataset_dir}
        for v in db.scalars(
            select(DatasetVersion).where(DatasetVersion.dataset_id == dataset.id)
        ).all()
    ]


@router.get("/api/datasets/{dataset_id}/versions/{version}/statistics")
def version_statistics(dataset_id: str, version: str, db: Session = Depends(get_db)):
    dataset = _load_dataset(db, dataset_id)
    ver = _load_version(db, dataset, version)
    return json.loads(ver.statistics or "{}")


@router.get("/api/datasets/{dataset_id}/versions/{version}/validation-report")
def version_validation(dataset_id: str, version: str, db: Session = Depends(get_db)):
    dataset = _load_dataset(db, dataset_id)
    ver = _load_version(db, dataset, version)
    return json.loads(ver.validation_report or "{}")


@router.get("/api/datasets/{dataset_id}/versions/{version}/export-report")
def version_export_report(dataset_id: str, version: str, db: Session = Depends(get_db)):
    dataset = _load_dataset(db, dataset_id)
    ver = _load_version(db, dataset, version)
    return json.loads(ver.export_report or "{}")


# --------------------------------------------------------------------- jobs


@router.get("/api/datasets/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(DatasetJob, _safe_id(job_id, "job_id"))
    if not job:
        raise HTTPException(404, "Job not found")
    return {
        "id": job.id, "dataset_id": job.dataset_id, "version": job.version_label,
        "status": job.status,
        "images_processed": job.images_processed,
        "annotations_processed": job.annotations_processed,
        "crops_generated": job.crops_generated,
        "progress_message": job.progress_message,
        "cancel_requested": job.cancel_requested,
        "error": job.error,
        "dataset_dir": job.dataset_dir,
        "staging_dir": job.staging_dir,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


@router.post("/api/datasets/jobs/{job_id}/cancel")
def cancel_job(job_id: str, manager=Depends(get_dataset_manager)):
    ok = manager.cancel(_safe_id(job_id, "job_id"))
    if not ok:
        raise HTTPException(409, "job not cancelable (missing or already finished)")
    return {"cancelled": True}


# ------------------------------------------------------- files / zip / folder


@router.get("/api/datasets/{dataset_id}/versions/{version}/download")
def download_version(dataset_id: str, version: str,
                     settings: Settings = Depends(get_settings)):
    base = _safe_version_path(settings, dataset_id, version)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(base.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(base).as_posix())
    buf.seek(0)
    return StreamingResponse(
        buf, media_type="application/zip",
        headers={"Content-Disposition":
                 f'attachment; filename="{dataset_id}_{version}.zip"'},
    )


@router.get("/api/datasets/{dataset_id}/versions/{version}/files")
def version_file(dataset_id: str, version: str, rel: str = "",
                 settings: Settings = Depends(get_settings)):
    target = _safe_version_path(settings, dataset_id, version, rel)
    if not target.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(str(target))


@router.post("/api/datasets/{dataset_id}/versions/{version}/open-folder")
def open_folder(dataset_id: str, version: str,
                settings: Settings = Depends(get_settings)):
    base = _safe_version_path(settings, dataset_id, version)
    if sys.platform.startswith("win"):
        subprocess.Popen(["explorer", str(base)])  # noqa: S603
        return {"opened": str(base)}
    return {"opened": str(base), "detail": "explorer launch is Windows-only"}


