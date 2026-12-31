"""Image upload / listing / file serving endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ..database.models import Image, Project
from ..schemas.schemas import ImageOut, ImageUpdate
from ..services import storage
from .deps import get_db, get_settings

router = APIRouter(tags=["images"])


def _image_out(image: Image) -> ImageOut:
    anns = image.annotations or []
    reviewed = sum(1 for a in anns if a.status in ("reviewed", "ignored", "rejected"))
    if image.transcription_complete:
        review_state = "transcription_complete"
    elif image.geometry_complete:
        review_state = "geometry_complete"
    elif anns:
        review_state = "in_progress"
    else:
        review_state = "not_started"
    return ImageOut(
        id=image.id,
        project_id=image.project_id,
        filename=image.filename,
        sha256=image.sha256,
        width=image.width,
        height=image.height,
        category=image.category,
        split=image.split,
        annotation_status=image.annotation_status,
        annotation_count=len(anns),
        reviewed_count=reviewed,
        geometry_complete=bool(image.geometry_complete),
        transcription_complete=bool(image.transcription_complete),
        review_state=review_state,
        created_at=image.created_at,
    )


@router.get("/api/projects/{project_id}/images", response_model=list[ImageOut])
def list_images(
    project_id: str,
    search: str = "",
    category: str = "",
    split: str = "",
    status: str = "",
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    stmt = select(Image).where(Image.project_id == project_id)
    if search:
        like = f"%{search}%"
        stmt = stmt.where(or_(Image.filename.ilike(like), Image.category.ilike(like)))
    if category:
        stmt = stmt.where(Image.category == category)
    if split:
        stmt = stmt.where(Image.split == split)
    if status:
        stmt = stmt.where(Image.annotation_status == status)
    stmt = stmt.order_by(Image.created_at)
    return [_image_out(im) for im in db.scalars(stmt).all()]


@router.post(
    "/api/projects/{project_id}/images", response_model=list[ImageOut], status_code=201
)
async def upload_images(
    project_id: str,
    files: list[UploadFile] = File(...),
    category: str = Query("", description="Optional default category for uploads"),
    db: Session = Depends(get_db),
    settings=Depends(get_settings),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if not files:
        raise HTTPException(400, "No files uploaded")
    images_dir = settings.images_dir(project_id)
    results: list[Image] = []
    errors: list[str] = []
    for upload in files:
        try:
            path, stored_name, sha256, width, height = storage.save_upload_stream(
                images_dir, upload.filename or "image.png", upload.file
            )
        except storage.StorageError as exc:
            errors.append(f"{upload.filename}: {exc}")
            continue
        image = Image(
            project_id=project_id,
            filename=storage.sanitize_filename(upload.filename or "image.png"),
            stored_path=str(path),
            sha256=sha256,
            width=width,
            height=height,
            category=category.strip(),
        )
        db.add(image)
        results.append(image)
    if results:
        db.commit()
        for image in results:
            db.refresh(image)
    if not results and errors:
        raise HTTPException(400, "; ".join(errors))
    return [_image_out(im) for im in results]


@router.get("/api/images/{image_id}", response_model=ImageOut)
def get_image(image_id: str, db: Session = Depends(get_db)):
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    return _image_out(image)


@router.put("/api/images/{image_id}", response_model=ImageOut)
def update_image(image_id: str, payload: ImageUpdate, db: Session = Depends(get_db)):
    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    if payload.category is not None:
        image.category = payload.category.strip()
    if payload.split is not None:
        image.split = payload.split
    db.commit()
    db.refresh(image)
    return _image_out(image)


@router.get("/api/images/{image_id}/file")
def get_image_file(image_id: str, db: Session = Depends(get_db)):
    """Serve the ORIGINAL image at original resolution (never modified)."""
    from pathlib import Path

    image = db.get(Image, image_id)
    if not image:
        raise HTTPException(404, "Image not found")
    path = Path(image.stored_path)
    if not path.exists():
        raise HTTPException(404, "Stored file missing on disk")
    return FileResponse(str(path), filename=image.filename)