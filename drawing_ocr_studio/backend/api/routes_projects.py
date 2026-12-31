"""Project management endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database.models import Image, Project
from ..schemas.schemas import ProjectCreate, ProjectOut, ProjectUpdate
from .deps import get_db

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _project_out(project: Project) -> ProjectOut:
    images = project.images or []
    return ProjectOut(
        id=project.id,
        name=project.name,
        description=project.description or "",
        archived=project.archived,
        created_at=project.created_at,
        image_count=len(images),
        annotated_image_count=sum(
            1 for im in images if im.annotation_status in ("in_progress", "complete")
        ),
    )


@router.get("", response_model=list[ProjectOut])
def list_projects(include_archived: bool = False, db: Session = Depends(get_db)):
    stmt = select(Project)
    if not include_archived:
        stmt = stmt.where(Project.archived.is_(False))
    stmt = stmt.order_by(Project.created_at.desc())
    return [_project_out(p) for p in db.scalars(stmt).all()]


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)):
    project = Project(name=payload.name.strip(), description=payload.description)
    db.add(project)
    db.commit()
    db.refresh(project)
    return _project_out(project)


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    return _project_out(project)


@router.put("/{project_id}", response_model=ProjectOut)
def update_project(project_id: str, payload: ProjectUpdate, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if payload.name is not None:
        project.name = payload.name.strip()
    if payload.description is not None:
        project.description = payload.description
    if payload.archived is not None:
        project.archived = payload.archived
    db.commit()
    db.refresh(project)
    return _project_out(project)