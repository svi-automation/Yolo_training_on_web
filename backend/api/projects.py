"""
Projects API — CRUD for annotation projects
"""
import json
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import get_session, Project, ImageRecord

router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────────────────────

class ProjectCreate(BaseModel):
    name: str
    description: str = ""
    labels: List[str] = []


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    labels: Optional[List[str]] = None
    status: Optional[str] = None


class ProjectResponse(BaseModel):
    id: int
    name: str
    description: str
    labels: List[str]
    status: str
    created_at: datetime
    image_count: int = 0
    annotated_count: int = 0


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[ProjectResponse])
async def list_projects(session: AsyncSession = Depends(get_session)):
    result = await session.execute(select(Project))
    projects = result.scalars().all()
    response = []
    for p in projects:
        imgs = await session.execute(select(ImageRecord).where(ImageRecord.project_id == p.id))
        all_imgs = imgs.scalars().all()
        response.append(ProjectResponse(
            id=p.id,
            name=p.name,
            description=p.description,
            labels=json.loads(p.labels) if p.labels else [],
            status=p.status,
            created_at=p.created_at,
            image_count=len(all_imgs),
            annotated_count=sum(1 for i in all_imgs if i.annotated),
        ))
    return response


@router.post("/", response_model=ProjectResponse, status_code=201)
async def create_project(data: ProjectCreate, session: AsyncSession = Depends(get_session)):
    project = Project(
        name=data.name,
        description=data.description,
        labels=json.dumps(data.labels),
    )
    session.add(project)
    await session.commit()
    await session.refresh(project)
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        labels=data.labels,
        status=project.status,
        created_at=project.created_at,
    )


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: int, session: AsyncSession = Depends(get_session)):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    imgs = await session.execute(select(ImageRecord).where(ImageRecord.project_id == project_id))
    all_imgs = imgs.scalars().all()
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        labels=json.loads(project.labels) if project.labels else [],
        status=project.status,
        created_at=project.created_at,
        image_count=len(all_imgs),
        annotated_count=sum(1 for i in all_imgs if i.annotated),
    )


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: int,
    data: ProjectUpdate,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if data.name is not None:
        project.name = data.name
    if data.description is not None:
        project.description = data.description
    if data.labels is not None:
        project.labels = json.dumps(data.labels)
    if data.status is not None:
        project.status = data.status
    project.updated_at = datetime.utcnow()
    session.add(project)
    await session.commit()
    await session.refresh(project)
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        labels=json.loads(project.labels) if project.labels else [],
        status=project.status,
        created_at=project.created_at,
    )


@router.delete("/{project_id}", status_code=204)
async def delete_project(project_id: int, session: AsyncSession = Depends(get_session)):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    await session.delete(project)
    await session.commit()
