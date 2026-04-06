"""
Images API — Upload and manage images per project
"""
import os
import shutil
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from PIL import Image as PILImage
from loguru import logger

from core.config import settings
from core.database import get_session, ImageRecord, Project

router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


class ImageResponse(BaseModel):
    id: int
    filename: str
    filepath: str
    width: int
    height: int
    annotated: bool
    annotation_path: str | None


@router.post("/upload/{project_id}", response_model=List[ImageResponse])
async def upload_images(
    project_id: int,
    files: List[UploadFile] = File(...),
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Project-specific image dir
    project_img_dir = os.path.join(settings.images_dir, str(project_id))
    os.makedirs(project_img_dir, exist_ok=True)

    saved = []
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            logger.warning(f"Skipped {file.filename}: unsupported format")
            continue

        dest = os.path.join(project_img_dir, file.filename)
        # Avoid overwriting
        if os.path.exists(dest):
            base, e = os.path.splitext(file.filename)
            dest = os.path.join(project_img_dir, f"{base}_{os.urandom(3).hex()}{e}")

        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Get dimensions
        try:
            with PILImage.open(dest) as img:
                w, h = img.size
        except Exception:
            w, h = 0, 0

        record = ImageRecord(
            project_id=project_id,
            filename=os.path.basename(dest),
            filepath=dest,
            width=w,
            height=h,
        )
        session.add(record)
        saved.append(record)

    await session.commit()
    for r in saved:
        await session.refresh(r)

    logger.info(f"Uploaded {len(saved)} images to project {project_id}")
    return [ImageResponse(
        id=r.id, filename=r.filename, filepath=r.filepath,
        width=r.width, height=r.height,
        annotated=r.annotated, annotation_path=r.annotation_path
    ) for r in saved]


@router.get("/{project_id}", response_model=List[ImageResponse])
async def list_images(project_id: int, session: AsyncSession = Depends(get_session)):
    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    records = result.scalars().all()
    return [ImageResponse(
        id=r.id, filename=r.filename, filepath=r.filepath,
        width=r.width, height=r.height,
        annotated=r.annotated, annotation_path=r.annotation_path,
    ) for r in records]


@router.get("/file/{image_id}")
async def serve_image(image_id: int, session: AsyncSession = Depends(get_session)):
    from fastapi.responses import FileResponse
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    if not os.path.exists(record.filepath):
        raise HTTPException(status_code=404, detail="File not found on disk")
    return FileResponse(record.filepath)


@router.delete("/{image_id}", status_code=204)
async def delete_image(image_id: int, session: AsyncSession = Depends(get_session)):
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    if os.path.exists(record.filepath):
        os.remove(record.filepath)
    await session.delete(record)
    await session.commit()
