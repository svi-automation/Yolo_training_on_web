"""
Browse API — let clients browse a server-side folder (IMAGE_BROWSE_DIR)
and import selected images into a project by copying them.
"""
import io
import os
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from PIL import Image as PILImage
from loguru import logger

from core.config import settings
from core.database import get_session, Project
from services.image_import import ALLOWED_EXTENSIONS, import_image_file
from utils.file_utils import list_images as rglob_images

router = APIRouter()

MAX_IMPORT_FILES = 2000
THUMBNAIL_SIZE = 256


def browse_root() -> Path:
    if not settings.image_browse_dir:
        raise HTTPException(
            status_code=404,
            detail="Server folder browsing is not configured (set IMAGE_BROWSE_DIR)",
        )
    root = Path(settings.image_browse_dir).resolve()
    if not root.is_dir():
        raise HTTPException(status_code=500, detail=f"Browse root does not exist: {root}")
    return root


def inside_root(path: str, root: Path) -> bool:
    try:
        Path(path).resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        return False


def resolve_browse_path(rel: str) -> Path:
    """Resolve a client-supplied relative path inside the browse root.

    Rejects absolute paths, `..` components, and symlinks that escape the root.
    """
    root = browse_root()
    rel_p = Path(rel or ".")
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise HTTPException(status_code=403, detail="Invalid path")

    candidate = (root / rel_p).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=403, detail="Path escapes browse root")
    return candidate


class DirEntry(BaseModel):
    name: str
    image_count: int


class FileEntry(BaseModel):
    name: str
    rel_path: str
    size_bytes: int


class ListResponse(BaseModel):
    path: str
    parent: str | None
    dirs: List[DirEntry]
    images: List[FileEntry]


class ImportRequest(BaseModel):
    project_id: int
    paths: List[str]
    recursive: bool = False


@router.get("/status")
async def browse_status():
    enabled = bool(settings.image_browse_dir) and Path(settings.image_browse_dir).is_dir()
    return {
        "enabled": enabled,
        "root_name": Path(settings.image_browse_dir).name if enabled else None,
    }


@router.get("/list", response_model=ListResponse)
async def list_directory(path: str = ""):
    target = resolve_browse_path(path)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="Directory not found")

    rel = "" if path in ("", ".") else path.strip("/")
    root = browse_root()
    dirs, images = [], []
    with os.scandir(target) as entries:
        for entry in entries:
            if entry.name.startswith("."):
                continue
            # Hide symlinks pointing outside the sandbox
            if entry.is_symlink() and not inside_root(entry.path, root):
                continue
            if entry.is_dir():
                try:
                    with os.scandir(entry.path) as sub:
                        count = sum(
                            1 for s in sub
                            if s.is_file() and os.path.splitext(s.name)[1].lower() in ALLOWED_EXTENSIONS
                        )
                except PermissionError:
                    count = 0
                dirs.append(DirEntry(name=entry.name, image_count=count))
            elif entry.is_file() and os.path.splitext(entry.name)[1].lower() in ALLOWED_EXTENSIONS:
                images.append(FileEntry(
                    name=entry.name,
                    rel_path=f"{rel}/{entry.name}" if rel else entry.name,
                    size_bytes=entry.stat().st_size,
                ))

    dirs.sort(key=lambda d: d.name.lower())
    images.sort(key=lambda f: f.name.lower())
    parent = None if not rel else str(Path(rel).parent).replace("\\", "/")
    if parent == ".":
        parent = ""
    return ListResponse(path=rel, parent=parent, dirs=dirs, images=images)


@router.get("/thumbnail")
async def thumbnail(path: str):
    target = resolve_browse_path(path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    try:
        with PILImage.open(target) as img:
            img.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
    except Exception:
        raise HTTPException(status_code=415, detail="Cannot read image")
    return Response(
        content=buf.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "max-age=3600"},
    )


@router.post("/import")
async def import_from_server(
    req: ImportRequest,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, req.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Expand selections into a flat file list
    root = browse_root()
    files: List[Path] = []
    for rel in req.paths:
        target = resolve_browse_path(rel)
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            if req.recursive:
                files.extend(
                    p for p in rglob_images(str(target))
                    if p.is_file() and inside_root(str(p), root)
                )
            else:
                with os.scandir(target) as entries:
                    files.extend(
                        Path(e.path) for e in entries
                        if e.is_file()
                        and os.path.splitext(e.name)[1].lower() in ALLOWED_EXTENSIONS
                        and inside_root(e.path, root)
                    )
        if len(files) > MAX_IMPORT_FILES:
            raise HTTPException(
                status_code=413,
                detail=f"Too many files selected (max {MAX_IMPORT_FILES} per import)",
            )

    imported = []
    for src in files:
        record = await import_image_file(session, req.project_id, src)
        if record:
            imported.append(record)

    await session.commit()
    logger.info(f"Imported {len(imported)} images from server folder into project {req.project_id}")
    return {
        "imported": len(imported),
        "skipped": len(files) - len(imported),
    }
