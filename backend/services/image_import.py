"""
Shared image-import helpers — used by multipart upload and server-folder import.
"""
import os
import shutil
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession
from PIL import Image as PILImage
from loguru import logger

from core.config import settings
from core.database import ImageRecord

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def project_image_dir(project_id: int) -> str:
    path = os.path.join(settings.images_dir, str(project_id))
    os.makedirs(path, exist_ok=True)
    return path


def unique_dest(dest_dir: str, filename: str) -> str:
    """Destination path in dest_dir, hex-suffixed if the name is taken."""
    dest = os.path.join(dest_dir, filename)
    if os.path.exists(dest):
        base, ext = os.path.splitext(filename)
        dest = os.path.join(dest_dir, f"{base}_{os.urandom(3).hex()}{ext}")
    return dest


async def import_image_file(
    session: AsyncSession, project_id: int, src: Path
) -> ImageRecord | None:
    """Copy a server-side image into the project and register it.

    Returns the (uncommitted) ImageRecord, or None if the file was skipped.
    The caller is responsible for committing the session.
    """
    if src.suffix.lower() not in ALLOWED_EXTENSIONS or not src.is_file():
        logger.warning(f"Skipped {src}: unsupported format or not a file")
        return None

    dest = unique_dest(project_image_dir(project_id), src.name)
    shutil.copy2(src, dest)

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
    return record
