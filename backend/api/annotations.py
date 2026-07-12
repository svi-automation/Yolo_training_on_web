"""
Annotations API — Launch LabelMe, sync JSON, convert to YOLO, paint mask
"""
import os
import sys
import subprocess
import json
import shutil
from typing import List
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, UploadFile, File
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.config import settings
from core.database import get_session, Project, ImageRecord
from services.labelme_service import sync_annotations_from_labelme
from services.converter import convert_project_to_yolo

router = APIRouter()


class ConvertRequest(BaseModel):
    project_id: int
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    task: str = "detect"
    apply_ignore: bool = True  # mask out __ignore__ regions in exported images


class ConvertResponse(BaseModel):
    dataset_yaml: str
    train_count: int
    val_count: int
    test_count: int
    labels: list


@router.post("/launch-labelme/{project_id}")
async def launch_labelme(project_id: int, session: AsyncSession = Depends(get_session)):
    """Launch LabelMe GUI for a project's image directory (server display required)."""
    headless = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    if not settings.labelme_launch_enabled or headless:
        raise HTTPException(
            status_code=400,
            detail="LabelMe cannot open a window on this server (headless/Docker). "
                   "Annotate on your own machine with LabelMe, then upload the JSON "
                   "files with the 'Upload LabelMe JSONs' button on the Annotate page.",
        )

    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    img_dir = os.path.join(settings.images_dir, str(project_id))
    ann_dir = os.path.join(settings.annotations_dir, str(project_id))
    os.makedirs(ann_dir, exist_ok=True)

    labels = json.loads(project.labels) if project.labels else []
    # Always include __ignore__ label for masking regions to exclude
    all_labels = labels + ["__ignore__"] if "__ignore__" not in labels else labels

    labelme_exe = os.path.join(os.path.dirname(sys.executable), "labelme.exe" if os.name == "nt" else "labelme")
    cmd = [labelme_exe, img_dir, "--output", ann_dir, "--autosave"]
    if all_labels:
        # Write a temp labels file
        labels_file = os.path.join(ann_dir, "_labels.txt")
        with open(labels_file, "w") as f:
            f.write("\n".join(all_labels))
        cmd += ["--labels", labels_file]

    try:
        subprocess.Popen(cmd)
        logger.info(f"LabelMe launched for project {project_id}")
        return {"status": "launched", "directory": img_dir}
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=f"LabelMe not found at {labelme_exe}. Please verify installation."
        )


@router.post("/upload/{project_id}")
async def upload_annotations(
    project_id: int,
    files: List[UploadFile] = File(...),
    session: AsyncSession = Depends(get_session),
):
    """Upload LabelMe JSON files (annotated on a client machine) and sync them."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    ann_dir = os.path.join(settings.annotations_dir, str(project_id))
    os.makedirs(ann_dir, exist_ok=True)

    uploaded = 0
    for file in files:
        name = os.path.basename(file.filename or "")
        # Skip non-JSON and internal files like _labels.txt
        if not name.endswith(".json") or name.startswith("_"):
            logger.warning(f"Skipped annotation upload {file.filename}: not a LabelMe JSON")
            continue
        content = await file.read()
        try:
            json.loads(content)
        except Exception:
            logger.warning(f"Skipped annotation upload {name}: invalid JSON")
            continue
        with open(os.path.join(ann_dir, name), "wb") as f:
            f.write(content)
        uploaded += 1

    synced = await sync_annotations_from_labelme(project_id, ann_dir, session)
    logger.info(f"Uploaded {uploaded} annotation file(s) to project {project_id}, synced {synced}")
    return {"uploaded": uploaded, "synced": synced}


@router.post("/sync/{project_id}")
async def sync_annotations(project_id: int, session: AsyncSession = Depends(get_session)):
    """Scan annotation directory and update DB records."""
    ann_dir = os.path.join(settings.annotations_dir, str(project_id))
    if not os.path.exists(ann_dir):
        return {"synced": 0}

    synced = await sync_annotations_from_labelme(project_id, ann_dir, session)
    return {"synced": synced}


@router.post("/convert", response_model=ConvertResponse)
async def convert_to_yolo(data: ConvertRequest, session: AsyncSession = Depends(get_session)):
    """Convert LabelMe JSON annotations to YOLO format dataset."""
    project = await session.get(Project, data.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    ann_dir = os.path.join(settings.annotations_dir, str(data.project_id))
    img_dir = os.path.join(settings.images_dir, str(data.project_id))
    dataset_dir = os.path.join(settings.datasets_dir, str(data.project_id))

    labels = json.loads(project.labels) if project.labels else []
    if not labels:
        raise HTTPException(status_code=400, detail="No labels defined for project")

    result = await convert_project_to_yolo(
        project_id=data.project_id,
        img_dir=img_dir,
        ann_dir=ann_dir,
        dataset_dir=dataset_dir,
        labels=labels,
        train_split=data.train_split,
        val_split=data.val_split,
        test_split=data.test_split,
        task=data.task,
        apply_ignore=data.apply_ignore,
    )
    return result


@router.get("/split-info/{project_id}")
async def get_split_info(project_id: int, session: AsyncSession = Depends(get_session)):
    """Return which images are in each split (train/val/test) for the current dataset."""
    dataset_dir = os.path.join(settings.datasets_dir, str(project_id))
    result = {"has_dataset": False, "train": [], "val": [], "test": []}

    # Map filename → image id from DB
    records = await session.execute(select(ImageRecord).where(ImageRecord.project_id == project_id))
    img_map = {r.filename: r.id for r in records.scalars().all()}

    for split in ("train", "val", "test"):
        split_img_dir = os.path.join(dataset_dir, "images", split)
        if os.path.isdir(split_img_dir):
            result["has_dataset"] = True
            for fn in sorted(os.listdir(split_img_dir)):
                full = os.path.join(split_img_dir, fn)
                if os.path.isfile(full):
                    result[split].append({"filename": fn, "id": img_map.get(fn)})

    return result


class MoveSplitRequest(BaseModel):
    project_id: int
    filename: str
    from_split: str
    to_split: str


@router.post("/move-split")
async def move_split(data: MoveSplitRequest):
    """Manually move an image (and its label) from one split to another."""
    dataset_dir = os.path.join(settings.datasets_dir, str(data.project_id))
    stem = os.path.splitext(data.filename)[0]

    for sub, name, ext in [("images", data.filename, None), ("labels", f"{stem}.txt", None)]:
        src = os.path.join(dataset_dir, sub, data.from_split, name or data.filename)
        dst_dir = os.path.join(dataset_dir, sub, data.to_split)
        dst = os.path.join(dst_dir, name or data.filename)
        os.makedirs(dst_dir, exist_ok=True)
        if os.path.exists(src):
            shutil.move(src, dst)

    return {"status": "ok"}


@router.get("/status/{project_id}")
async def annotation_status(project_id: int, session: AsyncSession = Depends(get_session)):
    """Get annotation progress for a project."""
    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    images = result.scalars().all()
    total = len(images)
    annotated = sum(1 for i in images if i.annotated)
    return {
        "total": total,
        "annotated": annotated,
        "remaining": total - annotated,
        "percent": round(annotated / total * 100, 1) if total else 0,
    }
