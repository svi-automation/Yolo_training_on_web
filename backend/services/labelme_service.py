"""
LabelMe Service — Parse LabelMe JSON annotations and sync to database
"""
import os
import json
import glob
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.database import ImageRecord


async def sync_annotations_from_labelme(
    project_id: int,
    ann_dir: str,
    session: AsyncSession,
) -> int:
    """
    Scan ann_dir for LabelMe JSON files, match to ImageRecord rows, 
    and mark images as annotated.
    Returns count of newly synced images.
    """
    json_files = glob.glob(os.path.join(ann_dir, "**", "*.json"), recursive=True)
    synced = 0

    for jf in json_files:
        if os.path.basename(jf).startswith("_"):
            continue  # skip internal files like _labels.json
        try:
            with open(jf) as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Could not parse {jf}: {e}")
            continue

        # LabelMe stores the image filename in "imagePath"
        img_filename = os.path.basename(data.get("imagePath", ""))
        if not img_filename:
            continue

        result = await session.execute(
            select(ImageRecord).where(
                ImageRecord.project_id == project_id,
                ImageRecord.filename == img_filename,
            )
        )
        record = result.scalars().first()
        if record and not record.annotated:
            record.annotated = True
            record.annotation_path = jf
            session.add(record)
            synced += 1

    if synced > 0:
        await session.commit()
        logger.info(f"Synced {synced} annotations for project {project_id}")

    return synced


def parse_labelme_json(json_path: str) -> dict:
    """
    Parse a single LabelMe JSON file.
    Returns: { "shapes": [...], "imageWidth": int, "imageHeight": int }
    
    Each shape has:
        label: str
        points: [[x1,y1], [x2,y2], ...]  — polygon or rectangle points
        shape_type: "rectangle" | "polygon" | "circle" | "line"
    """
    with open(json_path) as f:
        data = json.load(f)

    shapes = []
    for s in data.get("shapes", []):
        shape = {
            "label": s["label"],
            "points": s["points"],
            "shape_type": s.get("shape_type", "polygon"),
        }
        # Preserve mask data for mask-type shapes
        if s.get("mask") is not None:
            shape["mask"] = s["mask"]
        shapes.append(shape)

    return {
        "image_path": data.get("imagePath", ""),
        "image_width": data.get("imageWidth", 0),
        "image_height": data.get("imageHeight", 0),
        "shapes": shapes,
    }
