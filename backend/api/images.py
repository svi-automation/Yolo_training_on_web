"""
Images API — Upload and manage images per project
"""
import io
import json
import os
import posixpath
import re
import shutil
import zipfile
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from PIL import Image as PILImage
from loguru import logger

from core import pi_sftp
from core.config import settings
from core.database import get_session, ImageRecord, Project
from core.paths import resolve_dir

router = APIRouter()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _json_has_shapes(jp: str) -> bool:
    """True only if the LabelMe json exists AND holds at least one shape.

    An empty-shapes json ({"shapes": []}) is written the moment an image is
    opened in the annotator, so treating mere file existence as "annotated"
    marks every opened-but-unlabeled image as done — hiding it from the
    "New" filter. The annotated flag must track real shapes, not the file."""
    try:
        with open(jp, encoding="utf-8") as f:
            return bool(json.load(f).get("shapes"))
    except (OSError, ValueError):
        return False


# Windows Explorer "Copy" suffixes: "name - Copy", "name - Copy (2)".
_COPY_SUFFIX = re.compile(r"\s*-\s*Copy(\s*\(\d+\))?$", re.IGNORECASE)


def _unique_path(directory: str, filename: str, ann_dir: str | None = None) -> str:
    """Return a non-colliding path in directory for filename.

    Strips Windows "- Copy" suffixes, then if the name is taken appends
    _2, _3, ... before the extension until free (img.jpg -> img_2.jpg).
    So "1 - Copy.jpg" lands as "1_2.jpg" when "1.jpg" already exists —
    clean, deterministic, and never silently overwrites.

    When ann_dir is given, a candidate is also rejected if a stale
    "{stem}.json" already sits there — e.g. left behind by a since-deleted
    image with the same filename. Without this check, a brand-new upload
    that happens to reuse an old filename would silently inherit that old
    annotation and show up as already-labeled."""
    base, ext = os.path.splitext(filename)
    base = _COPY_SUFFIX.sub("", base).strip() or base

    def _stale_json(stem: str) -> bool:
        return bool(ann_dir) and os.path.isfile(os.path.join(ann_dir, f"{stem}.json"))

    stem = base
    candidate = os.path.join(directory, stem + ext)
    i = 2
    while os.path.exists(candidate) or _stale_json(stem):
        stem = f"{base}_{i}"
        candidate = os.path.join(directory, stem + ext)
        i += 1
    return candidate


class ImageResponse(BaseModel):
    id: int
    filename: str
    filepath: str
    width: int
    height: int
    annotated: bool
    annotation_path: str | None
    created_at: Optional[datetime] = None
    mtime: int = 0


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
    project_img_dir = resolve_dir(settings.images_dir, project_id, project.name, create=True)
    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)

    saved = []
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            logger.warning(f"Skipped {file.filename}: unsupported format")
            continue

        dest = _unique_path(project_img_dir, file.filename, ann_dir=ann_dir)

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
        annotated=r.annotated, annotation_path=r.annotation_path,
        created_at=r.created_at,
    ) for r in saved]


@router.get("/{project_id}", response_model=List[ImageResponse])
async def list_images(project_id: int, response: Response, reconcile: bool = False,
                      session: AsyncSession = Depends(get_session)):
    # This list changes on every upload/delete/annotate. Without an explicit directive
    # the browser may heuristically cache it and show a stale list — e.g. a just-deleted
    # image reappearing when the annotator re-fetches.
    response.headers["Cache-Control"] = "no-store"
    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    records = result.scalars().all()

    # Fast path (default): trust the DB, do ZERO filesystem stats. The reconcile below stats
    # every image ~4× (exists + annotation read + getmtime) — tens of thousands of syscalls
    # over a mounted volume for a project with thousands of images, which is exactly the
    # "loads slowly" symptom. The annotated flag is kept current whenever annotations are
    # saved through the API, and serve_thumb regenerates a stale thumbnail on its own. Only
    # self-heal after EXTERNAL edits (LabelMe / manual deletes) when asked: ?reconcile=true.
    if not reconcile:
        return [ImageResponse(
            id=r.id, filename=r.filename, filepath=r.filepath,
            width=r.width, height=r.height,
            annotated=r.annotated, annotation_path=r.annotation_path,
            created_at=r.created_at,
            mtime=int(r.created_at.timestamp()) if r.created_at else 0,
        ) for r in records]

    # Reconcile DB with disk so the page self-heals after LabelMe deletes a file
    # or its annotation: drop records whose image is gone, refresh annotated flag.
    ann_dir = resolve_dir(settings.annotations_dir, project_id)
    thumb_dir = os.path.join(settings.images_dir, "_thumbs")
    kept = []
    changed = False
    for r in records:
        if not os.path.exists(r.filepath):
            await session.delete(r)
            tp = os.path.join(thumb_dir, f"{r.id}.jpg")
            try:
                if os.path.isfile(tp):
                    os.remove(tp)
            except OSError:
                pass
            changed = True
            continue
        stem = os.path.splitext(r.filename)[0]
        jp = os.path.join(ann_dir, f"{stem}.json")
        has_ann = _json_has_shapes(jp)
        if bool(r.annotated) != has_ann:
            r.annotated = has_ann
            r.annotation_path = jp if has_ann else None
            session.add(r)
            changed = True
        kept.append(r)
    if changed:
        try:
            await session.commit()
        except Exception as e:
            await session.rollback()
            logger.warning(f"list_images reconcile commit failed: {e}")

    return [ImageResponse(
        id=r.id, filename=r.filename, filepath=r.filepath,
        width=r.width, height=r.height,
        annotated=r.annotated, annotation_path=r.annotation_path,
        created_at=r.created_at,
        mtime=int(os.path.getmtime(r.filepath)) if os.path.exists(r.filepath) else 0,
    ) for r in kept]


@router.get("/file/{image_id}")
async def serve_image(image_id: int, session: AsyncSession = Depends(get_session)):
    from fastapi.responses import FileResponse
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    if not os.path.exists(record.filepath):
        raise HTTPException(status_code=404, detail="File not found on disk")
    return FileResponse(record.filepath)


async def _import_missing_from_disk(project: Project, session: AsyncSession) -> int:
    """Add ImageRecords for image files on disk that the DB has no row for yet.

    Restores images that vanished from a project's page because their DB rows were dropped
    (e.g. by the old list_images reconcile running against un-migrated Windows paths), or
    files dropped into the folder by hand. Existing rows (matched by filename) are left
    untouched — nothing is re-imported. Annotation state is taken from the matching
    annotations/<stem>.json.
    """
    img_dir = resolve_dir(settings.images_dir, project.id, project.name)
    ann_dir = resolve_dir(settings.annotations_dir, project.id, project.name)
    if not os.path.isdir(img_dir):
        return 0
    existing = {r.filename for r in (await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project.id))).scalars().all()}
    added = 0
    for fn in sorted(os.listdir(img_dir)):
        if fn in existing or os.path.splitext(fn)[1].lower() not in ALLOWED_EXTENSIONS:
            continue
        fp = os.path.join(img_dir, fn)
        if not os.path.isfile(fp):
            continue
        try:
            with PILImage.open(fp) as im:
                w, h = im.size
        except Exception:
            w, h = 0, 0
        stem = os.path.splitext(fn)[0]
        jp = os.path.join(ann_dir, f"{stem}.json")
        has = _json_has_shapes(jp)
        session.add(ImageRecord(project_id=project.id, filename=fn, filepath=fp,
                                width=w, height=h, annotated=has,
                                annotation_path=jp if has else None))
        added += 1
    if added:
        await session.commit()
    return added


@router.post("/{project_id}/sync-disk")
async def sync_disk(project_id: int, session: AsyncSession = Depends(get_session)):
    """Import images sitting in THIS project's folder that the DB is missing (skip existing)."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    added = await _import_missing_from_disk(project, session)
    return {"project_id": project_id, "added": added}


@router.get("/{project_id}/sync-stream")
async def sync_stream(project_id: int, session: AsyncSession = Depends(get_session)):
    """Scan a project's folder and import missing images, streaming 0-100% progress (SSE).

    Emits `data: {progress, added}` lines while it works and a final
    `data: {done, progress:100, added, images, annotated}` summary. Existing rows (by
    filename) are skipped, so re-running only ever adds what is genuinely new.
    """
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    img_dir = resolve_dir(settings.images_dir, project.id, project.name)
    ann_dir = resolve_dir(settings.annotations_dir, project.id, project.name)

    async def gen():
        existing = {r.filename for r in (await session.execute(
            select(ImageRecord).where(ImageRecord.project_id == project.id))).scalars().all()}
        files = ([f for f in sorted(os.listdir(img_dir))
                  if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS]
                 if os.path.isdir(img_dir) else [])
        total = len(files)
        added = 0
        for i, fn in enumerate(files):
            if fn not in existing:
                fp = os.path.join(img_dir, fn)
                if os.path.isfile(fp):
                    try:
                        with PILImage.open(fp) as im:
                            w, h = im.size
                    except Exception:
                        w, h = 0, 0
                    stem = os.path.splitext(fn)[0]
                    jp = os.path.join(ann_dir, f"{stem}.json")
                    has = _json_has_shapes(jp)
                    session.add(ImageRecord(project_id=project.id, filename=fn, filepath=fp,
                                            width=w, height=h, annotated=has,
                                            annotation_path=jp if has else None))
                    added += 1
                    if added % 50 == 0:
                        await session.commit()
            if total and (i % 15 == 0 or i == total - 1):
                pct = int((i + 1) / total * 100)
                yield f"data: {json.dumps({'progress': pct, 'added': added})}\n\n"
        await session.commit()
        img_total = len(existing) + added
        ann_total = (await session.execute(
            select(func.count()).select_from(ImageRecord)
            .where(ImageRecord.project_id == project.id, ImageRecord.annotated == True)  # noqa: E712
        )).scalar() or 0
        yield ("data: " + json.dumps({"done": True, "progress": 100, "added": added,
                                       "images": img_total, "annotated": int(ann_total)}) + "\n\n")

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/sync-all-disk")
async def sync_all_disk(session: AsyncSession = Depends(get_session)):
    """Scan EVERY project's folder and import images missing from the DB. Existing rows kept."""
    projects = (await session.execute(select(Project))).scalars().all()
    per_project, total = {}, 0
    for p in projects:
        n = await _import_missing_from_disk(p, session)
        if n:
            per_project[p.name] = n
            total += n
    logger.info(f"sync-all-disk: imported {total} missing image(s) across {len(per_project)} project(s)")
    return {"total_added": total, "per_project": per_project}


_THUMB_SIZE = (160, 160)
_THUMB_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "images", "_thumbs")
from concurrent.futures import ThreadPoolExecutor as _ThumbPoolExecutor
_THUMB_POOL = _ThumbPoolExecutor(max_workers=4, thread_name_prefix="vf-thumb")


def _thumb_path(image_id: int) -> str:
    return os.path.join(_THUMB_DIR, f"{image_id}.jpg")


def _make_thumb(src: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f"{dest}.{os.getpid()}.{id(src)}.tmp"
    try:
        with PILImage.open(src) as img:
            img = img.convert("RGB")
            img.thumbnail(_THUMB_SIZE, PILImage.LANCZOS)
            img.save(tmp, "JPEG", quality=72, optimize=True)
        os.replace(tmp, dest)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


@router.get("/thumb/{image_id}")
async def serve_thumb(image_id: int, session: AsyncSession = Depends(get_session)):
    """Return a 160×160 JPEG thumbnail, generated on first request and cached on disk."""
    import asyncio
    from fastapi.responses import FileResponse
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    if not os.path.exists(record.filepath):
        raise HTTPException(status_code=404, detail="File not found on disk")

    thumb = _thumb_path(image_id)
    try:
        stale = (
            not os.path.exists(thumb)
            or os.path.getmtime(record.filepath) > os.path.getmtime(thumb)
        )
    except OSError:
        stale = True
    if stale:
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(_THUMB_POOL, _make_thumb, record.filepath, thumb)
        except Exception as e:
            logger.warning(f"Thumb generation failed for {image_id}: {e}")
            return FileResponse(record.filepath)

    return FileResponse(
        thumb,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache"},
    )


def _remove_image_and_annotation(record: ImageRecord) -> None:
    """Remove the image file, its sibling LabelMe JSON, and cached thumbnail (best-effort)."""
    if record.filepath and os.path.exists(record.filepath):
        try:
            os.remove(record.filepath)
        except OSError as e:
            logger.warning(f"Could not remove image {record.filepath}: {e}")
    ann_dir = resolve_dir(settings.annotations_dir, record.project_id)
    stem = os.path.splitext(record.filename)[0]
    json_path = os.path.join(ann_dir, f"{stem}.json")
    if os.path.exists(json_path):
        try:
            os.remove(json_path)
        except OSError as e:
            logger.warning(f"Could not remove annotation {json_path}: {e}")
    thumb_path = os.path.join(settings.images_dir, "_thumbs", f"{record.id}.jpg")
    if os.path.isfile(thumb_path):
        try:
            os.remove(thumb_path)
        except OSError as e:
            logger.warning(f"Could not remove thumbnail {thumb_path}: {e}")


@router.delete("/{image_id}", status_code=204)
async def delete_image(image_id: int, session: AsyncSession = Depends(get_session)):
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    _remove_image_and_annotation(record)
    await session.delete(record)
    await session.commit()


class BulkDeleteRequest(BaseModel):
    ids: List[int]


@router.post("/bulk-delete")
async def bulk_delete_images(
    req: BulkDeleteRequest,
    session: AsyncSession = Depends(get_session),
):
    """Delete many images in one request — one DB round-trip, one commit.

    Frontend should prefer this over firing N parallel DELETEs (which saturate
    the browser's connection pool and serialize against the same sqlite DB)."""
    if not req.ids:
        return {"deleted": 0}

    result = await session.execute(
        select(ImageRecord).where(ImageRecord.id.in_(req.ids))
    )
    records = result.scalars().all()

    for rec in records:
        _remove_image_and_annotation(rec)
        await session.delete(rec)
    await session.commit()

    logger.info(f"Bulk-deleted {len(records)}/{len(req.ids)} images")
    return {"deleted": len(records), "requested": len(req.ids)}


# ── Crop ─────────────────────────────────────────────────────────────────────

class CropRequest(BaseModel):
    x: int
    y: int
    width: int
    height: int


class CropResponse(BaseModel):
    count: int
    images: List[ImageResponse]


@router.post("/crop/{project_id}", response_model=CropResponse)
async def crop_project_images(
    project_id: int,
    req: CropRequest,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if req.width <= 0 or req.height <= 0:
        raise HTTPException(status_code=400, detail="Width and height must be positive")

    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    records = result.scalars().all()
    if not records:
        raise HTTPException(status_code=400, detail="No images in project to crop")

    updated: List[ImageRecord] = []
    for rec in records:
        if not os.path.exists(rec.filepath):
            continue
        try:
            pil_img = PILImage.open(rec.filepath).convert("RGB")
            W, H = pil_img.size
            x0 = max(0, req.x)
            y0 = max(0, req.y)
            x1 = min(x0 + req.width, W)
            y1 = min(y0 + req.height, H)
            if x1 <= x0 or y1 <= y0:
                logger.warning(f"Crop region out of bounds for {rec.filename}, skipping")
                continue
            pil_img.crop((x0, y0, x1, y1)).save(rec.filepath)
            rec.width = x1 - x0
            rec.height = y1 - y0
            session.add(rec)
            updated.append(rec)
        except Exception as e:
            logger.warning(f"Could not crop {rec.filepath}: {e}")

    await session.commit()
    for r in updated:
        await session.refresh(r)

    logger.info(
        f"Cropped {len(updated)} images in project {project_id} "
        f"to region ({req.x},{req.y},{req.width}x{req.height})"
    )
    return CropResponse(
        count=len(updated),
        images=[
            ImageResponse(
                id=r.id, filename=r.filename, filepath=r.filepath,
                width=r.width, height=r.height,
                annotated=r.annotated, annotation_path=r.annotation_path,
            )
            for r in updated
        ],
    )


# ── Resize ─────────────────────────────────────────────────────────────────────

class ResizeRequest(BaseModel):
    mode: str = "max_side"          # max_side | exact | scale
    max_side: int = 1280            # longest side (max_side mode)
    width: int = 0                  # exact mode
    height: int = 0                 # exact mode
    scale: float = 1.0              # scale mode (0.5 = half)
    only_if_larger: bool = True     # skip images already smaller (max_side/scale down)
    ids: Optional[List[int]] = None # None = all images in project


class ResizeResponse(BaseModel):
    resized: int
    skipped: int


def _scale_annotation_json(json_path: str, sx: float, sy: float,
                           new_w: int, new_h: int) -> None:
    """Scale every shape's points by (sx, sy) and fix image dimensions.

    Mask-type shapes keep their base64 bitmap unscaled (only the origin point is
    scaled) — rare in detection projects; rectangles/polygons scale exactly."""
    import json
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return
    for sh in data.get("shapes", []):
        pts = sh.get("points")
        if isinstance(pts, list):
            sh["points"] = [[round(x * sx, 2), round(y * sy, 2)] for x, y in pts]
    data["imageWidth"] = new_w
    data["imageHeight"] = new_h
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


@router.post("/resize/{project_id}", response_model=ResizeResponse)
async def resize_project_images(
    project_id: int,
    req: ResizeRequest,
    session: AsyncSession = Depends(get_session),
):
    """Bulk-resize project images and scale their annotations to match."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    q = select(ImageRecord).where(ImageRecord.project_id == project_id)
    if req.ids:
        q = q.where(ImageRecord.id.in_(req.ids))
    records = (await session.execute(q)).scalars().all()
    if not records:
        raise HTTPException(status_code=400, detail="No images to resize")

    ann_dir = resolve_dir(settings.annotations_dir, project_id)
    thumb_dir = os.path.join(settings.images_dir, "_thumbs")

    def _target(W: int, H: int):
        m = req.mode
        if m == "exact":
            if req.width <= 0 or req.height <= 0:
                return None
            return req.width, req.height
        if m == "scale":
            if req.scale <= 0:
                return None
            if req.only_if_larger and req.scale >= 1.0:
                return None
            return max(1, round(W * req.scale)), max(1, round(H * req.scale))
        # max_side (default)
        if req.max_side <= 0:
            return None
        longest = max(W, H)
        if req.only_if_larger and longest <= req.max_side:
            return None
        f = req.max_side / longest
        return max(1, round(W * f)), max(1, round(H * f))

    resized = skipped = 0
    for rec in records:
        if not rec.filepath or not os.path.exists(rec.filepath):
            skipped += 1
            continue
        try:
            img = PILImage.open(rec.filepath)
            W, H = img.size
            tgt = _target(W, H)
            if not tgt or tgt == (W, H):
                skipped += 1
                continue
            new_w, new_h = tgt
            fmt = img.format
            img = img.convert("RGB") if img.mode not in ("RGB", "L") else img
            img.resize((new_w, new_h), PILImage.LANCZOS).save(rec.filepath, format=fmt)

            # Scale the sibling annotation (if any) by the same factors.
            stem = os.path.splitext(rec.filename)[0]
            jp = os.path.join(ann_dir, f"{stem}.json")
            if os.path.isfile(jp):
                _scale_annotation_json(jp, new_w / W, new_h / H, new_w, new_h)

            rec.width, rec.height = new_w, new_h
            session.add(rec)

            # Drop cached thumbnail so it regenerates at the new size.
            t = os.path.join(thumb_dir, f"{rec.id}.jpg")
            if os.path.isfile(t):
                try:
                    os.remove(t)
                except OSError:
                    pass
            resized += 1
        except Exception as e:
            logger.warning(f"Resize failed for {rec.filepath}: {e}")
            skipped += 1

    await session.commit()
    logger.info(f"Resized {resized} images in project {project_id} "
                f"(mode={req.mode}), skipped {skipped}")
    return ResizeResponse(resized=resized, skipped=skipped)


# ── Pre-tiling ────────────────────────────────────────────────────────────────

class TileRequest(BaseModel):
    tile_size: int = 640
    overlap: float = 0.2
    keep_originals: bool = False
    output_prefix: str = ""


class TileResponse(BaseModel):
    original_count: int
    tile_count: int
    tiles: List[ImageResponse]


def _tile_starts(dim: int, tile_size: int, stride: int):
    if dim <= tile_size:
        return [0]
    positions = list(range(0, dim - tile_size, stride))
    positions.append(dim - tile_size)
    return sorted(set(positions))


@router.post("/tile/{project_id}", response_model=TileResponse)
async def tile_project_images(
    project_id: int,
    req: TileRequest,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    originals = result.scalars().all()
    if not originals:
        raise HTTPException(status_code=400, detail="No images in project to tile")

    project_img_dir = resolve_dir(settings.images_dir, project_id, project.name, create=True)
    stride = max(1, int(req.tile_size * (1 - req.overlap)))

    new_records: List[ImageRecord] = []

    for img_rec in originals:
        if not os.path.exists(img_rec.filepath):
            continue
        try:
            pil_img = PILImage.open(img_rec.filepath).convert("RGB")
            W, H = pil_img.size
        except Exception as e:
            logger.warning(f"Could not open {img_rec.filepath}: {e}")
            continue

        xs = _tile_starts(W, req.tile_size, stride)
        ys = _tile_starts(H, req.tile_size, stride)
        stem = os.path.splitext(img_rec.filename)[0]

        for row, y0 in enumerate(ys):
            for col, x0 in enumerate(xs):
                x1 = min(x0 + req.tile_size, W)
                y1 = min(y0 + req.tile_size, H)
                tile_name = f"{stem}_t{row}_{col}.jpg"
                tile_path = os.path.join(project_img_dir, tile_name)
                pil_img.crop((x0, y0, x1, y1)).save(tile_path, quality=95)
                tw, th = x1 - x0, y1 - y0
                rec = ImageRecord(
                    project_id=project_id,
                    filename=tile_name,
                    filepath=tile_path,
                    width=tw,
                    height=th,
                )
                session.add(rec)
                new_records.append(rec)

        if not req.keep_originals:
            if os.path.exists(img_rec.filepath):
                os.remove(img_rec.filepath)
            await session.delete(img_rec)

    await session.commit()
    for r in new_records:
        await session.refresh(r)

    logger.info(
        f"Tiled project {project_id}: {len(originals)} images → {len(new_records)} tiles "
        f"(tile_size={req.tile_size}, overlap={req.overlap}, keep_originals={req.keep_originals})"
    )
    return TileResponse(
        original_count=len(originals),
        tile_count=len(new_records),
        tiles=[
            ImageResponse(
                id=r.id, filename=r.filename, filepath=r.filepath,
                width=r.width, height=r.height,
                annotated=r.annotated, annotation_path=r.annotation_path,
            )
            for r in new_records
        ],
    )


# ── Staging ───────────────────────────────────────────────────────────────────
# Images are uploaded here first; user can crop / tile before transferring
# to the real project directory and creating DB records.

def _staging_dir(project_id: int) -> str:
    d = os.path.join(settings.images_dir, "_staging", str(project_id))
    os.makedirs(d, exist_ok=True)
    return d


class StagingFile(BaseModel):
    filename: str
    width: int
    height: int
    mtime: int = 0   # cache-buster: changes when the file is rotated/resized/cropped


class StagingListResponse(BaseModel):
    files: List[StagingFile]
    count: int


class StagingTileResult(BaseModel):
    original_count: int
    tile_count: int


class StagingCropRequest(BaseModel):
    x: int
    y: int
    width: int
    height: int
    keep_originals: bool = False
    output_suffix: str = "_crop"


class StagingCropResult(BaseModel):
    count: int


class ImportFilesRequest(BaseModel):
    paths: List[str]


@router.get("/browse-preview")
async def browse_preview(path: str, w: int = 0):
    """Serve an image that is NOT in the library yet, so it can be previewed before import.

    Listing arbitrary server folders is already possible (see /api/inference/browse), so
    handing back the pixels of a file the caller can already see the name of adds no reach —
    but the extension check stays, to keep this from becoming a general file-read endpoint.

    w>0 returns a downscaled JPEG. The capture folders hold 6 MB bitmaps; a grid of those at
    full size is unusable, and the thumbnail is the whole point of the picker.
    """
    from fastapi.responses import FileResponse, Response

    src = os.path.abspath(path)
    if os.path.splitext(src)[1].lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Not an image file")
    if not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="File not found")
    if w <= 0:
        return FileResponse(src)
    try:
        with PILImage.open(src) as img:
            img = img.convert("RGB")
            img.thumbnail((w, w))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=80)
        return Response(buf.getvalue(), media_type="image/jpeg")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")


@router.post("/import-files/{project_id}", response_model=List[ImageResponse])
async def import_files(project_id: int, req: ImportFilesRequest,
                       session: AsyncSession = Depends(get_session)):
    """Copy chosen files from a server folder into the project.

    Copies rather than moves: the source is the camera's own output directory, and emptying
    it as a side effect of importing would be a surprising thing for this button to do.
    """
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    img_dir = resolve_dir(settings.images_dir, project_id, project.name, create=True)
    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)

    saved: List[ImageRecord] = []
    skipped = 0
    for raw in req.paths:
        src = os.path.abspath((raw or "").strip().strip('"'))
        if not os.path.isfile(src) or os.path.splitext(src)[1].lower() not in ALLOWED_EXTENSIONS:
            skipped += 1
            continue
        dest = _unique_path(img_dir, os.path.basename(src), ann_dir=ann_dir)
        try:
            shutil.copy(src, dest)
        except OSError:
            skipped += 1
            continue
        saved.append(_add_record(session, project_id, dest))

    return await _finish_import(session, project_id, saved, skipped)


def _add_record(session: AsyncSession, project_id: int, dest: str) -> ImageRecord:
    try:
        with PILImage.open(dest) as im:
            w, h = im.size
    except Exception:
        w, h = 0, 0
    rec = ImageRecord(project_id=project_id, filename=os.path.basename(dest),
                      filepath=dest, width=w, height=h)
    session.add(rec)
    return rec


async def _finish_import(session: AsyncSession, project_id: int,
                         saved: List[ImageRecord], skipped: int) -> List[ImageResponse]:
    await session.commit()
    for r in saved:
        await session.refresh(r)
    logger.info(f"Imported {len(saved)} file(s) into project {project_id} "
                f"({skipped} skipped)")
    return [ImageResponse(
        id=r.id, filename=r.filename, filepath=r.filepath, width=r.width, height=r.height,
        annotated=r.annotated, annotation_path=r.annotation_path, created_at=r.created_at,
    ) for r in saved]


# ── Camera (Pi) over SFTP ─────────────────────────────────────────────────────
# Same picker flow as above, but the folder lives on the camera and is read over the
# project's SFTP settings instead of a mounted directory.

PI_THUMB_QUALITY = 90


async def _pi_cfg(session: AsyncSession, project_id: int):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    cfg = pi_sftp.load(project.pi_sftp)
    if not cfg["host"]:
        raise HTTPException(status_code=400,
                            detail="No camera configured — set it in Project Settings")
    return project, cfg


async def _pi_call(project_id: int, cfg: dict, fn):
    """Run fn(sftp) on the project's shared connection, off the event loop."""
    def run():
        with pi_sftp.pooled(project_id, cfg) as sftp:
            return fn(sftp)
    try:
        return await run_in_threadpool(run)
    except Exception as exc:
        code = 404 if isinstance(exc, FileNotFoundError) else 502
        raise HTTPException(status_code=code, detail=pi_sftp.explain(exc, cfg))


@router.get("/pi/browse/{project_id}")
async def pi_browse(project_id: int, path: str = "",
                    session: AsyncSession = Depends(get_session)):
    _, cfg = await _pi_cfg(session, project_id)
    return await _pi_call(project_id, cfg, lambda sftp: pi_sftp.listdir(sftp, path))


@router.get("/pi/file/{project_id}")
async def pi_file(project_id: int, path: str, w: int = 0, t: float = 0,
                  session: AsyncSession = Depends(get_session)):
    """One camera image; w>0 gives a JPEG thumbnail (the captures are multi-MB bitmaps).

    Thumbnails are cached on disk keyed by path + mtime (`t`): the SFTP link to the camera
    is only a few MB/s, so re-downloading a folder's worth every visit is the slow part.
    """
    if os.path.splitext(path)[1].lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Not an image file")
    _, cfg = await _pi_cfg(session, project_id)
    headers = {"Cache-Control": "private, max-age=300"}
    cached = None
    if w > 0:
        import hashlib
        key = hashlib.sha1(f"{cfg['host']}|{path}|{t}|{w}|{PI_THUMB_QUALITY}".encode()).hexdigest()
        cached = os.path.join(_THUMB_DIR, "pi", f"{key}.jpg")
        if os.path.isfile(cached):
            return FileResponse(cached, media_type="image/jpeg", headers=headers)

    def fetch(sftp):
        if w > 0:
            data = pi_sftp.remote_thumb(sftp, path, w, PI_THUMB_QUALITY)
            if data:
                return data
        # Full file: requested as-is, or the camera could not make the thumbnail itself.
        buf = io.BytesIO()
        sftp.getfo(path, buf)
        if w <= 0:
            return buf.getvalue()
        buf.seek(0)
        # Decoding happens here, in the worker thread — on the event loop it would
        # serialise every thumbnail in the grid.
        try:
            with PILImage.open(buf) as img:
                img = img.convert("RGB")
                img.thumbnail((w, w))
                out = io.BytesIO()
                img.save(out, "JPEG", quality=PI_THUMB_QUALITY)
        except Exception as exc:
            raise ValueError(f"Could not read image: {exc}")
        return out.getvalue()

    data = await _pi_call(project_id, cfg, fetch)
    if cached:
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        with open(cached, "wb") as fh:
            fh.write(data)
        return Response(data, media_type="image/jpeg", headers=headers)
    import mimetypes
    return Response(data, headers=headers,
                    media_type=mimetypes.guess_type(path)[0] or "application/octet-stream")


@router.post("/pi/import/{project_id}", response_model=List[ImageResponse])
async def pi_import(project_id: int, req: ImportFilesRequest,
                    session: AsyncSession = Depends(get_session)):
    """Download chosen camera images into the project. The camera's copies are left alone."""
    project, cfg = await _pi_cfg(session, project_id)
    img_dir = resolve_dir(settings.images_dir, project_id, project.name, create=True)
    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)
    paths = [p for p in req.paths
             if os.path.splitext(p)[1].lower() in ALLOWED_EXTENSIONS]
    skipped = len(req.paths) - len(paths)

    def download(sftp):
        done, failed = [], 0
        for p in paths:
            dest = _unique_path(img_dir, posixpath.basename(p), ann_dir=ann_dir)
            try:
                sftp.get(p, dest)
                done.append(dest)
            except (IOError, OSError) as exc:
                logger.warning(f"Pi import: {p}: {exc}")
                failed += 1
                if os.path.exists(dest):
                    os.remove(dest)
        return done, failed

    done, failed = await _pi_call(project_id, cfg, download)
    saved = [_add_record(session, project_id, d) for d in done]
    return await _finish_import(session, project_id, saved, skipped + failed)


@router.post("/staging/upload/{project_id}", response_model=StagingListResponse)
async def staging_upload(
    project_id: int,
    files: List[UploadFile] = File(...),
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    saved: List[StagingFile] = []
    for file in files:
        # A folder upload sends webkitRelativePath as the filename ("OK/img.jpg"); flatten
        # to the basename so we never try to write into a non-existent sub-directory.
        name = (file.filename or "").replace("\\", "/").split("/")[-1]
        ext = os.path.splitext(name)[1].lower()
        if not name or ext not in ALLOWED_EXTENSIONS:
            continue
        dest = _unique_path(d, name)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        try:
            with PILImage.open(dest) as img:
                w, h = img.size
        except Exception:
            w, h = 0, 0
        saved.append(StagingFile(filename=os.path.basename(dest), width=w, height=h))

    logger.info(f"Staged {len(saved)} files for project {project_id}")
    return StagingListResponse(files=saved, count=len(saved))


class StagingFoldersRequest(BaseModel):
    folders: List[str]
    recursive: bool = False


class StagingFoldersResult(BaseModel):
    count: int
    skipped: int
    folders: int


@router.post("/staging/add-folders/{project_id}", response_model=StagingFoldersResult)
async def staging_add_folders(
    project_id: int,
    req: StagingFoldersRequest,
    session: AsyncSession = Depends(get_session),
):
    """Copy images from one or more server-side folders into the staging area."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    added = skipped = 0
    used_folders = 0

    for raw in req.folders:
        folder = os.path.abspath(raw.strip().strip('"'))
        if not os.path.isdir(folder):
            skipped += 1
            continue
        used_folders += 1

        if req.recursive:
            files = []
            for root, _dirs, fnames in os.walk(folder):
                # skip our own staging tree to avoid recursive self-copy
                if os.path.abspath(root).startswith(os.path.abspath(d)):
                    continue
                for fn in fnames:
                    files.append(os.path.join(root, fn))
        else:
            files = [os.path.join(folder, fn) for fn in os.listdir(folder)]

        for src in sorted(files):
            if not os.path.isfile(src):
                continue
            if os.path.splitext(src)[1].lower() not in ALLOWED_EXTENSIONS:
                continue
            dest = _unique_path(d, os.path.basename(src))
            try:
                shutil.copy(src, dest)  # fresh mtime for thumbnail cache
                added += 1
            except OSError:
                skipped += 1

    logger.info(f"Staged {added} images from {used_folders} folder(s) for project {project_id}")
    return StagingFoldersResult(count=added, skipped=skipped, folders=used_folders)


@router.get("/staging/list/{project_id}", response_model=StagingListResponse)
async def staging_list(project_id: int, session: AsyncSession = Depends(get_session)):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    files: List[StagingFile] = []
    for fname in sorted(os.listdir(d)):
        fpath = os.path.join(d, fname)
        if os.path.splitext(fname)[1].lower() not in ALLOWED_EXTENSIONS:
            continue
        try:
            with PILImage.open(fpath) as img:
                w, h = img.size
        except Exception:
            w, h = 0, 0
        mt = int(os.path.getmtime(fpath)) if os.path.exists(fpath) else 0
        files.append(StagingFile(filename=fname, width=w, height=h, mtime=mt))

    return StagingListResponse(files=files, count=len(files))


@router.get("/staging/file/{project_id}/{filename}")
async def staging_serve_file(project_id: int, filename: str):
    from fastapi.responses import FileResponse
    safe = os.path.basename(filename)
    fpath = os.path.join(_staging_dir(project_id), safe)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="Staged file not found")
    return FileResponse(fpath)


@router.delete("/staging/file/{project_id}/{filename}", status_code=204)
async def staging_delete_file(
    project_id: int,
    filename: str,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    safe = os.path.basename(filename)
    fpath = os.path.join(_staging_dir(project_id), safe)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="Staged file not found")
    os.remove(fpath)
    logger.info(f"Deleted staged file {safe} from project {project_id}")


@router.get("/staging/download/{project_id}")
async def staging_download_zip(
    project_id: int,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    fnames = sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS)
    if not fnames:
        raise HTTPException(status_code=400, detail="No staged files to download")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in fnames:
            zf.write(os.path.join(d, fname), fname)
    buf.seek(0)

    zip_name = f"staging_project_{project_id}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
    )


@router.post("/staging/crop/{project_id}", response_model=StagingCropResult)
async def staging_crop(
    project_id: int,
    req: StagingCropRequest,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if req.width <= 0 or req.height <= 0:
        raise HTTPException(status_code=400, detail="Width and height must be positive")

    suffix = req.output_suffix.strip() or "_crop"

    d = _staging_dir(project_id)
    count = 0
    for fname in sorted(os.listdir(d)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            continue
        fpath = os.path.join(d, fname)
        try:
            pil_img = PILImage.open(fpath).convert("RGB")
            W, H = pil_img.size
            x0, y0 = max(0, req.x), max(0, req.y)
            x1, y1 = min(x0 + req.width, W), min(y0 + req.height, H)
            if x1 <= x0 or y1 <= y0:
                continue
            cropped = pil_img.crop((x0, y0, x1, y1))
            if req.keep_originals:
                stem = os.path.splitext(fname)[0]
                out_path = os.path.join(d, f"{stem}{suffix}.jpg")
                cropped.save(out_path, quality=95)
            else:
                cropped.save(fpath)
            count += 1
        except Exception as e:
            logger.warning(f"Staging crop failed for {fname}: {e}")

    logger.info(f"Cropped {count} staged images for project {project_id} (keep_originals={req.keep_originals})")
    return StagingCropResult(count=count)


class StagingRotateRequest(BaseModel):
    angle: int = 90  # 90 | 180 | 270


class StagingRotateResult(BaseModel):
    count: int


@router.post("/staging/rotate/{project_id}", response_model=StagingRotateResult)
async def staging_rotate(
    project_id: int,
    req: StagingRotateRequest,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if req.angle not in (90, 180, 270):
        raise HTTPException(status_code=400, detail="Angle must be 90, 180, or 270")

    d = _staging_dir(project_id)
    count = 0
    for fname in sorted(os.listdir(d)):
        if os.path.splitext(fname)[1].lower() not in ALLOWED_EXTENSIONS:
            continue
        fpath = os.path.join(d, fname)
        try:
            with PILImage.open(fpath) as img:
                rotated = img.rotate(-req.angle, expand=True)
                rotated.save(fpath)
            count += 1
        except Exception as e:
            logger.warning(f"Staging rotate failed for {fname}: {e}")

    logger.info(f"Rotated {count} staged images {req.angle}° for project {project_id}")
    return StagingRotateResult(count=count)


class StagingResizeResult(BaseModel):
    resized: int
    skipped: int


@router.post("/staging/resize/{project_id}", response_model=StagingResizeResult)
async def staging_resize(
    project_id: int,
    req: ResizeRequest,
    session: AsyncSession = Depends(get_session),
):
    """Resize staged images before they are transferred into the project.

    Staged images have no annotations yet, so there is nothing to rescale."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    def _target(W: int, H: int):
        if req.mode == "exact":
            if req.width <= 0 or req.height <= 0:
                return None
            return req.width, req.height
        if req.mode == "scale":
            if req.scale <= 0 or (req.only_if_larger and req.scale >= 1.0):
                return None
            return max(1, round(W * req.scale)), max(1, round(H * req.scale))
        if req.max_side <= 0:
            return None
        longest = max(W, H)
        if req.only_if_larger and longest <= req.max_side:
            return None
        f = req.max_side / longest
        return max(1, round(W * f)), max(1, round(H * f))

    d = _staging_dir(project_id)
    resized = skipped = 0
    for fname in sorted(os.listdir(d)):
        if os.path.splitext(fname)[1].lower() not in ALLOWED_EXTENSIONS:
            continue
        fpath = os.path.join(d, fname)
        try:
            with PILImage.open(fpath) as img:
                W, H = img.size
                fmt = img.format
                tgt = _target(W, H)
                if not tgt or tgt == (W, H):
                    skipped += 1
                    continue
                out = img.convert("RGB") if img.mode not in ("RGB", "L") else img.copy()
                out.resize(tgt, PILImage.LANCZOS).save(fpath, format=fmt)
            resized += 1
        except Exception as e:
            logger.warning(f"Staging resize failed for {fname}: {e}")
            skipped += 1

    logger.info(f"Staging resize: {resized} resized, {skipped} skipped "
                f"(mode={req.mode}) for project {project_id}")
    return StagingResizeResult(resized=resized, skipped=skipped)


@router.post("/staging/tile/{project_id}", response_model=StagingTileResult)
async def staging_tile(
    project_id: int,
    req: TileRequest,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    stride = max(1, int(req.tile_size * (1 - req.overlap)))
    originals = [f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS]
    tile_count = 0

    for fname in originals:
        fpath = os.path.join(d, fname)
        try:
            pil_img = PILImage.open(fpath).convert("RGB")
            W, H = pil_img.size
        except Exception as e:
            logger.warning(f"Staging tile: cannot open {fname}: {e}")
            continue

        stem = os.path.splitext(fname)[0]
        prefix = req.output_prefix.strip()
        out_stem = f"{prefix}_{stem}" if prefix else stem
        xs = _tile_starts(W, req.tile_size, stride)
        ys = _tile_starts(H, req.tile_size, stride)

        for row, y0 in enumerate(ys):
            for col, x0 in enumerate(xs):
                x1 = min(x0 + req.tile_size, W)
                y1 = min(y0 + req.tile_size, H)
                tile_path = os.path.join(d, f"{out_stem}_t{row}_{col}.jpg")
                pil_img.crop((x0, y0, x1, y1)).save(tile_path, quality=95)
                tile_count += 1

        if not req.keep_originals:
            os.remove(fpath)

    logger.info(f"Staged tiling project {project_id}: {len(originals)} → {tile_count} tiles")
    return StagingTileResult(original_count=len(originals), tile_count=tile_count)


@router.post("/staging/edit/{project_id}", response_model=StagingFile)
async def staging_edit(
    project_id: int,
    filename: str = Form(...),
    file: UploadFile = File(...),
    keep_original: bool = Form(False),
    session: AsyncSession = Depends(get_session),
):
    """Overwrite one staged image with a client-side edited (retouched) version.

    The browser composites the edit on a full-resolution canvas and posts the
    resulting image bytes here. Staged images have no DB row or annotation yet,
    so this is a plain file overwrite — nothing else to reconcile."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    # Path-traversal guard: the target must be a plain filename inside staging.
    safe = os.path.basename(filename)
    orig = os.path.join(d, safe)
    if not os.path.isfile(orig):
        raise HTTPException(status_code=404, detail="Staged file not found")

    stem, ext = os.path.splitext(safe)
    if ext.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image type")

    dest = _unique_path(d, f"{stem}_edit{ext}") if keep_original else orig
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        with PILImage.open(dest) as img:
            w, h = img.size
    except Exception:
        w, h = 0, 0

    logger.info(f"Edited staged image {safe} for project {project_id} "
                f"(keep_original={keep_original}) -> {os.path.basename(dest)}")
    return StagingFile(filename=os.path.basename(dest), width=w, height=h)


# RapidOCR (onnxruntime) — lazy singleton. This is NOT PaddleOCR, so it is safe
# to import in the FastAPI process (no paddle env poisoning); models load once on
# first use and are cached.
_RAPIDOCR = None


def _get_rapidocr():
    global _RAPIDOCR
    if _RAPIDOCR is None:
        from rapidocr_onnxruntime import RapidOCR  # imported lazily
        _RAPIDOCR = RapidOCR()
    return _RAPIDOCR


def _ocr_staged_file(path: str):
    """Run OCR on one image; return [{points:[[x,y]*4], text, score}]. Blocking."""
    import numpy as np
    import cv2
    ocr = _get_rapidocr()
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)  # unicode-safe
    if img is None:
        return []
    result, _ = ocr(img)
    boxes = []
    for box, text, score in (result or []):
        boxes.append({
            "points": [[int(round(float(x))), int(round(float(y)))] for x, y in box],
            "text": text,
            "score": round(float(score), 3),
        })
    return boxes


@router.post("/staging/ocr/{project_id}")
async def staging_ocr(
    project_id: int,
    filename: str = Form(...),
    session: AsyncSession = Depends(get_session),
):
    """Detect text boxes in one staged image (semi-auto edit: the client draws
    these boxes so the user can click the one to replace). Returns quad points in
    original image pixels. OCR runs in a threadpool so it never blocks the loop."""
    from starlette.concurrency import run_in_threadpool
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    safe = os.path.basename(filename)
    path = os.path.join(d, safe)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Staged file not found")

    try:
        boxes = await run_in_threadpool(_ocr_staged_file, path)
    except ImportError:
        raise HTTPException(status_code=503, detail="OCR engine (rapidocr_onnxruntime) not available")
    except Exception as e:
        logger.warning(f"Staging OCR failed for {safe}: {e}")
        raise HTTPException(status_code=500, detail=f"OCR failed: {e}")

    logger.info(f"Staging OCR {safe} (project {project_id}): {len(boxes)} boxes")
    return {"boxes": boxes, "count": len(boxes)}


# ── Realistic text replacement (inpaint old text + render matching new text) ──
# Component pad-printing (e.g. WIMA MKP2) is a bold, geometric sans — Arial Bold
# is the closest common match; the others let the user match different parts.
_FONT_CACHE: dict = {}
_WIN_FONTS = {
    "arial-bold": "arialbd.ttf",
    "arial-narrow-bold": "ARIALNB.TTF",
    "bahnschrift": "bahnschrift.ttf",
    "arial-black": "ariblk.ttf",
    "impact": "impact.ttf",
    "arial": "arial.ttf",
}


def _resolve_font(name: str) -> str:
    """Return a TrueType path for a font key. Prefers the matching Windows font,
    falls back to matplotlib's bundled DejaVu (also present in the frozen build)."""
    name = (name or "arial-bold").lower()
    if name in _FONT_CACHE:
        return _FONT_CACHE[name]
    path = ""
    fn = _WIN_FONTS.get(name)
    if fn:
        cand = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", fn)
        if os.path.isfile(cand):
            path = cand
    if not path:
        try:
            import matplotlib.font_manager as fm
            bold = name in ("arial-bold", "arial-black", "impact")
            path = fm.findfont(fm.FontProperties(family="DejaVu Sans",
                                                 weight="bold" if bold else "normal"))
        except Exception:
            path = ""
    _FONT_CACHE[name] = path
    return path


def _quad_metrics(quad):
    import math
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    w = math.hypot(x1 - x0, y1 - y0)      # top edge  (tl->tr)
    h = math.hypot(x3 - x0, y3 - y0)      # left edge (tl->bl)
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))  # screen CW (+), y is down
    cx = sum(p[0] for p in quad) / 4.0
    cy = sum(p[1] for p in quad) / 4.0
    return w, h, angle, cx, cy


def _alpha_paste(bg, fg_rgba, x0, y0):
    """Alpha-composite an RGBA overlay onto a BGR image at (x0,y0), clipped."""
    import numpy as np
    H, W = bg.shape[:2]
    fh, fw = fg_rgba.shape[:2]
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + fw), min(H, y0 + fh)
    if xb <= xa or yb <= ya:
        return bg
    fg = fg_rgba[ya - y0:yb - y0, xa - x0:xb - x0]
    alpha = fg[:, :, 3:4].astype(np.float32) / 255.0
    fg_bgr = fg[:, :, 2::-1].astype(np.float32)          # RGBA -> BGR
    roi = bg[ya:yb, xa:xb].astype(np.float32)
    bg[ya:yb, xa:xb] = (fg_bgr * alpha + roi * (1 - alpha)).astype("uint8")
    return bg


def _smart_replace_image(img, replacements, font_name="arial-bold"):
    """For each {quad, text}: inpaint the old glyphs away (seamless background)
    and render the new text in a real font, colour-matched to the old ink,
    rotated to the box angle and blurred to match the photo's softness."""
    import math
    import numpy as np
    import cv2
    from PIL import Image as _Img, ImageDraw, ImageFont

    H, W = img.shape[:2]
    fp = _resolve_font(font_name)

    for rep in replacements:
        quad = [[float(a), float(b)] for a, b in rep.get("quad", [])]
        if len(quad) != 4:
            continue
        text = str(rep.get("text", "")).strip()
        w, h, angle, cx, cy = _quad_metrics(quad)
        if w < 2 or h < 2:
            continue
        pts = np.array(quad, dtype=np.int32)

        # Ink colour = median of the darker (printed) pixels inside the box, BEFORE inpaint.
        mask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        ys, xs = np.where(mask > 0)
        ink_bgr = (25, 25, 25)
        if len(xs):
            region = img[ys, xs].astype(np.float32)
            lum = region @ np.array([0.114, 0.587, 0.299])
            dark = region[lum < np.median(lum) * 0.7]
            if len(dark) > 5:
                ink_bgr = tuple(int(v) for v in np.median(dark, axis=0))

        # Remove old text. Inpaint ONLY the dark glyph strokes, not the whole box —
        # inpainting a large rectangle whose border spans very different colours
        # (bright body vs dark component edges) makes TELEA smear a dark X across it.
        # Thin strokes reconstruct cleanly and leave the background untouched.
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inside = mask > 0
        thr = float(np.median(gray[inside])) * 0.72 if inside.any() else 0.0
        glyph = np.zeros((H, W), np.uint8)
        glyph[inside & (gray < thr)] = 255
        gd = max(1, int(round(h * 0.03)))       # cover anti-aliased glyph edges
        glyph = cv2.dilate(glyph, np.ones((3, 3), np.uint8), iterations=gd)
        img = cv2.inpaint(img, glyph, 3, cv2.INPAINT_TELEA)

        if not text:
            continue

        # Render new text tightly, then scale to fit the box. A small stroke widens
        # the glyphs to match the heavy ink spread of pad-printing.
        size = max(8, int(round(h * 0.9)))
        sw = max(0, int(round(size * 0.045)))
        font = ImageFont.truetype(fp, size) if fp else ImageFont.load_default()
        bb = font.getbbox(text, stroke_width=sw)
        tw = bb[2] - bb[0]
        if tw > w and tw > 0:                       # too wide -> shrink to box width
            size = max(6, int(size * (w * 0.98) / tw))
            sw = max(0, int(round(size * 0.045)))
            font = ImageFont.truetype(fp, size) if fp else ImageFont.load_default()
            bb = font.getbbox(text, stroke_width=sw)
            tw = bb[2] - bb[0]
        th = bb[3] - bb[1]
        pad = int(size * 0.35) + sw + 2
        ink_rgba = (ink_bgr[2], ink_bgr[1], ink_bgr[0], 255)      # BGR ink -> RGBA
        tlayer = _Img.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(tlayer).text(
            (pad - bb[0], pad - bb[1]), text, font=font, fill=ink_rgba,
            stroke_width=sw, stroke_fill=ink_rgba)
        tlayer = tlayer.rotate(-angle, expand=True, resample=_Img.BICUBIC)  # match box tilt

        tarr = np.array(tlayer)
        sigma = min(2.5, max(0.5, h * 0.02))         # blur so glyphs sit in a soft photo
        k = max(3, int(sigma * 4) | 1)
        tarr = cv2.GaussianBlur(tarr, (k, k), sigma)
        thh, tww = tarr.shape[:2]
        img = _alpha_paste(img, tarr, int(round(cx - tww / 2)), int(round(cy - thh / 2)))

    return img


@router.post("/staging/smart-replace/{project_id}")
async def staging_smart_replace(
    project_id: int,
    file: UploadFile = File(...),
    replacements: str = Form(...),
    font: str = Form("arial-bold"),
    session: AsyncSession = Depends(get_session),
):
    """Return a realistically edited image: old text inpainted out, new text drawn
    to match. The client posts the CURRENT canvas bitmap plus one or more
    {quad, text} replacements and swaps the returned image in as the new base, so
    edits stack. Nothing is written to staging until the normal Save."""
    import json
    from starlette.concurrency import run_in_threadpool
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        reps = json.loads(replacements)
        assert isinstance(reps, list)
    except Exception:
        raise HTTPException(status_code=400, detail="replacements must be a JSON list")

    data = await file.read()

    def _process(raw: bytes) -> bytes:
        import numpy as np
        import cv2
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("bad image")
        img = _smart_replace_image(img, reps, font)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise ValueError("encode failed")
        return buf.tobytes()

    try:
        out = await run_in_threadpool(_process, data)
    except Exception as e:
        logger.warning(f"Smart-replace failed (project {project_id}): {e}")
        raise HTTPException(status_code=500, detail=f"Smart replace failed: {e}")

    logger.info(f"Smart-replace applied {len(reps)} region(s) for project {project_id}")
    return StreamingResponse(io.BytesIO(out), media_type="image/png")


@router.post("/staging/transfer/{project_id}", response_model=List[ImageResponse])
async def staging_transfer(project_id: int, session: AsyncSession = Depends(get_session)):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    d = _staging_dir(project_id)
    fnames = sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS)
    if not fnames:
        raise HTTPException(status_code=400, detail="Staging area is empty")

    project_img_dir = resolve_dir(settings.images_dir, project_id, project.name, create=True)
    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)

    saved: List[ImageRecord] = []
    for fname in fnames:
        src = os.path.join(d, fname)
        dest = _unique_path(project_img_dir, fname, ann_dir=ann_dir)
        shutil.move(src, dest)
        try:
            with PILImage.open(dest) as img:
                w, h = img.size
        except Exception:
            w, h = 0, 0
        rec = ImageRecord(
            project_id=project_id,
            filename=os.path.basename(dest),
            filepath=dest,
            width=w,
            height=h,
        )
        session.add(rec)
        saved.append(rec)

    await session.commit()
    for r in saved:
        await session.refresh(r)

    logger.info(f"Transferred {len(saved)} staged images to project {project_id}")
    return [ImageResponse(
        id=r.id, filename=r.filename, filepath=r.filepath,
        width=r.width, height=r.height,
        annotated=r.annotated, annotation_path=r.annotation_path,
        created_at=r.created_at,
    ) for r in saved]


@router.delete("/staging/clear/{project_id}", status_code=204)
async def staging_clear(project_id: int, session: AsyncSession = Depends(get_session)):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    d = _staging_dir(project_id)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
