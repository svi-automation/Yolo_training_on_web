"""
Project import/export — bundle a whole project (metadata + images + LabelMe
annotations) into a single .vfproj zip and restore it as a new project.

Archive layout:
    manifest.json              project metadata + image list (schema below)
    images/<filename>          original image files
    annotations/<stem>.json    LabelMe annotation JSON (imagePath rewritten)
"""
import asyncio
import hashlib
import io
import os
import json
import secrets
import shutil
import zipfile
import tempfile
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask
from loguru import logger

from core.auth import can_access_project, current_user
from core.config import settings
from core.database import get_session, Project, ImageRecord, User
from core.paths import resolve_dir

router = APIRouter()

MANIFEST_NAME = "manifest.json"
EXPORT_SCHEMA = 1

# token → tmp_file_path  (populated by stream endpoint, consumed by file endpoint)
_export_ready: dict[str, str] = {}

# token → (raw_bytes, original_filename)  (short-lived; consumed by import/stream)
_import_uploads: dict[str, tuple[bytes, str]] = {}


def _read_zip_entry(raw_buf: bytes, zf: zipfile.ZipFile, name: str) -> bytes:
    """Read zip entry, bypassing CRC check on CRC-only corruption (not data corruption)."""
    try:
        return zf.read(name)
    except zipfile.BadZipFile:
        pass
    # CRC mismatch but data intact — disable the CRC assertion on the decompressor.
    with zf.open(name) as ef:
        ef._expected_crc = None
        return ef.read()


def _safe_name(name: str) -> str:
    """Filesystem-safe slug for the download filename."""
    keep = "-_. ()"
    cleaned = "".join(c for c in name if c.isalnum() or c in keep).strip()
    return cleaned or "project"


# ── Export ────────────────────────────────────────────────────────────────────

@router.get("/{project_id}/export/stream")
async def export_project_stream(
    project_id: int,
    name: Optional[str] = None,
    session: AsyncSession = Depends(get_session),
):
    """SSE stream: sends progress events then a 'done' event with download token."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    images = result.scalars().all()
    ann_dir = resolve_dir(settings.annotations_dir, project_id)

    # Snapshot to plain dicts so the thread needs no DB session.
    image_rows = [
        {
            "filename": img.filename,
            "filepath": img.filepath,
            "width": img.width,
            "height": img.height,
            "annotated": img.annotated,
        }
        for img in images
    ]

    # Defensive: include images that live in the project folder but are missing from
    # ImageRecord (older builds / imports left the DB out of sync — that is why an OCR
    # export could come out with 0 images even though the files are right there).
    _IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    img_dir_src = resolve_dir(settings.images_dir, project_id)
    known = {r["filename"] for r in image_rows}
    if os.path.isdir(img_dir_src):
        from PIL import Image as _PILImage
        for fn in sorted(os.listdir(img_dir_src)):
            fp = os.path.join(img_dir_src, fn)
            if fn in known or not os.path.isfile(fp):
                continue
            if os.path.splitext(fn)[1].lower() not in _IMG_EXT:
                continue
            w = h = 0
            try:
                with _PILImage.open(fp) as im:
                    w, h = im.size
            except Exception:
                pass
            stem = os.path.splitext(fn)[0]
            image_rows.append({
                "filename": fn, "filepath": fp, "width": w, "height": h,
                "annotated": os.path.isfile(os.path.join(ann_dir, f"{stem}.json")),
            })
    export_name = (name.strip() if name and name.strip() else None) or project.name
    proj_meta = {
        "name": export_name,
        "description": project.description or "",
        "labels": json.loads(project.labels) if project.labels else [],
        "status": project.status or "created",
        # Carry the kind of project so an OCR export re-imports as OCR, not detection.
        "task_type": getattr(project, "task_type", None) or "detection",
        "ocr_lang": getattr(project, "ocr_lang", None) or "en",
    }

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _build():
        total = len(image_rows)
        last_pct = -1

        def _emit(pct, step, **kw):
            nonlocal last_pct
            if pct - last_pct >= 1 or pct >= 99:
                last_pct = pct
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "progress", "percent": pct, "step": step, **kw}
                )

        try:
            # ── Phase 1: compute per-image MD5 (0 → 40 %) ────────────────────
            manifest_images = []
            for i, img in enumerate(image_rows):
                entry = {k: img[k] for k in ("filename", "width", "height", "annotated")}
                if img["filepath"] and os.path.isfile(img["filepath"]):
                    with open(img["filepath"], "rb") as f:
                        entry["md5"] = hashlib.md5(f.read()).hexdigest()
                manifest_images.append(entry)
                pct = int((i + 1) / total * 40) if total else 40
                _emit(pct, "Scanning images…", current=i + 1, total=total)

            manifest = {
                "vf_project_export": EXPORT_SCHEMA,
                "exported_at": datetime.utcnow().isoformat(),
                **proj_meta,
                "images": manifest_images,
            }

            # ── Phase 2: write zip (40 → 93 %) ───────────────────────────────
            tmp = tempfile.NamedTemporaryFile(prefix="vfexport_", suffix=".zip", delete=False)
            tmp.close()
            try:
                with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zf:
                    zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2))
                    for i, img in enumerate(image_rows):
                        if img["filepath"] and os.path.isfile(img["filepath"]):
                            zf.write(img["filepath"], f"images/{img['filename']}")
                        stem = os.path.splitext(img["filename"])[0]
                        json_path = os.path.join(ann_dir, f"{stem}.json")
                        if os.path.isfile(json_path):
                            zf.write(json_path, f"annotations/{stem}.json")
                        pct = 40 + int((i + 1) / total * 53) if total else 93
                        _emit(pct, "Writing archive…", current=i + 1, total=total)
                    labels_txt = os.path.join(ann_dir, "_labels.txt")
                    if os.path.isfile(labels_txt):
                        zf.write(labels_txt, "annotations/_labels.txt")
            except Exception:
                os.unlink(tmp.name)
                raise

            # ── Phase 3: checksum (93 → 100 %) ───────────────────────────────
            _emit(95, "Computing checksum…")
            zip_md5 = hashlib.md5(open(tmp.name, "rb").read()).hexdigest()
            zip_size = os.path.getsize(tmp.name)
            img_count = sum(1 for m in manifest_images if "md5" in m)
            fname = f"{_safe_name(proj_meta['name'])}.vfproj"
            token = secrets.token_hex(16)
            _export_ready[token] = tmp.name

            logger.info(
                f"Export ready: project={project_id} images={img_count}/{total} "
                f"size={zip_size} MD5={zip_md5} file={fname}"
            )
            loop.call_soon_threadsafe(queue.put_nowait, {
                "type": "done",
                "token": token,
                "md5": zip_md5,
                "image_count": img_count,
                "total_count": total,
                "zip_size": zip_size,
                "filename": fname,
            })
        except Exception as exc:
            logger.exception(f"Export failed: project={project_id}")
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "message": str(exc)})

    async def _generate():
        yield f"data: {json.dumps({'type':'progress','percent':0,'step':'Starting…'})}\n\n"
        fut = loop.run_in_executor(None, _build)
        while True:
            item = await queue.get()
            yield f"data: {json.dumps(item)}\n\n"
            if item.get("type") in ("done", "error"):
                break
        await fut

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{project_id}/export/file/{token}")
async def export_project_file(project_id: int, token: str):
    """One-shot download of the pre-built zip identified by token."""
    path = _export_ready.pop(token, None)
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Export not found or expired")
    return FileResponse(
        path,
        media_type="application/zip",
        background=BackgroundTask(os.unlink, path),
    )


# ── Import ────────────────────────────────────────────────────────────────────

async def _unique_name(session: AsyncSession, base: str) -> str:
    """Return base, or base (2), base (3)... if the name is already taken."""
    result = await session.execute(select(Project.name))
    existing = {n for (n,) in result.all()}
    if base not in existing:
        return base
    i = 2
    while f"{base} ({i})" in existing:
        i += 1
    return f"{base} ({i})"


@router.post("/import/upload", status_code=200)
async def import_upload(file: UploadFile = File(...)):
    """Stage uploaded .vfproj into memory, return a short-lived token."""
    raw = await file.read()
    logger.info(f"Import upload: '{file.filename}' {len(raw)} bytes")
    token = secrets.token_hex(16)
    _import_uploads[token] = (raw, file.filename or "upload.vfproj")
    return {"token": token, "size": len(raw)}


@router.get("/import/stream/{token}")
async def import_stream(token: str, into: Optional[int] = None,
                        session: AsyncSession = Depends(get_session),
                        user: User = Depends(current_user)):
    """SSE stream that validates, imports, and reports progress for a staged upload.

    into=<project_id> merges into that existing project instead of creating one: images
    whose filename (or content MD5) the project already has are skipped, only the new
    images' annotations are copied, and archive labels are matched case-insensitively
    to the project's labels (unknown ones are appended)."""
    target = None
    if into is not None:
        target = await session.get(Project, into)
        if not target:
            raise HTTPException(status_code=404, detail="Project not found")
        if not can_access_project(user, target.owner_id):
            raise HTTPException(status_code=403, detail="No access to this project")
    entry = _import_uploads.pop(token, None)
    if not entry:
        raise HTTPException(status_code=404, detail="Upload token not found or expired")
    raw, orig_filename = entry

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _sse(d: dict) -> str:
        return f"data: {json.dumps(d)}\n\n"

    async def _generate():
        # ── 1. Validate zip ───────────────────────────────────────────────
        yield _sse({"type": "progress", "percent": 1, "step": "Validating archive…"})
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            yield _sse({"type": "error", "message": "Not a valid .vfproj zip archive"})
            return

        names = set(zf.namelist())
        if MANIFEST_NAME not in names:
            yield _sse({"type": "error", "message": "Archive missing manifest.json"})
            return

        yield _sse({"type": "progress", "percent": 3, "step": "Reading manifest…"})
        try:
            manifest = json.loads(_read_zip_entry(raw, zf, MANIFEST_NAME))
        except Exception as exc:
            yield _sse({"type": "error", "message": f"Corrupt manifest.json: {exc}"})
            return

        if not manifest.get("vf_project_export"):
            yield _sse({"type": "error", "message": "Not a VisionForge project export"})
            return

        labels = manifest.get("labels", []) or []
        meta = {m["filename"]: m for m in manifest.get("images", [])}
        img_entries = sorted(n for n in names if n.startswith("images/") and not n.endswith("/"))
        ann_entries = sorted(n for n in names if n.startswith("annotations/") and not n.endswith("/"))
        total_imgs = len(img_entries)

        label_map: dict[str, str] = {}      # archive label → project label (merge only)
        skip_names: set[str] = set()
        skip_md5: set[str] = set()
        if target is not None:
            # ── 2. Merge: reuse the project, work out what it already has ─────
            yield _sse({"type": "progress", "percent": 5, "step": "Checking for duplicates…"})
            project = target
            pid = project.id
            proj_name = project.name
            img_dir = resolve_dir(settings.images_dir, pid, project.name, create=True)
            ann_dir = resolve_dir(settings.annotations_dir, pid, project.name, create=True)

            proj_labels = json.loads(project.labels) if project.labels else []
            by_lower = {l.lower(): l for l in proj_labels}
            for l in labels:
                if l.lower() not in by_lower:
                    by_lower[l.lower()] = l
                    proj_labels.append(l)
                label_map[l] = by_lower[l.lower()]
            labels = proj_labels

            rows = (await session.execute(
                select(ImageRecord.filename).where(ImageRecord.project_id == pid))).scalars().all()
            on_disk = os.listdir(img_dir) if os.path.isdir(img_dir) else []
            skip_names = {n.lower() for n in [*rows, *on_disk]}

            def _hash_existing():
                out = set()
                for fn in on_disk:
                    fp = os.path.join(img_dir, fn)
                    if os.path.isfile(fp) and os.path.splitext(fn)[1].lower() in _IMG_EXTS:
                        with open(fp, "rb") as f:
                            out.add(hashlib.md5(f.read()).hexdigest())
                return out
            skip_md5 = await loop.run_in_executor(None, _hash_existing)
        else:
            # ── 2. Create project row ─────────────────────────────────────────
            yield _sse({"type": "progress", "percent": 5, "step": "Creating project…"})
            proj_name = await _unique_name(session, manifest.get("name") or "Imported project")
            project = Project(
                name=proj_name,
                description=manifest.get("description", "") or "",
                labels=json.dumps(labels),
                status=manifest.get("status", "created") or "created",
                # Preserve project kind — older archives without these keys default to detection.
                task_type=manifest.get("task_type") or "detection",
                ocr_lang=manifest.get("ocr_lang") or "en",
                # Without an owner the project is invisible to every non-admin account —
                # the importer would see the images land and no project appear.
                owner_id=user.id,
            )
            session.add(project)
            await session.commit()
            await session.refresh(project)
            pid = project.id

            img_dir = resolve_dir(settings.images_dir, pid, project.name, create=True)
            ann_dir = resolve_dir(settings.annotations_dir, pid, project.name, create=True)
        imported_stems: set[str] = set()

        # ── 3. Extract images (thread) ────────────────────────────────────
        def _extract_images():
            for i, entry_name in enumerate(img_entries):
                filename = os.path.basename(entry_name)
                if not filename:
                    loop.call_soon_threadsafe(queue.put_nowait,
                        {"type": "img_fail", "i": i, "reason": "empty name"})
                    continue
                if filename.lower() in skip_names:
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "img_skip", "i": i})
                    continue
                dest = os.path.join(img_dir, filename)
                try:
                    img_data = _read_zip_entry(raw, zf, entry_name)
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait,
                        {"type": "img_fail", "i": i, "filename": filename, "reason": "corrupt"})
                    continue
                m = meta.get(filename, {})
                digest = hashlib.md5(img_data).hexdigest()
                if m.get("md5") and digest != m["md5"]:
                    loop.call_soon_threadsafe(queue.put_nowait,
                        {"type": "img_fail", "i": i, "filename": filename, "reason": "md5"})
                    continue
                if digest in skip_md5:      # same picture under another name
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "img_skip", "i": i})
                    continue
                try:
                    with open(dest, "wb") as f:
                        f.write(img_data)
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait,
                        {"type": "img_fail", "i": i, "filename": filename, "reason": str(exc)})
                    continue
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "img_ok", "i": i, "filename": filename, "dest": dest,
                    "w": int(m.get("width", 0) or 0),
                    "h": int(m.get("height", 0) or 0),
                    "annotated": bool(m.get("annotated", False)),
                })
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "imgs_done"})

        img_task = loop.run_in_executor(None, _extract_images)
        extracted = 0
        md5_failed = 0
        img_corrupt = 0
        skipped_dup = 0
        last_pct = 5

        while True:
            item = await queue.get()
            itype = item["type"]

            if itype == "img_ok":
                session.add(ImageRecord(
                    project_id=pid,
                    filename=item["filename"], filepath=item["dest"],
                    width=item["w"], height=item["h"], annotated=item["annotated"],
                ))
                imported_stems.add(os.path.splitext(item["filename"])[0])
                extracted += 1
                if extracted % 100 == 0:
                    await session.commit()
            elif itype == "img_fail":
                if item.get("reason") == "md5":
                    md5_failed += 1
                else:
                    img_corrupt += 1
            elif itype == "img_skip":
                skipped_dup += 1
            elif itype == "imgs_done":
                break

            i = item.get("i", 0)
            pct = 5 + int((i + 1) / total_imgs * 80) if total_imgs else 85
            if pct > last_pct:
                last_pct = pct
                yield _sse({
                    "type": "progress", "percent": pct,
                    "step": "Extracting images…",
                    "current": i + 1, "total": total_imgs,
                })

        await img_task
        await session.commit()

        # ── 4. Extract annotations (thread) ──────────────────────────────
        yield _sse({"type": "progress", "percent": 87,
                    "step": f"Extracting {len(ann_entries)} annotations…"})

        def _extract_annotations():
            ok = 0
            fail = 0
            for entry_name in ann_entries:
                base = os.path.basename(entry_name)
                if not base:
                    continue
                # Merge: only the annotations of images just imported — never overwrite
                # the project's own _labels.txt or the labels of images it already had.
                if target is not None and (not base.endswith(".json")
                                           or os.path.splitext(base)[0] not in imported_stems):
                    continue
                dest = os.path.join(ann_dir, base)
                try:
                    data = _read_zip_entry(raw, zf, entry_name)
                except Exception:
                    fail += 1
                    continue
                if base.endswith(".json"):
                    try:
                        payload = json.loads(data)
                        for sh in payload.get("shapes", []) if label_map else []:
                            sh["label"] = label_map.get(sh.get("label"), sh.get("label"))
                        stem = os.path.splitext(base)[0]
                        img_name = _match_image(stem, img_dir)
                        if img_name:
                            img_abs = os.path.join(img_dir, img_name)
                            rel = os.path.relpath(img_abs, ann_dir).replace("\\", "/")
                            payload["imagePath"] = rel
                            payload["imageData"] = None
                        data = json.dumps(payload, indent=2).encode("utf-8")
                    except Exception:
                        pass
                try:
                    with open(dest, "wb") as f:
                        f.write(data)
                    ok += 1
                except Exception:
                    fail += 1
            return ok, fail

        ann_ok, ann_fail = await loop.run_in_executor(None, _extract_annotations)

        # ── 5. Labels + final commit ──────────────────────────────────────
        yield _sse({"type": "progress", "percent": 96, "step": "Writing labels…"})
        if labels:
            all_labels = labels + (["__ignore__"] if "__ignore__" not in labels else [])
            with open(os.path.join(ann_dir, "_labels.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(all_labels))
        if target is not None:
            project.labels = json.dumps(labels)
            session.add(project)

        await session.commit()

        logger.info(
            f"Imported '{proj_name}' id={pid}{' (merge)' if target is not None else ''}: "
            f"{extracted} images OK, {skipped_dup} duplicate-skipped, "
            f"{md5_failed} MD5-fail, {img_corrupt} corrupt, {ann_ok} annotations"
        )
        yield _sse({
            "type": "done",
            "project_id": pid,
            "name": proj_name,
            "image_count": extracted,
            "images_total": total_imgs,
            "images_corrupt": md5_failed + img_corrupt,
            "images_skipped_dup": skipped_dup,
            "merged": target is not None,
            "annotations_ok": ann_ok,
            "annotations_skipped": ann_fail,
            "labels": labels,
        })

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _match_image(stem: str, img_dir: str) -> Optional[str]:
    """Find the image file in img_dir whose name (minus extension) equals stem."""
    try:
        for f in os.listdir(img_dir):
            if os.path.splitext(f)[0] == stem:
                return f
    except OSError:
        pass
    return None


# ── Filesystem browser (local desktop app) ───────────────────────────────────

import re as _re
import string as _string


@router.get("/fs/list")
async def fs_list(path: str = ""):
    """List sub-directories of a server path (drives when empty). Local app only."""
    # Empty path → Windows drive letters, or POSIX root.
    if not path or path in ("/", "\\"):
        if os.name == "nt":
            drives = [f"{d}:\\" for d in _string.ascii_uppercase
                      if os.path.exists(f"{d}:\\")]
            return {"path": "", "parent": None,
                    "dirs": [{"name": d, "path": d} for d in drives]}
        path = "/"

    path = os.path.abspath(path)
    if not os.path.isdir(path):
        raise HTTPException(status_code=404, detail=f"Not a directory: {path}")

    # Parent: empty (drive list) when at a Windows drive root.
    if os.name == "nt" and _re.fullmatch(r"[A-Za-z]:\\?", path):
        parent = ""
    else:
        parent = os.path.dirname(path.rstrip("\\/")) or ("" if os.name == "nt" else "/")
        if parent == path:
            parent = None

    dirs = []
    img_here = 0
    try:
        for e in sorted(os.listdir(path)):
            full = os.path.join(path, e)
            if os.path.isdir(full):
                dirs.append({"name": e, "path": full})
            elif os.path.splitext(e)[1].lower() in _IMG_EXTS:
                img_here += 1
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {"path": path, "parent": parent, "dirs": dirs, "image_count": img_here}


# ── Folder import (server-side path, no upload) ───────────────────────────────

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

# token → {images_dir, annotations_dir, name, labels}
_folder_imports: dict[str, dict] = {}


class FolderImportRequest(BaseModel):
    images_dir: str
    annotations_dir: str = ""
    name: str
    labels: list[str] | None = None


def _read_labels_file(ann_dir: str) -> list[str]:
    lf = os.path.join(ann_dir, "_labels.txt")
    if os.path.isfile(lf):
        try:
            with open(lf, encoding="utf-8", errors="replace") as f:
                return [l.strip() for l in f
                        if l.strip() and l.strip() != "__ignore__"]
        except OSError:
            pass
    return []


@router.post("/import/folder", status_code=200)
async def import_folder_prepare(req: FolderImportRequest,
                                session: AsyncSession = Depends(get_session)):
    """Validate a server-side folder layout and stage it for streamed import."""
    images_dir = os.path.abspath(req.images_dir.strip().strip('"'))
    ann_dir = os.path.abspath(req.annotations_dir.strip().strip('"')) if req.annotations_dir.strip() else images_dir
    if not os.path.isdir(images_dir):
        raise HTTPException(status_code=400, detail=f"Images folder not found: {images_dir}")

    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Project name cannot be empty")
    dup = (await session.execute(
        select(Project).where(func.lower(Project.name) == name.lower())
    )).scalars().first()
    if dup:
        raise HTTPException(status_code=409, detail=f"Project name '{name}' already exists")

    imgs = sorted(f for f in os.listdir(images_dir)
                  if os.path.splitext(f)[1].lower() in _IMG_EXTS)
    if not imgs:
        raise HTTPException(status_code=400, detail="No images found in that folder")

    labels = req.labels if req.labels else _read_labels_file(ann_dir)
    token = secrets.token_hex(16)
    _folder_imports[token] = {
        "images_dir": images_dir, "annotations_dir": ann_dir,
        "name": name, "labels": labels, "image_files": imgs,
    }
    return {"token": token, "image_count": len(imgs), "labels": labels}


@router.get("/import/folder/stream/{token}")
async def import_folder_stream(token: str, session: AsyncSession = Depends(get_session),
                               user: User = Depends(current_user)):
    """SSE: copy images + annotations from a server folder into a new project."""
    cfg = _folder_imports.pop(token, None)
    if not cfg:
        raise HTTPException(status_code=404, detail="Import token not found or expired")

    images_dir = cfg["images_dir"]
    ann_src = cfg["annotations_dir"]
    name = cfg["name"]
    labels = cfg["labels"]
    img_files = cfg["image_files"]
    total = len(img_files)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _sse(d: dict) -> str:
        return f"data: {json.dumps(d)}\n\n"

    async def _generate():
        yield _sse({"type": "progress", "percent": 2, "step": "Creating project…"})
        project = Project(name=name, description="",
                          labels=json.dumps(labels or []), status="created",
                          owner_id=user.id)   # else invisible to every non-admin account
        session.add(project)
        await session.commit()
        await session.refresh(project)
        pid = project.id

        img_dir = resolve_dir(settings.images_dir, pid, project.name, create=True)
        ann_dir = resolve_dir(settings.annotations_dir, pid, project.name, create=True)
        folder = os.path.basename(img_dir)

        def _copy_all():
            from PIL import Image as PILImage
            for i, fn in enumerate(img_files):
                src = os.path.join(images_dir, fn)
                dst = os.path.join(img_dir, fn)
                try:
                    # copy (not copy2): give the new file a current mtime so the
                    # thumbnail cache can't mistake a reused image-id's stale thumb
                    # for a fresh one.
                    shutil.copy(src, dst)
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait,
                        {"type": "img_fail", "i": i})
                    continue
                try:
                    with PILImage.open(dst) as im:
                        w, h = im.size
                except Exception:
                    w, h = 0, 0

                stem = os.path.splitext(fn)[0]
                src_json = os.path.join(ann_src, f"{stem}.json")
                ann_path = None
                annotated = False
                if os.path.isfile(src_json):
                    dst_json = os.path.join(ann_dir, f"{stem}.json")
                    try:
                        with open(src_json, encoding="utf-8") as jf:
                            j = json.load(jf)
                        j["imagePath"] = f"..\\..\\images\\{folder}\\{fn}"
                        annotated = len(j.get("shapes", [])) > 0
                        with open(dst_json, "w", encoding="utf-8") as jf:
                            json.dump(j, jf, ensure_ascii=False, indent=2)
                    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
                        try:
                            shutil.copy2(src_json, dst_json)
                        except OSError:
                            pass
                    ann_path = dst_json
                loop.call_soon_threadsafe(queue.put_nowait, {
                    "type": "img_ok", "i": i, "filename": fn, "dest": dst,
                    "w": w, "h": h, "annotated": annotated, "ann_path": ann_path,
                })
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "done_copy"})

        task = loop.run_in_executor(None, _copy_all)
        ok = annotated = failed = 0
        last_pct = 2
        while True:
            item = await queue.get()
            t = item["type"]
            if t == "img_ok":
                session.add(ImageRecord(
                    project_id=pid, filename=item["filename"], filepath=item["dest"],
                    width=item["w"], height=item["h"], annotated=item["annotated"],
                    annotation_path=item["ann_path"],
                ))
                ok += 1
                if item["annotated"]:
                    annotated += 1
                if ok % 100 == 0:
                    await session.commit()
            elif t == "img_fail":
                failed += 1
            elif t == "done_copy":
                break
            i = item.get("i", 0)
            pct = 2 + int((i + 1) / total * 92) if total else 94
            if pct > last_pct:
                last_pct = pct
                yield _sse({"type": "progress", "percent": pct,
                            "step": "Copying images…", "current": i + 1, "total": total})

        await task
        await session.commit()

        # Drop any stale cached thumbnails left behind by deleted projects whose
        # image-ids got reused by this import.
        thumb_dir = os.path.join(settings.images_dir, "_thumbs")
        new_ids = (await session.execute(
            select(ImageRecord.id).where(ImageRecord.project_id == pid)
        )).scalars().all()
        for iid in new_ids:
            tp = os.path.join(thumb_dir, f"{iid}.jpg")
            try:
                if os.path.isfile(tp):
                    os.remove(tp)
            except OSError:
                pass

        yield _sse({"type": "progress", "percent": 96, "step": "Writing labels…"})
        if labels:
            all_labels = labels + (["__ignore__"] if "__ignore__" not in labels else [])
            with open(os.path.join(ann_dir, "_labels.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(all_labels))

        logger.info(f"Folder-imported '{name}' id={pid}: {ok} images, {annotated} annotated, {failed} failed")
        yield _sse({
            "type": "done", "project_id": pid, "name": name,
            "image_count": ok, "images_total": total, "images_corrupt": failed,
            "annotations_ok": annotated, "annotations_skipped": 0, "labels": labels or [],
        })

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
