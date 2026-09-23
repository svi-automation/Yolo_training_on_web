"""
Projects API — CRUD for annotation projects
"""
import io
import json
import os
import re
import zipfile
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator
from sqlmodel import select
from sqlalchemy import func, case
from sqlalchemy.ext.asyncio import AsyncSession


from core.auth import can_access_project, current_user, admin_user
from core.config import settings
from core.database import get_session, Project, ImageRecord, User
from core import pi_sftp
from core.paths import resolve_dir, folder_name, folder_for, invalidate as _invalidate_folder

router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────────────────────

TASK_TYPES = ("detection", "ocr")


class ProjectCreate(BaseModel):
    name: str
    description: str = ""
    labels: List[str] = []
    task_type: str = "detection"
    ocr_lang: str = "en"

    @field_validator("task_type")
    @classmethod
    def _valid_task_type(cls, v: str) -> str:
        v = (v or "detection").strip().lower()
        if v not in TASK_TYPES:
            raise ValueError(f"task_type must be one of {TASK_TYPES}")
        return v

    @field_validator("ocr_lang")
    @classmethod
    def _valid_lang(cls, v: str) -> str:
        from core.paddle_env import load_languages
        v = (v or "en").strip().lower()
        known = load_languages()
        if known and v not in known:
            raise ValueError(f"ocr_lang must be one of {sorted(known)}")
        return v


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    labels: Optional[List[str]] = None
    status: Optional[str] = None
    ai_model_path: Optional[str] = None
    # OCR projects: the exported det/rec .onnx this project reads with. "" clears back to auto.
    ocr_det_model_path: Optional[str] = None
    ocr_rec_model_path: Optional[str] = None
    # JSON string of DBNet post-processing overrides; "" resets to the defaults.
    ocr_det_params: Optional[str] = None
    pi_images_dir: Optional[str] = None
    # {host, port, user, password}. An omitted/blank password keeps the stored
    # one; clear_password:true wipes it.
    pi_sftp: Optional[dict] = None
    # task_type / ocr_lang are deliberately absent: both are immutable after create.
    # Flipping them would strand the annotations, datasets and runs already produced.


class ProjectResponse(BaseModel):
    id: int
    name: str
    description: str
    labels: List[str]
    status: str
    created_at: datetime
    image_count: int = 0
    annotated_count: int = 0
    ai_model_path: Optional[str] = None
    task_type: str = "detection"
    ocr_lang: str = "en"
    ocr_det_model_path: Optional[str] = None
    ocr_rec_model_path: Optional[str] = None
    ocr_det_params: Optional[str] = None
    pi_images_dir: Optional[str] = None
    # Never the password — only whether one is stored.
    pi_sftp: Optional[dict] = None
    owner_id: Optional[int] = None
    owner: Optional[str] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/", response_model=List[ProjectResponse])
async def list_projects(user: User = Depends(current_user),
                        session: AsyncSession = Depends(get_session)):
    # Admins see every project; everyone else sees only their own. Ownerless projects are
    # admin-only (startup reassigns them, so there should not be any).
    q = select(Project)
    if user.role != "admin":
        q = q.where(Project.owner_id == user.id)
    result = await session.execute(q)
    projects = result.scalars().all()

    owners = {u.id: u.username for u in
              (await session.execute(select(User))).scalars().all()}

    # Image + annotated counts in ONE aggregate query, not one full-table load per project.
    # The old loop hydrated every ImageRecord row of every project just to len()/sum() them —
    # tens of thousands of rows for a busy install, which is why the Projects page was slow.
    counts: dict[int, tuple[int, int]] = {}
    rows = await session.execute(
        select(
            ImageRecord.project_id,
            func.count().label("n"),
            func.sum(case((ImageRecord.annotated == True, 1), else_=0)).label("ann"),  # noqa: E712
        ).group_by(ImageRecord.project_id)
    )
    for pid, n, ann in rows.all():
        counts[pid] = (int(n or 0), int(ann or 0))

    response = []
    for p in projects:
        n, ann = counts.get(p.id, (0, 0))
        response.append(ProjectResponse(
            id=p.id,
            name=p.name,
            description=p.description,
            labels=json.loads(p.labels) if p.labels else [],
            status=p.status,
            created_at=p.created_at,
            image_count=n,
            annotated_count=ann,
            ai_model_path=p.ai_model_path,
            task_type=p.task_type or "detection",   # `or`: rows predating the migration
            ocr_lang=p.ocr_lang or "en",
            ocr_det_model_path=p.ocr_det_model_path,
            ocr_rec_model_path=p.ocr_rec_model_path,
            ocr_det_params=p.ocr_det_params,
            pi_images_dir=p.pi_images_dir,
            pi_sftp=pi_sftp.public(p.pi_sftp),
            owner_id=p.owner_id,
            owner=owners.get(p.owner_id),
        ))
    return response


async def _assert_name_free(session: AsyncSession, name: str,
                            exclude_id: int | None = None) -> None:
    """Reject a project name already used by another project (case-insensitive)."""
    clean = (name or "").strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Project name cannot be empty")
    q = select(Project).where(func.lower(Project.name) == clean.lower())
    if exclude_id is not None:
        q = q.where(Project.id != exclude_id)
    if (await session.execute(q)).scalars().first():
        raise HTTPException(status_code=409, detail=f"Project name '{clean}' already exists")


@router.post("/", response_model=ProjectResponse, status_code=201)
async def create_project(data: ProjectCreate,
                         user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
    await _assert_name_free(session, data.name)
    labels = data.labels
    if data.task_type == "ocr":
        # OCR boxes carry a transcription, not a class. A single region label keeps the
        # LabelMe shape schema (and everything downstream that assumes shape["label"])
        # working unchanged.
        labels = labels or ["text"]
    project = Project(
        name=data.name.strip(),
        description=data.description,
        labels=json.dumps(labels),
        task_type=data.task_type,
        ocr_lang=data.ocr_lang,
        owner_id=user.id,
    )
    session.add(project)
    await session.commit()
    await session.refresh(project)
    _invalidate_folder(project.id)   # id→name cache must not serve a stale miss
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        labels=labels,
        status=project.status,
        created_at=project.created_at,
        ai_model_path=project.ai_model_path,
        task_type=project.task_type,
        ocr_lang=project.ocr_lang,
        ocr_det_model_path=project.ocr_det_model_path,
        ocr_rec_model_path=project.ocr_rec_model_path,
        ocr_det_params=project.ocr_det_params,
        pi_images_dir=project.pi_images_dir,
        pi_sftp=pi_sftp.public(project.pi_sftp),
        owner_id=project.owner_id,
        owner=user.username,
    )


class PiTestRequest(BaseModel):
    """Optional overrides so Test can try what is on screen before it has been saved."""
    host: Optional[str] = None
    port: Optional[int] = None
    user: Optional[str] = None
    password: Optional[str] = None


@router.post("/{project_id}/pi/test")
async def pi_test_connection(project_id: int, data: PiTestRequest,
                             user: User = Depends(current_user),
                             session: AsyncSession = Depends(get_session)):
    """Try the camera's SFTP and report what happened, in words a person can act on."""
    import asyncio

    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not can_access_project(user, project.owner_id):
        raise HTTPException(status_code=404, detail="Project not found")

    cfg = pi_sftp.load(project.pi_sftp)
    for k in ("host", "user"):
        v = getattr(data, k)
        if v is not None and str(v).strip():
            cfg[k] = str(v).strip()
    if data.port:
        cfg["port"] = int(data.port)
    if not cfg.get("host"):
        raise HTTPException(status_code=400, detail="Enter a host name first")

    # paramiko is blocking; keep it off the event loop.
    return await asyncio.get_event_loop().run_in_executor(
        None, pi_sftp.test, cfg, (data.password or None))


class AssignOwnerRequest(BaseModel):
    owner_id: int


@router.patch("/{project_id}/owner", response_model=ProjectResponse)
async def assign_owner(project_id: int, data: AssignOwnerRequest,
                       admin: User = Depends(admin_user),
                       session: AsyncSession = Depends(get_session)):
    """Reassign a project to another user (admin only).

    Ownership is single-owner: the new owner sees and works on the project; the previous
    owner (if a plain user) loses access. Admins always see every project, so the admin who
    reassigns keeps visibility either way.
    """
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    target = await session.get(User, data.owner_id)
    if not target or not target.active:
        raise HTTPException(status_code=400, detail="Target user not found or inactive")
    project.owner_id = target.id
    session.add(project)
    await session.commit()
    await session.refresh(project)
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
        ai_model_path=project.ai_model_path,
        task_type=project.task_type or "detection",
        ocr_lang=project.ocr_lang or "en",
        ocr_det_model_path=project.ocr_det_model_path,
        ocr_rec_model_path=project.ocr_rec_model_path,
        ocr_det_params=project.ocr_det_params,
        pi_images_dir=project.pi_images_dir,
        pi_sftp=pi_sftp.public(project.pi_sftp),
        owner_id=project.owner_id,
        owner=target.username,
    )


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: int,
                      user: User = Depends(current_user),
                      session: AsyncSession = Depends(get_session)):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not can_access_project(user, project.owner_id):
        # 404, not 403: do not confirm that someone else's project exists.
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
        ai_model_path=project.ai_model_path,
        task_type=project.task_type or "detection",
        ocr_lang=project.ocr_lang or "en",
        ocr_det_model_path=project.ocr_det_model_path,
        ocr_rec_model_path=project.ocr_rec_model_path,
        ocr_det_params=project.ocr_det_params,
        pi_images_dir=project.pi_images_dir,
        pi_sftp=pi_sftp.public(project.pi_sftp),
        owner_id=project.owner_id,
        owner=(await session.get(User, project.owner_id)).username if project.owner_id else None,
    )


async def _relocate_project_dirs(project_id: int, new_name: str,
                                 session: AsyncSession) -> None:
    """Rename per-project folders to ``{id}_{new_name}`` and fix stored paths.

    Moves images/annotations/datasets/models (incl. models/anomaly) folders,
    rewrites every ImageRecord.filepath, and patches the imagePath inside each
    annotation JSON so LabelMe still resolves the moved images.
    """
    import shutil
    from loguru import logger

    _invalidate_folder(project_id)
    new_folder = folder_name(project_id, new_name)
    pid = str(project_id)
    # Old canonical folder (DB still holds the previous name until commit) or the
    # legacy bare-id folder. Never a {id}_* sibling (e.g. 20_backup_polygon).
    old_folder = folder_for(project_id)

    def _find_existing(base: str) -> str | None:
        for cand in (os.path.join(base, old_folder), os.path.join(base, pid)):
            if os.path.isdir(cand):
                return cand
        return None

    # models/anomaly and models/ocr are nested bases, not project folders — a rename
    # must move the per-project folder inside each of them too, or the trained models
    # are orphaned from their project.
    bases = [settings.images_dir, settings.annotations_dir,
             settings.datasets_dir, settings.models_dir,
             os.path.join(settings.models_dir, "anomaly"),
             os.path.join(settings.models_dir, "ocr")]
    for base in bases:
        old = _find_existing(base)
        if not old:
            continue
        new = os.path.join(base, new_folder)
        if os.path.abspath(old) == os.path.abspath(new):
            continue
        try:
            if os.path.isdir(new):
                for item in os.listdir(old):
                    shutil.move(os.path.join(old, item), os.path.join(new, item))
                os.rmdir(old)
            else:
                os.rename(old, new)
        except OSError as e:
            logger.warning(f"Relocate {old} -> {new} failed: {e}")

    # Point image records at the new images folder.
    new_img_dir = os.path.join(settings.images_dir, new_folder)
    rows = (await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )).scalars().all()
    for r in rows:
        r.filepath = os.path.join(new_img_dir, os.path.basename(r.filepath))
        session.add(r)

    # Patch imagePath inside annotation JSONs.
    new_ann_dir = os.path.join(settings.annotations_dir, new_folder)
    if os.path.isdir(new_ann_dir):
        for fn in os.listdir(new_ann_dir):
            if not fn.endswith(".json"):
                continue
            p = os.path.join(new_ann_dir, fn)
            try:
                with open(p, encoding="utf-8") as f:
                    j = json.load(f)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not j.get("imagePath"):
                continue
            j["imagePath"] = f"..\\..\\images\\{new_folder}\\{os.path.basename(j['imagePath'])}"
            try:
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(j, f, ensure_ascii=False, indent=2)
            except OSError:
                pass
    logger.info(f"Relocated project {project_id} folders -> {new_folder}")


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: int,
    data: ProjectUpdate,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not can_access_project(user, project.owner_id):
        raise HTTPException(status_code=404, detail="Project not found")

    rename_needed = data.name is not None and data.name.strip() != project.name
    if data.name is not None:
        if rename_needed:
            await _assert_name_free(session, data.name, exclude_id=project_id)
        project.name = data.name.strip()
    if data.description is not None:
        project.description = data.description
    if rename_needed:
        await _relocate_project_dirs(project_id, data.name, session)
    if data.labels is not None:
        project.labels = json.dumps(data.labels)
        # Keep LabelMe's labels file in sync so it picks up new classes live
        ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)
        labels_file = os.path.join(ann_dir, "_labels.txt")
        all_labels = data.labels + (["__ignore__"] if "__ignore__" not in data.labels else [])
        with open(labels_file, "w") as f:
            f.write("\n".join(all_labels))
    if data.status is not None:
        project.status = data.status
    if data.ai_model_path is not None:
        project.ai_model_path = data.ai_model_path or None
    # "" is meaningful here — it clears the pin so the OCR pipeline auto-picks again.
    if data.ocr_det_model_path is not None:
        project.ocr_det_model_path = data.ocr_det_model_path or None
    if data.ocr_rec_model_path is not None:
        project.ocr_rec_model_path = data.ocr_rec_model_path or None
    if data.pi_images_dir is not None:
        project.pi_images_dir = data.pi_images_dir or None
    if data.pi_sftp is not None:
        project.pi_sftp = pi_sftp.merge(project.pi_sftp, data.pi_sftp)
    if data.ocr_det_params is not None:
        raw = (data.ocr_det_params or "").strip()
        if raw:
            try:
                parsed = json.loads(raw)
            except ValueError:
                raise HTTPException(status_code=400, detail="ocr_det_params is not valid JSON")
            if not isinstance(parsed, dict):
                raise HTTPException(status_code=400, detail="ocr_det_params must be a JSON object")
            # Re-serialise rather than storing the caller's text: keeps one canonical form
            # in the column no matter how the UI spaced it.
            project.ocr_det_params = json.dumps(parsed)
        else:
            project.ocr_det_params = None
    project.updated_at = datetime.utcnow()
    session.add(project)
    await session.commit()
    await session.refresh(project)
    if rename_needed:
        _invalidate_folder(project_id)
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        labels=json.loads(project.labels) if project.labels else [],
        status=project.status,
        created_at=project.created_at,
        ai_model_path=project.ai_model_path,
        task_type=project.task_type or "detection",
        ocr_lang=project.ocr_lang or "en",
        ocr_det_model_path=project.ocr_det_model_path,
        ocr_rec_model_path=project.ocr_rec_model_path,
        ocr_det_params=project.ocr_det_params,
        pi_images_dir=project.pi_images_dir,
        pi_sftp=pi_sftp.public(project.pi_sftp),
    )


@router.delete("/{project_id}", status_code=204)
async def delete_project(project_id: int,
                         user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
    import shutil
    from loguru import logger

    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if not can_access_project(user, project.owner_id):
        raise HTTPException(status_code=404, detail="Project not found")

    # Resolve folder name now, while the project row still exists.
    folder = folder_name(project_id, project.name)

    # Collect image ids first to purge their cached thumbnails.
    img_ids = (await session.execute(
        select(ImageRecord.id).where(ImageRecord.project_id == project_id)
    )).scalars().all()

    # Remove child rows (no FK cascade configured) then the project.
    from sqlalchemy import delete as sa_delete
    from core.database import TrainingRun, AnomalyRun, OCRRun
    await session.execute(sa_delete(ImageRecord).where(ImageRecord.project_id == project_id))
    await session.execute(sa_delete(TrainingRun).where(TrainingRun.project_id == project_id))
    await session.execute(sa_delete(AnomalyRun).where(AnomalyRun.project_id == project_id))
    await session.execute(sa_delete(OCRRun).where(OCRRun.project_id == project_id))
    await session.delete(project)
    await session.commit()

    # Purge on-disk data: images, annotations, datasets, models, thumbnails.
    pid = str(project_id)
    _invalidate_folder(project_id)
    purge = [
        os.path.join(settings.images_dir, pid),
        os.path.join(settings.annotations_dir, pid),
        os.path.join(settings.datasets_dir, pid),
        os.path.join(settings.models_dir, pid),
        os.path.join(settings.models_dir, "anomaly", pid),
        os.path.join(settings.models_dir, "ocr", pid),
        os.path.join(settings.images_dir, folder),
        os.path.join(settings.annotations_dir, folder),
        os.path.join(settings.datasets_dir, folder),
        os.path.join(settings.models_dir, folder),
        os.path.join(settings.models_dir, "anomaly", folder),
        os.path.join(settings.models_dir, "ocr", folder),
        os.path.join(settings.images_dir, "_staging", pid),
        os.path.join(settings.images_dir, "_filtered", pid),
    ]
    for d in purge:
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)

    thumb_dir = os.path.join(settings.images_dir, "_thumbs")
    for iid in img_ids:
        t = os.path.join(thumb_dir, f"{iid}.jpg")
        try:
            if os.path.isfile(t):
                os.remove(t)
        except OSError:
            pass

    logger.info(f"Deleted project {project_id}: {len(img_ids)} images + on-disk data")


@router.get("/{project_id}/export-yolo")
async def export_yolo_dataset(project_id: int, session: AsyncSession = Depends(get_session)):
    """Build and stream a YOLO-ready ZIP: images/ + labels/ + classes.txt + data.yaml."""
    from services.converter import (
        shape_to_polygon, polygon_to_bbox, bbox_to_yolo,
        mask_to_polygons, IGNORE_LABEL,
    )
    from services.labelme_service import parse_labelme_json
    from loguru import logger as _log

    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    labels = json.loads(project.labels) if project.labels else []
    label_map = {name: idx for idx, name in enumerate(labels)}

    imgs_result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    image_records = imgs_result.scalars().all()

    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=False)
    safe_name = re.sub(r"[^\w\-]", "_", project.name)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # classes.txt
        zf.writestr(f"{safe_name}/classes.txt", "\n".join(labels))

        # data.yaml (flat layout — user can split later)
        yaml_lines = [
            f"# VisionForge export — {project.name}",
            f"nc: {len(labels)}",
            f"names: {json.dumps(labels, ensure_ascii=False)}",
        ]
        zf.writestr(f"{safe_name}/data.yaml", "\n".join(yaml_lines) + "\n")

        ok = skipped = 0
        for rec in image_records:
            img_path = rec.filepath
            if not os.path.isfile(img_path):
                skipped += 1
                continue

            img_name = os.path.basename(img_path)
            stem = os.path.splitext(img_name)[0]

            # Image
            zf.write(img_path, f"{safe_name}/images/{img_name}")

            # Label
            lines: list[str] = []
            if ann_dir:
                json_path = os.path.join(ann_dir, f"{stem}.json")
                if os.path.isfile(json_path):
                    try:
                        ann = parse_labelme_json(json_path)
                        img_w = ann.get("image_width", 0)
                        img_h = ann.get("image_height", 0)
                        if img_w > 0 and img_h > 0:
                            for shape in ann.get("shapes", []):
                                lbl = shape.get("label")
                                if not lbl or lbl == IGNORE_LABEL or lbl not in label_map:
                                    continue
                                cls = label_map[lbl]
                                st = shape.get("shape_type", "polygon")
                                if st == "mask" and shape.get("mask"):
                                    for poly in mask_to_polygons(shape):
                                        xn, yn, xx, yx = polygon_to_bbox(poly)
                                        cx, cy, w, h = bbox_to_yolo(xn, yn, xx, yx, img_w, img_h)
                                        lines.append(f"{cls} {cx} {cy} {w} {h}")
                                else:
                                    poly = shape_to_polygon(shape)
                                    if poly:
                                        xn, yn, xx, yx = polygon_to_bbox(poly)
                                        cx, cy, w, h = bbox_to_yolo(xn, yn, xx, yx, img_w, img_h)
                                        cx = min(max(cx, 0.0), 1.0)
                                        cy = min(max(cy, 0.0), 1.0)
                                        w  = min(max(w,  0.0), 1.0)
                                        h  = min(max(h,  0.0), 1.0)
                                        lines.append(f"{cls} {cx} {cy} {w} {h}")
                    except Exception as e:
                        _log.warning(f"export-yolo: skip annotation {json_path}: {e}")

            zf.writestr(f"{safe_name}/labels/{stem}.txt", "\n".join(lines))
            ok += 1

    _log.info(f"export-yolo project {project_id}: {ok} images, {skipped} missing")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_yolo.zip"'},
    )
