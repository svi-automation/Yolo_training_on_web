"""
Annotations API — Launch LabelMe, sync JSON, convert to YOLO, paint mask
"""
import os
import sys
import subprocess
import json
import shutil
from datetime import datetime
from typing import Any, List
from fastapi import APIRouter, Body, Depends, HTTPException, BackgroundTasks, UploadFile, File
from typing import List
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.config import settings
from core.database import get_session, Project, ImageRecord
from core.paths import resolve_dir
from services.labelme_service import sync_annotations_from_labelme
from services.converter import convert_project_to_yolo
from api.settings import get_claude_api_key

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


def _build_labelme_cmd(img_dir: str, ann_dir: str, labels: list[str]) -> list[str]:
    all_labels = labels + ["__ignore__"] if "__ignore__" not in labels else labels
    if getattr(sys, "frozen", False):
        # Frozen: re-exec our own executable in LabelMe dispatch mode
        # (vf_entry.run_labelme). No standalone .py interpreter is available.
        cmd = [sys.executable, "--vf-labelme", img_dir, "--output", ann_dir, "--autosave"]
    else:
        launcher = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "services", "labelme_launcher.py")
        )
        cmd = [sys.executable, launcher, img_dir, "--output", ann_dir, "--autosave"]
    if all_labels:
        labels_file = os.path.join(ann_dir, "_labels.txt")
        with open(labels_file, "w") as f:
            f.write("\n".join(all_labels))
        cmd += ["--labels", labels_file]
    return cmd


def _launch_env(model_path: str | None = None, project_id: int | None = None,
                claude_api_key: str | None = None) -> dict:
    """Build env dict for subprocess, injecting model path and project context."""
    env = os.environ.copy()
    if model_path:
        env["VISIONFORGE_MODEL_PATH"] = model_path
    else:
        env.pop("VISIONFORGE_MODEL_PATH", None)
    if project_id is not None:
        env["VISIONFORGE_PROJECT_ID"] = str(project_id)
        env["VISIONFORGE_PORT"] = str(settings.port)
    if claude_api_key:
        env["ANTHROPIC_API_KEY"] = claude_api_key
    return env


def _write_labelmerc() -> None:
    labelmerc = os.path.join(os.path.expanduser("~"), ".labelmerc")
    rc_lines = []
    if os.path.exists(labelmerc):
        with open(labelmerc) as f:
            rc_lines = [l for l in f.readlines() if not l.startswith("auto_save")]
    rc_lines.append("auto_save: true\n")
    with open(labelmerc, "w") as f:
        f.writelines(rc_lines)


@router.post("/launch-labelme/{project_id}")
async def launch_labelme(project_id: int, session: AsyncSession = Depends(get_session)):
    """Launch LabelMe desktop GUI on the local machine (server only)."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    img_dir = resolve_dir(settings.images_dir, project_id, project.name)
    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)

    labels = json.loads(project.labels) if project.labels else []
    _write_labelmerc()
    cmd = _build_labelme_cmd(img_dir, ann_dir, labels)
    claude_key = await get_claude_api_key(session)

    try:
        subprocess.Popen(cmd, env=_launch_env(project.ai_model_path, project_id,
                                              claude_api_key=claude_key))
        logger.info(f"LabelMe launched for project {project_id}")
        return {"status": "launched", "directory": img_dir}
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=f"LabelMe not found at {cmd[0]}. Please verify installation.",
        )


class FilteredLaunchRequest(BaseModel):
    label: str


@router.post("/launch-labelme-filtered/{project_id}")
async def launch_labelme_filtered(
    project_id: int,
    req: FilteredLaunchRequest,
    session: AsyncSession = Depends(get_session),
):
    """Launch LabelMe showing only images annotated with a specific class."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)

    # Find which images carry the requested label
    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    all_images = result.scalars().all()

    matched_paths: list[str] = []
    for img in all_images:
        stem = os.path.splitext(img.filename)[0]
        json_path = os.path.join(ann_dir, f"{stem}.json")
        if os.path.exists(json_path):
            try:
                with open(json_path) as f:
                    data = json.load(f)
                labels_in_file = {s["label"] for s in data.get("shapes", [])}
                if req.label in labels_in_file and os.path.exists(img.filepath):
                    matched_paths.append(img.filepath)
            except Exception:
                pass

    if not matched_paths:
        raise HTTPException(
            status_code=404,
            detail=f"No annotated images found with class '{req.label}'",
        )

    # Build a temp directory of hardlinks (zero extra disk space on same drive)
    filtered_dir = os.path.join(settings.images_dir, "_filtered", str(project_id))
    if os.path.isdir(filtered_dir):
        shutil.rmtree(filtered_dir)
    os.makedirs(filtered_dir)

    for src in matched_paths:
        dst = os.path.join(filtered_dir, os.path.basename(src))
        try:
            os.link(src, dst)          # hardlink — instant, no copy
        except OSError:
            shutil.copy2(src, dst)     # fallback (cross-drive or filesystem limit)

    labels = json.loads(project.labels) if project.labels else []
    _write_labelmerc()
    cmd = _build_labelme_cmd(filtered_dir, ann_dir, labels)

    try:
        subprocess.Popen(cmd, env=_launch_env(project.ai_model_path, project_id))
        logger.info(
            f"LabelMe launched (filtered by '{req.label}') for project {project_id}: "
            f"{len(matched_paths)} images"
        )
        return {
            "status": "launched",
            "directory": filtered_dir,
            "count": len(matched_paths),
            "label": req.label,
        }
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=f"LabelMe not found at {cmd[0]}. Please verify installation.",
        )


@router.get("/load/{image_id}")
async def load_annotation(image_id: int, session: AsyncSession = Depends(get_session)):
    """Return existing LabelMe JSON annotation for an image, or empty skeleton."""
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")

    ann_dir = resolve_dir(settings.annotations_dir, record.project_id)
    stem = os.path.splitext(record.filename)[0]
    ann_path = os.path.join(ann_dir, f"{stem}.json")

    if os.path.exists(ann_path):
        with open(ann_path) as f:
            return json.load(f)

    return {"shapes": [], "imageWidth": record.width, "imageHeight": record.height}


@router.post("/save/{image_id}")
async def save_annotation(
    image_id: int,
    payload: Any = Body(...),
    session: AsyncSession = Depends(get_session),
):
    """Save a LabelMe JSON annotation from the web annotator."""
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")

    ann_dir = resolve_dir(settings.annotations_dir, record.project_id)
    os.makedirs(ann_dir, exist_ok=True)
    stem = os.path.splitext(record.filename)[0]
    ann_path = os.path.join(ann_dir, f"{stem}.json")

    # Fix imagePath to be relative from the annotation JSON to the actual image,
    # so LabelMe can open the JSON and locate the image correctly.
    img_abs = os.path.abspath(record.filepath)
    ann_abs = os.path.abspath(ann_path)
    payload["imagePath"] = os.path.relpath(img_abs, os.path.dirname(ann_abs)).replace("\\", "/")

    with open(ann_path, "w") as f:
        json.dump(payload, f, indent=2)

    has_shapes = bool(payload.get("shapes"))
    record.annotated = has_shapes
    if has_shapes:
        record.annotation_path = ann_path
    session.add(record)
    await session.commit()

    logger.info(f"Saved web annotation for image {image_id} ({len(payload.get('shapes', []))} shapes)")
    return {"status": "saved", "shapes": len(payload.get("shapes", []))}


@router.post("/sync-labels/{project_id}")
async def sync_labels_from_annotations(project_id: int, session: AsyncSession = Depends(get_session)):
    """Scan all annotation JSONs and merge any new label classes into the project."""
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    ann_dir = resolve_dir(settings.annotations_dir, project_id)
    existing = set(json.loads(project.labels) if project.labels else [])
    found: set[str] = set()

    if os.path.isdir(ann_dir):
        for fname in os.listdir(ann_dir):
            if not fname.endswith(".json") or fname.startswith("_"):
                continue
            try:
                with open(os.path.join(ann_dir, fname)) as f:
                    data = json.load(f)
                for shape in data.get("shapes", []):
                    lbl = shape.get("label", "").strip()
                    if lbl and lbl != "__ignore__":
                        found.add(lbl)
            except Exception:
                continue

    new_labels = sorted(found - existing)
    merged = list(existing - {"__ignore__"}) + new_labels
    # keep __ignore__ at end if it was present
    if "__ignore__" in existing:
        merged.append("__ignore__")

    project.labels = json.dumps(merged)
    project.updated_at = datetime.utcnow()
    session.add(project)
    await session.commit()

    logger.info(f"Synced labels for project {project_id}: added {new_labels}")
    return {"labels": merged, "added": new_labels}


class RenameLabelRequest(BaseModel):
    old: str
    new: str


@router.post("/rename-label/{project_id}")
async def rename_label(project_id: int, data: RenameLabelRequest,
                       session: AsyncSession = Depends(get_session)):
    """Rename a class everywhere: project labels, all annotation JSONs, _labels.txt.

    If the new name already exists, the two classes are merged into one.
    Rewriting the JSON files IS the LabelMe sync — they are LabelMe's source files.
    """
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    old = data.old.strip()
    new = data.new.strip()
    if not old or not new:
        raise HTTPException(status_code=400, detail="Old and new label are required")
    if old == new:
        return {"renamed_shapes": 0, "renamed_files": 0, "labels": json.loads(project.labels or "[]")}

    labels = json.loads(project.labels) if project.labels else []
    if old not in labels:
        raise HTTPException(status_code=404, detail=f"Label '{old}' not found in project")

    # Update project label list (rename, or drop-into-existing on merge).
    merged = new in labels
    labels = [l for l in labels if l != old]
    if not merged:
        labels.append(new)
    # de-dup while preserving order, keep __ignore__ last
    seen, ordered = set(), []
    for l in labels:
        if l not in seen:
            seen.add(l); ordered.append(l)
    if "__ignore__" in ordered:
        ordered = [l for l in ordered if l != "__ignore__"] + ["__ignore__"]
    project.labels = json.dumps(ordered)
    project.updated_at = datetime.utcnow()
    session.add(project)

    # Rewrite every annotation JSON: shape.label old -> new.
    ann_dir = resolve_dir(settings.annotations_dir, project_id)
    renamed_shapes = renamed_files = 0
    if os.path.isdir(ann_dir):
        for fname in os.listdir(ann_dir):
            if not fname.endswith(".json") or fname.startswith("_"):
                continue
            p = os.path.join(ann_dir, fname)
            try:
                with open(p, encoding="utf-8") as f:
                    j = json.load(f)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            changed = 0
            for shape in j.get("shapes", []):
                if shape.get("label", "").strip() == old:
                    shape["label"] = new
                    changed += 1
            if changed:
                try:
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump(j, f, ensure_ascii=False, indent=2)
                    renamed_shapes += changed
                    renamed_files += 1
                except OSError:
                    pass

    # Update LabelMe's labels file.
    all_labels = ordered + (["__ignore__"] if "__ignore__" not in ordered else [])
    try:
        with open(os.path.join(ann_dir, "_labels.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(all_labels))
    except OSError:
        pass

    await session.commit()
    logger.info(f"Renamed label '{old}'→'{new}' in project {project_id}: "
                f"{renamed_shapes} shapes in {renamed_files} files (merged={merged})")
    return {"renamed_shapes": renamed_shapes, "renamed_files": renamed_files,
            "labels": ordered, "merged": merged}


@router.post("/sync/{project_id}")
async def sync_annotations(project_id: int, session: AsyncSession = Depends(get_session)):
    """Scan annotation directory and update DB records."""
    ann_dir = resolve_dir(settings.annotations_dir, project_id)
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

    ann_dir = resolve_dir(settings.annotations_dir, data.project_id)
    img_dir = resolve_dir(settings.images_dir, data.project_id)
    dataset_dir = resolve_dir(settings.datasets_dir, data.project_id)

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


def _parse_yolo_label(lbl_path: str, labels: list[str]) -> list[dict]:
    """Parse a YOLO .txt label file into normalized shapes for overlay drawing.

    Detect line:  cls cx cy w h            → {type:'rect', x,y,w,h}
    Segment line: cls x1 y1 x2 y2 ...       → {type:'poly', points:[[x,y],...]}
    Coordinates are normalized 0..1 (as stored by YOLO).
    """
    shapes: list[dict] = []
    try:
        with open(lbl_path) as f:
            for line in f:
                t = line.split()
                if len(t) < 5:
                    continue
                try:
                    ci = int(float(t[0]))
                    coords = [float(x) for x in t[1:]]
                except ValueError:
                    continue
                name = labels[ci] if 0 <= ci < len(labels) else str(ci)
                if len(coords) == 4:
                    cx, cy, w, h = coords
                    shapes.append({"label": name, "cls": ci, "type": "rect",
                                   "x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h})
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    pts = [[coords[i], coords[i + 1]] for i in range(0, len(coords), 2)]
                    shapes.append({"label": name, "cls": ci, "type": "poly", "points": pts})
    except OSError:
        pass
    return shapes


@router.get("/split-info/{project_id}")
async def get_split_info(project_id: int, shapes: bool = False,
                         session: AsyncSession = Depends(get_session)):
    """Return which images are in each split (train/val/test) for the current dataset.

    shapes=False (default) is the FAST path: image lists per split straight from the DB, no
    per-file stat and no label parsing. shapes=True reads every YOLO label to attach box /
    polygon overlays — correct but heavy (a 650-image segmentation split is ~20 s and a 7 MB
    response), so it is opt-in, requested only when the UI actually draws the overlays.
    """
    dataset_dir = resolve_dir(settings.datasets_dir, project_id)
    result = {"has_dataset": False, "train": [], "val": [], "test": [], "labels": [],
              "class_counts": {"train": {}, "val": {}, "test": {}}}

    project = await session.get(Project, project_id)

    # Class names MUST come from dataset.yaml, because the integer class indices
    # in the YOLO label .txt files are assigned in dataset.yaml order — which can
    # differ from project.labels order. Falling back to project.labels would
    # mislabel boxes (e.g. show "ng" where the box is really "pcb").
    labels = []
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    if os.path.isfile(yaml_path):
        try:
            import yaml as _yaml
            # Older dataset.yaml files were written as cp1252 (em-dash in the
            # header comment); read tolerantly so we never silently fall back to
            # project.labels — whose order can differ from the .txt class indices.
            with open(yaml_path, encoding="utf-8", errors="replace") as f:
                ydata = _yaml.safe_load(f) or {}
            names = ydata.get("names")
            if isinstance(names, dict):
                labels = [names[k] for k in sorted(names.keys())]
            elif isinstance(names, list):
                labels = list(names)
        except Exception as e:
            logger.warning(f"Could not read names from {yaml_path}: {e}")
    if not labels:
        labels = json.loads(project.labels) if project and project.labels else []
    result["labels"] = labels

    # Map filename → (id, annotated, w, h) from DB so split tiles can show the
    # original image, its overlay, and the green ✓ badge like the Images page.
    records = await session.execute(select(ImageRecord).where(ImageRecord.project_id == project_id))
    img_map = {r.filename: (r.id, bool(r.annotated), r.width, r.height)
               for r in records.scalars().all()}

    for split in ("train", "val", "test"):
        split_img_dir = os.path.join(dataset_dir, "images", split)
        split_lbl_dir = os.path.join(dataset_dir, "labels", split)
        if os.path.isdir(split_img_dir):
            result["has_dataset"] = True
            for fn in sorted(os.listdir(split_img_dir)):
                # Filter by extension instead of an os.path.isfile stat per entry — the split
                # dirs only ever hold image files, and skipping the stat matters at hundreds
                # of files over a mounted volume.
                if os.path.splitext(fn)[1].lower() not in _IMG_EXTS_ANN:
                    continue
                rec_id, rec_annotated, w, h = img_map.get(fn, (None, False, 0, 0))
                annotated = rec_annotated       # trust the DB flag; no label stat on the fast path
                shape_list = []
                if shapes:
                    # Overlay path (opt-in): read the YOLO label for boxes/polygons.
                    stem = os.path.splitext(fn)[0]
                    lbl_path = os.path.join(split_lbl_dir, f"{stem}.txt")
                    if os.path.exists(lbl_path):
                        annotated = os.path.getsize(lbl_path) > 0
                        if annotated:
                            shape_list = _parse_yolo_label(lbl_path, labels)
                    for sh in shape_list:
                        lbl = sh.get("label") or "unknown"
                        result["class_counts"][split][lbl] = \
                            result["class_counts"][split].get(lbl, 0) + 1
                result[split].append({
                    "filename": fn,
                    "id": rec_id,
                    "annotated": annotated,
                    "width": w or 0,
                    "height": h or 0,
                    "shapes": shape_list,
                })

    return result


class MoveSplitRequest(BaseModel):
    project_id: int
    filename: str
    from_split: str
    to_split: str


@router.post("/move-split")
async def move_split(data: MoveSplitRequest):
    """Manually move an image (and its label) from one split to another."""
    dataset_dir = resolve_dir(settings.datasets_dir, data.project_id)
    stem = os.path.splitext(data.filename)[0]

    for sub, name, ext in [("images", data.filename, None), ("labels", f"{stem}.txt", None)]:
        src = os.path.join(dataset_dir, sub, data.from_split, name or data.filename)
        dst_dir = os.path.join(dataset_dir, sub, data.to_split)
        dst = os.path.join(dst_dir, name or data.filename)
        os.makedirs(dst_dir, exist_ok=True)
        if os.path.exists(src):
            shutil.move(src, dst)

    return {"status": "ok"}


_IMG_EXTS_ANN = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


class UnsupervisedSplitRequest(BaseModel):
    project_id: int
    train_split: float = 0.8
    val_split: float = 0.2


@router.post("/unsupervised-split")
async def unsupervised_split(data: UnsupervisedSplitRequest, session: AsyncSession = Depends(get_session)):
    """Copy raw images (no labels) into anomaly train/val folders."""
    import random
    project = await session.get(Project, data.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    img_dir = resolve_dir(settings.images_dir, data.project_id)
    if not os.path.isdir(img_dir):
        raise HTTPException(status_code=400, detail="No images directory found")

    imgs = sorted(f for f in os.listdir(img_dir)
                  if os.path.splitext(f)[1].lower() in _IMG_EXTS_ANN
                  and os.path.isfile(os.path.join(img_dir, f)))
    if not imgs:
        raise HTTPException(status_code=400, detail="No images found in project")

    random.shuffle(imgs)
    n_total = len(imgs)
    n_train = max(1, round(n_total * data.train_split))
    train_imgs = imgs[:n_train]
    val_imgs   = imgs[n_train:]

    base = os.path.join(resolve_dir(settings.datasets_dir, data.project_id), "anomaly", "images")
    for split_name in ("train", "val"):
        split_dir = os.path.join(base, split_name)
        if os.path.isdir(split_dir):
            shutil.rmtree(split_dir)
        os.makedirs(split_dir, exist_ok=True)

    for fn in train_imgs:
        shutil.copy2(os.path.join(img_dir, fn), os.path.join(base, "train", fn))
    for fn in val_imgs:
        shutil.copy2(os.path.join(img_dir, fn), os.path.join(base, "val", fn))

    return {
        "train_count": len(train_imgs),
        "val_count":   len(val_imgs),
        "train_dir":   os.path.join(base, "train"),
        "val_dir":     os.path.join(base, "val"),
    }


@router.get("/anomaly-split-info/{project_id}")
async def anomaly_split_info(project_id: int):
    """Return current anomaly train/val/test_ok/test_ng split image lists."""
    base = os.path.join(resolve_dir(settings.datasets_dir, project_id), "anomaly", "images")
    result = {"has_split": False, "train": [], "val": [], "test_ok": [], "test_ng": []}
    for split in ("train", "val", "test_ok", "test_ng"):
        d = os.path.join(base, split)
        if os.path.isdir(d):
            result["has_split"] = True
            result[split] = sorted(
                f for f in os.listdir(d)
                if os.path.splitext(f)[1].lower() in _IMG_EXTS_ANN
                and os.path.isfile(os.path.join(d, f))
            )
    return result


@router.post("/anomaly-move-split")
async def anomaly_move_split(data: MoveSplitRequest):
    """Move an image between anomaly train/val splits."""
    base = os.path.join(resolve_dir(settings.datasets_dir, data.project_id), "anomaly", "images")
    src = os.path.join(base, data.from_split, data.filename)
    dst_dir = os.path.join(base, data.to_split)
    dst = os.path.join(dst_dir, data.filename)
    os.makedirs(dst_dir, exist_ok=True)
    if os.path.isfile(src):
        shutil.move(src, dst)
    return {"status": "ok"}


@router.post("/anomaly-import-test")
async def anomaly_import_test(
    project_id: int,
    split: str,
    files: List[UploadFile] = File(...),
):
    """Upload images directly into test_ok or test_ng folder."""
    if split not in ("test_ok", "test_ng"):
        raise HTTPException(status_code=400, detail="split must be test_ok or test_ng")

    dst_dir = os.path.join(
        resolve_dir(settings.datasets_dir, project_id), "anomaly", "images", split
    )
    os.makedirs(dst_dir, exist_ok=True)

    saved = []
    for f in files:
        ext = os.path.splitext(f.filename or "")[1].lower()
        if ext not in _IMG_EXTS_ANN:
            continue
        safe_name = os.path.basename(f.filename or "image.jpg")
        dst = os.path.join(dst_dir, safe_name)
        # Avoid overwrite collision
        stem, ex = os.path.splitext(safe_name)
        idx = 1
        while os.path.exists(dst):
            dst = os.path.join(dst_dir, f"{stem}_{idx}{ex}")
            idx += 1
        content = await f.read()
        with open(dst, "wb") as out:
            out.write(content)
        saved.append(os.path.basename(dst))

    return {"saved": saved, "count": len(saved), "split": split}


@router.get("/label-map/{project_id}")
async def annotation_label_map(project_id: int, session: AsyncSession = Depends(get_session)):
    """Return {image_id: [labels]} by scanning annotation JSON files."""
    result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    images = result.scalars().all()
    ann_dir = resolve_dir(settings.annotations_dir, project_id)
    label_map: dict[int, list[str]] = {}
    for img in images:
        stem = os.path.splitext(img.filename)[0]
        json_path = os.path.join(ann_dir, f"{stem}.json")
        labels: list[str] = []
        if os.path.exists(json_path):
            try:
                with open(json_path) as f:
                    data = json.load(f)
                labels = list({s["label"] for s in data.get("shapes", [])})
            except Exception:
                pass
        label_map[img.id] = labels
    return label_map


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


# ── SAM click-to-segment (Photoshop-style Object Selection) ───────────────────
_sam_model = None


_sam_model_name = None


def _get_sam():
    """Cache the SAM predictor. Default sam2_b (SAM 2, markedly sharper masks than MobileSAM);
    override with SAM_MODEL (e.g. sam2_l.pt / sam_h.pt on a beefy GPU box like the server).
    Prefer a weight bundled in the image or on the ./data mount so there is no slow GitHub
    download at click time; fall back to the name so ultralytics fetches it once when online."""
    global _sam_model, _sam_model_name
    want = os.environ.get("SAM_MODEL", "sam2_b.pt")
    if _sam_model is None or _sam_model_name != want:
        from ultralytics import SAM
        cands = [f"/app/models/{want}",                                      # image bundle
                 os.path.join(settings.models_dir, "pretrained", want)]      # ./data mount
        weight = next((c for c in cands if os.path.isfile(c)), want)
        _sam_model = SAM(weight)
        _sam_model_name = want
    return _sam_model


class SamRequest(BaseModel):
    points: List[List[float]] = []      # [[x, y], ...] in IMAGE pixels
    labels: List[int] = []              # 1 = include (positive), 0 = exclude (negative click)
    box: List[float] | None = None      # optional [x1, y1, x2, y2] prompt (more accurate)
    simplify: float = 0.002             # polygon epsilon as a fraction of perimeter (lower = finer)


@router.post("/sam/{image_id}")
async def sam_segment(image_id: int, req: SamRequest,
                      session: AsyncSession = Depends(get_session)):
    """Click-to-segment: given click point(s) on an image, return a polygon outlining the
    object under them — like Photoshop's Object Selection. Runs SAM on the GPU, returns the
    largest mask simplified to an editable polygon (image-pixel coordinates)."""
    import asyncio

    import cv2
    import numpy as np

    rec = await session.get(ImageRecord, image_id)
    if not rec or not rec.filepath or not os.path.isfile(rec.filepath):
        raise HTTPException(status_code=404, detail="Image not found")
    pts = [[float(p[0]), float(p[1])] for p in (req.points or [])]
    if not pts and not req.box:
        raise HTTPException(status_code=400, detail="Provide at least one point or a box")
    labels = req.labels if len(req.labels) == len(pts) else [1] * len(pts)
    src, box = rec.filepath, req.box
    eps_frac = max(0.0005, min(0.02, float(req.simplify or 0.002)))

    def _run():
        ox = oy = 0
        if box:
            # CROP to the ROI (+15% margin) and segment the crop. SAM downsamples its input to
            # ~1024 px, so on a big image a small box loses detail — cropping first gives the
            # region SAM's full resolution, sharpening the boundary a lot for small ROIs.
            img = cv2.imread(src)
            if img is None:
                return []
            H, W = img.shape[:2]
            bx1, by1, bx2, by2 = box
            mx = 0.15 * max(1.0, bx2 - bx1); my = 0.15 * max(1.0, by2 - by1)
            ox = max(0, int(bx1 - mx)); oy = max(0, int(by1 - my))
            ex = min(W, int(bx2 + mx)); ey = min(H, int(by2 + my))
            crop = img[oy:ey, ox:ex]
            if crop.size == 0:
                return []
            kw = dict(source=crop, verbose=False, retina_masks=True,
                      bboxes=[[bx1 - ox, by1 - oy, bx2 - ox, by2 - oy]])
            if pts:
                kw["points"] = [[p[0] - ox, p[1] - oy] for p in pts]
                kw["labels"] = labels
        else:
            kw = dict(source=src, verbose=False, retina_masks=True, points=pts, labels=labels)
        r = _get_sam().predict(**kw)[0]
        if r.masks is None or not len(r.masks.xy):
            return []
        polys = [p for p in r.masks.xy if len(p) >= 3]
        if not polys:
            return []
        poly = max(polys, key=lambda p: cv2.contourArea(p.astype(np.float32)))
        peri = cv2.arcLength(poly.astype(np.float32), True)
        approx = cv2.approxPolyDP(poly.astype(np.float32), max(1.0, eps_frac * peri), True).reshape(-1, 2)
        approx = approx + np.array([ox, oy], dtype=approx.dtype)   # crop → full-image coords
        return approx.tolist()

    try:
        polygon = await asyncio.get_event_loop().run_in_executor(None, _run)
    except Exception as exc:
        logger.exception(f"SAM segment failed for image {image_id}")
        raise HTTPException(status_code=500, detail=f"SAM failed: {exc}")
    return {"points": polygon, "count": len(polygon)}
