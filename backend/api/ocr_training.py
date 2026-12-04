"""
OCR API — PaddleOCR text-recognition projects.

Mounted at /api/ocr. Parallels api/anomaly_training.py: its own run table, its own
manager, its own dataset layout, so the detection (YOLO) pipeline is untouched.

Training and export shell out to the paddle sidecar interpreter; everything else
(auto-label, convert, ONNX inference) runs in-process on onnxruntime. See
core/paddle_env.py for why paddle is never imported here.
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import (APIRouter, Depends, File, Form, HTTPException, UploadFile,
                     WebSocket, WebSocketDisconnect)
from loguru import logger
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from core import paddle_env
from core.auth import current_user
from core.config import settings
from core.database import (AsyncSessionLocal, ImageRecord, OCRRun, Project, User,
                           get_session, set_run_status)
from core.paths import folder_for, resolve_dir
from services.job_queue import job_queue

router = APIRouter()


async def _get_ocr_project(project_id: int, session: AsyncSession) -> Project:
    project = await session.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if (project.task_type or "detection") != "ocr":
        raise HTTPException(status_code=400,
                            detail=f"Project '{project.name}' is not an OCR project")
    return project


#: Stored in Project.ocr_det_model_path / ocr_rec_model_path to force the stock model.
STOCK_SENTINEL = "__stock__"


async def _project_model_onnx(project_id: int, kind: str,
                              session: AsyncSession) -> Optional[str]:
    """The det (or rec) ONNX this project should use.

    A path pinned in project settings wins; it may point anywhere on disk, so a model
    trained elsewhere and copied in works too. With nothing pinned — or a pin whose file
    has since been deleted — fall back to the newest exported run of that kind, and
    finally to None, which the callers read as "use the stock RapidOCR model".
    """
    project = await session.get(Project, project_id)
    pinned = (project.ocr_det_model_path if kind == "det"
              else project.ocr_rec_model_path) if project else None
    # A trained model is not automatically better than the stock one — on a 16-image project
    # the trained detector missed 11 of 224 real lines that stock found. STOCK_SENTINEL lets
    # a project say "use stock", which plain auto-pick cannot express once a run exists.
    if pinned == STOCK_SENTINEL:
        return None
    if pinned and os.path.isfile(pinned):
        return pinned
    run = (await session.execute(
        select(OCRRun).where(OCRRun.project_id == project_id, OCRRun.kind == kind,
                             OCRRun.status == "done", OCRRun.onnx_path.is_not(None))
        .order_by(OCRRun.id.desc())
    )).scalars().first()
    return run.onnx_path if (run and os.path.isfile(run.onnx_path or "")) else None


async def _project_det_onnx(project_id: int, session: AsyncSession) -> Optional[str]:
    """Det model for this project, or None → use the stock detector."""
    return await _project_model_onnx(project_id, "det", session)


async def _project_det_params(project_id: int, session: AsyncSession) -> dict:
    """This project's DBNet post-processing overrides, merged onto the defaults.

    A malformed column is ignored rather than raised: the settings form validates on save,
    so a bad value here means hand-edited data, and losing auto-label over it would be
    worse than quietly using the defaults.
    """
    from services.ocr_autolabel import merge_det_params

    project = await session.get(Project, project_id)
    raw = getattr(project, "ocr_det_params", None) if project else None
    if not raw:
        return merge_det_params(None)
    try:
        return merge_det_params(json.loads(raw))
    except (ValueError, TypeError):
        logger.warning(f"Project {project_id}: unreadable ocr_det_params, using defaults")
        return merge_det_params(None)


async def _project_rec_onnx(project_id: int, session: AsyncSession) -> Optional[str]:
    """Rec model for this project, or None → use the stock recognizer."""
    return await _project_model_onnx(project_id, "rec", session)


@router.get("/models/{project_id}")
async def list_project_ocr_models(project_id: int,
                                  session: AsyncSession = Depends(get_session)):
    """Exported det/rec models available to this project, plus what it uses today.

    Only runs that finished AND were exported appear: an unexported run has no ONNX, and
    the read pipeline can load nothing else. `effective_*` is what the project would use
    right now, so the UI can show the auto-pick instead of an empty box.
    """
    await _get_ocr_project(project_id, session)
    project = await session.get(Project, project_id)

    runs = (await session.execute(
        select(OCRRun).where(OCRRun.project_id == project_id, OCRRun.status == "done",
                             OCRRun.onnx_path.is_not(None))
        .order_by(OCRRun.id.desc())
    )).scalars().all()

    out: dict = {"det": [], "rec": []}
    for r in runs:
        kind = (r.kind or "rec")
        if kind not in out:
            continue
        if not os.path.isfile(r.onnx_path or ""):
            continue          # exported once, file since moved or deleted
        metric = f"acc {r.best_acc:.3f}" if kind == "rec" else f"hmean {r.best_acc:.3f}"
        out[kind].append({
            "run_id": r.id,
            "label": f"Run #{r.id} — {r.run_name} · {r.lang} · {metric}",
            "model_path": r.onnx_path,
            "best_acc": r.best_acc,
        })

    return {
        **out,
        "det_model_path": project.ocr_det_model_path,
        "rec_model_path": project.ocr_rec_model_path,
        "effective_det": await _project_det_onnx(project_id, session),
        "effective_rec": await _project_rec_onnx(project_id, session),
        "det_params": await _project_det_params(project_id, session),
    }


@router.get("/languages")
async def list_languages():
    """Languages offered at project creation, each with an availability flag.

    A language is only trainable once its warm-start checkpoint has been fetched
    (scripts/fetch_ppocr_pretrain.py), so the UI needs per-language readiness rather
    than a single global yes/no.
    """
    status = paddle_env.runtime_status()
    langs = paddle_env.load_languages()
    return {
        "languages": [
            {
                "code": code,
                "label": meta.get("label", code),
                "model_name": meta.get("model_name", ""),
                "rec_height": meta.get("rec_height", 48),
                "rec_width": meta.get("rec_width", 320),
                "epochs": meta.get("epochs", 150),
                "learning_rate": meta.get("learning_rate", 0.0001),
                "max_text_length": meta.get("max_text_length", 50),
                **status["languages"].get(code, {}),
            }
            for code, meta in langs.items()
        ],
        "can_train": status["can_train"],
        # The det-training tab reads runtime.det off THIS response (ocr.js), so it must be
        # here — not only under /api/ocr/runtime — or the Start button stays disabled.
        "det": status["det"],
    }


@router.get("/runtime")
async def get_runtime():
    """Sidecar health — drives the 'PaddleOCR runtime not configured' banner."""
    return paddle_env.runtime_status()


# ── Auto-label ───────────────────────────────────────────────────────────────

def _ocr_shape(s: dict) -> dict:
    """A RapidOCR result as a LabelMe shape. `description` mirrors the text so desktop
    LabelMe can display it; `transcription` is what our converter reads."""
    return {
        "label": "text",
        "points": s["points"],
        "group_id": None,
        "shape_type": "polygon",
        "flags": {},
        "transcription": s["transcription"],
        "difficult": False,
        "description": s["transcription"],
    }


@router.post("/auto-label/{image_id}")
async def auto_label_image(
    image_id: int,
    min_score: float = 0.5,
    session: AsyncSession = Depends(get_session),
):
    """Pre-fill one image with quads + transcriptions.

    Unlike the YOLO equivalent this ignores project.ai_model_path (a .pt): the OCR
    pipeline reads its det/rec ONNX from the project's OCR model settings, falling back
    to the stock RapidOCR models when neither is pinned or trained.
    """
    from services import ocr_autolabel

    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    await _get_ocr_project(record.project_id, session)
    if not os.path.isfile(record.filepath):
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    det_onnx = await _project_det_onnx(record.project_id, session)
    rec_onnx = await _project_rec_onnx(record.project_id, session)
    det_params = await _project_det_params(record.project_id, session)
    try:
        shapes = await asyncio.get_event_loop().run_in_executor(
            None, ocr_autolabel.detect_and_read, record.filepath, min_score,
            det_onnx, rec_onnx, det_params
        )
    except ocr_autolabel.OcrEngineUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.warning(f"Auto-label failed for image {image_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Auto-label failed: {exc}")

    return {"shapes": shapes, "count": len(shapes),
            "engine": f"{'vf-det' if det_onnx else 'stock-det'} + {'vf-rec' if rec_onnx else 'stock-rec'}"}


@router.get("/auto-label-pending/{project_id}")
async def auto_label_pending(project_id: int,
                             session: AsyncSession = Depends(get_session)):
    """How many images have no boxes yet — i.e. what "auto-label new" would touch."""
    await _get_ocr_project(project_id, session)
    images = (await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )).scalars().all()
    pending = [r for r in images if not r.annotated]
    return {
        "total": len(images),
        "pending": len(pending),
        "labelled": len(images) - len(pending),
        "filenames": [r.filename for r in pending[:50]],
    }


@router.post("/auto-label-batch/{project_id}")
async def auto_label_batch(
    project_id: int,
    min_score: float = 0.5,
    scope: str = "new",     # "new" = images with no boxes yet | "all" = re-label everything
    session: AsyncSession = Depends(get_session),
):
    """Auto-label images in the project, writing LabelMe JSON per image.

    scope="new" is the normal case: label only images that have no boxes yet, so adding
    a batch of photos to an existing project does not re-run (and overwrite) the ones a
    human has already corrected.

    "Has boxes" is judged by ImageRecord.annotated, not by the annotation file existing —
    an empty JSON left behind by a stray save would otherwise mark an image as done
    forever and it could never be auto-labelled.
    """
    from services import ocr_autolabel

    if scope not in ("new", "all"):
        raise HTTPException(status_code=400, detail="scope must be 'new' or 'all'")

    project = await _get_ocr_project(project_id, session)
    images = (await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )).scalars().all()

    ann_dir = resolve_dir(settings.annotations_dir, project_id, project.name, create=True)
    det_onnx = await _project_det_onnx(project_id, session)
    rec_onnx = await _project_rec_onnx(project_id, session)
    det_params = await _project_det_params(project_id, session)
    processed = skipped = failed = boxes = 0

    for rec in images:
        stem = os.path.splitext(rec.filename)[0]
        ann_path = os.path.join(ann_dir, f"{stem}.json")
        if scope == "new" and rec.annotated:
            skipped += 1
            continue
        if not os.path.isfile(rec.filepath):
            failed += 1
            continue
        try:
            shapes = await asyncio.get_event_loop().run_in_executor(
                None, ocr_autolabel.detect_and_read, rec.filepath, min_score,
                det_onnx, rec_onnx, det_params
            )
            rel = os.path.relpath(os.path.abspath(rec.filepath),
                                  os.path.dirname(os.path.abspath(ann_path))).replace("\\", "/")
            payload = {
                "version": "5.0.0",
                "flags": {},
                "shapes": [_ocr_shape(s) for s in shapes],
                "imagePath": rel,
                "imageData": None,
                "imageHeight": rec.height,
                "imageWidth": rec.width,
            }
            with open(ann_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            rec.annotated = len(shapes) > 0
            if rec.annotated:
                rec.annotation_path = ann_path
            session.add(rec)
            processed += 1
            boxes += len(shapes)
        except ocr_autolabel.OcrEngineUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except Exception as exc:
            logger.warning(f"Batch auto-label failed for image {rec.id}: {exc}")
            failed += 1

    await session.commit()
    logger.info(f"OCR batch auto-label project {project_id} (scope={scope}): "
                f"processed={processed} boxes={boxes} skipped={skipped} failed={failed}")
    return {"scope": scope, "processed": processed, "boxes": boxes,
            "skipped": skipped, "failed": failed}


# ── Convert (quads → crops → rec_gt → train/val) ─────────────────────────────

class ConvertRequest(BaseModel):
    project_id: int
    train_split: float = 0.8
    seed: int = 42
    group_by_image: bool = True
    include_difficult: bool = False


def _dataset_dir(project_id: int, name: str) -> str:
    return resolve_dir(settings.datasets_dir, project_id, name, create=True)


@router.post("/convert")
async def convert_dataset(req: ConvertRequest,
                          session: AsyncSession = Depends(get_session)):
    """Crop every transcribed quad and write the PaddleOCR rec dataset."""
    from services import ocr_converter

    project = await _get_ocr_project(req.project_id, session)
    lang = project.ocr_lang or "en"
    try:
        dict_src = str(paddle_env.dict_path(lang))
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not os.path.isfile(dict_src):
        raise HTTPException(status_code=400,
                            detail=f"Charset file missing for '{lang}': {dict_src}")

    img_dir = resolve_dir(settings.images_dir, req.project_id, project.name)
    ann_dir = resolve_dir(settings.annotations_dir, req.project_id, project.name)
    ds_dir = _dataset_dir(req.project_id, project.name)

    try:
        report = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: ocr_converter.convert_project_to_rec(
                req.project_id, img_dir, ann_dir, ds_dir, dict_src,
                train_split=req.train_split,
                seed=req.seed,
                group_by_image=req.group_by_image,
                include_difficult=req.include_difficult,
                default_rec_height=int(
                    paddle_env.get_language(lang).get("rec_height", 48) or 48),
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(f"OCR convert failed for project {req.project_id}")
        raise HTTPException(status_code=500, detail=f"Convert failed: {exc}")

    report["lang"] = lang
    return report


@router.get("/dataset-info/{project_id}")
async def dataset_info(project_id: int, session: AsyncSession = Depends(get_session)):
    """Convert report + the train/val crop lists that back the crop browser."""
    from services import ocr_converter

    project = await _get_ocr_project(project_id, session)
    ds_dir = resolve_dir(settings.datasets_dir, project_id, project.name)
    report = ocr_converter.load_report(ds_dir)
    if not report:
        return {"converted": False}
    return {
        "converted": True,
        "report": report,
        "train": ocr_converter.read_split(ds_dir, "train"),
        "val": ocr_converter.read_split(ds_dir, "val"),
    }


@router.get("/crop/{project_id}")
async def get_crop(project_id: int, path: str,
                   session: AsyncSession = Depends(get_session)):
    """Serve one crop image for the browser.

    `path` is a rec_gt-relative path like "crop_img/x.jpg". It comes from the client, so
    it is resolved and then confirmed to sit inside the project's own dataset dir —
    otherwise it is a path-traversal read of arbitrary files.
    """
    from fastapi.responses import FileResponse

    project = await _get_ocr_project(project_id, session)
    base = Path(resolve_dir(settings.datasets_dir, project_id, project.name)) / "ocr"
    target = (base / path).resolve()
    if not str(target).startswith(str(base.resolve())):
        raise HTTPException(status_code=400, detail="Invalid crop path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Crop not found")
    return FileResponse(str(target), media_type="image/jpeg")


# ── Training ─────────────────────────────────────────────────────────────────

class OCRTrainConfig(BaseModel):
    project_id: int
    run_name: str = "rec"
    kind: str = "rec"               # rec (read the text) | det (find the boxes)
    epochs: int = 40
    batch_size: int = 4
    # The rec input size. Height is fixed for the model; WIDTH must cover the longest
    # line — the reference config uses 1600 for long part labels, and a line squeezed
    # into 320px is unreadable, so this is the knob that matters most after epochs.
    rec_height: int = 48
    rec_width: int = 320
    learning_rate: float = 0.0001
    max_text_length: int = 0        # 0 → take it from the convert report
    use_gpu: bool = True
    # "" = the language's cold-start checkpoint; "__run_{id}__" = warm-start from a
    # previous run of this project (mirrors the YOLO trainer's convention).
    pretrained_model: str = ""

    # ── Advanced (0 / default → keep the base config's value) ────────────────
    warmup_epoch: int = 0
    augment: bool = True            # RecAug + RecConAug
    regularizer_factor: float = 0.0
    eval_interval: int = 0          # iters between evals; 0 → once per epoch


class OCRRunResponse(BaseModel):
    id: int
    project_id: int
    run_name: str
    kind: str = "rec"
    lang: str
    epochs: int
    batch_size: int
    rec_height: int
    rec_width: int
    max_text_length: int
    learning_rate: float
    status: str
    current_epoch: int
    best_acc: float
    best_norm_edit_dis: float
    output_dir: str
    config_path: str
    onnx_path: Optional[str] = None
    created_at: datetime
    finished_at: Optional[datetime] = None
    error_message: Optional[str] = None


async def _resolve_pretrained(project_id: int, lang: str, spec: str,
                              session: AsyncSession, kind: str = "rec") -> str:
    """Turn a pretrained selection into an extension-less checkpoint path.

    Paddle appends '.pdparams' itself, so what we return deliberately has no suffix.
    kind picks the cold-start default: the language's rec checkpoint, or the shared det one.
    """
    spec = (spec or "").strip()
    if spec.startswith("__run_") and spec.endswith("__"):
        try:
            prev_id = int(spec[6:-2])
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Bad pretrained spec: {spec}")
        prev = await session.get(OCRRun, prev_id)
        if not prev or prev.project_id != project_id:
            raise HTTPException(status_code=404, detail=f"Run {prev_id} not found")
        ckpt = Path(prev.output_dir) / "best_accuracy"
        if not ckpt.with_suffix(".pdparams").is_file():
            raise HTTPException(status_code=400,
                                detail=f"Run {prev_id} has no best_accuracy.pdparams to resume from")
        return str(ckpt)

    if spec:
        return spec

    if kind == "det":
        p = paddle_env.det_pretrained_prefix()
        if not p or not p.with_suffix(".pdparams").is_file():
            raise HTTPException(
                status_code=400,
                detail="No detection checkpoint. Fetch it: "
                       "python scripts/fetch_ppocr_pretrain.py det")
        return str(p)

    if not paddle_env.pretrained_available(lang):
        raise HTTPException(
            status_code=400,
            detail=f"No pretrained checkpoint for '{lang}'. Fetch it first: "
                   f"python scripts/fetch_ppocr_pretrain.py {lang}",
        )
    return str(paddle_env.pretrained_prefix(lang))


def _assert_runtime_ready() -> None:
    """The paddle sidecar has to exist before any kind of run is worth creating."""
    if not paddle_env.runtime_status()["can_train"]:
        raise HTTPException(
            status_code=503,
            detail="PaddleOCR runtime not found. Create the sidecar venv "
                   "(.venv-paddle) from requirements-paddle.txt, or set paddle_python_exe "
                   "in Settings.",
        )


async def _create_run(config: OCRTrainConfig, kind: str, project: Project,
                      session: AsyncSession) -> OCRRun:
    """Validate, template the yml and persist one queued run. Does NOT submit it.

    Split out of the endpoint so /start and /start-both build a run the same way — the
    config templating below is where the two kinds genuinely differ, and having one copy of
    it is what keeps "train both" from drifting away from "train one".
    """
    from services import ocr_config, ocr_converter

    lang = project.ocr_lang or "en"
    ds_dir = resolve_dir(settings.datasets_dir, config.project_id, project.name)
    ocr_dir = Path(ds_dir) / "ocr"
    # rec reads crops (rec_train/rec_val); det reads whole-image labels (det_train/det_val).
    need = "rec" if kind == "rec" else "det"
    if not (ocr_dir / f"{need}_train.txt").is_file():
        raise HTTPException(status_code=400,
                            detail=f"No {need} dataset. Build it on the Annotate page first.")
    val_file = ocr_dir / f"{need}_val.txt"
    if not val_file.is_file() or not val_file.stat().st_size:
        raise HTTPException(status_code=400,
                            detail=f"{need}_val.txt is empty — rebuild the dataset.")

    # One active run per project PER KIND: det and rec can both be queued (the GPU queue
    # runs them together when the VRAM fits, otherwise back to back), but the same kind
    # must not pile up twice.
    active = (await session.execute(
        select(OCRRun).where(OCRRun.project_id == config.project_id,
                             OCRRun.kind == kind,
                             OCRRun.status.in_(("running", "queued", "exporting")))
    )).scalars().first()
    if active:
        raise HTTPException(status_code=409,
                            detail=f"A {kind} run is already active for this project (run {active.id})")

    report = ocr_converter.load_report(ds_dir) or {}
    output_dir = os.path.join(settings.models_dir, "ocr",
                              folder_for(config.project_id, project.name), config.run_name)
    os.makedirs(output_dir, exist_ok=True)
    train_samples = sum(1 for _ in open(ocr_dir / f"{need}_train.txt", encoding="utf-8"))
    max_len = config.max_text_length or max(25, int(report.get("max_text_length") or 0) + 5)

    try:
        if kind == "det":
            if not paddle_env.det_pretrained_available() and not config.pretrained_model:
                raise HTTPException(
                    status_code=400,
                    detail="No detection checkpoint. Fetch it: "
                           "python scripts/fetch_ppocr_pretrain.py det")
            pretrained = await _resolve_pretrained(config.project_id, lang,
                                                   config.pretrained_model, session, kind="det")
            cfg_path = ocr_config.build_det_config(
                dataset_dir=ds_dir,
                output_dir=output_dir,
                epochs=config.epochs,
                batch_size=config.batch_size,
                image_size=config.rec_width if config.rec_width >= 320 else 640,
                # 0.0001, not the 0.001 the upstream config uses: that value is for training a detector
                # from scratch on a large corpus. Fine-tuning the pretrained PP-OCRv4 detector on a few
                # hundred label photos at 0.001 destroys it — measured on a 16-image project, eval hmean
                # fell 0.745 -> 0.084 within three evaluations while the training loss kept dropping, so
                # the saved 'best' checkpoint was epoch 1, i.e. the pretrained weights. At 0.0001 the
                # same data reaches hmean 0.899 with recall 1.000 in 20 epochs.
                learning_rate=config.learning_rate if config.learning_rate else 0.0001,
                pretrained_model=pretrained,
                use_gpu=config.use_gpu,
                warmup_epoch=config.warmup_epoch,
                train_samples=train_samples,
                eval_interval=config.eval_interval,
            )
        else:
            pretrained = await _resolve_pretrained(config.project_id, lang,
                                                   config.pretrained_model, session)
            longest = int(report.get("max_text_length") or 0)
            if longest and max_len < longest:
                raise HTTPException(
                    status_code=400,
                    detail=f"max_text_length={max_len} is shorter than the longest label "
                           f"({longest} chars) — those labels would be truncated.")
            cfg_path = ocr_config.build_config(
                lang=lang, dataset_dir=ds_dir, output_dir=output_dir,
                dict_path=str(ocr_dir / "dict.txt"),
                epochs=config.epochs, batch_size=config.batch_size,
                rec_height=config.rec_height, rec_width=config.rec_width,
                max_text_length=max_len, learning_rate=config.learning_rate,
                pretrained_model=pretrained, use_gpu=config.use_gpu,
                train_samples=train_samples, warmup_epoch=config.warmup_epoch,
                augment=config.augment, regularizer_factor=config.regularizer_factor,
                eval_interval=config.eval_interval,
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("OCR config templating failed")
        raise HTTPException(status_code=500, detail=f"Config build failed: {exc}")

    run = OCRRun(
        project_id=config.project_id,
        run_name=config.run_name,
        kind=kind,
        lang=lang,
        epochs=config.epochs,
        batch_size=config.batch_size,
        rec_height=config.rec_height,
        rec_width=config.rec_width,
        max_text_length=max_len,
        learning_rate=config.learning_rate,
        pretrained_model=pretrained,
        dataset_dir=str(ocr_dir),
        config_path=cfg_path,
        output_dir=output_dir,
        status="queued",          # the global GPU queue promotes it to "running"
        config_json=config.model_dump_json(),
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)
    return run


# Peak VRAM of a 1-epoch run, measured on this stack (paddle 3.2.2, cu129) with nvidia-smi:
#   rec  batch 8  at 48x320 -> 2.60 GB
#   det  batch 4  at 640    -> 3.15 GB
# Split into a fixed cost (weights, optimiser, CUDA context) plus a per-sample cost that
# scales with the input area, which is what actually grows with batch size and image size.
# The queue's own live-free-VRAM check is the backstop if this under-estimates.
_VRAM_FIXED = {"rec": 1.2, "det": 1.5}
_VRAM_PER_SAMPLE = {"rec": 0.18, "det": 0.40}     # GB per batch item at the reference size
_VRAM_REF_AREA = {"rec": 48 * 320, "det": 640 * 640}
_VRAM_SAFETY = 1.15                               # headroom over the measurement


def _vram_estimate(kind: str, config: OCRTrainConfig) -> float:
    """Estimated peak VRAM in GB for this run.

    Without this every OCR job claimed a flat 4 GB, so two of them "needed" 8 GB and the
    queue refused to overlap them on an 8 GB card — even though the pair actually measures
    5.75 GB together. Scaling the estimate by what the run is really doing is what lets
    det and rec train side by side.
    """
    k = "det" if kind == "det" else "rec"
    if k == "det":
        side = config.rec_width if config.rec_width >= 320 else 640
        area = side * side
    else:
        area = max(1, config.rec_height * config.rec_width)
    scale = area / _VRAM_REF_AREA[k]
    need = _VRAM_FIXED[k] + _VRAM_PER_SAMPLE[k] * max(1, config.batch_size) * scale
    return round(min(16.0, max(1.5, need * _VRAM_SAFETY)), 2)


async def _submit_run(run: OCRRun, use_gpu: bool, project: Project, user: User,
                      config: OCRTrainConfig | None = None) -> None:
    """Hand one prepared run to the global GPU queue."""
    from services.ocr_trainer import ocr_training_manager

    run_id, cfg_path = run.id, run.config_path
    vram = _vram_estimate(run.kind or "rec", config) if config else 4.0

    async def _run_and_finalise() -> None:
        await ocr_training_manager.run_training(run_id, cfg_path, use_gpu)
        final_status = ocr_training_manager.get_status(run_id)
        metrics = ocr_training_manager.get_metrics(run_id)
        async with AsyncSessionLocal() as db:
            db_run = await db.get(OCRRun, run_id)
            if db_run:
                db_run.status = final_status
                db_run.finished_at = datetime.utcnow()
                db_run.current_epoch = int(metrics.get("epoch") or db_run.current_epoch)
                db_run.best_acc = float(metrics.get("best_acc") or db_run.best_acc)
                db_run.best_norm_edit_dis = float(
                    metrics.get("best_norm_edit_dis") or db_run.best_norm_edit_dis)
                if final_status == "failed":
                    tail = ocr_training_manager.get_logs(run_id)[-4:]
                    db_run.error_message = (metrics.get("error") or " | ".join(tail))[:2000]
                db.add(db_run)
                await db.commit()

    async def _job() -> None:
        await set_run_status(OCRRun, run_id, "running")
        await _run_and_finalise()

    async def _cancelled() -> None:
        await set_run_status(OCRRun, run_id, "cancelled", finished=True)

    await job_queue.submit(
        kind="ocr", run_id=run_id, project_id=run.project_id,
        project_name=project.name, user=user.username,
        run=_job, on_cancel=_cancelled, vram_need_gb=vram,
    )


@router.post("/start", response_model=OCRRunResponse)
async def start_training(config: OCRTrainConfig,
                         user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
    project = await _get_ocr_project(config.project_id, session)
    _assert_runtime_ready()
    kind = config.kind if config.kind in ("rec", "det") else "rec"

    run = await _create_run(config, kind, project, session)
    await _submit_run(run, config.use_gpu, project, user, config)
    logger.info(f"OCR run {run.id} queued (project {config.project_id}, kind {kind})")
    return OCRRunResponse(**run.model_dump())


class OCRTrainBothConfig(BaseModel):
    """One request that starts a detection run and a recognition run.

    Two full configs rather than one shared set of numbers: det trains on whole images at
    640px and rec on 48px crops, so epochs, batch size and learning rate have no sensible
    common value. project_id and use_gpu come from the top level so the two halves cannot
    disagree about which project they belong to.
    """
    project_id: int
    use_gpu: bool = True
    det: OCRTrainConfig
    rec: OCRTrainConfig


@router.post("/start-both", response_model=List[OCRRunResponse])
async def start_training_both(config: OCRTrainBothConfig,
                              user: User = Depends(current_user),
                              session: AsyncSession = Depends(get_session)):
    """Queue a det run and a rec run together.

    Both are created BEFORE either is submitted: creating a run writes a yml and a row, and
    the second one can still be rejected (no det checkpoint, empty det_val.txt, a run of
    that kind already active). Submitting as we go would leave the first half running while
    the caller is told the request failed — so validate both, then hand both to the queue.

    Whether they then overlap is the queue's call, not ours: it admits a second job only
    while the running set's estimated VRAM still fits (see services/job_queue.py). On a GPU
    with room they train side by side; on a smaller one the second starts as the first
    frees the card. Either way it is one button and no waiting around to press the next.
    """
    project = await _get_ocr_project(config.project_id, session)
    _assert_runtime_ready()

    det_cfg = config.det.model_copy(update={"project_id": config.project_id,
                                            "kind": "det", "use_gpu": config.use_gpu})
    rec_cfg = config.rec.model_copy(update={"project_id": config.project_id,
                                            "kind": "rec", "use_gpu": config.use_gpu})
    if det_cfg.run_name.strip() == rec_cfg.run_name.strip():
        # Same run_name means the same output_dir, and the two trainings would overwrite
        # each other's checkpoints halfway through.
        raise HTTPException(status_code=400,
                            detail="det and rec need different run names — they share an "
                                   "output folder otherwise")

    det_run = await _create_run(det_cfg, "det", project, session)
    try:
        rec_run = await _create_run(rec_cfg, "rec", project, session)
    except HTTPException:
        # Roll the det row back so a rejected request leaves nothing queued behind it.
        await session.delete(det_run)
        await session.commit()
        raise

    await _submit_run(det_run, config.use_gpu, project, user, det_cfg)
    await _submit_run(rec_run, config.use_gpu, project, user, rec_cfg)
    logger.info(f"OCR runs {det_run.id} (det) + {rec_run.id} (rec) queued together "
                f"for project {config.project_id}")
    return [OCRRunResponse(**det_run.model_dump()), OCRRunResponse(**rec_run.model_dump())]



@router.post("/stop/{run_id}")
async def stop_training(run_id: int, session: AsyncSession = Depends(get_session)):
    from services.ocr_trainer import ocr_training_manager

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    ocr_training_manager.stop(run_id)
    # Status is NOT written here: the streaming loop observes the terminate, sets
    # "stopped", and _run_and_finalise persists it. Writing it now would race.
    return {"status": "stopping", "run_id": run_id}


@router.get("/status/{run_id}")
async def get_run_status(run_id: int, session: AsyncSession = Depends(get_session)):
    from services.ocr_trainer import ocr_training_manager

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    live = ocr_training_manager.get_status(run_id)
    metrics = ocr_training_manager.get_metrics(run_id)
    # Live state wins while the process is alive; the DB row is the record afterwards.
    status = live if run.status in ("running", "exporting") and live != "pending" else run.status
    return {
        "id": run.id,
        "status": status,
        "current_epoch": metrics.get("epoch", run.current_epoch),
        "total_epochs": run.epochs,
        "best_acc": metrics.get("best_acc", run.best_acc),
        "metrics": metrics,
        "error_message": run.error_message,
    }


@router.get("/runs/{project_id}", response_model=List[OCRRunResponse])
async def list_runs(project_id: int, session: AsyncSession = Depends(get_session)):
    from services.ocr_trainer import ocr_training_manager

    runs = (await session.execute(
        select(OCRRun).where(OCRRun.project_id == project_id).order_by(OCRRun.id.desc())
    )).scalars().all()

    # Repair rows left "running" by a crash the startup sweep didn't see (e.g. the
    # trainer died but the server stayed up).
    for run in runs:
        if run.status in ("running", "exporting"):
            live = ocr_training_manager.get_status(run.id)
            if live in ("done", "failed", "stopped"):
                run.status = live
                run.finished_at = datetime.utcnow()
                session.add(run)
            elif live == "pending":
                has_weights = (Path(run.output_dir) / "best_accuracy.pdparams").is_file()
                run.status = "done" if has_weights else "interrupted"
                run.finished_at = datetime.utcnow()
                session.add(run)
    await session.commit()

    return [OCRRunResponse(**r.model_dump()) for r in runs]


@router.delete("/runs/{run_id}")
async def delete_run(run_id: int, session: AsyncSession = Depends(get_session)):
    import shutil

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status in ("running", "exporting"):
        raise HTTPException(status_code=409, detail="Stop the run before deleting it")
    if run.output_dir and os.path.isdir(run.output_dir):
        shutil.rmtree(run.output_dir, ignore_errors=True)
    await session.delete(run)
    await session.commit()
    return {"status": "deleted", "run_id": run_id}


@router.get("/logs/{run_id}")
async def get_logs(run_id: int):
    from services.ocr_trainer import ocr_training_manager
    return {"lines": ocr_training_manager.get_logs(run_id)}


@router.get("/history/{run_id}")
async def get_history(run_id: int, session: AsyncSession = Depends(get_session)):
    """Metric series for the loss curve.

    Live from the trainer's memory while running; otherwise rebuilt from paddle's
    train.log, so a finished run (or one from before a server restart) still charts.
    """
    from services import ocr_trainer as _t
    from services.ocr_trainer import ocr_training_manager

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    points = ocr_training_manager.get_history(run_id)
    source = "live"
    if not points and run.output_dir:
        points = _t.parse_log_file(os.path.join(run.output_dir, "train.log"))
        source = "train.log"

    losses = [p["loss"] for p in points if p.get("t") == "train" and p.get("loss") is not None]
    return {
        "run_id": run_id,
        "status": run.status,
        "source": source,
        "points": points,
        "total_epochs": run.epochs,
        # Cheap divergence signal: a loss that is not below where it started, or is NaN,
        # means the run is not learning — worth surfacing rather than making the user
        # squint at the curve.
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_min": min(losses) if losses else None,
    }


# ── Export (inference model → ONNX + sidecar) ────────────────────────────────

class ExportRequest(BaseModel):
    opset: int = 14
    use_gpu: bool = True
    custom_name: str = ""


def _pick_checkpoint(output_dir: str) -> Optional[str]:
    """Best available checkpoint prefix, extension-less.

    Prefer best_accuracy. But paddle only writes it when eval *improves*, so a short run
    (or one whose accuracy never moved) legitimately has only `latest` — exporting
    should still work rather than dying on a missing file.
    """
    out = Path(output_dir)
    for name in ("best_accuracy", "latest"):
        if (out / f"{name}.pdparams").is_file():
            return str(out / name)
    return None


@router.post("/export/{run_id}")
async def export_run(run_id: int, req: ExportRequest,
                     user: User = Depends(current_user),
                     session: AsyncSession = Depends(get_session)):
    """tools/export_model.py → paddle2onnx → .onnx + a .rec.json sidecar.

    The sidecar is not optional bookkeeping: an ONNX rec model is unusable without the
    exact charset and input height it was trained with, and nothing inside the .onnx
    records them. The reference has no sidecar, which is precisely why its rec height is
    a footgun.
    """
    from services import ocr_config as ocr_cfg
    from services.ocr_trainer import ocr_training_manager

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status in ("running", "exporting"):
        raise HTTPException(status_code=409, detail="Run is still active")

    # Export runs on the EXPORT interpreter (paddle 2.6.1 CPU in Docker) — the classic
    # export_model.py path is broken under the training venv's paddle 3.x PIR. On the .exe
    # this resolves to the same 2.6.1 interpreter as training, so nothing changes there.
    py = paddle_env.resolve_paddle_export_python()
    paddle_dir = paddle_env.paddleocr_dir()
    if not py:
        raise HTTPException(status_code=503, detail="PaddleOCR runtime not found")
    if not os.path.isfile(run.config_path):
        raise HTTPException(status_code=400, detail=f"Config missing: {run.config_path}")

    ckpt = _pick_checkpoint(run.output_dir)
    if not ckpt:
        raise HTTPException(
            status_code=400,
            detail="No checkpoint in this run (no best_accuracy.pdparams or latest.pdparams).",
        )

    is_det = (run.kind or "rec") == "det"
    out = Path(run.output_dir)
    inf_dir = out / "inference"
    default_name = f"det_run{run.id}" if is_det else f"{run.lang}_rec_run{run.id}"
    name = (req.custom_name or default_name).strip()
    onnx_path = out / f"{name}.onnx"

    run.status = "exporting"
    session.add(run)
    await session.commit()

    async def _do_export() -> None:
        loop = asyncio.get_event_loop()
        try:
            # 1. dygraph checkpoint → static inference model
            cmd = [py, "tools/export_model.py", "-c", run.config_path,
                   "-o", f"Global.pretrained_model={Path(ckpt).as_posix()}",
                   f"Global.save_inference_dir={inf_dir.as_posix()}",
                   f"Global.use_gpu={'true' if req.use_gpu else 'false'}"]
            rc = await loop.run_in_executor(
                None, ocr_training_manager.run_subprocess, run_id, cmd, paddle_dir)
            if rc != 0:
                raise RuntimeError(f"export_model.py failed (exit {rc})")

            # Paddle 2.x emits inference.pdmodel; 3.x emits inference.json. Check for
            # both and say which is missing, rather than handing paddle2onnx a ghost.
            pdmodel = inf_dir / "inference.pdmodel"
            pdjson = inf_dir / "inference.json"
            if pdmodel.is_file():
                model_filename = "inference.pdmodel"
            elif pdjson.is_file():
                model_filename = "inference.json"
            else:
                raise RuntimeError(f"No inference model produced in {inf_dir}")

            # 2. static model → ONNX
            cmd = paddle_env.resolve_paddle2onnx(py) + [
                "--model_dir", str(inf_dir),
                "--model_filename", model_filename,
                "--params_filename", "inference.pdiparams",
                "--save_file", str(onnx_path),
                "--opset_version", str(req.opset),
                "--enable_onnx_checker", "True",
            ]
            rc = await loop.run_in_executor(
                None, ocr_training_manager.run_subprocess, run_id, cmd, paddle_dir)
            if rc != 0 or not onnx_path.is_file():
                raise RuntimeError(f"paddle2onnx failed (exit {rc})")

            # 3. the sidecar
            if is_det:
                # Detection: just enough for RapidOCR to load it as its det model. No
                # charset — det does not read text, it finds boxes.
                sidecar = out / f"{name}.det.json"
                with open(sidecar, "w", encoding="utf-8") as f:
                    json.dump({
                        "kind": "det",
                        "algorithm": "DB",
                        "limit_side_len": 960,
                        "run_id": run.id,
                        "checkpoint": Path(ckpt).name,
                    }, f, ensure_ascii=False, indent=2)
            else:
                # Recognition: charset + input height, without which the ONNX is dead.
                dict_file = Path(run.dataset_dir) / "dict.txt"
                chars = []
                if dict_file.is_file():
                    with open(dict_file, "r", encoding="utf-8") as f:
                        chars = [ln.rstrip("\n").rstrip("\r") for ln in f]
                sidecar = out / f"{name}.rec.json"
                with open(sidecar, "w", encoding="utf-8") as f:
                    json.dump({
                        "dict": chars,
                        "rec_image_shape": [3, run.rec_height, run.rec_width],
                        "use_space_char": True,
                        "lang": run.lang,
                        "algorithm": "SVTR_LCNet",
                        "max_text_length": run.max_text_length,
                        "run_id": run.id,
                        "checkpoint": Path(ckpt).name,
                    }, f, ensure_ascii=False, indent=2)

            ocr_training_manager.log(run_id, f"--- exported {onnx_path.name} ---")
            async with AsyncSessionLocal() as db:
                r = await db.get(OCRRun, run_id)
                if r:
                    r.onnx_path = str(onnx_path)
                    r.status = "done"
                    db.add(r)
                    await db.commit()
        except Exception as exc:
            logger.exception(f"OCR export failed for run {run_id}")
            ocr_training_manager.log(run_id, f"ERROR: {exc}")
            async with AsyncSessionLocal() as db:
                r = await db.get(OCRRun, run_id)
                if r:
                    r.status = "failed"
                    r.error_message = str(exc)[:2000]
                    db.add(r)
                    await db.commit()

    # Export drives the GPU too (export_model.py runs the net once), so it queues behind
    # any training rather than fighting it for memory.
    async def _cancelled() -> None:
        await set_run_status(OCRRun, run_id, "done", finished=True)   # nothing was changed

    await job_queue.submit(
        kind="ocr-export", run_id=run_id, project_id=run.project_id,
        project_name=(await session.get(Project, run.project_id)).name,
        user=user.username, run=_do_export, on_cancel=_cancelled,
    )
    return {"status": "exporting", "run_id": run_id,
            "onnx_path": str(onnx_path), "checkpoint": Path(ckpt).name}


# ── Inference ────────────────────────────────────────────────────────────────

@router.post("/evaluate/{run_id}")
async def evaluate_run(run_id: int, session: AsyncSession = Depends(get_session)):
    """Score the exported ONNX over rec_val.txt and compare with the training metric.

    This is the guard against the classic silent failure: the model trains to 0.93 and
    the ONNX then reads nothing, because the preprocessing or the CTC decode disagrees
    with how it was trained. The two accuracies must match closely.
    """
    from services import ocr_infer

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if not run.onnx_path or not os.path.isfile(run.onnx_path):
        raise HTTPException(status_code=400, detail="Run has no exported ONNX — export it first")

    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, ocr_infer.evaluate_val_set, run.onnx_path, run.dataset_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception(f"OCR evaluate failed for run {run_id}")
        raise HTTPException(status_code=500, detail=f"Evaluate failed: {exc}")

    train_acc = run.best_acc or 0.0
    onnx_acc = result["accuracy"]
    gap = abs(train_acc - onnx_acc)
    result.update({
        "train_acc": train_acc,
        "onnx_acc": onnx_acc,
        "gap": round(gap, 6),
        # A large gap means the ONNX path disagrees with training — almost always the
        # preprocessing, the charset, or the rec height.
        "consistent": gap <= 0.05 or train_acc == 0.0,
    })
    return result


@router.post("/predict/{run_id}")
async def predict(run_id: int, file: UploadFile = File(...),
                  min_score: float = 0.3, det_run_id: int = -1,
                  session: AsyncSession = Depends(get_session)):
    """Full-page OCR: a detector finds the text regions, our fine-tuned rec ONNX reads them.

    det_run_id picks the detector: -1 = auto (this project's newest trained det, else stock),
    0 = force the stock RapidOCR detector, N = a specific trained det run. This is what lets
    the UI test a chosen det + rec pair together.
    """
    import base64

    import cv2
    import numpy as np
    from services import ocr_autolabel, ocr_converter, ocr_infer

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if not run.onnx_path or not os.path.isfile(run.onnx_path):
        raise HTTPException(status_code=400, detail="Run has no exported ONNX — export it first")

    # Detection model: explicit choice (det_run_id) wins; 0 forces stock; -1 auto-picks this
    # project's newest exported det run, else the stock RapidOCR detector.
    det_onnx = None
    if det_run_id > 0:
        det_run = await session.get(OCRRun, det_run_id)
        if not det_run or (det_run.kind or "rec") != "det":
            raise HTTPException(status_code=400, detail="det_run_id is not a detection run")
        det_onnx = det_run.onnx_path if os.path.isfile(det_run.onnx_path or "") else None
    elif det_run_id < 0:
        # Same resolution the auto-label path uses, so "auto" here means what the project
        # settings say — not a second, silently different auto-pick.
        det_onnx = await _project_det_onnx(run.project_id, session)
    det_params = await _project_det_params(run.project_id, session)

    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    # Snapshot ORM columns HERE, on the event-loop thread. Reading them inside the
    # executor thread below would touch the async session cross-thread — SQLAlchemy's
    # greenlet guard turns that into an opaque 500.
    onnx_path = run.onnx_path

    def _run() -> dict:
        # Detect with our own det model when trained, else the stock one; then substitute
        # OUR recognizer for the rec step.
        engine = ocr_autolabel.get_engine_with_det(det_onnx, det_params)
        det_res, _ = engine(img, use_det=True, use_cls=True, use_rec=False)
        boxes = [np.array(b, dtype=np.float32) for b in (det_res or [])]

        sess = ocr_infer.get_session(onnx_path)
        crops, kept = [], []
        for b in boxes:
            crop = ocr_converter.crop_quad(img, b)
            if crop is None or crop.shape[0] < 4 or crop.shape[1] < 4:
                continue
            crops.append(crop)
            kept.append(b)

        results = sess.read_batch(crops) if crops else []
        min_chars = int(det_params.get("min_chars") or 0)
        overlay = img.copy()
        out = []
        for b, (text, conf) in zip(kept, results):
            if conf < min_score:
                continue
            if min_chars and len((text or "").strip()) < min_chars:
                continue
            pts = ocr_converter.order_quad(b).astype(np.int32)
            cv2.polylines(overlay, [pts], True, (0, 220, 160), 2)
            cv2.putText(overlay, text, (int(pts[0][0]), max(14, int(pts[0][1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 160), 2)
            out.append({"points": pts.tolist(), "text": text, "score": round(conf, 4)})

        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return {
            "boxes": out,
            "count": len(out),
            "engine": f"{'visionforge-det' if det_onnx else 'stock-det'} + visionforge-rec-onnx",
            "overlay_b64": base64.b64encode(buf).decode() if ok else "",
        }

    try:
        return await asyncio.get_event_loop().run_in_executor(None, _run)
    except ocr_autolabel.OcrEngineUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception(f"OCR predict failed for run {run_id}")
        raise HTTPException(status_code=500, detail=f"Predict failed: {exc}")


@router.post("/predict-det/{run_id}")
async def predict_det(run_id: int, file: UploadFile = File(...),
                      session: AsyncSession = Depends(get_session)):
    """Detection-only: run a trained DET model and return the boxes it finds — no reading.

    /predict exercises the full det→rec pipeline; this one isolates the detector so a det run
    can be judged on its own (upload an image, see where the fine-tuned model puts boxes)
    before it is wired into the read pipeline as the project's detector.
    """
    import base64

    import cv2
    import numpy as np
    from services import ocr_autolabel, ocr_converter

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if (run.kind or "rec") != "det":
        raise HTTPException(status_code=400, detail="Not a detection run")
    if not run.onnx_path or not os.path.isfile(run.onnx_path):
        raise HTTPException(status_code=400, detail="Run has no exported ONNX — export it first")

    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    det_onnx = run.onnx_path            # snapshot on the loop thread (see /predict)
    det_params = await _project_det_params(run.project_id, session)

    def _run() -> dict:
        # Point RapidOCR at THIS run's det model and detect only — no cls, no rec. The
        # project's post-processing settings apply here too: this view is how the boxes get
        # judged, so it has to show what auto-label will actually produce.
        engine = ocr_autolabel.get_engine_with_det(det_onnx, det_params)
        det_res, _ = engine(img, use_det=True, use_cls=False, use_rec=False)
        boxes = [np.array(b, dtype=np.float32) for b in (det_res or [])]
        overlay = img.copy()
        out = []
        for b in boxes:
            pts = ocr_converter.order_quad(b).astype(np.int32)
            cv2.polylines(overlay, [pts], True, (255, 111, 124), 2)
            out.append({"points": pts.tolist()})
        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return {
            "boxes": out,
            "count": len(out),
            "engine": "visionforge-det-onnx",
            "overlay_b64": base64.b64encode(buf).decode() if ok else "",
        }

    try:
        return await asyncio.get_event_loop().run_in_executor(None, _run)
    except ocr_autolabel.OcrEngineUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception(f"OCR predict-det failed for run {run_id}")
        raise HTTPException(status_code=500, detail=f"Detect failed: {exc}")


@router.post("/predict-boxes/{run_id}")
async def predict_boxes(run_id: int, file: UploadFile = File(...),
                        boxes: str = Form(...), min_score: float = 0.3,
                        session: AsyncSession = Depends(get_session)):
    """Skip detection: read text inside caller-supplied boxes with the fine-tuned ONNX.

    The stock detector frames text differently from the tight crops the rec model was
    trained on, so on a small single-pattern dataset it reads confident nonsense (see
    ocr_infer's module docstring). When the boxes are known — the user drew them, or the
    part sits in a fixed jig — feeding them straight to rec sidesteps that entirely.

    `boxes` is a JSON array of quads, each quad four [x, y] points in IMAGE pixels.
    """
    import base64

    import cv2
    import numpy as np
    from services import ocr_converter, ocr_infer

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if not run.onnx_path or not os.path.isfile(run.onnx_path):
        raise HTTPException(status_code=400, detail="Run has no exported ONNX — export it first")

    try:
        quads = json.loads(boxes)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Bad boxes JSON: {exc}")
    if not isinstance(quads, list) or not quads:
        raise HTTPException(status_code=400, detail="boxes must be a non-empty JSON array of quads")

    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    onnx_path = run.onnx_path

    def _run() -> dict:
        sess = ocr_infer.get_session(onnx_path)
        parsed = []
        for q in quads:
            try:
                pts = np.array(q, dtype=np.float32).reshape(4, 2)
            except (ValueError, TypeError):
                continue    # skip malformed quad rather than fail the whole request
            parsed.append(pts)

        crops, kept = [], []
        for pts in parsed:
            crop = ocr_converter.crop_quad(img, pts)
            if crop is None or crop.shape[0] < 4 or crop.shape[1] < 4:
                continue
            crops.append(crop)
            kept.append(pts)

        results = sess.read_batch(crops) if crops else []
        overlay = img.copy()
        out = []
        for pts, (text, conf) in zip(kept, results):
            if conf < min_score:
                continue
            poly = ocr_converter.order_quad(pts).astype(np.int32)
            cv2.polylines(overlay, [poly], True, (0, 220, 160), 2)
            cv2.putText(overlay, text, (int(poly[0][0]), max(14, int(poly[0][1]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 160), 2)
            out.append({"points": poly.tolist(), "text": text, "score": round(conf, 4)})

        ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return {
            "boxes": out,
            "count": len(out),
            "engine": "manual-boxes + visionforge-rec-onnx",
            "overlay_b64": base64.b64encode(buf).decode() if ok else "",
        }

    try:
        return await asyncio.get_event_loop().run_in_executor(None, _run)
    except Exception as exc:
        logger.exception(f"OCR predict-boxes failed for run {run_id}")
        raise HTTPException(status_code=500, detail=f"Predict failed: {exc}")


@router.get("/download/{run_id}/{what}")
async def download_artifact(run_id: int, what: str,
                            session: AsyncSession = Depends(get_session)):
    """Serve a run's exported ONNX or its dict.txt for use outside VisionForge.

    what="onnx" → the recognition model.
    what="dict" → the character dictionary that pairs with it. Preference order:
      the training copy on disk (dataset_dir/dict.txt — the exact file training used),
      else rebuilt from the ONNX's .rec.json sidecar so a downloaded model is never
      left without its charset.
    """
    from fastapi.responses import FileResponse, PlainTextResponse

    run = await session.get(OCRRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    if what == "onnx":
        if not run.onnx_path or not os.path.isfile(run.onnx_path):
            raise HTTPException(status_code=404, detail="Run has no exported ONNX — export it first")
        return FileResponse(run.onnx_path, media_type="application/octet-stream",
                            filename=os.path.basename(run.onnx_path))

    if what == "dict":
        disk = os.path.join(run.dataset_dir or "", "dict.txt")
        if os.path.isfile(disk):
            return FileResponse(disk, media_type="text/plain", filename="dict.txt")
        # Fall back to the sidecar charset so the download is still self-sufficient.
        if run.onnx_path:
            sidecar = Path(str(Path(run.onnx_path).with_suffix("")) + ".rec.json")
            if sidecar.is_file():
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                chars = meta.get("dict") or []
                return PlainTextResponse(
                    "\n".join(chars) + "\n",
                    headers={"Content-Disposition": 'attachment; filename="dict.txt"'},
                )
        raise HTTPException(status_code=404, detail="No dict.txt found for this run")

    raise HTTPException(status_code=400, detail="what must be 'onnx' or 'dict'")


@router.websocket("/ws/{run_id}")
async def training_ws(websocket: WebSocket, run_id: int):
    """Push status/metrics/logs every 2s. Best-effort: the REST poll is the source of
    truth, this just carries the log lines."""
    from services.ocr_trainer import ocr_training_manager

    await websocket.accept()
    try:
        while True:
            await websocket.send_json({
                "status": ocr_training_manager.get_status(run_id),
                "metrics": ocr_training_manager.get_metrics(run_id),
                "log_lines": ocr_training_manager.get_logs(run_id)[-40:],
            })
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug(f"OCR ws {run_id} closed: {exc}")
