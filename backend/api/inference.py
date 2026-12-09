"""
Inference API — Run prediction on uploaded images using a trained YOLO model
Supports standard inference and SAHI (Slicing Aided Hyper Inference) for small objects.
"""
import os
import io
import json
import base64
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.database import get_session, TrainingRun
from core.torch_env import cuda_usable as _cuda_usable, preserve_cuda_env as _preserve_cuda_env

router = APIRouter()


def _find_weights(output_dir: str) -> str | None:
    """Find best.pt — prefers the most recently modified run subdirectory."""
    if not os.path.isdir(output_dir):
        return None
    hits = []
    for name in os.listdir(output_dir):
        sub = os.path.join(output_dir, name)
        if not os.path.isdir(sub):
            continue
        for rel in ["weights/best.pt", "best.pt"]:
            p = os.path.join(sub, *rel.split("/"))
            if os.path.isfile(p):
                hits.append((os.path.getmtime(sub), p))
                break
    if hits:
        return max(hits, key=lambda x: x[0])[1]
    p = os.path.join(output_dir, "best.pt")
    return p if os.path.isfile(p) else None


#: Single-file export formats Ultralytics can load back for inference.
#: (.zip is deliberately absent — it is the download bundle, not a loadable model.)
_EXPORT_EXTS = {
    ".onnx":       "ONNX",
    ".engine":     "TensorRT",
    ".torchscript": "TorchScript",
    ".tflite":     "TFLite",
    ".mlpackage":  "CoreML",
}


def _find_run_artifacts(output_dir: str) -> list[dict]:
    """Every loadable model in a run's weights folder — best.pt *and* its exports.

    Exports land next to best.pt: OpenVINO as a directory (IR = .xml + .bin), the other
    formats as single files. Without this the model picker only ever offered best.pt, so
    an exported OpenVINO/ONNX model could not be selected for detection at all.
    """
    import glob as _glob

    best = _find_weights(output_dir)
    if not best:
        return []
    wdir = os.path.dirname(best)

    artifacts = [{"format": "PyTorch", "path": best}]
    try:
        names = sorted(os.listdir(wdir))
    except OSError:
        return artifacts

    for name in names:
        p = os.path.join(wdir, name)
        if os.path.isdir(p):
            # OpenVINO IR is a folder holding an .xml (+ .bin + metadata.yaml).
            if _glob.glob(os.path.join(p, "*.xml")):
                artifacts.append({"format": "OpenVINO", "path": p})
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext in _EXPORT_EXTS:
            artifacts.append({"format": _EXPORT_EXTS[ext], "path": p})
    return artifacts


def _resolve_model_path(run_id: int | None, model_path: str | None, run: TrainingRun | None) -> str:
    import glob as _glob
    if model_path:
        # OpenVINO model = a directory holding <name>.xml + <name>.bin (+ metadata.yaml)
        if os.path.isdir(model_path):
            if not _glob.glob(os.path.join(model_path, "*.xml")):
                raise HTTPException(status_code=400,
                                    detail="Directory has no OpenVINO .xml (not an OpenVINO model)")
            return model_path
        if not os.path.isfile(model_path):
            raise HTTPException(status_code=404, detail=f"Model file not found: {model_path}")
        ext = os.path.splitext(model_path)[1].lower()
        if ext not in (".pt", ".onnx", ".xml"):
            raise HTTPException(status_code=400, detail="Model must be .pt, .onnx or OpenVINO (.xml / folder)")
        return model_path
    if run is None:
        raise HTTPException(status_code=400, detail="Either run_id or model_path required")
    p = _find_weights(run.output_dir)
    if not p:
        raise HTTPException(status_code=404, detail="Model weights not found for this run")
    return p


@router.post("/upload-model")
async def upload_model(file: UploadFile = File(...)):
    """Accept .pt / .onnx, or an OpenVINO .zip (unpacked to a folder). Returns model_path."""
    from core.config import settings as cfg
    import time, io as _io, zipfile, glob as _glob

    fname = os.path.basename(file.filename or "")
    ext = os.path.splitext(fname)[1].lower()
    if ext not in (".pt", ".onnx", ".zip", ".xml"):
        raise HTTPException(status_code=400,
                            detail="Accepted: .pt, .onnx, or an OpenVINO .zip")

    target_dir = os.path.join(cfg.models_dir, "uploaded")
    os.makedirs(target_dir, exist_ok=True)
    stem = os.path.splitext(fname)[0] or "model"
    safe_stem = "".join(c for c in stem if c.isalnum() or c in ("_", "-")).strip("_-") or "model"
    ts = int(time.time())
    data = await file.read()

    # OpenVINO .zip → unpack into a *_openvino_model folder, return that folder
    if ext == ".zip":
        ov_dir = os.path.join(target_dir, f"{ts}_{safe_stem}_openvino_model")
        os.makedirs(ov_dir, exist_ok=True)
        try:
            with zipfile.ZipFile(_io.BytesIO(data)) as zf:
                zf.extractall(ov_dir)
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="Not a valid .zip file")
        xmls = _glob.glob(os.path.join(ov_dir, "**", "*.xml"), recursive=True)
        if not xmls:
            raise HTTPException(status_code=400,
                                detail="ZIP contains no OpenVINO .xml — export as OpenVINO first")
        model_dir = os.path.dirname(xmls[0])   # dir that actually holds the .xml/.bin
        logger.info(f"Uploaded OpenVINO model unpacked: {model_dir}")
        return {"model_path": model_dir, "filename": os.path.basename(model_dir),
                "size": len(data), "type": "openvino"}

    target = os.path.join(target_dir, f"{ts}_{safe_stem}{ext}")
    with open(target, "wb") as f:
        f.write(data)

    # A torch .pt is a zip archive. Reject a truncated/corrupt one HERE — otherwise it saves
    # fine and only blows up later as an opaque 500 at inference ("failed finding central
    # directory"). A model whose training was interrupted, or a partial download/copy, lands
    # here. onnx is protobuf, not a zip, so it is not checked this way.
    if ext == ".pt" and not zipfile.is_zipfile(target):
        os.remove(target)
        raise HTTPException(
            status_code=400,
            detail="This .pt is incomplete or corrupt (not a valid model archive). It was "
                   "likely truncated by an interrupted training run or a partial "
                   "download/copy. Re-export or re-download the model and try again.")

    logger.info(f"Uploaded model saved: {target} ({len(data)} bytes)")
    return {"model_path": target, "filename": os.path.basename(target), "size": len(data)}


@router.post("/predict")
async def predict(
    run_id: int | None = Form(None),
    model_path: str | None = Form(None),
    conf: float = Form(0.5),
    device: str = Form("auto"),   # auto | cpu | 0 (gpu)
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
):
    run = await session.get(TrainingRun, run_id) if run_id else None
    if run_id and not run:
        raise HTTPException(status_code=404, detail="Training run not found")

    model_path = _resolve_model_path(run_id, model_path, run)

    # Read uploaded image bytes
    img_bytes = await file.read()

    import asyncio
    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None, _predict_blocking, model_path, img_bytes, conf, device
        )
    except HTTPException:
        raise
    except Exception as exc:
        # Most often a corrupt/incomplete weights file (torch: "failed finding central
        # directory"). Surface a clear 400 instead of a raw 500 traceback.
        msg = str(exc)
        if "central directory" in msg or "corrupt" in msg or "PytorchStreamReader" in msg:
            raise HTTPException(status_code=400,
                                detail="The model file is incomplete or corrupt — re-export "
                                       "or re-upload it and try again.")
        logger.exception(f"Inference failed for {model_path}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {msg}")
    return result


def _resolve_device(model_path: str, device: str) -> str:
    """Pick the predict device. Always returns an explicit 'cpu' or '0' — never None.

    Handing ultralytics no device lets it enumerate CUDA itself, which is exactly the
    path that crashes when the GPU is not really usable. Decide here instead, and degrade
    to CPU rather than raising.
    """
    d = (device or "auto").strip().lower()
    is_pt = os.path.splitext(model_path)[1].lower() == ".pt"

    if d == "cpu":
        return "cpu"
    if d in ("0", "gpu", "cuda", "cuda:0"):
        if _cuda_usable():
            return "0"
        logger.warning("GPU requested but no usable CUDA device — falling back to CPU")
        return "cpu"
    # auto: ORT / OpenVINO GPU execution providers are usually unavailable, so non-.pt
    # weights run on CPU regardless.
    if not is_pt:
        return "cpu"
    return "0" if _cuda_usable() else "cpu"


def _predict_blocking(model_path: str, img_bytes: bytes, conf: float,
                      device: str = "auto") -> dict:
    from ultralytics import YOLO
    import numpy as np
    from PIL import Image
    import cv2

    logger.info(f"Running inference with {model_path}, conf={conf}, device={device}")

    model = YOLO(model_path)

    # Decode image
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image")

    dev = _resolve_device(model_path, device)
    predict_kwargs = dict(conf=conf, verbose=False, device=dev)
    trained_imgsz = _infer_model_imgsz(model)
    if trained_imgsz:
        predict_kwargs["imgsz"] = trained_imgsz
    if getattr(model, "task", None) == "segment":
        predict_kwargs["retina_masks"] = True
    logger.info(f"Predict device resolved: {device} -> {dev}, imgsz={predict_kwargs.get('imgsz', 'default')}")

    with _preserve_cuda_env():
        results = model.predict(img_bgr, **predict_kwargs)
    result = results[0]

    # Render annotated image
    annotated = result.plot()  # BGR numpy array
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(annotated_rgb)

    # Encode to base64 PNG
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    # Build detections list
    detections = []
    if result.boxes is not None:
        names = model.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            detections.append({
                "label": names.get(cls_id, str(cls_id)),
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [round(float(x), 1) for x in box.xyxy[0].tolist()],
            })

    logger.info(f"Inference done: {len(detections)} detections")
    return {
        "image_b64": img_b64,
        "detections": detections,
        "count": len(detections),
    }


# ── SAHI inference ────────────────────────────────────────────────────────────

@router.post("/predict-sahi")
async def predict_sahi(
    run_id: int | None = Form(None),
    model_path: str | None = Form(None),
    conf: float = Form(0.5),
    iou: float = Form(0.5),
    slice_height: int = Form(512),
    slice_width: int = Form(512),
    overlap_height_ratio: float = Form(0.2),
    overlap_width_ratio: float = Form(0.2),
    device: str = Form("auto"),
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
):
    run = await session.get(TrainingRun, run_id) if run_id else None
    if run_id and not run:
        raise HTTPException(status_code=404, detail="Training run not found")

    model_path = _resolve_model_path(run_id, model_path, run)

    img_bytes = await file.read()

    import asyncio
    result = await asyncio.get_event_loop().run_in_executor(
        None, _predict_sahi_blocking,
        model_path, img_bytes, conf, iou,
        slice_height, slice_width, overlap_height_ratio, overlap_width_ratio, device,
    )
    return result


def _predict_sahi_blocking(
    model_path: str,
    img_bytes: bytes,
    conf: float,
    iou: float,
    slice_height: int,
    slice_width: int,
    overlap_height_ratio: float,
    overlap_width_ratio: float,
    device: str = "auto",
) -> dict:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    import numpy as np
    from PIL import Image, ImageDraw
    import cv2

    logger.info(
        f"SAHI inference: model={model_path}, conf={conf}, iou={iou}, "
        f"slice={slice_width}x{slice_height}, overlap=({overlap_width_ratio},{overlap_height_ratio})"
    )

    # Decode image
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # Resolve device: SAHI wants "cpu" or "cuda:0". _resolve_device already checks that
    # CUDA is really usable (device_count > 0), so trust it rather than is_available().
    _dev = _resolve_device(model_path, device)
    sahi_device = "cuda:0" if _dev == "0" else "cpu"

    # Same guard as the plain predict path: a CPU run must not leave
    # CUDA_VISIBLE_DEVICES="" behind and break every later GPU inference.
    with _preserve_cuda_env():
        # Load SAHI detection model (ultralytics covers YOLOv8/v11/v12)
        detection_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=model_path,
            confidence_threshold=conf,
            device=sahi_device,
        )

        # Sliced prediction
        result = get_sliced_prediction(
            pil_img,
            detection_model,
            slice_height=slice_height,
            slice_width=slice_width,
            overlap_height_ratio=overlap_height_ratio,
            overlap_width_ratio=overlap_width_ratio,
            postprocess_match_threshold=iou,
            verbose=0,
        )

    # Draw detections on a copy of the image
    draw_img = pil_img.copy()
    draw = ImageDraw.Draw(draw_img)
    _COLORS = [
        (0, 229, 160), (124, 111, 255), (255, 107, 53),
        (245, 158, 11), (168, 85, 247), (236, 72, 153),
    ]
    detections = []
    for pred in result.object_prediction_list:
        x1, y1, x2, y2 = pred.bbox.to_xyxy()
        label = pred.category.name
        score = float(pred.score.value)
        color = _COLORS[hash(label) % len(_COLORS)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.rectangle([x1, y1 - 16, x1 + len(label) * 7 + 40, y1], fill=color)
        draw.text((x1 + 3, y1 - 15), f"{label} {score:.2f}", fill=(0, 0, 0))
        detections.append({
            "label": label,
            "confidence": round(score, 3),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })

    buf = io.BytesIO()
    draw_img.save(buf, format="JPEG", quality=90)
    img_b64 = base64.b64encode(buf.getvalue()).decode()

    logger.info(f"SAHI inference done: {len(detections)} detections")
    return {
        "image_b64": img_b64,
        "detections": detections,
        "count": len(detections),
        "mode": "sahi",
        "slices": f"{slice_width}×{slice_height}",
    }


# ── AI Auto-Label ─────────────────────────────────────────────────────────────

@router.get("/browse")
async def browse_filesystem(path: str = "", ext: str = ".pt"):
    """List subdirectories and model files at a given local path.

    ext is a comma-separated suffix filter (".pt" by default, ".onnx" for the OCR
    pipeline) so the same browser serves both project types.
    """
    import pathlib
    from core.config import settings as cfg

    p = pathlib.Path(path) if path else pathlib.Path(cfg.models_dir)
    if not p.exists() or not p.is_dir():
        p = p.parent if p.parent != p and p.parent.exists() else pathlib.Path(cfg.models_dir)

    wanted = {e.strip().lower() for e in (ext or ".pt").split(",") if e.strip()}
    dirs, pt_files = [], []
    try:
        for item in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if item.is_dir() and not item.name.startswith('.'):
                dirs.append({"name": item.name, "path": str(item)})
            elif item.is_file() and item.suffix.lower() in wanted:
                pt_files.append({"name": item.name, "path": str(item)})
    except PermissionError:
        pass

    parent = str(p.parent) if str(p.parent) != str(p) else None
    return {"current": str(p), "parent": parent, "dirs": dirs, "files": pt_files}


@router.get("/model-classes")
async def get_model_classes(model_path: str):
    """Return class names and task type embedded in a YOLO .pt file."""
    if not os.path.isfile(model_path):
        raise HTTPException(status_code=404, detail=f"Model file not found: {model_path}")
    import asyncio
    meta = await asyncio.get_event_loop().run_in_executor(None, _load_model_meta, model_path)
    return {"classes": meta["classes"], "task": meta["task"]}


def _load_model_classes(model_path: str) -> list[str]:
    return _load_model_meta(model_path)["classes"]


def _load_model_meta(model_path: str) -> dict:
    from ultralytics import YOLO
    model = YOLO(model_path)
    classes = [model.names[i] for i in sorted(model.names.keys())]
    task = getattr(model, "task", None) or "detect"
    return {"classes": classes, "task": str(task)}


@router.get("/models/{project_id}")
async def list_project_models(project_id: int, session: AsyncSession = Depends(get_session)):
    """Return all done training runs for a project with resolved model paths."""
    from core.database import TrainingRun
    from sqlmodel import select
    result = await session.execute(
        select(TrainingRun).where(
            TrainingRun.project_id == project_id,
            TrainingRun.status == "done",
        )
    )
    runs = result.scalars().all()
    models = []
    for r in runs:
        for a in _find_run_artifacts(r.output_dir):
            fmt = a["format"]
            # Tag the format so an exported model is distinguishable from the .pt it
            # came from — they share a run id and mAP.
            suffix = "" if fmt == "PyTorch" else f" [{fmt}]"
            models.append({
                "run_id": r.id,
                "label": f"Run #{r.id} — {r.model_variant}{suffix}  mAP {r.best_map:.3f}",
                "model_path": a["path"],
                "format": fmt,
            })
    return models


def _parse_class_conf(raw: str | None) -> dict | None:
    """Parse the class_conf query arg — a JSON object {class_name: threshold}."""
    if not raw:
        return None
    try:
        d = json.loads(raw)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="class_conf must be a JSON object")
    if not isinstance(d, dict):
        raise HTTPException(status_code=400, detail="class_conf must be a JSON object")
    return {str(k): float(v) for k, v in d.items()}


@router.post("/auto-label/{image_id}")
async def auto_label_image(
    image_id: int,
    conf: float = 0.5,
    class_conf: str | None = None,
    shape_mode: str = "auto",
    simplify: float = 0.002,
    session: AsyncSession = Depends(get_session),
):
    """Run inference on one image using the project's AI model; return shapes.

    class_conf (optional): JSON object of per-class thresholds, e.g.
    {"Capa3": 0.3, "screw": 0.6}. Classes absent from it fall back to `conf`.
    shape_mode: "auto" (polygon for -seg models, rectangle for detect models),
    "polygon", or "rectangle".
    simplify: polygon Douglas-Peucker epsilon fraction of perimeter (0 = raw contour).
    """
    from core.database import ImageRecord, Project
    record = await session.get(ImageRecord, image_id)
    if not record:
        raise HTTPException(status_code=404, detail="Image not found")
    project = await session.get(Project, record.project_id)
    if not project or not project.ai_model_path:
        raise HTTPException(status_code=400, detail="No AI model configured for this project")
    if not os.path.isfile(project.ai_model_path):
        raise HTTPException(status_code=404, detail=f"Model file not found: {project.ai_model_path}")
    if not os.path.isfile(record.filepath):
        raise HTTPException(status_code=404, detail="Image file not found on disk")

    with open(record.filepath, "rb") as f:
        img_bytes = f.read()

    cc = _parse_class_conf(class_conf)
    import asyncio
    shapes = await asyncio.get_event_loop().run_in_executor(
        None,
        _predict_shapes_blocking,
        project.ai_model_path,
        img_bytes,
        conf,
        cc,
        True,
        shape_mode,
        simplify,
    )
    poly_count = sum(1 for s in shapes if s.get("shape_type") == "polygon")
    rect_count = sum(1 for s in shapes if s.get("shape_type") == "rectangle")
    return {
        "shapes": shapes,
        "count": len(shapes),
        "polygon_count": poly_count,
        "rectangle_count": rect_count,
    }


def _json_has_shapes(jp: str) -> bool:
    """True only if the annotation exists AND holds at least one shape. Merely opening an
    image in the annotator writes an empty-shapes json, so 'file exists' overcounts as
    labelled — the batch's skip must match how the UI counts "new" (real shapes)."""
    try:
        with open(jp, encoding="utf-8") as f:
            return bool(json.load(f).get("shapes"))
    except (OSError, ValueError):
        return False


@router.post("/auto-label-batch/{project_id}")
async def auto_label_batch(
    project_id: int,
    conf: float = 0.5,
    overwrite: bool = False,
    class_conf: str | None = None,
    shape_mode: str = "auto",
    simplify: float = 0.002,
    session: AsyncSession = Depends(get_session),
):
    """Run inference on all images in a project and save annotations.

    class_conf (optional): JSON object of per-class thresholds; classes not listed
    use `conf`.
    shape_mode: "auto" (polygon for -seg models, rectangle for detect models),
    "polygon", or "rectangle".
    """
    cc = _parse_class_conf(class_conf)
    import json as _json
    import asyncio
    from core.database import ImageRecord, Project
    from core.config import settings as cfg
    from sqlmodel import select

    project = await session.get(Project, project_id)
    if not project or not project.ai_model_path:
        raise HTTPException(status_code=400, detail="No AI model configured for this project")
    if not os.path.isfile(project.ai_model_path):
        raise HTTPException(status_code=404, detail=f"Model file not found: {project.ai_model_path}")

    imgs_result = await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id)
    )
    images = imgs_result.scalars().all()

    processed = skipped = failed = 0
    from core.paths import resolve_dir
    ann_dir = resolve_dir(cfg.annotations_dir, project_id, create=True)

    # Pre-filter targets so we only load the YOLO model once if there is actual work.
    pending_recs = []
    for rec in images:
        stem = os.path.splitext(rec.filename)[0]
        ann_path = os.path.join(ann_dir, f"{stem}.json")
        if not overwrite and _json_has_shapes(ann_path):
            skipped += 1
            continue
        if not os.path.isfile(rec.filepath):
            failed += 1
            continue
        pending_recs.append((rec, ann_path))

    loop = asyncio.get_running_loop()
    loaded_model = None
    if pending_recs:
        def _load_yolo(p):
            from ultralytics import YOLO
            return YOLO(p)
        loaded_model = await loop.run_in_executor(None, _load_yolo, project.ai_model_path)

    for rec, ann_path in pending_recs:
        try:
            with open(rec.filepath, "rb") as f:
                img_bytes = f.read()
            shapes = await loop.run_in_executor(
                None,
                _predict_shapes_with_model,
                loaded_model,
                project.ai_model_path,
                img_bytes,
                conf,
                cc,
                True,
                shape_mode,
                simplify,
            )
            img_abs = os.path.abspath(rec.filepath)
            ann_abs = os.path.abspath(ann_path)
            rel_path = os.path.relpath(img_abs, os.path.dirname(ann_abs)).replace("\\", "/")
            payload = {
                "version": "5.0.0",
                "flags": {},
                "shapes": [
                    {"label": s["label"], "points": s["points"],
                     "group_id": None, "shape_type": s["shape_type"], "flags": {}}
                    for s in shapes
                ],
                "imagePath": rel_path,
                "imageData": None,
                "imageHeight": rec.height,
                "imageWidth": rec.width,
            }
            with open(ann_path, "w") as f:
                _json.dump(payload, f, indent=2)
            rec.annotated = len(shapes) > 0
            if rec.annotated:
                rec.annotation_path = ann_path
            session.add(rec)
            processed += 1
        except Exception as exc:
            logger.warning(f"Batch auto-label failed for image {rec.id}: {exc}")
            failed += 1

    await session.commit()
    logger.info(f"Batch auto-label project {project_id}: processed={processed} skipped={skipped} failed={failed}")
    return {"processed": processed, "skipped": skipped, "failed": failed}


# Two boxes are "the same object" if they overlap by either measure. IoU alone is not
# enough: a small box sitting entirely inside a big one scores a low IoU — NMS keeps both —
# yet it is plainly a duplicate, which is what the containment ratio catches.
DEDUP_IOU = 0.5          # similar-sized boxes on the same object
DEDUP_CONTAIN = 0.85     # one box almost entirely inside the other


def box_overlap(a, b) -> tuple[float, float]:
    """(IoU, intersection-over-smaller-area) for two xyxy boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0, 0.0
    aa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter), inter / min(aa, ab)


def _is_end2end(model) -> bool:
    """True for an NMS-free model (YOLO26 and friends).

    These predict one box per object directly and ultralytics runs no NMS on them at all,
    so every NMS knob — iou, agnostic_nms — is silently inert. Measured on a trained
    yolo26n: passing agnostic_nms=True returned byte-identical output at conf 0.5 and 0.25.
    """
    try:
        head = model.model.model[-1]
    except (AttributeError, IndexError, TypeError):
        head = None
    return bool(getattr(model.model, "end2end", False) or getattr(head, "end2end", False))


def _shape_bbox(shape: dict) -> tuple[float, float, float, float]:
    """Axis-aligned bounding box (x1, y1, x2, y2) for a rectangle or polygon shape."""
    pts = shape.get("points") or []
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def dedup_boxes(shapes: list, iou_thr: float = DEDUP_IOU,
                contain_thr: float = DEDUP_CONTAIN) -> list:
    """Collapse overlapping shapes covering the same object down to the most confident one.

    Works on both rectangle (2-point) and polygon (N-point) shapes.
    - High IoU (>= iou_thr) suppresses duplicates across classes (same-sized object claimed
      by two different classes).
    - High containment (>= contain_thr) is restricted to the SAME label so legitimate nested
      different-class objects (e.g. a small 'ng' defect inside a full-board 'pcb' polygon)
      are preserved instead of discarded.
    """
    if len(shapes) < 2:
        return shapes
    order = sorted(shapes, key=lambda s: s.get("confidence", 0.0), reverse=True)
    kept: list = []
    kept_boxes: list[tuple[float, float, float, float]] = []
    for s in order:
        box = _shape_bbox(s)
        dup = False
        for k, kbox in zip(kept, kept_boxes):
            iou, contain = box_overlap(box, kbox)
            same_label = s.get("label") == k.get("label")
            if iou >= iou_thr or (same_label and contain >= contain_thr):
                dup = True
                break
        if not dup:
            kept.append(s)
            kept_boxes.append(box)
    # Return in the model's original order, not confidence order: the annotator lists shapes
    # in the order they arrive, and reshuffling them on every run is disorienting.
    keep_ids = {id(k) for k in kept}
    return [s for s in shapes if id(s) in keep_ids]


def _simplify_mask_polygon(poly_xy, img_w: int, img_h: int,
                           simplify: float = 0.002) -> list[list[float]] | None:
    """Convert an Ultralytics mask contour (N, 2) into a clean, editable polygon.

    Clamps points to image bounds, applies Douglas-Peucker simplification to avoid
    hundreds of pixel-staircase vertices, and guarantees >= 3 distinct points with
    non-zero area so downstream YOLO-seg training never sees degenerate polygons.
    """
    import numpy as np
    import cv2

    if poly_xy is None or len(poly_xy) < 3:
        return None
    pts = np.asarray(poly_xy, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))

    eps_frac = max(0.0, min(0.02, float(simplify or 0.0)))
    final_pts = pts
    if eps_frac > 0.0 and len(pts) > 4:
        peri = cv2.arcLength(pts, True)
        if peri > 0:
            approx = cv2.approxPolyDP(pts, max(0.5, eps_frac * peri), True).reshape(-1, 2)
            if len(approx) >= 3:
                final_pts = approx

    rounded: list[list[float]] = []
    for x, y in final_pts.tolist():
        pt = [round(float(x), 1), round(float(y), 1)]
        if not rounded or rounded[-1] != pt:
            rounded.append(pt)
    if len(rounded) > 1 and rounded[0] == rounded[-1]:
        rounded.pop()
    if len(rounded) < 3:
        return None
    area = cv2.contourArea(np.asarray(rounded, dtype=np.float32))
    if area <= 0.5:
        return None
    return rounded


def _infer_model_imgsz(model) -> int | None:
    """Read the training imgsz baked into a YOLO .pt checkpoint (e.g. 1280).

    Ultralytics defaults predict() to imgsz=640 even when a model was trained at
    1280, which shrinks high-res inspection images and loses small defects.
    Returning None lets Ultralytics use its normal default when not embedded.
    """
    candidates = []
    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        ta = ckpt.get("train_args")
        if isinstance(ta, dict) and ta.get("imgsz") is not None:
            candidates.append(ta.get("imgsz"))
    inner = getattr(model, "model", None)
    inner_args = getattr(inner, "args", None)
    if isinstance(inner_args, dict) and inner_args.get("imgsz") is not None:
        candidates.append(inner_args.get("imgsz"))
    overrides = getattr(model, "overrides", None)
    if isinstance(overrides, dict) and overrides.get("imgsz") is not None:
        candidates.append(overrides.get("imgsz"))

    for val in candidates:
        try:
            if isinstance(val, (list, tuple)) and val:
                sz = int(max(val))
            else:
                sz = int(val)
            if 32 <= sz <= 4096:
                return sz
        except (TypeError, ValueError):
            continue
    return None


def _predict_shapes_blocking(model_path: str, img_bytes: bytes, conf: float,
                             class_conf: dict | None = None,
                             dedup: bool = True,
                             shape_mode: str = "auto",
                             simplify: float = 0.002) -> list:
    from ultralytics import YOLO
    model = YOLO(model_path)
    return _predict_shapes_with_model(
        model, model_path, img_bytes, conf, class_conf, dedup, shape_mode, simplify
    )


def _predict_shapes_with_model(model, model_path: str, img_bytes: bytes, conf: float,
                               class_conf: dict | None = None,
                               dedup: bool = True,
                               shape_mode: str = "auto",
                               simplify: float = 0.002) -> list:
    import numpy as np
    import cv2

    mode = (shape_mode or "auto").strip().lower()
    if mode not in ("auto", "polygon", "rectangle"):
        mode = "auto"

    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image")
    img_h, img_w = img_bgr.shape[:2]

    # Per-class thresholds override the global one. Run detection at the LOWEST threshold
    # in play so nothing a lenient class wants is discarded up front, then apply each
    # class's own threshold below. Empty/None → the single global conf, unchanged.
    class_conf = class_conf or {}
    base_conf = min([conf] + list(class_conf.values())) if class_conf else conf

    # Explicit device (never None) + env guard, same as the main predict path: a CPU run
    # here would otherwise leave CUDA_VISIBLE_DEVICES="" and break later GPU inference.
    dev = _resolve_device(model_path, "auto")
    predict_kwargs = dict(conf=base_conf, verbose=False, device=dev)
    trained_imgsz = _infer_model_imgsz(model)
    if trained_imgsz:
        predict_kwargs["imgsz"] = trained_imgsz
    if getattr(model, "task", None) == "segment" and mode != "rectangle":
        predict_kwargs["retina_masks"] = True
    # On a classic model, letting NMS suppress across classes is the cheap half of the job
    # and it uses the model's own scores. On an end-to-end one it does nothing, so do not
    # ask for it — the flag would only suggest a de-duplication that never happened.
    if dedup and not _is_end2end(model):
        predict_kwargs["agnostic_nms"] = True
    with _preserve_cuda_env():
        results = model.predict(img_bgr, **predict_kwargs)
    result = results[0]

    has_masks = result.masks is not None and len(result.masks) > 0
    masks_xy = result.masks.xy if has_masks else []
    use_masks = (mode in ("auto", "polygon")) and has_masks

    shapes = []
    if result.boxes is not None:
        names = model.names
        for idx, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            score = float(box.conf[0])
            if score < class_conf.get(label, conf):     # class threshold, else global
                continue
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]

            poly_pts = None
            if use_masks and idx < len(masks_xy):
                poly_pts = _simplify_mask_polygon(masks_xy[idx], img_w, img_h, simplify=simplify)

            if poly_pts is not None:
                shapes.append({
                    "label": label,
                    "shape_type": "polygon",
                    "points": poly_pts,
                    "confidence": round(score, 3),
                })
            elif mode == "polygon":
                shapes.append({
                    "label": label,
                    "shape_type": "polygon",
                    "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    "confidence": round(score, 3),
                })
            else:
                shapes.append({
                    "label": label,
                    "shape_type": "rectangle",
                    "points": [[x1, y1], [x2, y2]],
                    "confidence": round(score, 3),
                })
    return dedup_boxes(shapes) if dedup else shapes
