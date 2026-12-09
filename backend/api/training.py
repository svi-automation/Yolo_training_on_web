"""
Training API — Start/stop YOLO training, stream logs via WebSocket
"""
import asyncio
import re
import time as _time
from datetime import datetime, timezone
from typing import Optional, Union
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.auth import current_user
from core.config import settings
from core.database import (get_session, set_run_status as _set_run_status, TrainingRun,
                           Project, User, AsyncSessionLocal)
from core.paths import resolve_dir
from services.job_queue import job_queue
from services.trainer import TrainingManager
import json
import os
import sys
import yaml as _yaml
import httpx

router = APIRouter()
training_manager = TrainingManager()


def _local_ip() -> str:
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()

# Directory where uploaded custom models are stored
_UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "models", "uploads")


# ── Upload custom model ──────────────────────────────────────────────────────────

@router.post("/upload-model")
async def upload_model(file: UploadFile = File(...)):
    if not file.filename.endswith(".pt"):
        raise HTTPException(status_code=400, detail="Only .pt model files are supported")
    os.makedirs(_UPLOAD_DIR, exist_ok=True)
    # Sanitise filename
    safe_name = os.path.basename(file.filename).replace(" ", "_")
    dest = os.path.abspath(os.path.join(_UPLOAD_DIR, safe_name))
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    size_mb = round(len(content) / 1024 / 1024, 2)
    logger.info(f"Uploaded custom model: {dest} ({size_mb} MB)")
    return {"path": dest, "filename": safe_name, "size_mb": size_mb}


# ── Schemas ───────────────────────────────────────────────────────────────────

class TrainingConfig(BaseModel):
    project_id: int
    run_name: str = "weights"
    model_variant: str = "yolo26n"
    task: str = "detect"          # detect | segment
    epochs: int = 100
    batch_size: int = 2
    imgsz: int = 640
    device: str = "0"
    lr0: float = 0.0001
    patience: int = 50
    augment: bool = True
    cache: Union[bool, str] = False      # False | "disk" | "ram"
    # Advanced parameters
    optimizer: str = "AdamW"       # auto | SGD | Adam | AdamW | RMSProp
    momentum: float = 0.937
    weight_decay: float = 0.0005
    lrf: float = 0.01             # final OneCycleLR learning rate factor
    warmup_epochs: float = 3.0
    close_mosaic: int = 10        # disable mosaic for last N epochs
    iou: float = 0.7              # IoU training threshold
    label_smoothing: float = 0.0
    dropout: float = 0.1
    # Loss-function weights (ultralytics defaults)
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5
    mosaic: float = 1.0           # mosaic augmentation probability
    mixup: float = 0.0
    copy_paste: float = 0.0       # segmentation only — no-op on box-only labels
    copy_paste_mode: str = "flip"  # flip | mixup
    fliplr: float = 0.0
    flipud: float = 0.0
    degrees: float = 0.0
    translate: float = 0.0
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0      # 0..0.001
    multi_scale: bool = False     # vary imgsz ±50% per batch
    auto_augment: str = "randaugment"  # randaugment | autoaugment | augmix | none
    cos_lr: bool = False
    retina_masks: bool = False
    overlap_mask: bool = True     # segment: merge overlapping masks into one tensor
    mask_ratio: int = 4           # segment: mask downsample factor — lower keeps tiny defects
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    erasing: float = 0.4          # random erasing probability (photometric occlusion)
    blur: float = 0.5             # probability of blurring an image (motion/gaussian) — robustness to blurry inputs
    # Dataloader / validation
    workers: int = 8              # dataloader workers; forced to 0 in the frozen .exe
    max_det: int = 300            # max detections per image at val time
    conf: Optional[float] = None  # val confidence threshold; None = ultralytics default (0.001)
    class_weights: Optional[str] = None   # comma-separated per-class weights e.g. "1.0,2.0,1.5"
    custom_model_path: Optional[str] = None  # absolute path to an uploaded .pt file
    # Pre-tiling (slice images into smaller overlapping tiles before training)
    tile_enabled: bool = False
    tile_size: int = 640
    tile_overlap: float = 0.2
    tile_min_visibility: float = 0.1
    # Central GPU Server (plan-server API)
    central_server_url: str = ""   # e.g. http://192.168.1.50:8001
    central_server_token: str = "" # EDGE_TOKEN shared bearer token


class TrainingRunResponse(BaseModel):
    id: int
    project_id: int
    model_variant: str
    epochs: int
    # The size the run was trained at. The Export page needs it: exports bake in a fixed
    # input size, and exporting at anything else yields a model that detects nothing.
    imgsz: int = 640
    status: str
    current_epoch: int
    best_map: float
    config_json: Optional[str] = None
    created_at: datetime


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/start", response_model=TrainingRunResponse, status_code=201)
async def start_training(
    config: TrainingConfig,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, config.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Check dataset exists
    import os
    dataset_yaml = os.path.join(resolve_dir(settings.datasets_dir, config.project_id), "dataset.yaml")
    if not os.path.exists(dataset_yaml):
        raise HTTPException(
            status_code=400,
            detail="Dataset not found. Run annotation conversion first."
        )

    # Check no active run. "queued" counts: it is not running yet, but it will be, and
    # letting the same project pile up twice in the queue is never what anyone meant.
    active = await session.execute(
        select(TrainingRun).where(
            TrainingRun.project_id == config.project_id,
            TrainingRun.status.in_(("running", "queued")),
        )
    )
    if active.scalars().first():
        raise HTTPException(status_code=409,
                            detail="Training is already running or queued for this project")

    output_dir = os.path.join(resolve_dir(settings.models_dir, config.project_id), "train")
    os.makedirs(output_dir, exist_ok=True)

    # Auto-name the run V1, V2, … unless the user typed something of their own.
    # "weights" is the old default and means "no name given", not a deliberate choice.
    if config.run_name.strip().lower() in ("", "weights"):
        config.run_name = await _next_run_name(config.project_id, output_dir, session)

    # Intercept __run_{id}__ for model_variant
    import re
    run_match = re.match(r"^__run_(\d+)__$", config.model_variant)
    if run_match:
        past_run_id = int(run_match.group(1))
        past_run = await session.get(TrainingRun, past_run_id)
        if not past_run:
            raise HTTPException(status_code=400, detail=f"Past run {past_run_id} not found")
        
        best_pt = _find_weights(past_run.output_dir)
        if not best_pt:
            raise HTTPException(status_code=400, detail=f"Weights for run {past_run_id} not found. Ensure the run completed successfully.")
            
        config.model_variant = best_pt
        
    # Decide the dispatch target BEFORE creating the row: a local run starts life as
    # "queued" (it waits for the one GPU), a remote one is handed straight off.
    remote_url = settings.remote_gpu_url.strip()
    use_remote = bool(remote_url) and not os.path.isabs(config.model_variant)
    central_url = (config.central_server_url or "").strip()
    is_local = not central_url and not use_remote

    run = TrainingRun(
        project_id=config.project_id,
        model_variant=config.model_variant,
        epochs=config.epochs,
        batch_size=config.batch_size,
        imgsz=config.imgsz,
        dataset_path=dataset_yaml,
        output_dir=output_dir,
        status="queued" if is_local else "running",
        config_json=config.model_dump_json(),
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    logger.info(f"Training run {run.id} created for project {config.project_id}")

    # ── Background task: train then persist result to DB ─────────────────────
    async def _run_and_finalise(rid: int, cfg: dict, yaml: str, out: str):
        await training_manager.run_training(rid, cfg, yaml, out)
        # Training thread finished — persist final status to DB
        final_status  = training_manager.get_status(rid)
        final_metrics = training_manager.get_metrics(rid)
        async with AsyncSessionLocal() as db:
            db_run = await db.get(TrainingRun, rid)
            if db_run:
                db_run.status        = final_status
                db_run.finished_at   = datetime.now(timezone.utc)
                db_run.current_epoch = final_metrics.get("epoch", db_run.current_epoch)
                db_run.best_map      = final_metrics.get("map50", db_run.best_map)
                # Calibration for future pre-run time estimates (only when we got real timing).
                spe = final_metrics.get("sec_per_epoch") or 0
                if spe and spe > 0:
                    db_run.sec_per_epoch = float(spe)
                    db_run.train_images  = _count_train_images(yaml)
                if final_metrics.get("peak_vram_mb"):
                    db_run.peak_vram_mb = float(final_metrics["peak_vram_mb"])
                if final_metrics.get("actual_batch"):
                    db_run.actual_batch = int(final_metrics["actual_batch"])
                if final_status == "failed":
                    logs = training_manager.get_recent_logs(rid, n=3)
                    db_run.error_message = " | ".join(logs)
                db.add(db_run)
                await db.commit()
                logger.info(f"DB updated: run {rid} → {final_status}, mAP={db_run.best_map}")

    logger.info(f"Training dispatch: central_url={central_url!r} remote_url={remote_url!r} use_remote={use_remote}")

    if central_url:
        logger.info(f"→ Central GPU Server: {central_url}")
        asyncio.create_task(_dispatch_central_server(
            run.id, config.model_dump(), config.project_id, project.name,
            dataset_yaml, central_url, config.central_server_token or "",
        ))
    elif use_remote:
        # Someone else's GPU — no contention with ours, so it does not enter the queue.
        asyncio.create_task(_dispatch_yolo_remote(
            run.id, config.model_dump(),
            f"http://{_local_ip()}:{settings.port}",
            remote_url, config.project_id, dataset_yaml,
        ))
    else:
        cfg = config.model_dump()

        async def _job() -> None:
            await _set_run_status(TrainingRun, run.id, "running")
            await _run_and_finalise(run.id, cfg, dataset_yaml, output_dir)

        async def _cancelled() -> None:
            await _set_run_status(TrainingRun, run.id, "cancelled", finished=True)

        try:
            vneed, _ = await _vram_need_gb(session, config.model_variant, config.imgsz,
                                           config.batch_size, config.task)
        except Exception:
            vneed = 4.0

        await job_queue.submit(
            kind="yolo", run_id=run.id, project_id=config.project_id,
            project_name=project.name, user=user.username,
            run=_job, on_cancel=_cancelled, vram_need_gb=vneed,
        )
    return TrainingRunResponse(**run.model_dump())


async def _dispatch_yolo_remote(
    run_id: int, cfg: dict, rpi_self_url: str,
    remote_url: str, project_id: int, dataset_yaml: str,
):
    """POST YOLO job to GPU worker, poll for completion, finalise DB."""
    training_manager._status[run_id]  = "running"
    training_manager._metrics[run_id] = {}
    training_manager._logs[run_id]    # touch deque

    def _log(msg):
        training_manager._logs[run_id].append(
            f"[{datetime.now().strftime('%H:%M:%S')}] [GPU PC] {msg}"
        )

    # ── Build image/label manifest from dataset.yaml ──────────────────────────
    try:
        with open(dataset_yaml) as fh:
            ds_meta = _yaml.safe_load(fh)
    except Exception as e:
        training_manager._status[run_id] = "failed"
        _log(f"Cannot read dataset.yaml: {e}")
        return

    base_path = ds_meta.get("path", os.path.dirname(dataset_yaml))
    nc        = int(ds_meta.get("nc", 0))
    names     = list(ds_meta.get("names", []))
    _IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def _resolve(key: str) -> str:
        val = ds_meta.get(key, "")
        if not val:
            return ""
        return val if os.path.isabs(val) else os.path.join(base_path, val)

    def _img_to_lbl(img_dir: str) -> str:
        img_dir = os.path.normpath(img_dir)
        sep = os.sep
        token = sep + "images" + sep
        if token in img_dir:
            idx = img_dir.rfind(token)
            return img_dir[:idx] + sep + "labels" + sep + img_dir[idx + len(token):]
        return img_dir

    def _collect(img_dir: str, split_name: str) -> list:
        if not os.path.isdir(img_dir):
            return []
        lbl_dir = _img_to_lbl(img_dir)
        items = []
        for fn in sorted(os.listdir(img_dir)):
            if os.path.splitext(fn)[1].lower() not in _IMG_EXTS:
                continue
            stem = os.path.splitext(fn)[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            lbl_content = ""
            if os.path.isfile(lbl_path):
                try:
                    with open(lbl_path) as f:
                        lbl_content = f.read()
                except Exception:
                    pass
            items.append({"fn": fn, "label": lbl_content, "split": split_name})
        return items

    train_dir   = _resolve("train")
    val_dir     = _resolve("val")
    train_items = _collect(train_dir, "train")
    val_items   = _collect(val_dir, "val")

    _log(f"Dataset scan: train_dir={train_dir!r} → {len(train_items)} images | "
         f"val_dir={val_dir!r} → {len(val_items)} images")

    if not train_items:
        training_manager._status[run_id] = "failed"
        _log(f"No training images found in {train_dir!r}. Check the Split page.")
        async with AsyncSessionLocal() as db:
            db_run = await db.get(TrainingRun, run_id)
            if db_run:
                db_run.status        = "failed"
                db_run.error_message = f"No training images found in {train_dir}"
                db_run.finished_at   = datetime.now(timezone.utc)
                db.add(db_run)
                await db.commit()
        return

    job_id = None
    try:
        _log(f"Dispatching YOLO ({len(train_items)} train, {len(val_items)} val) → {remote_url}")
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(f"{remote_url}/train", json={
                "rpi_url":     rpi_self_url,
                "run_id":      run_id,
                "project_id":  project_id,
                "config":      cfg,
                "job_type":    "yolo",
                "nc":          nc,
                "names":       names,
                "train_items": train_items,
                "val_items":   val_items,
                "image_list":  [],
            })
            r.raise_for_status()
            job_id = r.json()["job_id"]
        _log(f"GPU worker job_id={job_id[:8]}. Training started.")

        final_status = "failed"
        async with httpx.AsyncClient(timeout=15) as client:
            while True:
                await asyncio.sleep(5)
                try:
                    r = await client.get(f"{remote_url}/status/{job_id}")
                    r.raise_for_status()
                    data = r.json()
                except Exception as e:
                    _log(f"Poll error: {e}")
                    continue
                for line in data.get("logs", []):
                    training_manager._logs[run_id].append(line)
                if data.get("metrics"):
                    training_manager._metrics[run_id] = data["metrics"]
                final_status = data["status"]
                if final_status in ("done", "failed", "stopped"):
                    break

        training_manager._status[run_id] = final_status

    except Exception as e:
        training_manager._status[run_id] = "failed"
        _log(f"❌ Remote dispatch error: {e}")
        logger.exception(f"YOLO remote dispatch run {run_id} failed")

    # Finalise DB
    final_metrics = training_manager.get_metrics(run_id)
    async with AsyncSessionLocal() as db:
        db_run = await db.get(TrainingRun, run_id)
        if db_run:
            db_run.status        = training_manager._status[run_id]
            db_run.finished_at   = datetime.now(timezone.utc)
            db_run.current_epoch = final_metrics.get("epoch", db_run.current_epoch)
            db_run.best_map      = final_metrics.get("map50", db_run.best_map)
            db.add(db_run)
            await db.commit()


async def _dispatch_central_server(
    run_id: int, cfg: dict, project_id: int, project_name: str,
    dataset_yaml: str, server_url: str, token: str,
):
    """POST dataset ZIP to Central GPU Server (plan-server API), poll, download model."""
    import io
    import zipfile

    training_manager._status[run_id]  = "running"
    training_manager._metrics[run_id] = {}
    training_manager._logs[run_id]    # touch deque

    def _log(msg: str):
        training_manager._logs[run_id].append(
            f"[{datetime.now().strftime('%H:%M:%S')}] [Central GPU] {msg}"
        )
        logger.info(f"[run={run_id}] [Central GPU] {msg}")

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    server_url = server_url.rstrip("/")
    job_id = None

    try:
        # ── Pack dataset ZIP ──────────────────────────────────────────────────
        _log("Building dataset ZIP...")
        try:
            # Converter may have written the yaml as cp1252 (em-dash comment),
            # so read tolerantly rather than assuming strict UTF-8.
            with open(dataset_yaml, encoding="utf-8", errors="replace") as fh:
                ds_meta = _yaml.safe_load(fh)
        except Exception as e:
            raise RuntimeError(f"Cannot read dataset.yaml: {e}")

        # Resolve dataset base dir. The `path:` inside dataset.yaml can be stale
        # after a project folder rename (points at the old bare-id dir), so prefer
        # the yaml's OWN directory — images/ & labels/ always live beside it.
        yaml_dir  = os.path.dirname(os.path.abspath(dataset_yaml))
        meta_path = ds_meta.get("path", "")
        candidates = [yaml_dir]
        if meta_path and os.path.abspath(meta_path) != yaml_dir:
            candidates.append(meta_path)
        dataset_dir = next(
            (c for c in candidates if os.path.isdir(os.path.join(c, "images", "train"))),
            yaml_dir,
        )
        _log(f"Dataset base: {dataset_dir}")

        # Rewrite dataset.yaml `path:` to a relative '.' so the remote worker
        # resolves images/labels inside the unpacked ZIP, not our stale abs path.
        ds_meta_out = dict(ds_meta)
        ds_meta_out["path"] = "."

        buf = io.BytesIO()
        n_files = 0
        yaml_text = _yaml.dump(ds_meta_out, default_flow_style=False, allow_unicode=True)
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            # plan-server unpacks the ZIP and looks for `data.yaml`; also ship
            # `dataset.yaml` as an alias for ultralytics-convention consumers.
            zf.writestr("data.yaml", yaml_text)
            zf.writestr("dataset.yaml", yaml_text)
            # Pack training hyperparams so the server's worker can read them.
            # Add ultralytics-style aliases (batch/model) alongside VisionForge
            # names so the server picks them up whichever convention it reads.
            cfg_out = dict(cfg)
            cfg_out.setdefault("batch", cfg.get("batch_size"))
            cfg_out.setdefault("model", cfg.get("model_variant"))
            zf.writestr("config.yaml", _yaml.dump(cfg_out, default_flow_style=False, allow_unicode=True))
            for split in ("train", "val", "test"):
                for sub in ("images", "labels"):
                    d = os.path.join(dataset_dir, sub, split)
                    if not os.path.isdir(d):
                        continue
                    for fn in os.listdir(d):
                        fp = os.path.join(d, fn)
                        if os.path.isfile(fp):
                            zf.write(fp, f"{sub}/{split}/{fn}")
                            n_files += 1
        zip_bytes = buf.getvalue()
        _log(f"Dataset ZIP ready: {n_files} files, {len(zip_bytes) // 1024} KB")
        if n_files == 0:
            raise RuntimeError(
                f"Dataset is empty — no images/labels found under {dataset_dir}. "
                f"Convert & split the dataset first (Split page)."
            )

        # Save a copy to disk for inspection (overwritten each run).
        try:
            debug_zip = os.path.join(dataset_dir, "_central_upload.zip")
            with open(debug_zip, "wb") as _zf:
                _zf.write(zip_bytes)
            _log(f"ZIP copy saved: {debug_zip}")
        except OSError as _e:
            _log(f"(could not save ZIP copy: {_e})")

        # ── POST /train (streamed, with live upload progress) ─────────────────
        mb = len(zip_bytes) / 1024 / 1024
        _log(f"Uploading {mb:.1f} MB to {server_url}/train (may be slow over VPN)...")
        _t0 = _time.monotonic()

        # Build the multipart body by hand so we can stream it in chunks and
        # report bytes-sent as upload progress (httpx `files=` gives no callback).
        import uuid as _uuid
        boundary = _uuid.uuid4().hex

        def _text_field(name: str, value: str) -> str:
            return (f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                    f"{value}\r\n")

        # base_model: the YOLO weights the server should train from. The server
        # whitelists names WITH the .pt suffix (e.g. "yolo26n.pt"), so normalise.
        # Skip when the variant is an absolute custom path (not on the whitelist).
        base_model = os.path.basename(str(cfg.get("model_variant") or "").strip())
        # Server groups jobs by project_id — send the human-readable project name
        # (fall back to the numeric id if the name is somehow empty).
        pid_field = (project_name or "").strip() or str(project_id)
        parts = _text_field("project_id", pid_field)
        _log(f"project_id (name) = {pid_field}")
        if base_model and not os.path.isabs(str(cfg.get("model_variant") or "")):
            if not base_model.lower().endswith(".pt"):
                base_model += ".pt"
            parts += _text_field("base_model", base_model)
            _log(f"base_model = {base_model}")
        parts += (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="dataset"; filename="dataset.zip"\r\n'
            f"Content-Type: application/zip\r\n\r\n"
        )
        pre = parts.encode()
        post = f"\r\n--{boundary}--\r\n".encode()
        total = len(pre) + len(zip_bytes) + len(post)

        async def _body_stream():
            sent = 0
            yield pre; sent += len(pre)
            CH = 256 * 1024
            last_pct = -1
            for i in range(0, len(zip_bytes), CH):
                chunk = zip_bytes[i:i + CH]
                yield chunk
                sent += len(chunk)
                pct = min(99, int(sent / total * 100))
                if pct != last_pct:
                    last_pct = pct
                    training_manager._metrics[run_id] = {
                        "phase":           "uploading",
                        "upload_pct":      pct,
                        "upload_mb":       round(sent / 1024 / 1024, 1),
                        "upload_total_mb": round(total / 1024 / 1024, 1),
                    }
            yield post
            # All bytes flushed to the socket — now waiting on server to accept.
            training_manager._metrics[run_id] = {
                "phase":           "uploading",
                "upload_pct":      100,
                "upload_mb":       round(total / 1024 / 1024, 1),
                "upload_total_mb": round(total / 1024 / 1024, 1),
                "waiting_server":  True,
            }
            _log("All bytes sent — waiting for server to queue the job...")

        up_headers = dict(headers)
        up_headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        up_headers["Content-Length"] = str(total)

        post_timeout = httpx.Timeout(connect=15.0, read=600.0, write=600.0, pool=15.0)
        async with httpx.AsyncClient(timeout=post_timeout) as client:
            r = await client.post(
                f"{server_url}/train",
                content=_body_stream(),
                headers=up_headers,
            )
            _log(f"Upload done in {_time.monotonic()-_t0:.1f}s — HTTP {r.status_code}")
            # Clear the upload phase; polling metrics take over below.
            training_manager._metrics[run_id] = {"phase": "queued"}
            if r.status_code == 404:
                raise RuntimeError(
                    f"POST {server_url}/train returned 404 — the server at this URL "
                    f"does not implement the training-server API (no /train endpoint). "
                    f"Confirm the plan-server is running there, not another app."
                )
            if r.status_code in (401, 403):
                raise RuntimeError(
                    f"POST /train returned {r.status_code} — auth failed. Check EDGE_TOKEN."
                )
            if r.status_code == 503:
                body = r.text[:300].strip()
                raise RuntimeError(
                    f"Server returned 503 (Service Unavailable). The GPU server can't accept "
                    f"the job right now — usually another training job is already running "
                    f"(single-GPU, one at a time) OR the Celery worker / Redis broker is down. "
                    f"Server said: {body or '(no body)'}"
                )
            if r.status_code >= 500:
                raise RuntimeError(
                    f"Server error HTTP {r.status_code}: {r.text[:300].strip() or '(no body)'}"
                )
            if r.status_code >= 400:
                # Surface the server's explanation (400/422 validation, whitelist, etc.)
                try:
                    detail = r.json().get("detail", r.text)
                except Exception:
                    detail = r.text
                raise RuntimeError(
                    f"POST /train rejected (HTTP {r.status_code}): {str(detail)[:400]}"
                )
            resp = r.json()
            job_id = resp.get("job_id")
            if not job_id:
                raise RuntimeError(f"Server accepted request but returned no job_id: {resp}")
        _log(f"Job queued: {job_id} (status={resp.get('status','?')})")

        # ── Poll GET /jobs/{job_id} ───────────────────────────────────────────
        final_data: dict = {}
        async with httpx.AsyncClient(timeout=15, headers=headers) as client:
            while True:
                await asyncio.sleep(5)
                try:
                    r = await client.get(f"{server_url}/jobs/{job_id}")
                    r.raise_for_status()
                    final_data = r.json()
                except Exception as e:
                    _log(f"Poll error: {e}")
                    continue

                status   = final_data.get("status", "unknown")
                progress = final_data.get("progress", 0) or 0
                metrics  = final_data.get("metrics") or {}
                # Server sends None for metrics until the first val epoch — coalesce.
                map50     = metrics.get("map50") or 0
                precision = metrics.get("precision") or 0
                recall    = metrics.get("recall") or 0
                training_manager._metrics[run_id] = {
                    "map50":     map50,
                    "precision": precision,
                    "recall":    recall,
                    "progress":  progress,
                }
                _log(f"status={status} progress={progress}% map50={map50:.4f}")
                if status in ("succeeded", "failed", "cancelled"):
                    break

        if final_data.get("status") != "succeeded":
            raise RuntimeError(f"Job ended with status: {final_data.get('status')}")

        # ── Download GET /models/{model_id} ───────────────────────────────────
        model_id = final_data.get("model_id", job_id)
        _log(f"Downloading model {model_id} ...")
        async with httpx.AsyncClient(timeout=300, headers=headers) as client:
            r = await client.get(f"{server_url}/models/{model_id}")
            r.raise_for_status()
            model_bytes = r.content

        async with AsyncSessionLocal() as db:
            db_run = await db.get(TrainingRun, run_id)
            if db_run:
                weights_dir = os.path.join(db_run.output_dir, "central_weights")
                os.makedirs(weights_dir, exist_ok=True)
                dest = os.path.join(weights_dir, "best.pt")
                with open(dest, "wb") as f:
                    f.write(model_bytes)
                _log(f"Model saved: {dest} ({len(model_bytes) // 1024} KB)")

        training_manager._status[run_id] = "done"
        _log("✅ Training complete!")

    except RuntimeError as e:
        # Expected/handled failure — clean message, no traceback spam
        training_manager._status[run_id] = "failed"
        _log(f"❌ {e}")
        logger.error(f"Central server dispatch run {run_id} failed: {e}")
    except Exception as e:
        training_manager._status[run_id] = "failed"
        _log(f"❌ Central server error: {e}")
        logger.exception(f"Central server dispatch run {run_id} failed")

    # Finalise DB
    final_metrics = training_manager.get_metrics(run_id)
    async with AsyncSessionLocal() as db:
        db_run = await db.get(TrainingRun, run_id)
        if db_run:
            db_run.status        = training_manager._status[run_id]
            db_run.finished_at   = datetime.now(timezone.utc)
            db_run.current_epoch = final_metrics.get("epoch") or db_run.current_epoch or 0
            # best_map is NOT NULL — never write None back.
            db_run.best_map      = (final_metrics.get("map50")
                                    if final_metrics.get("map50") is not None
                                    else db_run.best_map) or 0.0
            db.add(db_run)
            await db.commit()


@router.get("/test-central-server")
async def test_central_server(url: str, token: str = ""):
    """Probe Central GPU Server. Pulls /openapi.json to list the server's REAL
    routes, then checks that a POST /train endpoint actually exists."""
    server_url = url.rstrip("/")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    results = []

    async with httpx.AsyncClient(timeout=8, headers=headers, follow_redirects=True) as client:
        # ── 1. TCP reachability + what kind of server ─────────────────────────
        try:
            root = await client.get(f"{server_url}/")
            body = root.text or ""
            m = re.search(r"<title[^>]*>(.*?)</title>", body, re.I | re.S)
            title = m.group(1).strip() if m else ""
            ident = f' [title="{title}"]' if title else f": {body[:80].strip()}"
            results.append(f"/ → HTTP {root.status_code}{ident}")
            if title and "visionforge" in title.lower():
                results.append("⚠ Root page is VisionForge — this is a VisionForge app, NOT the plan-server.")
        except httpx.ConnectError as e:
            return {"ok": False,
                    "detail": f"Cannot reach {server_url} — port closed / firewall / wrong port. ({e})",
                    "probes": [f"/ → ConnectError: {e}"]}
        except httpx.TimeoutException:
            return {"ok": False,
                    "detail": f"Timeout after 8s reaching {server_url} — check URL/firewall.",
                    "probes": ["/ → Timeout (8s)"]}
        except Exception as e:
            return {"ok": False, "detail": f"{type(e).__name__}: {e}", "probes": results}

        # ── 2. Pull OpenAPI schema → definitive list of routes ────────────────
        train_paths = []
        try:
            oa = await client.get(f"{server_url}/openapi.json")
            if oa.status_code == 200:
                paths = (oa.json() or {}).get("paths", {})
                route_list = sorted(paths.keys())
                results.append(f"/openapi.json → {len(route_list)} routes: {', '.join(route_list[:20])}")
                # find any path that ends in /train and supports POST
                for p, methods in paths.items():
                    if p.rstrip("/").endswith("/train") and "post" in {m.lower() for m in methods}:
                        train_paths.append(p)
            else:
                results.append(f"/openapi.json → HTTP {oa.status_code} (not a FastAPI server?)")
        except Exception as e:
            results.append(f"/openapi.json → {type(e).__name__}: {e}")

        if train_paths:
            return {"ok": True,
                    "detail": f"✅ Training server found. POST endpoint(s): {', '.join(train_paths)}",
                    "probes": results, "train_paths": train_paths}

        # ── 3. Definitive check — actually POST to /train ─────────────────────
        # openapi may be disabled, so probe the real endpoint. Status codes tell us:
        #   404 = route missing | 422 = route exists (validation) | 401/403 = auth
        #   200/201 = accepted (would actually queue a job)
        try:
            tp = await client.post(f"{server_url}/train")
            results.append(f"POST /train → HTTP {tp.status_code}: {tp.text[:100].strip()}")
            if tp.status_code == 422:
                return {"ok": True,
                        "detail": "✅ POST /train exists (422 = needs dataset+project_id, as expected). Server ready.",
                        "probes": results, "train_paths": ["/train"]}
            if tp.status_code in (200, 201):
                return {"ok": True,
                        "detail": "✅ POST /train exists (accepted an empty request).",
                        "probes": results, "train_paths": ["/train"]}
            if tp.status_code in (401, 403):
                return {"ok": False,
                        "detail": f"POST /train exists but auth failed (HTTP {tp.status_code}). Check EDGE_TOKEN.",
                        "probes": results}
            if tp.status_code == 405:
                return {"ok": False,
                        "detail": "A /train path exists but does NOT accept POST (405). Wrong server?",
                        "probes": results}
        except Exception as e:
            results.append(f"POST /train → {type(e).__name__}: {e}")

        # No /train route — probe /health for extra context
        try:
            h = await client.get(f"{server_url}/health")
            results.append(f"/health → HTTP {h.status_code}")
        except Exception as e:
            results.append(f"/health → {type(e).__name__}")

        return {"ok": False,
                "detail": ("Server reachable but POST /train returns 404 — not the training server. "
                           "Likely a plain VisionForge / other app, or plan-server is on a different port."),
                "probes": results}


@router.get("/dataset-image/{project_id}/{split}/{filename}")
async def get_dataset_image(project_id: int, split: str, filename: str):
    """Serve an image from the dataset split directory (used by GPU worker)."""
    from fastapi.responses import FileResponse
    safe_split = os.path.basename(split)
    safe_fn    = os.path.basename(filename)
    path = os.path.join(resolve_dir(settings.datasets_dir, project_id), "images", safe_split, safe_fn)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"Not found: {safe_split}/{safe_fn}")
    return FileResponse(path)


@router.post("/upload-yolo-weights/{run_id}", status_code=200)
async def upload_yolo_weights(
    run_id: int,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
):
    """GPU worker pushes best.pt here after remote YOLO training."""
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    weights_dir = os.path.join(run.output_dir, "remote_weights")
    os.makedirs(weights_dir, exist_ok=True)
    dest = os.path.join(weights_dir, "best.pt")
    content = await file.read()
    with open(dest, "wb") as f:
        f.write(content)
    run.status      = "done"
    run.finished_at = datetime.now(timezone.utc)
    session.add(run)
    await session.commit()
    logger.info(f"YOLO weights received for run {run_id} ({len(content) // 1024} KB)")
    return {"status": "ok", "bytes": len(content)}


@router.post("/stop/{run_id}")
async def stop_training(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    # Signal the training thread to abort at the next batch boundary.
    # Do NOT update the DB here — the background _run_and_finalise task will
    # update status to "stopped" once the thread actually exits.
    training_manager.stop(run_id)
    # If there is no active in-memory thread for this run (e.g. server was
    # restarted), update the DB directly so the UI can recover.
    if training_manager.get_status(run_id) == "unknown":
        run.status = "stopped"
        run.finished_at = datetime.now(timezone.utc)
        session.add(run)
        await session.commit()
        return {"status": "stopped"}
    return {"status": "stopping"}


@router.get("/status/{run_id}")
async def training_status(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    metrics = training_manager.get_metrics(run_id)
    return {
        "id": run.id,
        "status": run.status,
        "current_epoch": run.current_epoch,
        "total_epochs": run.epochs,
        "best_map": run.best_map,
        "metrics": metrics,
    }


@router.get("/runs/{project_id}", response_model=list[TrainingRunResponse])
async def list_runs(project_id: int, session: AsyncSession = Depends(get_session)):
    result = await session.execute(
        select(TrainingRun).where(TrainingRun.project_id == project_id)
    )
    return [TrainingRunResponse(**r.model_dump()) for r in result.scalars().all()]


@router.get("/mlflow-links/{project_id}")
async def mlflow_links(project_id: int):
    """Which of this project's runs are in MLflow, and the UI address of each.

    Backs the "MLflow ↗" buttons on the training page. MLflow off, down or slow comes
    back as an empty map plus a reason — never as an error that breaks the page.
    The client is synchronous, so it runs off the event loop.
    """
    import asyncio
    from services.mlflow_tracking import run_links
    return await asyncio.to_thread(run_links, project_id)


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    if run.status == "running":
        raise HTTPException(status_code=409, detail="Cannot delete a run that is currently running. Stop it first.")
    await session.delete(run)
    await session.commit()


_TRAIN_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _count_train_images(dataset_yaml: str) -> int:
    """Count images in a dataset's train split (for time-estimate calibration).

    Resolves the yaml's `train` entry against its `path` (or the yaml dir) and counts image
    files. Falls back to <yaml_dir>/images/train. Returns 0 if nothing resolves."""
    try:
        with open(dataset_yaml, encoding="utf-8") as fh:
            d = _yaml.safe_load(fh) or {}
    except Exception:
        d = {}
    base = d.get("path") or os.path.dirname(dataset_yaml)
    if not os.path.isabs(base):
        base = os.path.join(os.path.dirname(dataset_yaml), base)
    train = d.get("train") or "images/train"
    cand = train if os.path.isabs(train) else os.path.join(base, train)
    for path in (cand, os.path.join(os.path.dirname(dataset_yaml), "images", "train")):
        if os.path.isdir(path):
            return sum(1 for fn in os.listdir(path)
                       if os.path.splitext(fn)[1].lower() in _TRAIN_IMG_EXTS)
    return 0


def _find_weights(output_dir: str) -> str | None:
    """Find best.pt — prefers the most recently modified run subdirectory."""
    if not os.path.isdir(output_dir):
        return None
    # Collect all subdirs that contain a best.pt, sorted newest-first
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
    # Flat fallback (output_dir itself contains best.pt)
    p = os.path.join(output_dir, "best.pt")
    return p if os.path.isfile(p) else None


# ── Results: list charts + parsed CSV ────────────────────────────────────────

_V_NAME = re.compile(r"^V(\d+)$", re.IGNORECASE)


async def _next_run_name(project_id: int, output_dir: str, session: AsyncSession) -> str:
    """Next free "V<n>" for a project.

    Looks at both the run names already recorded in the DB and the folders sitting in
    output_dir — a folder can outlive its row (deleted run, hand-copied results), and
    reusing its name would make Ultralytics write into the old run's directory.
    """
    used: set[int] = set()

    rows = await session.execute(
        select(TrainingRun.config_json).where(TrainingRun.project_id == project_id)
    )
    for (cfg_json,) in rows.all():
        if not cfg_json:
            continue
        try:
            name = (json.loads(cfg_json) or {}).get("run_name") or ""
        except (TypeError, ValueError):
            continue
        m = _V_NAME.match(str(name).strip())
        if m:
            used.add(int(m.group(1)))

    if os.path.isdir(output_dir):
        for entry in os.listdir(output_dir):
            m = _V_NAME.match(entry)
            if m and os.path.isdir(os.path.join(output_dir, entry)):
                used.add(int(m.group(1)))

    return f"V{max(used) + 1 if used else 1}"


def _has_results(d: str) -> bool:
    return (os.path.isfile(os.path.join(d, "results.csv")) or
            os.path.isfile(os.path.join(d, "results.png")))


def _run_dir_for(run) -> str | None:
    """The directory Ultralytics wrote for THIS run.

    output_dir is shared by every run of a project (…/models/<project>/train); each
    run lives in a subfolder named after its run_name (V7, V8, …). Resolving by name
    is the only way to tell them apart — falling back to "newest subfolder" made the
    Results page show the latest run no matter which one the dropdown selected.
    """
    base = run.output_dir
    if not base or not os.path.isdir(base):
        return None
    name = None
    if getattr(run, "config_json", None):
        try:
            name = (json.loads(run.config_json) or {}).get("run_name")
        except (TypeError, ValueError):
            name = None
    if name:
        d = os.path.join(base, str(name))
        if os.path.isdir(d) and _has_results(d):
            return d
    # Legacy runs (no run_name recorded) — fall back to the newest folder.
    return _find_run_dir(base)


def _find_run_dir(output_dir: str) -> str | None:
    """
    Locate the YOLO run output directory inside output_dir.
    Returns the most recently modified subdirectory that contains
    results.csv or results.png, so the latest run always wins.
    """
    if not os.path.isdir(output_dir):
        return None
    candidates = []
    for name in os.listdir(output_dir):
        sub = os.path.join(output_dir, name)
        if not os.path.isdir(sub):
            continue
        if (os.path.isfile(os.path.join(sub, "results.csv")) or
                os.path.isfile(os.path.join(sub, "results.png"))):
            candidates.append(sub)
    if not candidates:
        return None
    # Pick the most recently modified — this is the latest training run
    return max(candidates, key=os.path.getmtime)


@router.get("/results/{run_id}")
async def get_results(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    weights_dir = _run_dir_for(run)
    if not weights_dir:
        raise HTTPException(status_code=404, detail="Results not generated yet — output files are missing for this run")

    # Chart images that YOLO may produce
    chart_files = [
        "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
        "BoxF1_curve.png", "BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png",
        "MaskF1_curve.png", "MaskPR_curve.png", "MaskP_curve.png", "MaskR_curve.png",
        "labels.jpg", "val_batch0_labels.jpg", "val_batch0_pred.jpg",
    ]
    available_charts = [f for f in chart_files if os.path.isfile(os.path.join(weights_dir, f))]

    # Parse results.csv for the last-epoch row
    csv_summary = {}
    csv_path = os.path.join(weights_dir, "results.csv")
    if os.path.isfile(csv_path):
        import csv
        with open(csv_path, newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [r for r in reader]
        if rows:
            last = {k.strip(): v.strip() for k, v in rows[-1].items()}
            csv_summary = last

    return {
        "run_id": run_id,
        "output_dir": run.output_dir,
        "weights_dir": weights_dir,
        "available_charts": available_charts,
        "csv_summary": csv_summary,
        "model_variant": run.model_variant,
        "epochs": run.epochs,
        "best_map": run.best_map,
        "status": run.status,
    }


# ── Serve individual chart image ──────────────────────────────────────────────

from fastapi.responses import FileResponse

@router.get("/image/{run_id}/{filename}")
async def get_chart_image(run_id: int, filename: str, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    safe_name = os.path.basename(filename)
    run_dir = _run_dir_for(run)
    candidates = [
        os.path.join(run_dir, safe_name) if run_dir else None,
        os.path.join(run.output_dir, safe_name),
    ]
    img_path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if not img_path:
        raise HTTPException(status_code=404, detail=f"Image not found: {safe_name}")
    return FileResponse(img_path)


# ── Error analysis — which val images the model got wrong ────────────────────

def _iou(a, b) -> float:
    """IoU of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _gt_boxes_from_label(lbl_path: str, w: int, h: int, names: list) -> list:
    """Parse a YOLO label file into [{cls,label,box(xyxy)}] using image w,h."""
    out = []
    if not os.path.isfile(lbl_path):
        return out
    try:
        with open(lbl_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(float(parts[0]))
                vals = list(map(float, parts[1:]))
                if len(vals) == 4:            # detect: cx cy bw bh
                    cx, cy, bw, bh = vals
                    x1 = (cx - bw / 2) * w; y1 = (cy - bh / 2) * h
                    x2 = (cx + bw / 2) * w; y2 = (cy + bh / 2) * h
                else:                          # segment: polygon → bbox
                    xs = vals[0::2]; ys = vals[1::2]
                    x1, x2 = min(xs) * w, max(xs) * w
                    y1, y2 = min(ys) * h, max(ys) * h
                out.append({
                    "cls": cls,
                    "label": names[cls] if 0 <= cls < len(names) else str(cls),
                    "box": [x1, y1, x2, y2],
                })
    except (OSError, ValueError):
        pass
    return out


def _error_analysis_blocking(model_path: str, dataset_dir: str, names: list,
                             conf: float, iou_thr: float, limit: int) -> dict:
    from ultralytics import YOLO
    import cv2

    model = YOLO(model_path)
    pred_kwargs = dict(conf=conf, verbose=False)
    if os.path.splitext(model_path)[1].lower() != ".pt":
        pred_kwargs["device"] = "cpu"

    val_img_dir = os.path.join(dataset_dir, "images", "val")
    val_lbl_dir = os.path.join(dataset_dir, "labels", "val")
    if not os.path.isdir(val_img_dir):
        return {"error": "No val split found. Convert & split first."}

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = sorted(f for f in os.listdir(val_img_dir)
                   if os.path.splitext(f)[1].lower() in exts)
    total = len(files)
    if limit and total > limit:
        files = files[:limit]

    images = []
    checked = 0
    for fn in files:
        img_path = os.path.join(val_img_dir, fn)
        img = cv2.imread(img_path)
        if img is None:
            continue
        checked += 1
        h, w = img.shape[:2]
        stem = os.path.splitext(fn)[0]
        gt = _gt_boxes_from_label(os.path.join(val_lbl_dir, f"{stem}.txt"), w, h, names)

        res = model.predict(img, **pred_kwargs)[0]
        preds = []
        if res.boxes is not None:
            for b in res.boxes:
                cls = int(b.cls[0])
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                preds.append({
                    "cls": cls,
                    "label": names[cls] if 0 <= cls < len(names) else str(cls),
                    "box": [x1, y1, x2, y2],
                    "conf": round(float(b.conf[0]), 3),
                })

        # Greedy match preds → GT by IoU (any class), then judge correctness.
        gt_used = [False] * len(gt)
        errors = []
        pred_out = []
        for p in preds:
            best_j, best_iou = -1, 0.0
            for j, g in enumerate(gt):
                if gt_used[j]:
                    continue
                v = _iou(p["box"], g["box"])
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thr:
                gt_used[best_j] = True
                if gt[best_j]["cls"] == p["cls"]:
                    status = "ok"
                else:
                    status = "misclass"
                    errors.append(f"MISCLASS: {gt[best_j]['label']}→{p['label']}")
            else:
                status = "fp"
                errors.append(f"FP: {p['label']}")
            pred_out.append({**p, "status": status})

        for j, g in enumerate(gt):
            if not gt_used[j]:
                errors.append(f"FN: {g['label']}")

        if errors:
            images.append({
                "filename": fn,
                "width": w, "height": h,
                "errors": errors,
                "n_errors": len(errors),
                # matched=False marks a missed GT box (False Negative).
                "gt": [{"label": g["label"], "box": [round(v, 1) for v in g["box"]],
                        "matched": gt_used[j]} for j, g in enumerate(gt)],
                "pred": [{"label": p["label"], "box": [round(v, 1) for v in p["box"]],
                          "conf": p["conf"], "status": p["status"]} for p in pred_out],
            })

    images.sort(key=lambda x: x["n_errors"], reverse=True)
    return {"total_val": total, "checked": checked,
            "error_count": len(images), "images": images}


@router.get("/error-analysis/{run_id}")
async def error_analysis(
    run_id: int,
    conf: float = 0.25,
    iou: float = 0.5,
    limit: int = 300,
    session: AsyncSession = Depends(get_session),
):
    """Run best.pt on the val split and return images with wrong predictions."""
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    best_pt = _find_weights(run.output_dir)
    if not best_pt:
        raise HTTPException(status_code=404, detail="best.pt not found for this run")

    dataset_dir = os.path.dirname(run.dataset_path) if run.dataset_path else \
        resolve_dir(settings.datasets_dir, run.project_id)

    # Class names from dataset.yaml (matches the label indices).
    names = []
    yaml_path = run.dataset_path or os.path.join(dataset_dir, "dataset.yaml")
    if os.path.isfile(yaml_path):
        try:
            with open(yaml_path, encoding="utf-8", errors="replace") as f:
                y = _yaml.safe_load(f) or {}
            n = y.get("names")
            names = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n or [])
        except Exception:
            pass

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None, _error_analysis_blocking, best_pt, dataset_dir, names, conf, iou, limit,
    )
    if result.get("error"):
        raise HTTPException(status_code=400, detail=result["error"])
    result["project_id"] = run.project_id
    return result


# ── GPU / device diagnostics ────────────────────────────────────────────────

@router.get("/next-run-name/{project_id}")
async def next_run_name(project_id: int, session: AsyncSession = Depends(get_session)):
    """The V<n> the next run would get — so the form can show it before starting."""
    output_dir = os.path.join(resolve_dir(settings.models_dir, project_id), "train")
    return {"run_name": await _next_run_name(project_id, output_dir, session)}


@router.get("/gpu-info")
async def gpu_info():
    import torch
    info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda or "n/a",
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": [],
        "mps_available": getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            info["gpus"].append({
                "index": i,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / 1024**3, 1),
                "compute_capability": f"{props.major}.{props.minor}",
            })
    # Why is there no GPU? is_available() only ever returns a bare False, which on a
    # machine that plainly has a card tells you nothing. Collect what actually decides
    # it: the kernels this build ships, whether the env is hiding devices, and the real
    # exception from CUDA init.
    info["arch_list"] = list(getattr(torch.cuda, "get_arch_list", lambda: [])())
    info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
    info["frozen"] = bool(getattr(sys, "frozen", False))

    init_error = None
    if not torch.cuda.is_available():
        try:
            torch.cuda.init()
            torch._C._cuda_getDeviceCount()
        except Exception as exc:
            init_error = f"{type(exc).__name__}: {exc}"
    info["cuda_init_error"] = init_error

    try:
        import subprocess
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        info["nvidia_smi"] = (smi.stdout or smi.stderr or "").strip() or "(no output)"
    except Exception as exc:
        info["nvidia_smi"] = f"nvidia-smi not runnable: {exc}"

    if torch.cuda.is_available():
        hint = None
    elif info["cuda_visible_devices"] == "":
        hint = ("CUDA_VISIBLE_DEVICES is set to an empty string — every GPU is hidden. "
                "Restart the app; if it persists, clear that environment variable.")
    elif not torch.version.cuda:
        hint = "This is a CPU-only PyTorch build — it has no CUDA support compiled in."
    else:
        hint = (f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) found no usable GPU. "
                f"Kernels in this build: {', '.join(info['arch_list']) or 'none'}. "
                "A Blackwell card (RTX PRO 6000 = sm_120) needs sm_120 in that list and "
                "driver 570+. Check the nvidia_smi and cuda_init_error fields above.")
    info["install_hint"] = hint
    return info


_GPU_STATS_CACHE: dict = {"ts": 0.0, "data": None}


def _read_gpu_stats_sync() -> dict:
    import subprocess, time as _t
    now = _t.monotonic()
    if _GPU_STATS_CACHE["data"] is not None and (now - _GPU_STATS_CACHE["ts"]) < 1.5:
        return _GPU_STATS_CACHE["data"]

    gpus = []
    free_gb = None
    total_gb = None
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        )
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    continue
                gpus.append({
                    "index": int(parts[0]), "name": parts[1],
                    "util": float(parts[2]), "mem_used_mb": float(parts[3]),
                    "mem_total_mb": float(parts[4]), "temp": float(parts[5]),
                })
                if len(parts) >= 7 and free_gb is None:
                    free_gb = round(float(parts[6]) / 1024, 1)
                    total_gb = round(float(parts[4]) / 1024, 1)
    except Exception as exc:
        logger.debug(f"nvidia-smi gpu-stats failed: {exc}")
    if not gpus:
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    free_b, total_b = torch.cuda.mem_get_info(i)
                    props = torch.cuda.get_device_properties(i)
                    gpus.append({
                        "index": i, "name": props.name, "util": None,
                        "mem_used_mb": (total_b - free_b) / 1024**2,
                        "mem_total_mb": total_b / 1024**2, "temp": None,
                    })
        except Exception as exc:
            logger.debug(f"torch gpu-stats fallback failed: {exc}")
    if total_gb is None and gpus:   # torch-fallback path (no nvidia-smi): derive from rows
        g0 = gpus[0]
        total_gb = round(g0["mem_total_mb"] / 1024, 1)
        free_gb  = round(max(0.0, g0["mem_total_mb"] - g0["mem_used_mb"]) / 1024, 1)
    data = {"gpus": gpus, "free_vram_gb": free_gb, "total_vram_gb": total_gb, "ts": int(_t.time())}
    _GPU_STATS_CACHE["ts"] = now
    _GPU_STATS_CACHE["data"] = data
    return data


@router.get("/gpu-stats")
async def gpu_stats(user = Depends(current_user)):
    """Live GPU snapshot for the dashboard monitor graph (polled ~2s, off event loop)."""
    import asyncio
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _read_gpu_stats_sync)


@router.get("/dashboard-summary")
async def dashboard_summary(user = Depends(current_user),
                            session: AsyncSession = Depends(get_session)):
    """Per-project latest training status + latest model, scoped to the signed-in user
    (admins see all). Powers the dashboard training panel."""
    from core.database import Project

    q = select(Project)
    if getattr(user, "role", "") != "admin":
        q = q.where(Project.owner_id == user.id)
    projects = (await session.execute(q)).scalars().all()
    pids = [p.id for p in projects]

    runs_by_pid: dict = {}
    if pids:
        runs = (await session.execute(
            select(TrainingRun).where(TrainingRun.project_id.in_(pids))
        )).scalars().all()
        for r in runs:
            runs_by_pid.setdefault(r.project_id, []).append(r)

    out = []
    for p in projects:
        runs = sorted(runs_by_pid.get(p.id, []), key=lambda r: r.id, reverse=True)
        latest = runs[0] if runs else None
        counts = {"done": 0, "failed": 0, "running": 0, "stopped": 0}
        for r in runs:
            s = r.status
            if s == "done":
                counts["done"] += 1
            elif s == "failed":
                counts["failed"] += 1
            elif s in ("running", "queued", "pending"):
                counts["running"] += 1
            elif s in ("stopped", "cancelled", "interrupted"):
                counts["stopped"] += 1

        latest_done = next((r for r in runs if r.status == "done"), None)
        latest_model = None
        if latest_done:
            w = _find_weights(latest_done.output_dir) if latest_done.output_dir else None
            latest_model = {
                "run_id": latest_done.id, "model_variant": latest_done.model_variant,
                "best_map": round(latest_done.best_map or 0, 4), "weights_ok": bool(w),
            }
        elif getattr(p, "ai_model_path", None):
            latest_model = {
                "run_id": None, "model_variant": os.path.basename(p.ai_model_path),
                "best_map": None, "weights_ok": os.path.exists(p.ai_model_path),
            }

        out.append({
            "project_id": p.id, "name": p.name,
            "task_type": getattr(p, "task_type", "detection"),
            "latest_run": ({
                "id": latest.id, "status": latest.status,
                "model_variant": latest.model_variant,
                "best_map": round(latest.best_map or 0, 4),
                "created_at": latest.created_at.isoformat() if latest.created_at else None,
                "finished_at": latest.finished_at.isoformat() if latest.finished_at else None,
            } if latest else None),
            "counts": counts, "latest_model": latest_model,
        })
    return out


def _read_system_stats_sync() -> dict:
    import shutil, psutil
    data_dir = settings.data_dir if os.path.isdir(settings.data_dir) else "/"
    du = shutil.disk_usage(data_dir)
    vm = psutil.virtual_memory()
    return {
        "disk": {
            "used_gb": round(du.used / 1024**3, 1),
            "total_gb": round(du.total / 1024**3, 1),
            "free_gb": round(du.free / 1024**3, 1),
            "pct": round(du.used / du.total * 100, 1) if du.total else 0,
        },
        "mem": {
            "used_gb": round(vm.used / 1024**3, 1),
            "total_gb": round(vm.total / 1024**3, 1),
            "pct": round(vm.percent, 1),
        },
        "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
        "cpu_count": psutil.cpu_count(),
    }


@router.get("/system-stats")
async def system_stats(user = Depends(current_user)):
    """CPU / RAM / disk for the dashboard health card (off event loop)."""
    import asyncio
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _read_system_stats_sync)


# ── Pre-run training time estimate + VRAM feasibility ────────────────────────
#
# The estimate is history-calibrated: once real runs on THIS machine record their
# seconds/epoch (TrainingRun.sec_per_epoch), we scale the nearest match to the requested
# config. With no history yet we fall back to a crude reference-throughput heuristic — clearly
# labelled "heuristic" so the UI can say "approximate". Free VRAM (mem_get_info) plus a rough
# per-model memory table give a fits / doesn't-fit flag for the chosen batch/imgsz.

# Relative training throughput per model size. The RATIOS between sizes come from Ultralytics'
# published YOLOv8 inference speed (A100 TensorRT ms/img: n 0.99, s 1.20, m 1.83, l 2.39, x 3.53
# → ~3.5x from n to x) — real GPU behaviour, NOT raw GFLOPs (which overstates the gap ~30x because
# small models are overhead-bound). Anchored at s≈90 img/s for a mid GPU; only the ratio matters
# for cross-model scaling, and history overrides the absolute value once a real run exists.
_HEUR_IMGS_PER_S = {"n": 110.0, "s": 90.0, "m": 59.0, "l": 45.0, "x": 31.0}
# GB @640, batch 16, detect — scaled by (imgsz/640)^2 and batch/16 for the estimate.
_HEUR_VRAM_GB = {"n": 2.5, "s": 4.0, "m": 7.0, "l": 11.0, "x": 16.0}


def _gpu_mem_gb_smi():
    """(free_gb, total_gb) for GPU 0 from nvidia-smi — the physically free VRAM. Preferred over
    torch.cuda.mem_get_info: it does NOT initialise a CUDA context in the FastAPI process (which
    would waste ~0.8 GB and is irrelevant since training runs in a separate subprocess)."""
    import subprocess
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            free_mb, total_mb = r.stdout.strip().splitlines()[0].split(",")
            return round(float(free_mb) / 1024, 1), round(float(total_mb) / 1024, 1)
    except Exception as exc:
        logger.debug(f"nvidia-smi mem query failed: {exc}")
    return None, None


def _model_letter(model_variant: str) -> str:
    """Pull the size letter (n/s/m/l/x) out of a variant name like yolov8s / yolo11m-seg."""
    stem = os.path.basename(model_variant or "").lower()
    for suf in (".pt", "-seg", "-cls", "-pose", "-obb"):
        stem = stem.replace(suf, "")
    return stem[-1] if stem and stem[-1] in _HEUR_IMGS_PER_S else "s"


def _human_secs(s: float) -> str:
    s = int(max(0, s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


async def _vram_need_gb(session, model_variant: str, imgsz: int, batch_size: int, task: str):
    """Estimate peak VRAM (GB) for a training config — measured history first (peak scaled by
    batch + pixels), heuristic table fallback. Returns (need_gb, basis). Shared by the estimate
    endpoint and the queue's VRAM-based admission."""
    imgsz = max(1, int(imgsz))
    auto = int(batch_size) <= 0
    is_seg = "seg" in (task or "").lower() or "-seg" in (model_variant or "").lower()
    letter = _model_letter(model_variant)

    # AutoBatch (-1) fills ~60% of the GPU at runtime, so its real footprint is a fraction of
    # total VRAM — not a fixed batch. Estimate + reserve it that way (keeps the queue from
    # admitting two AutoBatch runs that would each want 60%).
    if auto:
        from services.job_queue import job_queue
        total = job_queue._total_vram_gb()
        if total > 0:
            return round(total * 0.6, 1), "auto"
    batch = 16 if auto else max(1, int(batch_size))

    vrows = (await session.execute(
        select(TrainingRun).where(
            TrainingRun.peak_vram_mb.is_not(None),
            TrainingRun.actual_batch.is_not(None),
            TrainingRun.actual_batch > 0,
        )
    )).scalars().all()

    def _vscaled(r) -> float:
        # Peak VRAM ∝ batch × pixels × model size × (seg overhead). Rescale all so a different
        # model size changes the estimate (a fixed-batch x model needs far more than an n).
        model_ratio = (_HEUR_VRAM_GB.get(letter, 4.0)
                       / _HEUR_VRAM_GB.get(_model_letter(r.model_variant), 4.0))
        r_seg = "-seg" in (r.model_variant or "").lower()
        seg_ratio = (1.4 if is_seg else 1.0) / (1.4 if r_seg else 1.0)
        return ((r.peak_vram_mb / 1024.0) * (batch / r.actual_batch)
                * (imgsz / max(1, r.imgsz)) ** 2 * model_ratio * seg_ratio)

    vexact = [r for r in vrows if _model_letter(r.model_variant) == letter and r.imgsz == imgsz]
    vsame  = [r for r in vrows if _model_letter(r.model_variant) == letter]
    if vexact:
        return round(sum(_vscaled(r) for r in vexact) / len(vexact), 1), "history"
    if vsame:
        return round(sum(_vscaled(r) for r in vsame) / len(vsame), 1), "history"
    if vrows:
        return round(sum(_vscaled(r) for r in vrows) / len(vrows), 1), "history"
    need = _HEUR_VRAM_GB.get(letter, 4.0) * (imgsz / 640.0) ** 2 * (batch / 16.0)
    if is_seg:
        need *= 1.4
    return round(need, 1), "heuristic"


@router.get("/estimate")
async def estimate_training(
    project_id: int,
    model_variant: str = "yolov8s",
    imgsz: int = 640,
    batch_size: int = 16,
    epochs: int = 100,
    task: str = "detect",
    session: AsyncSession = Depends(get_session),
):
    """Estimate total training time (from free VRAM + past runs) before the user hits Train."""
    imgsz = max(1, int(imgsz)); epochs = max(1, int(epochs))
    # batch <= 0 means "Auto" (ultralytics AutoBatch, batch=-1) — size is unknown until run
    # start, so estimate VRAM against a nominal batch of 16.
    auto_batch = int(batch_size) <= 0
    batch_size = 16 if auto_batch else max(1, int(batch_size))
    dataset_yaml = os.path.join(resolve_dir(settings.datasets_dir, project_id), "dataset.yaml")
    n_train = _count_train_images(dataset_yaml) if os.path.isfile(dataset_yaml) else 0
    is_seg = "seg" in (task or "").lower() or "-seg" in (model_variant or "").lower()

    # ── seconds/epoch: history first, heuristic fallback ──────────────────────
    sec_per_epoch = None
    basis = "heuristic"
    rows = (await session.execute(
        select(TrainingRun).where(
            TrainingRun.sec_per_epoch.is_not(None),
            TrainingRun.train_images.is_not(None),
            TrainingRun.train_images > 0,
        )
    )).scalars().all()

    req_letter = _model_letter(model_variant)
    def _scaled(r) -> float:
        # Per-epoch time ∝ images × pixels × model compute × (seg overhead). Scale the historical
        # run to the requested config on all four so a bigger/smaller model changes the estimate.
        img_ratio = (n_train / r.train_images) if (n_train and r.train_images) else 1.0
        px_ratio  = (imgsz / max(1, r.imgsz)) ** 2
        # imgs/s table is inverse of compute, so time ratio = hist_speed / req_speed.
        model_ratio = (_HEUR_IMGS_PER_S.get(_model_letter(r.model_variant), 90.0)
                       / _HEUR_IMGS_PER_S.get(req_letter, 90.0))
        r_seg = "-seg" in (r.model_variant or "").lower()
        seg_ratio = (1.6 if is_seg else 1.0) / (1.6 if r_seg else 1.0)
        return r.sec_per_epoch * img_ratio * px_ratio * model_ratio * seg_ratio

    exact = [r for r in rows if r.model_variant == model_variant and r.imgsz == imgsz]
    same_model = [r for r in rows if _model_letter(r.model_variant) == _model_letter(model_variant)]
    if exact:
        sec_per_epoch = sum(_scaled(r) for r in exact) / len(exact); basis = "history"
    elif same_model:
        sec_per_epoch = sum(_scaled(r) for r in same_model) / len(same_model); basis = "history"
    elif rows:
        sec_per_epoch = sum(_scaled(r) for r in rows) / len(rows); basis = "history"

    if sec_per_epoch is None:
        letter = _model_letter(model_variant)
        imgs_s = _HEUR_IMGS_PER_S.get(letter, 90.0) * (640.0 / imgsz) ** 2
        if is_seg:
            imgs_s /= 1.6
        sec_per_epoch = (n_train / imgs_s) if (n_train and imgs_s > 0) else 0.0

    est_seconds = sec_per_epoch * epochs
    # A little fixed overhead: dataset scan / cache warmup / final val.
    if est_seconds > 0:
        est_seconds += 30

    # ── VRAM: free now (nvidia-smi, no CUDA init) + rough need for this config ─────
    free_gb, total_gb = _gpu_mem_gb_smi()

    # VRAM need: measured history first (peak VRAM scaled by batch + pixels), heuristic fallback.
    # Pass -1 back when the user chose Auto so the helper estimates the AutoBatch (~60%) footprint
    # rather than the nominal batch of 16 used above for the time estimate.
    est_vram_need_gb, vram_basis = await _vram_need_gb(
        session, model_variant, imgsz, (-1 if auto_batch else batch_size), task)
    # AutoBatch targets ~60% of the AVAILABLE (free) VRAM at run start — not total — so base the
    # auto estimate on what's actually free right now.
    if auto_batch and free_gb:
        est_vram_need_gb = round(0.6 * free_gb, 1)
        vram_basis = "auto"
    fits = (free_gb is None) or (est_vram_need_gb < free_gb)

    # Estimated batch AutoBatch would pick: ~60% of free VRAM ÷ the per-image footprint.
    est_batch = None
    if auto_batch and free_gb:
        per_img_gb, _ = await _vram_need_gb(session, model_variant, imgsz, 1, task)
        if per_img_gb and per_img_gb > 0:
            est_batch = max(1, min(512, int(0.6 * free_gb / per_img_gb)))

    return {
        "est_batch": est_batch,
        "n_train": n_train,
        "epochs": epochs,
        "sec_per_epoch": round(sec_per_epoch, 1),
        "est_seconds": int(est_seconds),
        "est_human": _human_secs(est_seconds) if est_seconds > 0 else "—",
        "basis": basis,
        "free_vram_gb": free_gb,
        "total_vram_gb": total_gb,
        "est_vram_need_gb": est_vram_need_gb,
        "vram_basis": vram_basis,
        "fits": fits,
        "auto_batch": auto_batch,
    }


@router.get("/aug-preview/{project_id}")
async def aug_preview(
    project_id: int,
    fliplr: float = 0, flipud: float = 0, degrees: float = 0, translate: float = 0,
    scale: float = 0, shear: float = 0, hsv_h: float = 0, hsv_s: float = 0, hsv_v: float = 0,
    mosaic: float = 0, blur: float = 0, erasing: float = 0, imgsz: int = 640, seed: int = 0,
    session: AsyncSession = Depends(get_session),
):
    """Render one project image with the requested augmentations applied — a live preview for
    the Simple training page. Approximates ultralytics' pipeline with cv2 (exact fidelity isn't
    the point; showing the *kind* and *strength* of each effect is)."""
    import cv2, numpy as np, math, random
    from fastapi import Response
    from core.database import ImageRecord

    rows = (await session.execute(
        select(ImageRecord).where(ImageRecord.project_id == project_id).limit(8)
    )).scalars().all()
    paths = [r.filepath for r in rows if r.filepath and os.path.exists(r.filepath)]
    if not paths:
        raise HTTPException(status_code=404, detail="No images in this project to preview")

    rng = random.Random(seed or 12345)
    def _load(p):
        return cv2.imread(p)

    S = max(64, min(int(imgsz), 2048))   # render at the training resolution → shows detail loss
    # Mosaic: tile 4 images into one (or resize the single sample).
    if mosaic > 0 and rng.random() < max(mosaic, 0.99):
        cell = S // 2
        canvas = np.full((S, S, 3), 114, np.uint8)
        for idx in range(4):
            im = _load(paths[idx % len(paths)])
            if im is None:
                continue
            r, c = divmod(idx, 2)
            canvas[r*cell:(r+1)*cell, c*cell:(c+1)*cell] = cv2.resize(im, (cell, cell))
        img = canvas
    else:
        base = _load(paths[0])
        if base is None:
            raise HTTPException(status_code=400, detail="Could not read sample image")
        img = cv2.resize(base, (S, S))
    H, W = img.shape[:2]

    # Affine: rotate / scale / shear / translate (single combined warp, grey border like YOLO).
    if degrees > 0 or scale > 0 or shear > 0 or translate > 0:
        ang = rng.uniform(-degrees, degrees) if degrees > 0 else 0.0
        sc  = 1 + (rng.uniform(-scale, scale) if scale > 0 else 0.0)
        M = cv2.getRotationMatrix2D((W/2, H/2), ang, max(0.1, sc))
        if shear > 0:
            M[0, 1] += math.tan(math.radians(rng.uniform(-shear, shear)))
        if translate > 0:
            M[0, 2] += rng.uniform(-translate, translate) * W
            M[1, 2] += rng.uniform(-translate, translate) * H
        img = cv2.warpAffine(img, M, (W, H), borderValue=(114, 114, 114))

    # HSV jitter (hue/sat/val gains).
    if hsv_h > 0 or hsv_s > 0 or hsv_v > 0:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        if hsv_h > 0:
            hsv[..., 0] = (hsv[..., 0] + rng.uniform(-hsv_h, hsv_h) * 180) % 180
        if hsv_s > 0:
            hsv[..., 1] = np.clip(hsv[..., 1] * (1 + rng.uniform(-hsv_s, hsv_s)), 0, 255)
        if hsv_v > 0:
            hsv[..., 2] = np.clip(hsv[..., 2] * (1 + rng.uniform(-hsv_v, hsv_v)), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if blur > 0:
        k = rng.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)

    if erasing > 0:
        for _ in range(max(1, int(erasing * 4))):
            ew, eh = int(W * rng.uniform(0.05, 0.2)), int(H * rng.uniform(0.05, 0.2))
            x, y = rng.randint(0, max(1, W - ew)), rng.randint(0, max(1, H - eh))
            img[y:y+eh, x:x+ew] = rng.randint(0, 255)

    if fliplr > 0:
        img = cv2.flip(img, 1)
    if flipud > 0:
        img = cv2.flip(img, 0)

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(status_code=500, detail="Encode failed")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


# ── WebSocket — live training stream ─────────────────────────────────────────

@router.websocket("/ws/{run_id}")
async def training_websocket(websocket: WebSocket, run_id: int):
    await websocket.accept()
    logger.info(f"WS client connected for run {run_id}")
    try:
        while True:
            metrics = training_manager.get_metrics(run_id)
            status = training_manager.get_status(run_id)
            await websocket.send_json({
                "run_id": run_id,
                "status": status,
                "metrics": metrics,
                "log_lines": training_manager.get_recent_logs(run_id, n=20),
            })
            if status in ("done", "failed", "stopped"):
                break
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        logger.info(f"WS client disconnected for run {run_id}")
    except Exception as e:
        logger.error(f"WS error: {e}")
    finally:
        await websocket.close()
