"""
Training API — Start/stop YOLO training, stream logs via WebSocket
"""
import asyncio
import json
from datetime import datetime
from typing import Optional, Union
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.config import settings
from core.database import get_session, TrainingRun, Project, AsyncSessionLocal
from services.trainer import TrainingManager
import os

router = APIRouter()
training_manager = TrainingManager()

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
    model_variant: str = "yolov8s"
    task: str = "detect"          # detect | segment
    epochs: int = 100
    batch_size: int = 16
    imgsz: int = 640
    device: str = "0"
    lr0: float = 0.01
    patience: int = 50
    augment: bool = True
    cache: Union[bool, str] = False      # False | "disk" | "ram"
    # Advanced parameters
    optimizer: str = "auto"       # auto | SGD | Adam | AdamW | RMSProp
    momentum: float = 0.937
    weight_decay: float = 0.0005
    lrf: float = 0.01             # final OneCycleLR learning rate factor
    warmup_epochs: float = 3.0
    close_mosaic: int = 10        # disable mosaic for last N epochs
    iou: float = 0.7              # IoU training threshold
    label_smoothing: float = 0.0
    dropout: float = 0.0
    mosaic: float = 1.0           # mosaic augmentation probability
    mixup: float = 0.0
    copy_paste: float = 0.0
    fliplr: float = 0.5
    flipud: float = 0.0
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    class_weights: Optional[str] = None   # comma-separated per-class weights e.g. "1.0,2.0,1.5"
    custom_model_path: Optional[str] = None  # absolute path to an uploaded .pt file


class TrainingRunResponse(BaseModel):
    id: int
    project_id: int
    model_variant: str
    epochs: int
    status: str
    current_epoch: int
    best_map: float
    config_json: Optional[str] = None
    created_at: datetime


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/start", response_model=TrainingRunResponse, status_code=201)
async def start_training(
    config: TrainingConfig,
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, config.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Check dataset exists
    import os
    dataset_yaml = os.path.join(settings.datasets_dir, str(config.project_id), "dataset.yaml")
    if not os.path.exists(dataset_yaml):
        raise HTTPException(
            status_code=400,
            detail="Dataset not found. Run annotation conversion first."
        )

    # Check no active run
    active = await session.execute(
        select(TrainingRun).where(
            TrainingRun.project_id == config.project_id,
            TrainingRun.status == "running",
        )
    )
    if active.scalars().first():
        raise HTTPException(status_code=409, detail="Training already running for this project")

    output_dir = os.path.join(settings.models_dir, str(config.project_id), "train")
    os.makedirs(output_dir, exist_ok=True)

    # Intercept __run_{id}__ for model_variant
    import re
    run_match = re.match(r"^__run_(\d+)__$", config.model_variant)
    if run_match:
        past_run_id = int(run_match.group(1))
        past_run = await session.get(TrainingRun, past_run_id)
        if not past_run:
            raise HTTPException(status_code=400, detail=f"Past run {past_run_id} not found")
        
        candidates = [
            os.path.join(past_run.output_dir, "weights", "weights", "best.pt"),
            os.path.join(past_run.output_dir, "weights", "best.pt"),
            os.path.join(past_run.output_dir, "best.pt"),
        ]
        best_pt = next((p for p in candidates if os.path.exists(p)), None)
        if not best_pt:
            raise HTTPException(status_code=400, detail=f"Weights for run {past_run_id} not found. Ensure the run completed successfully.")
            
        config.model_variant = best_pt
        
    run = TrainingRun(
        project_id=config.project_id,
        model_variant=config.model_variant,
        epochs=config.epochs,
        batch_size=config.batch_size,
        imgsz=config.imgsz,
        dataset_path=dataset_yaml,
        output_dir=output_dir,
        status="running",
        config_json=config.model_dump_json(),
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    logger.info(f"Training run {run.id} started for project {config.project_id}")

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
                db_run.finished_at   = datetime.utcnow()
                db_run.current_epoch = final_metrics.get("epoch", db_run.current_epoch)
                db_run.best_map      = final_metrics.get("map50", db_run.best_map)
                if final_status == "failed":
                    logs = training_manager.get_recent_logs(rid, n=3)
                    db_run.error_message = " | ".join(logs)
                db.add(db_run)
                await db.commit()
                logger.info(f"DB updated: run {rid} → {final_status}, mAP={db_run.best_map}")

    asyncio.create_task(_run_and_finalise(run.id, config.dict(), dataset_yaml, output_dir))
    return TrainingRunResponse(**run.dict())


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
        run.finished_at = datetime.utcnow()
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
    return [TrainingRunResponse(**r.dict()) for r in result.scalars().all()]


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")
    if run.status == "running":
        raise HTTPException(status_code=409, detail="Cannot delete a run that is currently running. Stop it first.")
    await session.delete(run)
    await session.commit()


# ── Results: list charts + parsed CSV ────────────────────────────────────────

@router.get("/results/{run_id}")
async def get_results(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    weights_dir = os.path.join(run.output_dir, "weights")
    # YOLO nests actual weight files one level deeper when name='weights'
    actual_weights = os.path.join(weights_dir, "weights")
    if os.path.isdir(actual_weights):
        weights_dir_for_pt = actual_weights
    else:
        weights_dir_for_pt = weights_dir

    if not os.path.isdir(weights_dir) and not os.path.isdir(weights_dir_for_pt):
        raise HTTPException(status_code=404, detail="Results not generated yet")

    # Chart images that YOLO may produce
    chart_files = [
        "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
        "BoxF1_curve.png", "BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png",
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
    # Check both possible chart locations (YOLO nests under run name dir)
    candidates = [
        os.path.join(run.output_dir, "weights", safe_name),
        os.path.join(run.output_dir, safe_name),
    ]
    img_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not img_path:
        raise HTTPException(status_code=404, detail=f"Image not found: {safe_name}")
    return FileResponse(img_path)


# ── GPU / device diagnostics ────────────────────────────────────────────────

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
    # Hint: CPU-only PyTorch install?
    info["install_hint"] = (
        None if torch.cuda.is_available()
        else "torch.cuda.is_available() is False. "
             "Your PyTorch may be the CPU-only build. "
             "Re-install with: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
    )
    return info


# ── WebSocket — live training stream ─────────────────────────────────────────

@router.websocket("/ws/{run_id}")
async def training_websocket(websocket: WebSocket, run_id: int):
    # HTTP auth middleware does not cover the websocket scope — check the
    # session cookie (sent automatically by the browser on the WS upgrade).
    from core.auth import SESSION_COOKIE, is_authenticated
    if not is_authenticated(websocket.cookies.get(SESSION_COOKIE)):
        await websocket.close(code=4401)
        return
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
