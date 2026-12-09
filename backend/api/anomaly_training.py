"""
Anomaly Training API — Start/stop autoencoder training, predict heatmaps
"""
import asyncio
import base64
import io
import json
import os
from datetime import datetime, timezone
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.auth import current_user
from core.config import settings
from core.database import (get_session, set_run_status, AnomalyRun, Project, User,
                           AsyncSessionLocal)
from core.paths import resolve_dir, folder_for
from services.anomaly_trainer import AnomalyTrainingManager, build_model
from services.job_queue import job_queue

router = APIRouter()
anomaly_manager = AnomalyTrainingManager()

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ── Schemas ───────────────────────────────────────────────────────────────────

class AnomalyConfig(BaseModel):
    project_id: int
    run_name: str = "anomaly"
    backbone: str = "mobilenet_v3_small"   # mobilenet_v3_small|large|efficientnet_b0|b2
    imgsz: int = 256                        # patch size: 256 | 512
    patches_per_image: int = 6             # random patches sampled per image per epoch
    patch_stride_ratio: float = 0.5        # inference stride = imgsz * ratio
    use_amp: bool = True                   # Automatic Mixed Precision (CUDA only)
    epochs: int = 100
    batch_size: int = 16
    lr: float = 0.001
    device: str = "auto"
    freeze_encoder: bool = True
    threshold_percentile: float = 95.0
    # Augmentation
    aug_enabled:    bool  = True
    aug_hflip:      float = 0.5
    aug_vflip:      float = 0.0
    aug_rotation:   float = 10.0
    aug_brightness: float = 0.2
    aug_contrast:   float = 0.2
    aug_saturation: float = 0.2


class AnomalyRunResponse(BaseModel):
    id: int
    project_id: int
    backbone: str
    epochs: int
    status: str
    current_epoch: int
    best_loss: float
    anomaly_threshold: Optional[float] = None
    onnx_path: Optional[str] = None
    config_json: Optional[str] = None
    created_at: datetime


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/start", response_model=AnomalyRunResponse, status_code=201)
async def start_anomaly_training(
    config: AnomalyConfig,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    project = await session.get(Project, config.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Prefer anomaly-split train folder if it exists; fall back to raw images dir
    anomaly_split_dir = os.path.join(resolve_dir(settings.datasets_dir, config.project_id), "anomaly", "images", "train")
    raw_dir = resolve_dir(settings.images_dir, config.project_id)
    if os.path.isdir(anomaly_split_dir) and any(
        os.path.splitext(f)[1].lower() in _IMG_EXTS for f in os.listdir(anomaly_split_dir)
    ):
        image_dir = anomaly_split_dir
        logger.info(f"Using anomaly split train dir: {anomaly_split_dir}")
    else:
        image_dir = raw_dir

    if not os.path.isdir(image_dir):
        raise HTTPException(status_code=400, detail="No images directory found for this project")

    img_count = sum(1 for f in os.listdir(image_dir)
                    if os.path.splitext(f)[1].lower() in _IMG_EXTS)
    if img_count == 0:
        raise HTTPException(status_code=400, detail="No images found in project")

    # Check no active anomaly run for this project
    active = await session.execute(
        select(AnomalyRun).where(
            AnomalyRun.project_id == config.project_id,
            AnomalyRun.status.in_(("running", "queued")),
        )
    )
    if active.scalars().first():
        raise HTTPException(status_code=409,
                            detail="Anomaly training is already running or queued for this project")

    output_dir = os.path.join(settings.models_dir, "anomaly", folder_for(config.project_id), config.run_name)
    os.makedirs(output_dir, exist_ok=True)

    run = AnomalyRun(
        project_id=config.project_id,
        backbone=config.backbone,
        imgsz=config.imgsz,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        output_dir=output_dir,
        # Local runs wait for the shared GPU; a remote one is handed straight off.
        status="running" if settings.remote_gpu_url.strip() else "queued",
        config_json=config.model_dump_json(),
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    logger.info(f"Anomaly run {run.id} started for project {config.project_id}")

    remote_url = settings.remote_gpu_url.strip()

    if remote_url:
        # ── Remote GPU dispatch ──────────────────────────────────────────────
        image_list = sorted(f for f in os.listdir(image_dir)
                            if os.path.splitext(f)[1].lower() in _IMG_EXTS)
        # RPi's self-URL for the GPU PC to pull images from
        rpi_self_url = config.model_dump().get("rpi_self_url") or \
                       f"http://{_local_ip()}:{settings.port}"

        asyncio.create_task(_dispatch_remote(
            run.id, config.model_dump(), rpi_self_url,
            remote_url, config.project_id, image_list, output_dir
        ))
    else:
        # ── Local training ───────────────────────────────────────────────────
        async def _run_and_finalise(rid: int, cfg: dict, img_dir: str, out: str):
            await anomaly_manager.run_training(rid, cfg, img_dir, out)
            final_status  = anomaly_manager.get_status(rid)
            final_metrics = anomaly_manager.get_metrics(rid)
            async with AsyncSessionLocal() as db:
                db_run = await db.get(AnomalyRun, rid)
                if db_run:
                    db_run.status        = final_status
                    db_run.finished_at   = datetime.now(timezone.utc)
                    db_run.current_epoch = final_metrics.get("epoch", db_run.current_epoch)
                    db_run.best_loss     = final_metrics.get("best_loss", db_run.best_loss)
                    if "threshold" in final_metrics:
                        db_run.anomaly_threshold = final_metrics["threshold"]
                    if final_status == "failed":
                        logs = anomaly_manager.get_recent_logs(rid, n=3)
                        db_run.error_message = " | ".join(logs)
                    db.add(db_run)
                    await db.commit()

        cfg = config.model_dump()

        async def _job() -> None:
            await set_run_status(AnomalyRun, run.id, "running")
            await _run_and_finalise(run.id, cfg, image_dir, output_dir)

        async def _cancelled() -> None:
            await set_run_status(AnomalyRun, run.id, "cancelled", finished=True)

        await job_queue.submit(
            kind="anomaly", run_id=run.id, project_id=config.project_id,
            project_name=project.name, user=user.username,
            run=_job, on_cancel=_cancelled,
        )

    return AnomalyRunResponse(**run.model_dump())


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


async def _dispatch_remote(
    run_id: int, config: dict, rpi_self_url: str,
    remote_url: str, project_id: int, image_list: list, output_dir: str
):
    """Post job to GPU worker, poll for completion, finalise DB run."""
    # Register in anomaly_manager so WebSocket clients get logs
    anomaly_manager._status[run_id]  = "running"
    anomaly_manager._metrics[run_id] = {}
    anomaly_manager._logs[run_id]    # touch deque

    def _log(msg): anomaly_manager._logs[run_id].append(
        f"[{datetime.now().strftime('%H:%M:%S')}] [GPU PC] {msg}"
    )

    job_id = None
    try:
        _log(f"Dispatching to GPU worker at {remote_url}...")
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(f"{remote_url}/train", json={
                "rpi_url":    rpi_self_url,
                "run_id":     run_id,
                "project_id": project_id,
                "config":     config,
                "image_list": image_list,
                "job_type":   "anomaly",
            })
            r.raise_for_status()
            job_id = r.json()["job_id"]
        _log(f"GPU worker job_id={job_id[:8]}. Training started.")

        # Poll for status every 5 s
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

                # Forward logs + metrics
                for line in data.get("logs", []):
                    anomaly_manager._logs[run_id].append(line)
                if data.get("metrics"):
                    anomaly_manager._metrics[run_id] = data["metrics"]

                final_status = data["status"]
                if final_status in ("done", "failed", "stopped"):
                    break

        anomaly_manager._status[run_id] = final_status

    except Exception as e:
        anomaly_manager._status[run_id] = "failed"
        _log(f"❌ Remote dispatch error: {e}")
        logger.exception(f"Remote dispatch run {run_id} failed")

    # Finalise DB
    final_metrics = anomaly_manager.get_metrics(run_id)
    async with AsyncSessionLocal() as db:
        db_run = await db.get(AnomalyRun, run_id)
        if db_run:
            db_run.status      = anomaly_manager._status[run_id]
            db_run.finished_at = datetime.now(timezone.utc)
            db_run.current_epoch = final_metrics.get("epoch", db_run.current_epoch)
            db_run.best_loss     = final_metrics.get("best_loss", db_run.best_loss)
            if "threshold" in final_metrics:
                db_run.anomaly_threshold = final_metrics["threshold"]
            db.add(db_run)
            await db.commit()


@router.post("/stop/{run_id}")
async def stop_anomaly_training(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Anomaly run not found")
    anomaly_manager.stop(run_id)
    if anomaly_manager.get_status(run_id) == "unknown":
        run.status = "stopped"
        run.finished_at = datetime.now(timezone.utc)
        session.add(run)
        await session.commit()
        return {"status": "stopped"}
    return {"status": "stopping"}


@router.get("/status/{run_id}")
async def anomaly_status(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Anomaly run not found")
    metrics = anomaly_manager.get_metrics(run_id)
    return {
        "id":               run.id,
        "status":           run.status,
        "current_epoch":    run.current_epoch,
        "total_epochs":     run.epochs,
        "best_loss":        run.best_loss,
        "anomaly_threshold": run.anomaly_threshold,
        "metrics":          metrics,
    }


@router.get("/runs/{project_id}", response_model=list[AnomalyRunResponse])
async def list_anomaly_runs(project_id: int, session: AsyncSession = Depends(get_session)):
    result = await session.execute(
        select(AnomalyRun)
        .where(AnomalyRun.project_id == project_id)
        .order_by(AnomalyRun.id.desc())
    )
    runs = result.scalars().all()

    # Auto-fix stale "running" runs whose training thread is gone (e.g. after server restart)
    updated = False
    for run in runs:
        if run.status == "running":
            live_status = anomaly_manager.get_status(run.id)
            if live_status not in ("running",):
                # Thread is gone — mark as interrupted so it appears in results
                model_exists = os.path.isfile(os.path.join(run.output_dir or "", "best_model.pt"))
                thr_exists   = os.path.isfile(os.path.join(run.output_dir or "", "threshold.json"))
                run.status   = "done" if (model_exists and thr_exists) else "interrupted"
                run.finished_at = datetime.now(timezone.utc)
                session.add(run)
                updated = True

    if updated:
        await session.commit()
        for run in runs:
            await session.refresh(run)

    return [AnomalyRunResponse(**r.model_dump()) for r in runs]


@router.delete("/runs/{run_id}", status_code=204)
async def delete_anomaly_run(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Anomaly run not found")
    if run.status == "running":
        raise HTTPException(status_code=409, detail="Cannot delete a running run. Stop it first.")
    await session.delete(run)
    await session.commit()


@router.get("/results/{run_id}")
async def get_anomaly_results(run_id: int, session: AsyncSession = Depends(get_session)):
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")

    out = run.output_dir
    thr_data = {}
    thr_path = os.path.join(out, "threshold.json")
    if os.path.isfile(thr_path):
        with open(thr_path) as f:
            thr_data = json.load(f)

    available_charts = [f for f in ["loss_curve.png"] if os.path.isfile(os.path.join(out, f))]

    sample_heatmaps = []
    hmap_dir = os.path.join(out, "sample_heatmaps")
    if os.path.isdir(hmap_dir):
        sample_heatmaps = sorted(f for f in os.listdir(hmap_dir) if f.endswith(".jpg"))

    return {
        "run_id":            run_id,
        "backbone":          run.backbone,
        "epochs":            run.epochs,
        "best_loss":         run.best_loss,
        "anomaly_threshold": run.anomaly_threshold,
        "threshold_data":    thr_data,
        "available_charts":  available_charts,
        "sample_heatmaps":   sample_heatmaps,
        "status":            run.status,
        "onnx_path":         run.onnx_path,
        "exported":          bool(run.onnx_path and os.path.isfile(run.onnx_path or "")),
    }


@router.get("/image/{run_id}/{filename}")
async def get_anomaly_image(run_id: int, filename: str, session: AsyncSession = Depends(get_session)):
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    safe = os.path.basename(filename)
    candidates = [
        os.path.join(run.output_dir, safe),
        os.path.join(run.output_dir, "sample_heatmaps", safe),
    ]
    img_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not img_path:
        raise HTTPException(status_code=404, detail=f"Image not found: {safe}")
    return FileResponse(img_path)


@router.post("/export/{run_id}")
async def export_anomaly(run_id: int, session: AsyncSession = Depends(get_session)):
    """Export the trained autoencoder to ONNX + a sidecar, and zip both for download.

    Anomaly models are our own PyTorch, not paddle. The ONNX is just the autoencoder's
    forward pass (a fixed [1,3,P,P] → [1,3,P,P] graph). Everything an outside consumer
    needs to reproduce the verdict lives in the sidecar: patch size, sliding stride, the
    ToTensor 1/255 normalisation (NO mean/std — matching training), and the decision
    threshold. Without the threshold the ONNX is a reconstruction net with no notion of
    'anomalous', so the sidecar is mandatory, exactly like the OCR one.

    Runs on CPU: the model is tiny and one forward pass is cheap, and staying off the GPU
    avoids both queue contention and the CUDA_VISIBLE_DEVICES poisoning trap.
    """
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "done":
        raise HTTPException(status_code=400, detail="Run is not complete yet")

    model_path = os.path.join(run.output_dir, "best_model.pt")
    if not os.path.isfile(model_path):
        raise HTTPException(status_code=404, detail="Model weights not found — retrain")

    cfg = json.loads(run.config_json) if run.config_json else {}
    patch_size = int(cfg.get("imgsz", run.imgsz or 224))
    stride_ratio = float(cfg.get("patch_stride_ratio", 0.5))
    freeze_enc = cfg.get("freeze_encoder", True)

    threshold = run.anomaly_threshold or 0.0
    thr_path = os.path.join(run.output_dir, "threshold.json")
    if os.path.isfile(thr_path):
        with open(thr_path) as f:
            threshold = json.load(f).get("threshold", threshold)

    def _do_export() -> dict:
        import torch
        import shutil
        from services.anomaly_trainer import build_model

        # CPU + restore the CUDA env after: a stray CUDA_VISIBLE_DEVICES="" here would
        # break every later GPU inference (the "Invalid device id" bug).
        from core.torch_env import preserve_cuda_env
        with preserve_cuda_env():
            model = build_model(run.backbone, patch_size, freeze_enc)
            model.load_state_dict(torch.load(model_path, map_location="cpu"))
            model.eval()

            out = run.output_dir
            onnx_path = os.path.join(out, f"anomaly_run{run_id}.onnx")
            dummy = torch.zeros(1, 3, patch_size, patch_size)
            kw = dict(
                input_names=["input"], output_names=["reconstruction"],
                opset_version=14,
                dynamic_axes={"input": {0: "batch"}, "reconstruction": {0: "batch"}},
            )
            # torch 2.11 defaults to the dynamo exporter, which pulls in onnxscript (not
            # installed). The legacy TorchScript exporter needs none of that. Fall back to
            # it explicitly; older torch that lacks the flag ignores the retry.
            try:
                torch.onnx.export(model, dummy, onnx_path, dynamo=False, **kw)
            except TypeError:
                torch.onnx.export(model, dummy, onnx_path, **kw)

        sidecar = os.path.join(out, f"anomaly_run{run_id}.anomaly.json")
        meta = {
            "kind": "anomaly-autoencoder",
            "backbone": run.backbone,
            "input_shape": [1, 3, patch_size, patch_size],
            "patch_size": patch_size,
            "stride_ratio": stride_ratio,
            "normalize": {"scale": 1.0 / 255.0, "mean": None, "std": None},
            "score": "per-pixel MSE of (input - reconstruction), gaussian-blurred (15x15)",
            "threshold": threshold,
            "verdict": "score.mean() > threshold  =>  anomalous",
            "run_id": run_id,
        }
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # A single zip is what people actually move to another machine.
        bundle = os.path.join(out, f"anomaly_run{run_id}_bundle")
        if os.path.isfile(bundle + ".zip"):
            os.remove(bundle + ".zip")
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            shutil.copy2(onnx_path, td)
            shutil.copy2(sidecar, td)
            if os.path.isfile(thr_path):
                shutil.copy2(thr_path, td)
            shutil.make_archive(bundle, "zip", td)

        size_mb = os.path.getsize(onnx_path) / 1024 / 1024
        return {"onnx_path": onnx_path, "sidecar": sidecar,
                "bundle": bundle + ".zip", "size_mb": round(size_mb, 2)}

    try:
        result = await asyncio.get_event_loop().run_in_executor(None, _do_export)
    except Exception as exc:
        logger.exception(f"Anomaly export failed for run {run_id}")
        raise HTTPException(status_code=500, detail=f"Export failed: {exc}")

    run.onnx_path = result["onnx_path"]
    session.add(run)
    await session.commit()
    logger.info(f"Anomaly run {run_id} exported → {os.path.basename(result['onnx_path'])}")
    return {"status": "exported", **result,
            "threshold": threshold, "patch_size": patch_size}


@router.post("/predict/{run_id}")
async def predict_anomaly(
    run_id: int,
    file: UploadFile = File(...),
    threshold_override: Optional[float] = None,
    session: AsyncSession = Depends(get_session),
):
    """Run inference on an uploaded image. Returns heatmap as base64 + score + verdict."""
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "done":
        raise HTTPException(status_code=400, detail="Run is not complete yet")

    model_path = os.path.join(run.output_dir, "best_model.pt")
    if not os.path.isfile(model_path):
        raise HTTPException(status_code=404, detail="Model weights not found")

    # Use override threshold if provided, else load from file / DB
    if threshold_override is not None:
        threshold = threshold_override
    else:
        threshold = run.anomaly_threshold or 0.0
        thr_path  = os.path.join(run.output_dir, "threshold.json")
        if os.path.isfile(thr_path):
            with open(thr_path) as f:
                threshold = json.load(f).get("threshold", threshold)

    import torch
    import cv2
    import numpy as np
    from PIL import Image
    from torchvision import transforms

    cfg          = json.loads(run.config_json) if run.config_json else {}
    patch_size   = int(cfg.get("imgsz", run.imgsz or 256))
    freeze_enc   = cfg.get("freeze_encoder", True)
    raw_device   = cfg.get("device", "auto")
    if raw_device == "auto":
        raw_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(raw_device)

    # Load stride from saved threshold.json if available
    thr_meta = {}
    thr_path = os.path.join(run.output_dir, "threshold.json")
    if os.path.isfile(thr_path):
        with open(thr_path) as f:
            thr_meta = json.load(f)
    stride_ratio = float(thr_meta.get("stride_ratio", cfg.get("patch_stride_ratio", 0.5)))
    stride       = max(1, int(patch_size * stride_ratio))

    model = build_model(run.backbone, patch_size, freeze_enc).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img_bytes = await file.read()
    img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tf        = transforms.ToTensor()

    # Sliding-window inference → full-resolution heatmap
    heatmap = model.anomaly_map_sliding(img, patch_size, stride, tf, device)
    score   = float(heatmap.mean())
    verdict = "ANOMALY" if score > threshold else "NORMAL"

    # Build colormap overlay at original image resolution
    h_min, h_max = heatmap.min(), heatmap.max()
    if h_max > h_min:
        hmap_norm = ((heatmap - h_min) / (h_max - h_min) * 255).astype(np.uint8)
    else:
        hmap_norm = np.zeros_like(heatmap, dtype=np.uint8)

    hmap_color = cv2.applyColorMap(hmap_norm, cv2.COLORMAP_JET)
    img_bgr    = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if hmap_color.shape[:2] != img_bgr.shape[:2]:
        hmap_color = cv2.resize(hmap_color, (img_bgr.shape[1], img_bgr.shape[0]))
    overlay = cv2.addWeighted(img_bgr, 0.6, hmap_color, 0.4, 0)
    color   = (0, 0, 255) if verdict == "ANOMALY" else (0, 200, 0)
    cv2.putText(overlay, f"{verdict}  score={score:.4f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    _, buf = cv2.imencode(".jpg", overlay)
    heatmap_b64 = base64.b64encode(buf.tobytes()).decode()

    return {
        "score":       score,
        "threshold":   threshold,
        "verdict":     verdict,
        "heatmap_b64": heatmap_b64,
    }


# ── Remote GPU — upload endpoints (GPU PC pushes model back to RPi) ───────────

@router.post("/upload-model/{run_id}", status_code=200)
async def upload_model(run_id: int, file: UploadFile = File(...),
                       session: AsyncSession = Depends(get_session)):
    """GPU worker calls this to push the trained model back to RPi."""
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    os.makedirs(run.output_dir, exist_ok=True)
    model_path = os.path.join(run.output_dir, "best_model.pt")
    content = await file.read()
    with open(model_path, "wb") as f:
        f.write(content)
    logger.info(f"Model received for run {run_id} ({len(content)//1024} KB)")
    return {"status": "ok", "bytes": len(content)}


@router.post("/upload-threshold/{run_id}", status_code=200)
async def upload_threshold(run_id: int, data: dict,
                           session: AsyncSession = Depends(get_session)):
    """GPU worker calls this to push threshold.json back to RPi."""
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    os.makedirs(run.output_dir, exist_ok=True)
    thr_path = os.path.join(run.output_dir, "threshold.json")
    with open(thr_path, "w") as f:
        json.dump(data, f)
    run.anomaly_threshold = data.get("threshold")
    run.status = "done"
    run.finished_at = datetime.now(timezone.utc)
    session.add(run)
    await session.commit()
    logger.info(f"Threshold received for run {run_id}: {data.get('threshold')}")
    return {"status": "ok"}


# ── Batch Evaluation ─────────────────────────────────────────────────────────

@router.post("/evaluate/{run_id}")
async def evaluate_anomaly(
    run_id: int,
    threshold_override: Optional[float] = None,
    session: AsyncSession = Depends(get_session),
):
    """
    Batch evaluation using test_ok / test_ng folders.
    Returns precision, recall, F1, accuracy, AUC-ROC, and confusion matrix.
    """
    run = await session.get(AnomalyRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    if run.status != "done":
        raise HTTPException(status_code=400, detail="Run is not complete yet")

    model_path = os.path.join(run.output_dir, "best_model.pt")
    if not os.path.isfile(model_path):
        raise HTTPException(status_code=404, detail="Model weights not found")

    # Resolve threshold
    if threshold_override is not None:
        threshold = threshold_override
    else:
        threshold = run.anomaly_threshold or 0.0
        thr_path  = os.path.join(run.output_dir, "threshold.json")
        if os.path.isfile(thr_path):
            with open(thr_path) as f:
                threshold = json.load(f).get("threshold", threshold)

    import torch
    import numpy as np
    from PIL import Image
    from torchvision import transforms

    cfg          = json.loads(run.config_json) if run.config_json else {}
    patch_size   = int(cfg.get("imgsz", run.imgsz or 256))
    freeze_enc   = cfg.get("freeze_encoder", True)
    raw_device   = cfg.get("device", "auto")
    if raw_device == "auto":
        raw_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(raw_device)

    thr_meta     = {}
    thr_path     = os.path.join(run.output_dir, "threshold.json")
    if os.path.isfile(thr_path):
        with open(thr_path) as f:
            thr_meta = json.load(f)
    stride_ratio = float(thr_meta.get("stride_ratio", cfg.get("patch_stride_ratio", 0.5)))
    stride       = max(1, int(patch_size * stride_ratio))

    model = build_model(run.backbone, patch_size, freeze_enc).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    tf = transforms.ToTensor()

    # Locate test folders
    test_base = os.path.join(
        resolve_dir(settings.datasets_dir, run.project_id), "anomaly", "images"
    )
    ok_dir = os.path.join(test_base, "test_ok")
    ng_dir = os.path.join(test_base, "test_ng")

    ok_images = sorted(
        os.path.join(ok_dir, f) for f in os.listdir(ok_dir)
        if os.path.splitext(f)[1].lower() in _IMG_EXTS
    ) if os.path.isdir(ok_dir) else []

    ng_images = sorted(
        os.path.join(ng_dir, f) for f in os.listdir(ng_dir)
        if os.path.splitext(f)[1].lower() in _IMG_EXTS
    ) if os.path.isdir(ng_dir) else []

    if not ok_images and not ng_images:
        raise HTTPException(
            status_code=400,
            detail="No test images found. Add images to test_ok and test_ng folders in the Split page."
        )

    scores_ok: list[float] = []
    scores_ng: list[float] = []

    for path in ok_images:
        try:
            img   = Image.open(path).convert("RGB")
            hmap  = model.anomaly_map_sliding(img, patch_size, stride, tf, device)
            scores_ok.append(float(hmap.mean()))
        except Exception as e:
            logger.warning(f"Eval skip {path}: {e}")

    for path in ng_images:
        try:
            img   = Image.open(path).convert("RGB")
            hmap  = model.anomaly_map_sliding(img, patch_size, stride, tf, device)
            scores_ng.append(float(hmap.mean()))
        except Exception as e:
            logger.warning(f"Eval skip {path}: {e}")

    all_scores = scores_ok + scores_ng
    all_labels = [0] * len(scores_ok) + [1] * len(scores_ng)

    if not all_scores:
        raise HTTPException(status_code=500, detail="All images failed to process")

    arr_scores = np.array(all_scores, dtype=np.float32)
    arr_labels = np.array(all_labels, dtype=np.int32)
    preds      = (arr_scores > threshold).astype(np.int32)

    tp = int(np.sum((preds == 1) & (arr_labels == 1)))
    fp = int(np.sum((preds == 1) & (arr_labels == 0)))
    tn = int(np.sum((preds == 0) & (arr_labels == 0)))
    fn = int(np.sum((preds == 0) & (arr_labels == 1)))

    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy  = (tp + tn) / max(len(all_labels), 1)

    # AUC-ROC via trapezoidal rule (no sklearn needed)
    thresholds_roc = sorted(set(all_scores), reverse=True)
    tprs, fprs = [0.0], [0.0]
    n_pos = max(sum(arr_labels), 1)
    n_neg = max(len(arr_labels) - sum(arr_labels), 1)
    for t in thresholds_roc:
        p = (arr_scores >= t).astype(np.int32)
        tprs.append(float(np.sum((p == 1) & (arr_labels == 1))) / n_pos)
        fprs.append(float(np.sum((p == 1) & (arr_labels == 0))) / n_neg)
    tprs.append(1.0); fprs.append(1.0)
    auc = float(np.trapz(tprs, fprs))
    if auc < 0:
        auc = -auc

    # Roc curve — downsample to 50 points for frontend
    step   = max(1, len(fprs) // 50)
    roc_fpr = [round(fprs[i], 4) for i in range(0, len(fprs), step)]
    roc_tpr = [round(tprs[i], 4) for i in range(0, len(tprs), step)]

    return {
        "run_id":       run_id,
        "threshold":    threshold,
        "n_ok":         len(scores_ok),
        "n_ng":         len(scores_ng),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision":    round(precision, 4),
        "recall":       round(recall, 4),
        "f1":           round(f1, 4),
        "accuracy":     round(accuracy, 4),
        "auc_roc":      round(auc, 4),
        "score_stats": {
            "ok_mean":  round(float(np.mean(scores_ok)), 6) if scores_ok else None,
            "ok_max":   round(float(np.max(scores_ok)), 6)  if scores_ok else None,
            "ng_mean":  round(float(np.mean(scores_ng)), 6) if scores_ng else None,
            "ng_min":   round(float(np.min(scores_ng)), 6)  if scores_ng else None,
        },
        "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr},
    }


# ── WebSocket — live training stream ──────────────────────────────────────────

@router.websocket("/ws/{run_id}")
async def anomaly_websocket(websocket: WebSocket, run_id: int):
    await websocket.accept()
    try:
        while True:
            metrics = anomaly_manager.get_metrics(run_id)
            status  = anomaly_manager.get_status(run_id)
            await websocket.send_json({
                "run_id":    run_id,
                "status":    status,
                "metrics":   metrics,
                "log_lines": anomaly_manager.get_recent_logs(run_id, n=20),
            })
            if status in ("done", "failed", "stopped"):
                break
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"Anomaly WS error: {e}")
    finally:
        await websocket.close()


# ── Pi-Sight Anomaly Reference (.npz) ─────────────────────────────────────────

class RefBuildRequest(BaseModel):
    project_id: int
    backbone: str = "efficientnet_b0"
    source: str = "all"                 # "all" | "train_split"
    filename: str = "anomaly_reference.npz"
    threshold: Optional[float] = None
    crop_enabled: bool = False
    crop_x: int = 0
    crop_y: int = 0
    crop_w: int = 0
    crop_h: int = 0


class RefThresholdRequest(BaseModel):
    project_id: int
    filename: str
    threshold: float


def _ref_dir(project_id: int, create: bool = False) -> str:
    base = resolve_dir(settings.models_dir, project_id, create=create)
    d = os.path.join(base, "anomaly_refs")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def _collect_dir_images(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    out = []
    for fn in sorted(os.listdir(folder)):
        if os.path.splitext(fn)[1].lower() in _IMG_EXTS:
            out.append(os.path.join(folder, fn))
    return out


@router.get("/ref/list/{project_id}")
async def list_anomaly_refs(project_id: int, user: User = Depends(current_user)):
    """List Pi-Sight compatible .npz anomaly reference files for a project."""
    from services.anomaly_reference import read_ref_info
    d = _ref_dir(project_id, create=False)
    if not os.path.isdir(d):
        return []
    items = []
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith(".npz"):
            p = os.path.join(d, fn)
            if os.path.isfile(p):
                items.append(read_ref_info(p))
    items.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
    return items


@router.post("/ref/build")
async def build_anomaly_ref(
    req: RefBuildRequest,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    """Build a Pi-Sight compatible .npz anomaly reference from project good images."""
    from core.database import ImageRecord
    from services.anomaly_reference import build_reference_blocking, sanitize_npz_name

    project = await session.get(Project, req.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    dataset_dir = resolve_dir(settings.datasets_dir, req.project_id)
    train_good_dir = os.path.join(dataset_dir, "anomaly", "train", "good")
    test_good_dir = os.path.join(dataset_dir, "anomaly", "test", "good")
    test_bad_dir = os.path.join(dataset_dir, "anomaly", "test", "bad")

    image_paths: list[str] = []
    if req.source == "train_split":
        image_paths = _collect_dir_images(train_good_dir)
        if len(image_paths) < 2:
            raise HTTPException(
                status_code=400,
                detail="No Unsupervised Split train/good images found (need >= 2). "
                       "Run Split first or switch Source to 'All project images'.",
            )
    else:
        res = await session.execute(
            select(ImageRecord).where(ImageRecord.project_id == req.project_id)
        )
        image_paths = [r.filepath for r in res.scalars().all() if r.filepath and os.path.isfile(r.filepath)]
        if len(image_paths) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 images in this project.")

    test_items: list[tuple[str, str]] = []
    for p in _collect_dir_images(test_good_dir):
        test_items.append(("test/good", p))
    for p in _collect_dir_images(test_bad_dir):
        test_items.append(("test/bad", p))

    crop = (
        {"x": req.crop_x, "y": req.crop_y, "w": req.crop_w, "h": req.crop_h}
        if req.crop_enabled and req.crop_w > 0 and req.crop_h > 0
        else None
    )

    safe_name = sanitize_npz_name(req.filename)
    out_path = os.path.join(_ref_dir(req.project_id, create=True), safe_name)

    loop = asyncio.get_running_loop()
    try:
        info = await loop.run_in_executor(
            None,
            build_reference_blocking,
            image_paths,
            out_path,
            req.backbone,
            req.threshold,
            crop,
            test_items,
            req.source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Failed building Pi-Sight .npz reference")
        raise HTTPException(status_code=500, detail=f"Build failed: {exc}")
    return info


@router.post("/ref/threshold")
async def set_anomaly_ref_threshold(
    req: RefThresholdRequest,
    user: User = Depends(current_user),
):
    """Update the threshold recorded inside an existing .npz without refitting."""
    from services.anomaly_reference import sanitize_npz_name, update_ref_threshold
    safe_name = sanitize_npz_name(req.filename)
    path = os.path.join(_ref_dir(req.project_id, create=False), safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Reference .npz not found")
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, update_ref_threshold, path, req.threshold)


@router.post("/ref/predict")
async def predict_anomaly_ref(
    project_id: int = Form(...),
    filename: str = Form(...),
    threshold: Optional[float] = Form(None),
    use_saved_crop: bool = Form(True),
    files: list[UploadFile] = File(...),
    user: User = Depends(current_user),
):
    """Score one or more uploaded images against a project's Pi-Sight .npz reference."""
    from services.anomaly_reference import sanitize_npz_name, score_images_blocking
    safe_name = sanitize_npz_name(filename)
    path = os.path.join(_ref_dir(project_id, create=False), safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Reference .npz not found")

    payloads = []
    for f in files:
        raw = await f.read()
        payloads.append((os.path.basename(f.filename or "image.png"), raw))

    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            None, score_images_blocking, path, payloads, threshold, use_saved_crop
        )
    except Exception as exc:
        logger.exception("Pi-Sight .npz scoring failed")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}")


@router.get("/ref/download/{project_id}/{filename}")
async def download_anomaly_ref(
    project_id: int,
    filename: str,
    user: User = Depends(current_user),
):
    """Download a Pi-Sight compatible .npz file."""
    from services.anomaly_reference import sanitize_npz_name
    safe_name = sanitize_npz_name(filename)
    path = os.path.join(_ref_dir(project_id, create=False), safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Reference .npz not found")
    return FileResponse(path, media_type="application/octet-stream", filename=safe_name)


@router.delete("/ref/{project_id}/{filename}")
async def delete_anomaly_ref(
    project_id: int,
    filename: str,
    user: User = Depends(current_user),
):
    """Delete a saved .npz reference file and its sidecar metadata."""
    from services.anomaly_reference import sanitize_npz_name, meta_path_for
    safe_name = sanitize_npz_name(filename)
    path = os.path.join(_ref_dir(project_id, create=False), safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Reference .npz not found")
    os.remove(path)
    mp = meta_path_for(path)
    if os.path.isfile(mp):
        os.remove(mp)
    return {"deleted": safe_name}
