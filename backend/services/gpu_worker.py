"""
VisionForge GPU Worker — runs on the GPU PC.

The RPi (VisionForge server) dispatches training jobs here.
This worker downloads images from the RPi, trains with GPU, then pushes the
model + threshold back to the RPi.

Usage on GPU PC:
    python backend/services/gpu_worker.py --rpi-url http://192.168.x.x:8800 [--port 8001]

The RPi must be reachable from the GPU PC on the given URL.
"""
import argparse
import asyncio
import base64
import io
import json
import os
import sys
import threading
import time
import uuid
from collections import deque
from typing import Dict, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel

# ── Make backend packages importable ──────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.dirname(_HERE)
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

app = FastAPI(title="VisionForge GPU Worker")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── In-memory job store ────────────────────────────────────────────────────────

class _Job:
    def __init__(self, job_id: str, config: dict, rpi_url: str, run_id: int, job_type: str = "anomaly"):
        self.job_id   = job_id
        self.config   = config
        self.rpi_url  = rpi_url.rstrip("/")
        self.run_id   = run_id
        self.job_type = job_type
        self.status   = "queued"
        self.metrics: dict        = {}
        self.logs: deque          = deque(maxlen=300)
        self.stop_event           = threading.Event()
        self.model_path: Optional[str] = None

    def log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {msg}")
        logger.info(f"[job={self.job_id[:8]}] {msg}")


_jobs: Dict[str, _Job] = {}
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ── Schemas ───────────────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    rpi_url:    str        # e.g. http://192.168.1.x:8800
    run_id:     int
    project_id: int
    config:     dict
    image_list: list[str] = []   # anomaly: filenames fetched from rpi_url
    job_type:   str = "anomaly"  # "anomaly" | "yolo"
    # YOLO-specific
    nc:          int = 0
    names:       list[str] = []
    train_items: list[dict] = []  # [{"fn": "img.jpg", "label": "0 0.5 0.5 0.3 0.3\n"}, ...]
    val_items:   list[dict] = []


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/train", status_code=201)
async def start_job(req: TrainRequest):
    job_id = str(uuid.uuid4())
    job    = _Job(job_id, req.config, req.rpi_url, req.run_id, req.job_type)
    _jobs[job_id] = job

    loop = asyncio.get_event_loop()
    if req.job_type == "yolo":
        loop.run_in_executor(
            None, _train_thread_yolo, job,
            req.train_items, req.val_items, req.nc, req.names, req.project_id,
        )
    else:
        loop.run_in_executor(None, _train_thread, job, req.image_list, req.project_id)

    return {"job_id": job_id, "status": "queued"}


@app.get("/status/{job_id}")
async def job_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id":   job_id,
        "status":   job.status,
        "metrics":  job.metrics,
        "logs":     list(job.logs)[-30:],
    }


@app.post("/stop/{job_id}")
async def stop_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job.stop_event.set()
    return {"status": "stopping"}


@app.get("/model/{job_id}")
async def download_model(job_id: str):
    from fastapi.responses import FileResponse
    job = _jobs.get(job_id)
    if not job or not job.model_path or not os.path.isfile(job.model_path):
        raise HTTPException(status_code=404, detail="Model not ready")
    return FileResponse(job.model_path, filename="best_model.pt")


@app.get("/threshold/{job_id}")
async def download_threshold(job_id: str):
    job = _jobs.get(job_id)
    if not job or not job.model_path:
        raise HTTPException(status_code=404, detail="Job not ready")
    thr_path = os.path.join(os.path.dirname(job.model_path), "threshold.json")
    if not os.path.isfile(thr_path):
        raise HTTPException(status_code=404, detail="Threshold not computed yet")
    with open(thr_path) as f:
        return json.load(f)


@app.websocket("/ws/{job_id}")
async def job_ws(websocket: WebSocket, job_id: str):
    await websocket.accept()
    try:
        while True:
            job = _jobs.get(job_id)
            if not job:
                await websocket.send_json({"error": "job not found"})
                break
            await websocket.send_json({
                "job_id":  job_id,
                "status":  job.status,
                "metrics": job.metrics,
                "logs":    list(job.logs)[-20:],
            })
            if job.status in ("done", "failed", "stopped"):
                break
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass
    finally:
        await websocket.close()


# ── Training thread ───────────────────────────────────────────────────────────

def _train_thread(job: _Job, image_list: list[str], project_id: int):
    import tempfile, shutil
    job.status = "downloading"
    job.log(f"Downloading {len(image_list)} images from {job.rpi_url}...")

    tmp_dir = tempfile.mkdtemp(prefix="vf_worker_")
    try:
        # Download images from RPi
        with httpx.Client(timeout=60) as client:
            for fn in image_list:
                url = f"{job.rpi_url}/api/images/file/{project_id}/{fn}"
                try:
                    r = client.get(url)
                    r.raise_for_status()
                    with open(os.path.join(tmp_dir, fn), "wb") as f:
                        f.write(r.content)
                except Exception as e:
                    job.log(f"  skip {fn}: {e}")

        downloaded = [f for f in os.listdir(tmp_dir)
                      if os.path.splitext(f)[1].lower() in _IMG_EXTS]
        job.log(f"Downloaded {len(downloaded)} images → {tmp_dir}")

        if not downloaded:
            raise RuntimeError("No images downloaded — check RPi URL and project_id")

        # Output dir (local to GPU PC)
        output_dir = os.path.join(tmp_dir, "output")
        os.makedirs(output_dir, exist_ok=True)

        # Train
        job.status = "training"
        _run_anomaly_training(job, tmp_dir, output_dir)

        if job.stop_event.is_set():
            job.status = "stopped"
            job.log("Stopped by user")
            return

        # Push results back to RPi
        job.log("Pushing model + threshold back to RPi...")
        _push_results_to_rpi(job, output_dir)
        job.status = "done"
        job.log("✅ Done! Model pushed to RPi.")

    except Exception as e:
        job.status = "failed"
        job.log(f"❌ Failed: {e}")
        logger.exception(f"Job {job.job_id} failed")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_anomaly_training(job: _Job, image_dir: str, output_dir: str):
    """Inline training loop (mirrors anomaly_trainer._train_blocking)."""
    import random as _random
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image

    cfg = job.config
    backbone        = cfg.get("backbone", "mobilenet_v3_small")
    patch_size      = int(cfg.get("imgsz", 256))
    patches_per_img = int(cfg.get("patches_per_image", 6))
    stride_ratio    = float(cfg.get("patch_stride_ratio", 0.5))
    epochs          = int(cfg.get("epochs", 100))
    batch_size      = int(cfg.get("batch_size", 16))
    lr              = float(cfg.get("lr", 0.001))
    freeze_enc      = bool(cfg.get("freeze_encoder", True))
    percentile      = float(cfg.get("threshold_percentile", 95.0))
    use_amp         = bool(cfg.get("use_amp", True))

    raw_device = cfg.get("device", "auto")
    if raw_device == "auto":
        raw_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(raw_device)
    job.log(f"Device: {device} | backbone: {backbone} | patch: {patch_size} | AMP: {use_amp and device.type=='cuda'}")

    use_amp = use_amp and device.type == "cuda"
    scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Import trainer utilities
    from services.anomaly_trainer import build_model

    model = build_model(backbone, patch_size, freeze_enc).to(device)

    # Cache PIL images
    img_files = sorted(f for f in os.listdir(image_dir)
                       if os.path.splitext(f)[1].lower() in _IMG_EXTS
                       and os.path.isfile(os.path.join(image_dir, f)))
    pil_images = []
    for fn in img_files:
        try:
            img = Image.open(os.path.join(image_dir, fn)).convert("RGB")
            img.load()
            pil_images.append(img)
        except Exception:
            pass
    job.log(f"Cached {len(pil_images)} images. Patches/epoch: {len(pil_images)*patches_per_img}")

    # Augmentation
    aug_ops = []
    if cfg.get("aug_enabled", True):
        hflip = cfg.get("aug_hflip", 0.5)
        vflip = cfg.get("aug_vflip", 0.0)
        rot   = cfg.get("aug_rotation", 10.0)
        bri   = cfg.get("aug_brightness", 0.2)
        con   = cfg.get("aug_contrast", 0.2)
        sat   = cfg.get("aug_saturation", 0.2)
        if hflip > 0: aug_ops.append(transforms.RandomHorizontalFlip(p=hflip))
        if vflip > 0: aug_ops.append(transforms.RandomVerticalFlip(p=vflip))
        if rot   > 0: aug_ops.append(transforms.RandomRotation(degrees=rot))
        if bri > 0 or con > 0 or sat > 0:
            aug_ops.append(transforms.ColorJitter(brightness=bri, contrast=con, saturation=sat))
    aug_ops.append(transforms.ToTensor())
    tf_train = transforms.Compose(aug_ops)
    tf_eval  = transforms.ToTensor()

    class _PatchDataset(Dataset):
        def __init__(self, images, ps, ppi, tf):
            self._imgs = images; self._ps = ps; self._ppi = ppi; self._tf = tf
            self._len  = len(images) * ppi
        def __len__(self): return self._len
        def __getitem__(self, idx):
            img = self._imgs[idx % len(self._imgs)]
            W, H = img.size; ps = self._ps
            x = _random.randint(0, max(0, W-ps)); y = _random.randint(0, max(0, H-ps))
            patch = img.crop((x, y, x+ps, y+ps))
            if patch.size != (ps, ps): patch = patch.resize((ps, ps))
            return self._tf(patch)

    dataset = _PatchDataset(pil_images, patch_size, patches_per_img, tf_train)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0,
                         pin_memory=(device.type=="cuda"))

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.MSELoss()

    best_model_path = os.path.join(output_dir, "best_model.pt")
    best_loss   = float("inf")
    train_start = time.time()
    epoch_times = []

    for epoch in range(1, epochs + 1):
        if job.stop_event.is_set():
            break
        model.train()
        total_loss = 0.0
        for batch in loader:
            if job.stop_event.is_set(): break
            x = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                loss = criterion(model(x), x)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            total_loss += loss.item()

        epoch_loss = total_loss / max(len(loader), 1)
        epoch_times.append(time.time())
        if len(epoch_times) >= 2:
            avg_s   = (epoch_times[-1] - epoch_times[0]) / (len(epoch_times) - 1)
            eta_s   = int(avg_s * max(epochs - epoch, 0))
            h, r    = divmod(eta_s, 3600); m2, s = divmod(r, 60)
            eta_str = f"{h}h {m2:02d}m {s:02d}s" if h else f"{m2}m {s:02d}s"
        else:
            eta_str = "..."

        elapsed     = int(time.time() - train_start)
        eh, er      = divmod(elapsed, 3600); em, es = divmod(er, 60)
        elapsed_str = f"{eh}h {em:02d}m {es:02d}s" if eh else f"{em}m {es:02d}s"
        job.metrics = {"epoch": epoch, "epochs": epochs, "loss": round(epoch_loss,6),
                       "best_loss": round(min(best_loss, epoch_loss),6),
                       "eta": eta_str, "elapsed": elapsed_str}
        job.log(f"Epoch {epoch}/{epochs} loss={epoch_loss:.6f} ETA={eta_str}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), best_model_path)

    if job.stop_event.is_set():
        return

    # Threshold
    job.log("Computing threshold...")
    scores = []
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    with torch.no_grad():
        for img in pil_images:
            W, H = img.size
            for _ in range(4):
                x = _random.randint(0, max(0, W-patch_size))
                y = _random.randint(0, max(0, H-patch_size))
                patch = img.crop((x, y, x+patch_size, y+patch_size))
                if patch.size != (patch_size, patch_size): patch = patch.resize((patch_size, patch_size))
                t = tf_eval(patch).unsqueeze(0).to(device)
                _, sc = model.anomaly_map(t)
                scores.append(sc)
    threshold = float(np.percentile(scores, percentile)) if scores else 0.0
    stride    = max(1, int(patch_size * stride_ratio))
    thr_path  = os.path.join(output_dir, "threshold.json")
    with open(thr_path, "w") as f:
        json.dump({"threshold": threshold, "percentile": percentile,
                   "patch_size": patch_size, "stride_ratio": stride_ratio}, f)
    job.log(f"Threshold ({percentile}th pct) = {threshold:.6f}")
    job.model_path = best_model_path
    job.metrics["threshold"] = threshold


def _push_results_to_rpi(job: _Job, output_dir: str):
    """Upload model + threshold back to RPi via its upload endpoint."""
    model_path = os.path.join(output_dir, "best_model.pt")
    thr_path   = os.path.join(output_dir, "threshold.json")

    with httpx.Client(timeout=120) as client:
        # Push model
        with open(model_path, "rb") as f:
            r = client.post(
                f"{job.rpi_url}/api/anomaly/upload-model/{job.run_id}",
                files={"file": ("best_model.pt", f, "application/octet-stream")},
            )
            r.raise_for_status()
            job.log("Model uploaded to RPi ✓")

        # Push threshold
        if os.path.isfile(thr_path):
            with open(thr_path) as f:
                thr_data = json.load(f)
            r = client.post(
                f"{job.rpi_url}/api/anomaly/upload-threshold/{job.run_id}",
                json=thr_data,
            )
            r.raise_for_status()
            job.log("Threshold uploaded to RPi ✓")


# ── YOLO training (GPU PC) ───────────────────────────────────────────────────

def _train_thread_yolo(
    job: _Job, train_items: list, val_items: list,
    nc: int, names: list, project_id: int,
):
    import tempfile, shutil
    import yaml as _yaml

    job.status = "downloading"
    job.log(f"Downloading {len(train_items)} train + {len(val_items)} val images from {job.rpi_url}...")

    tmp_dir = tempfile.mkdtemp(prefix="vf_yolo_")
    try:
        train_img_dir = os.path.join(tmp_dir, "images", "train")
        val_img_dir   = os.path.join(tmp_dir, "images", "val")
        train_lbl_dir = os.path.join(tmp_dir, "labels", "train")
        val_lbl_dir   = os.path.join(tmp_dir, "labels", "val")
        for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
            os.makedirs(d, exist_ok=True)

        if not train_items:
            raise RuntimeError(
                "train_items is empty — ensure the project has a train split "
                "and restart the VisionForge server."
            )

        with httpx.Client(timeout=60) as client:
            for items, img_dir, lbl_dir in [
                (train_items, train_img_dir, train_lbl_dir),
                (val_items,   val_img_dir,   val_lbl_dir),
            ]:
                for item in items:
                    fn    = item["fn"]
                    split = item.get("split", "train")
                    # Prefer dataset-specific endpoint; fall back to raw images
                    url = f"{job.rpi_url}/api/training/dataset-image/{project_id}/{split}/{fn}"
                    try:
                        r = client.get(url)
                        if r.status_code == 404:
                            url = f"{job.rpi_url}/api/images/file/{project_id}/{fn}"
                            r = client.get(url)
                        r.raise_for_status()
                        with open(os.path.join(img_dir, fn), "wb") as f:
                            f.write(r.content)
                    except Exception as e:
                        job.log(f"  skip {fn}: {e}")
                        continue
                    stem = os.path.splitext(fn)[0]
                    with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
                        f.write(item.get("label", ""))

        n_train = sum(1 for f in os.listdir(train_img_dir)
                      if os.path.splitext(f)[1].lower() in _IMG_EXTS)
        n_val   = sum(1 for f in os.listdir(val_img_dir)
                      if os.path.splitext(f)[1].lower() in _IMG_EXTS)
        job.log(f"Downloaded: {n_train} train, {n_val} val images")

        if n_train == 0:
            raise RuntimeError("No training images downloaded")

        yaml_path = os.path.join(tmp_dir, "dataset.yaml")
        with open(yaml_path, "w") as f:
            _yaml.dump({"path": tmp_dir, "train": "images/train", "val": "images/val",
                        "nc": nc, "names": names}, f)

        job.status = "training"
        output_dir = os.path.join(tmp_dir, "output")
        os.makedirs(output_dir, exist_ok=True)
        _run_yolo_training(job, yaml_path, output_dir)

        if job.stop_event.is_set():
            job.status = "stopped"
            job.log("Stopped by user")
            return

        job.log("Pushing weights to RPi...")
        _push_yolo_weights_to_rpi(job, output_dir)
        job.status = "done"
        job.log("✅ Done! Weights pushed to RPi.")

    except Exception as e:
        job.status = "failed"
        job.log(f"❌ Failed: {e}")
        logger.exception(f"YOLO job {job.job_id} failed")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_yolo_training(job: _Job, dataset_yaml: str, output_dir: str):
    """Run ultralytics YOLO training on GPU PC."""
    import torch
    from ultralytics import YOLO

    cfg           = job.config
    model_variant = cfg.get("model_variant", "yolov8s")
    epochs        = int(cfg.get("epochs", 100))
    batch_size    = int(cfg.get("batch_size", 16))
    imgsz         = int(cfg.get("imgsz", 640))
    device        = cfg.get("device", "0")
    lr0           = float(cfg.get("lr0", 0.01))
    patience      = int(cfg.get("patience", 50))
    task          = cfg.get("task", "detect")
    augment       = bool(cfg.get("augment", True))

    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    model = YOLO(model_variant)
    # Ultralytics' own MLflow logger is ON by default and wakes up the moment mlflow
    # is installed (requirements.txt now carries the client). Unguarded, it fails the
    # run when no tracking server is configured — so it comes off here too.
    from services.mlflow_tracking import strip_builtin
    model.add_callback("on_pretrain_routine_start", strip_builtin)

    def on_epoch_end(trainer):
        if job.stop_event.is_set():
            raise KeyboardInterrupt("Stopped by user")
        e   = trainer.epoch + 1
        m   = getattr(trainer, "metrics", {}) or {}
        map50    = float(m.get("metrics/mAP50(B)", 0) or 0)
        box_loss = float(m.get("train/box_loss", 0) or 0)
        job.metrics = {"epoch": e, "epochs": epochs,
                       "map50": round(map50, 4), "box_loss": round(box_loss, 4)}
        job.log(f"Epoch {e}/{epochs}  box_loss={box_loss:.4f}  mAP50={map50:.4f}")

    model.add_callback("on_train_epoch_end", on_epoch_end)

    try:
        model.train(
            data=dataset_yaml, epochs=epochs, batch=batch_size,
            imgsz=imgsz, device=device, lr0=lr0, patience=patience,
            project=output_dir, name="run", exist_ok=True,
            verbose=False, augment=augment, task=task,
        )
    except KeyboardInterrupt:
        job.log("Training stopped early")
        job.stop_event.set()

    # Locate best.pt
    best_pt = os.path.join(output_dir, "run", "weights", "best.pt")
    if not os.path.isfile(best_pt):
        for dirpath, _dirs, files in os.walk(output_dir):
            if "best.pt" in files:
                best_pt = os.path.join(dirpath, "best.pt")
                break
    job.model_path = best_pt if os.path.isfile(best_pt) else None


def _push_yolo_weights_to_rpi(job: _Job, output_dir: str):  # noqa: ARG001
    best_pt = job.model_path
    if not best_pt or not os.path.isfile(best_pt):
        raise RuntimeError("best.pt not found — training may not have completed")
    with httpx.Client(timeout=120) as client:
        with open(best_pt, "rb") as f:
            r = client.post(
                f"{job.rpi_url}/api/training/upload-yolo-weights/{job.run_id}",
                files={"file": ("best.pt", f, "application/octet-stream")},
            )
            r.raise_for_status()
            job.log("Weights uploaded to RPi ✓")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="VisionForge GPU Worker")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--rpi-url", default="", help="Override RPi URL (informational)")
    args = parser.parse_args()

    logger.info(f"GPU Worker starting on {args.host}:{args.port}")
    if args.rpi_url:
        logger.info(f"Will push results to RPi at: {args.rpi_url}")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
