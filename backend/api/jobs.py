"""
Jobs API — what is training right now, and what is waiting behind it.

The queue is global (one GPU), so every signed-in user sees the same list. That is the
point: you can tell that the GPU is busy with someone else's run rather than wondering
why yours has not started.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from core.auth import current_user
from core.database import AnomalyRun, OCRRun, TrainingRun, User, get_session
from services.job_queue import job_queue

router = APIRouter()

_RUN_MODEL = {"yolo": TrainingRun, "anomaly": AnomalyRun,
              "ocr": OCRRun, "ocr-export": OCRRun}


@router.get("/")
async def list_jobs(user: User = Depends(current_user)):
    """Running job + queue. Everyone sees everything — one shared GPU.

    Each running YOLO job is enriched with its live metrics (epoch, mAP50, elapsed, ETA) so the
    dashboard can show training progress without opening a per-run WebSocket."""
    st = job_queue.status()
    try:
        from api.training import training_manager
        for j in st.get("running", []):
            if j.get("kind") == "yolo":
                gm = training_manager.get_metrics(j["run_id"]) or {}
                j["metrics"] = {
                    "epoch":   gm.get("epoch"),
                    "epochs":  gm.get("epochs"),
                    "map50":   gm.get("best_map50", gm.get("map50")),   # best so far
                    "elapsed": gm.get("elapsed"),
                    "eta":     gm.get("eta"),
                }
    except Exception:
        pass
    st["me"] = user.username
    return st


@router.delete("/{job_id}")
async def cancel_job(job_id: int,
                     user: User = Depends(current_user),
                     session: AsyncSession = Depends(get_session)):
    """Drop a job that has not started yet.

    A job that is already running must be stopped through its own trainer (/stop), which
    knows how to terminate the process — cancelling it here would only orphan it.
    """
    st = job_queue.status()
    target = next((j for j in st["queued"] if j["job_id"] == job_id), None)
    if not target:
        if any(j["job_id"] == job_id for j in st["running"]):
            raise HTTPException(
                status_code=409,
                detail="That job is already running — stop it from its Train page instead.")
        raise HTTPException(status_code=404, detail="Job not found in the queue")

    if user.role != "admin" and target["user"] != user.username:
        raise HTTPException(status_code=403, detail="That job belongs to another user")

    if not await job_queue.cancel(job_id):
        raise HTTPException(status_code=409, detail="Job already started")
    return {"status": "cancelled", "job_id": job_id}
