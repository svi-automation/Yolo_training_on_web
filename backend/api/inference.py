"""
Inference API — Run prediction on uploaded images using a trained YOLO model
"""
import os
import io
import base64
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.database import get_session, TrainingRun

router = APIRouter()


@router.post("/predict")
async def predict(
    run_id: int = Form(...),
    conf: float = Form(0.5),
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
):
    run = await session.get(TrainingRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")

    # Locate best.pt
    candidates = [
        os.path.join(run.output_dir, "weights", "weights", "best.pt"),
        os.path.join(run.output_dir, "weights", "best.pt"),
        os.path.join(run.output_dir, "best.pt"),
    ]
    model_path = next((p for p in candidates if os.path.exists(p)), None)
    if not model_path:
        raise HTTPException(status_code=404, detail="Model weights not found for this run")

    # Read uploaded image bytes
    img_bytes = await file.read()

    import asyncio
    result = await asyncio.get_event_loop().run_in_executor(
        None, _predict_blocking, model_path, img_bytes, conf
    )
    return result


def _predict_blocking(model_path: str, img_bytes: bytes, conf: float) -> dict:
    from ultralytics import YOLO
    import numpy as np
    from PIL import Image
    import cv2

    logger.info(f"Running inference with {model_path}, conf={conf}")

    model = YOLO(model_path)

    # Decode image
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image")

    results = model.predict(img_bgr, conf=conf, verbose=False)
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
