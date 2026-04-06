"""
Export API — Export trained model to various formats
"""
import os
import re
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.config import settings
from core.database import get_session, TrainingRun, Project
from services.exporter import export_model

router = APIRouter()

SUPPORTED_FORMATS = ["pt", "onnx", "torchscript", "tflite", "coreml", "engine"]


class ExportRequest(BaseModel):
    run_id: int
    format: str         # pt | onnx | tflite | coreml | engine | torchscript
    imgsz: int = 640
    half: bool = False  # FP16 quantization
    dynamic: bool = False


class ExportResponse(BaseModel):
    format: str
    output_path: str
    file_size_mb: float


@router.post("/", response_model=ExportResponse)
async def export(data: ExportRequest, session: AsyncSession = Depends(get_session)):
    if data.format not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Choose from: {SUPPORTED_FORMATS}"
        )

    run = await session.get(TrainingRun, data.run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Training run not found")

    project = await session.get(Project, run.project_id)
    project_name = re.sub(r'[^\w\-]', '_', project.name) if project else f"project_{run.project_id}"

    # YOLO saves weights one level deeper: {output_dir}/weights/weights/best.pt
    # but older/future runs may have {output_dir}/weights/best.pt — check both
    candidates = [
        os.path.join(run.output_dir, "weights", "weights", "best.pt"),
        os.path.join(run.output_dir, "weights", "best.pt"),
        os.path.join(run.output_dir, "best.pt"),
    ]
    best_pt = next((p for p in candidates if os.path.exists(p)), None)
    if not best_pt:
        raise HTTPException(
            status_code=404,
            detail=f"best.pt not found (checked: {candidates[0]})"
        )

    result = await export_model(
        model_path=best_pt,
        fmt=data.format,
        imgsz=data.imgsz,
        half=data.half,
        dynamic=data.dynamic,
        project_name=project_name,
    )
    return result


@router.get("/download")
async def download_model(path: str):
    """Download an exported model file by path."""
    # Security: only allow files inside models dir
    abs_path = os.path.realpath(os.path.abspath(path))
    models_dir = os.path.realpath(os.path.abspath(settings.models_dir))
    # Normalise separators for Windows comparison
    abs_norm = abs_path.replace('\\', '/').lower()
    models_norm = models_dir.replace('\\', '/').lower()
    if not abs_norm.startswith(models_norm):
        raise HTTPException(status_code=403, detail="Access denied")
    if not os.path.exists(abs_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(abs_path, filename=os.path.basename(abs_path))


@router.get("/formats")
async def list_formats():
    return {
        "formats": [
            {"id": "pt",          "name": "PyTorch (.pt)",   "desc": "Native weights, best for inference"},
            {"id": "onnx",        "name": "ONNX",            "desc": "Cross-platform, widely supported"},
            {"id": "torchscript", "name": "TorchScript",     "desc": "Optimized PyTorch deployment"},
            {"id": "tflite",      "name": "TFLite",          "desc": "Mobile & embedded edge devices"},
            {"id": "coreml",      "name": "CoreML",          "desc": "Apple iOS / macOS devices"},
            {"id": "engine",      "name": "TensorRT",        "desc": "Maximum NVIDIA GPU performance"},
        ]
    }
