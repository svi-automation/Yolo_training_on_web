"""
Export API — Export trained model to various formats
"""
import os
import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from core.config import settings
from core.database import get_session, TrainingRun, Project
from services.exporter import export_model

router = APIRouter()

SUPPORTED_FORMATS = ["pt", "onnx", "torchscript", "tflite", "coreml", "engine", "openvino", "hef"]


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


class ExportRequest(BaseModel):
    run_id: int
    format: str         # pt | onnx | tflite | coreml | engine | torchscript | openvino | hef
    # None → use the size the run was TRAINED at. Exports bake in a fixed input size
    # (OpenVINO/ONNX are static unless dynamic=True), and a model trained at 1280 detects
    # nothing at 640 — so defaulting to a hardcoded 640 silently produces a dead model.
    imgsz: Optional[int] = None
    half: bool = False  # FP16 quantization
    dynamic: bool = False
    int8: bool = False  # INT8 quantization (openvino / tflite)
    hw_arch: str = "hailo8l"  # hailo8 | hailo8l (for hef format)
    custom_name: str = ""     # override output filename (empty = use project name)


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

    # Use caller-supplied name if provided, otherwise fall back to project name
    if data.custom_name and data.custom_name.strip():
        export_name = re.sub(r'[^\w\-]', '_', data.custom_name.strip())
    else:
        export_name = project_name

    best_pt = _find_weights(run.output_dir)
    if not best_pt:
        raise HTTPException(
            status_code=404,
            detail=f"best.pt not found in {run.output_dir} — ensure the run completed successfully"
        )

    # INT8 quantization needs calibration images from the dataset.yaml.
    dataset_yaml = run.dataset_path if getattr(run, "dataset_path", None) else ""

    # Match the training size unless the caller deliberately overrides it.
    train_imgsz = int(getattr(run, "imgsz", 0) or 640)
    imgsz = int(data.imgsz or train_imgsz)
    if imgsz != train_imgsz:
        logger.warning(
            f"Exporting run {run.id} at imgsz={imgsz} but it was trained at "
            f"{train_imgsz}. The export bakes in a fixed input size — a mismatch usually "
            f"destroys accuracy (a 1280-trained model detects nothing at 640)."
        )
    logger.info(f"Export run {run.id}: format={data.format} imgsz={imgsz} (trained at {train_imgsz})")

    try:
        result = await export_model(
            model_path=best_pt,
            fmt=data.format,
            imgsz=imgsz,
            half=data.half,
            dynamic=data.dynamic,
            project_name=export_name,
            hw_arch=data.hw_arch,
            int8=data.int8,
            data=dataset_yaml,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e))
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
            {"id": "openvino",    "name": "OpenVINO",        "desc": "Fastest on Intel CPU (batch/offline)"},
            {"id": "hef",         "name": "Hailo HEF",       "desc": "Hailo-8/8L AI accelerator (Raspberry Pi)"},
        ]
    }
