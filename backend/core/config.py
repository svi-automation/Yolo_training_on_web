"""
Core application configuration — loaded from .env
"""
import os
import sys
from pathlib import Path
from pydantic_settings import BaseSettings

if getattr(sys, "frozen", False):
    # Frozen exe: __file__ is a pseudo-path inside the bundle. Anchor data,
    # database and .env next to the executable instead.
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8842
    debug: bool = True
    secret_key: str = "change-me-in-production"

    # Directories
    data_dir: str = str(BASE_DIR / "data")
    images_dir: str = str(BASE_DIR / "data" / "images")
    annotations_dir: str = str(BASE_DIR / "data" / "annotations")
    datasets_dir: str = str(BASE_DIR / "data" / "datasets")
    models_dir: str = str(BASE_DIR / "data" / "models")

    # Database
    database_url: str = f"sqlite+aiosqlite:///{BASE_DIR}/visionforge.db"

    # Remote GPU worker (leave empty for local training)
    # Example: http://192.168.1.50:8001
    remote_gpu_url: str = ""

    # MLflow tracking for YOLO training (optional). Empty → off, and training is
    # exactly as before. Example: http://192.168.137.66:5000
    # Read from MLFLOW_TRACKING_URI in the environment or .env. A server that is
    # down only turns tracking off for that run — see services/mlflow_tracking.py.
    # Runs on the remote GPU worker (remote_gpu_url) are not tracked yet.
    mlflow_tracking_uri: str = ""
    # The MLflow address a BROWSER should open, for the "MLflow ↗" buttons on the
    # training page. Only needed when it differs from the tracking URI — in Docker
    # training may reach MLflow as http://mlflow:5000 while browsers need the host IP.
    mlflow_ui_url: str = ""

    # ── PaddleOCR sidecar (OCR projects) ──────────────────────────────────────
    # Paddle runs in its own interpreter, never this one: its protobuf 3.20 pin
    # conflicts with onnx/openvino, and its CUDA 12.0 DLLs conflict with torch's
    # 12.8. See core/paddle_env.py.
    paddleocr_dir: str = str(BASE_DIR / "third_party" / "PaddleOCR")
    paddle_python_exe: str = ""   # "" → autodetect paddle_runtime/ or .venv-paddle/
    # Separate interpreter for model EXPORT (dygraph ckpt → inference → ONNX). PaddleOCR's
    # classic export_model.py breaks under paddle 3.x's PIR static export, so the Docker image
    # trains on paddle 3.x (Blackwell GPU) but exports on a paddle-2.6.1 CPU venv. "" → fall
    # back to paddle_python_exe (the Windows .exe is on 2.6.1 for everything, so it needs no
    # split). See core/paddle_env.py :: resolve_paddle_export_python.
    paddle_export_python_exe: str = ""
    paddle_cuda_paths: str = ""   # ";"-separated PATH additions; "" → sensible defaults

    # YOLO defaults
    default_yolo_model: str = "yolov8s.pt"
    device: str = "auto"

    # Training defaults
    default_epochs: int = 100
    default_batch: int = 16
    default_imgsz: int = 640
    default_workers: int = 4

    class Config:
        env_file = str(BASE_DIR / ".env")
        case_sensitive = False


settings = Settings()
