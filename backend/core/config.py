"""
Core application configuration — loaded from .env
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root


class Settings(BaseSettings):
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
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
