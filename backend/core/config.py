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
    debug: bool = False
    secret_key: str = "change-me-in-production"

    # Security
    app_password: str = ""  # empty => no login required
    cors_origins: str = ""  # comma-separated origins; empty => no CORS middleware (same-origin app)

    # Server-side image browsing
    image_browse_dir: str = ""  # root folder clients may browse; empty => feature disabled

    # LabelMe desktop launch (only works when the server has a display)
    labelme_launch_enabled: bool = True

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
