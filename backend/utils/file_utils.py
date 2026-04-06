"""File system utility helpers."""
import os
import shutil
from pathlib import Path


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_size_mb(path: str) -> float:
    if os.path.isfile(path):
        return round(os.path.getsize(path) / 1024 / 1024, 2)
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return round(total / 1024 / 1024, 2)


def safe_delete(path: str):
    if os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def list_images(directory: str) -> list:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    return [
        f for f in Path(directory).rglob("*")
        if f.suffix.lower() in exts
    ]
