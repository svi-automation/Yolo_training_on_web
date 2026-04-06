"""Image processing utility helpers."""
import os
import base64
from pathlib import Path
from PIL import Image


def get_image_dimensions(path: str) -> tuple:
    """Return (width, height) of an image."""
    with Image.open(path) as img:
        return img.size


def image_to_base64(path: str, max_size: int = 800) -> str:
    """Resize and encode image as base64 data URL for frontend previews."""
    with Image.open(path) as img:
        img.thumbnail((max_size, max_size))
        # Convert RGBA to RGB if needed
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        data = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{data}"


def is_valid_image(path: str) -> bool:
    """Check if a file is a valid readable image."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False
