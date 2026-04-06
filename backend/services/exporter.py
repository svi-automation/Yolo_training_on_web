"""
Exporter Service — Export YOLO model to multiple formats using Ultralytics
"""
import os
import asyncio
from loguru import logger


async def export_model(
    model_path: str,
    fmt: str,
    imgsz: int = 640,
    half: bool = False,
    dynamic: bool = False,
    project_name: str = "model",
) -> dict:
    """
    Export a trained YOLO model to the specified format.

    Supported formats: pt, onnx, torchscript, tflite, coreml, engine (TensorRT)
    """
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        _export_blocking,
        model_path, fmt, imgsz, half, dynamic, project_name,
    )


def _export_blocking(
    model_path: str,
    fmt: str,
    imgsz: int,
    half: bool,
    dynamic: bool,
    project_name: str = "model",
) -> dict:
    from ultralytics import YOLO

    logger.info(f"Exporting {model_path} → {fmt} (imgsz={imgsz})")
    model = YOLO(model_path)

    # Map friendly names
    format_map = {
        "pt":          "torchscript",  # actually pt is just the file itself
        "onnx":        "onnx",
        "torchscript": "torchscript",
        "tflite":      "tflite",
        "coreml":      "coreml",
        "engine":      "engine",
    }

    output_dir = os.path.dirname(model_path)

    # For pt format, rename/copy best.pt → {project_name}.pt
    if fmt == "pt":
        dest = os.path.join(output_dir, f"{project_name}.pt")
        if os.path.realpath(model_path) != os.path.realpath(dest):
            import shutil
            shutil.copy2(model_path, dest)
        size_mb = os.path.getsize(dest) / 1024 / 1024
        return {
            "format":       "pt",
            "output_path":  dest,
            "file_size_mb": round(size_mb, 2),
        }

    exported_path = model.export(
        format=format_map[fmt],
        imgsz=imgsz,
        half=half,
        dynamic=dynamic,
    )

    # Rename exported file to project name
    exported_path = str(exported_path)
    ext = os.path.splitext(exported_path)[1]
    # Some formats export a directory (e.g. tflite, coreml) — only rename files
    if os.path.isfile(exported_path):
        named_path = os.path.join(os.path.dirname(exported_path), f"{project_name}{ext}")
        if os.path.realpath(exported_path) != os.path.realpath(named_path):
            import shutil
            shutil.move(exported_path, named_path)
        exported_path = named_path

    size_mb = os.path.getsize(exported_path) / 1024 / 1024
    logger.info(f"Export complete: {exported_path} ({size_mb:.1f} MB)")

    return {
        "format":       fmt,
        "output_path":  exported_path,
        "file_size_mb": round(size_mb, 2),
    }
