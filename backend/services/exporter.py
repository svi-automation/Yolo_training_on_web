"""
Exporter Service — Export YOLO model to multiple formats using Ultralytics
"""
import os
import shutil
import subprocess
import asyncio
from loguru import logger


async def export_model(
    model_path: str,
    fmt: str,
    imgsz: int = 640,
    half: bool = False,
    dynamic: bool = False,
    project_name: str = "model",
    hw_arch: str = "hailo8l",
    int8: bool = False,
    data: str = "",
) -> dict:
    """
    Export a trained YOLO model to the specified format.

    Supported formats: pt, onnx, torchscript, tflite, coreml, engine, openvino, hef
    """
    from core.torch_env import preserve_cuda_env

    def _run():
        # Ultralytics exports on CPU by default, and select_device('cpu') leaves
        # CUDA_VISIBLE_DEVICES="" set process-wide — which then breaks every later GPU
        # inference with "Invalid device id". Contain the side effect here.
        with preserve_cuda_env():
            return _export_blocking(
                model_path, fmt, imgsz, half, dynamic, project_name, hw_arch, int8, data,
            )

    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _run)


def _export_blocking(
    model_path: str,
    fmt: str,
    imgsz: int,
    half: bool,
    dynamic: bool,
    project_name: str = "model",
    hw_arch: str = "hailo8l",
    int8: bool = False,
    data: str = "",
) -> dict:
    from ultralytics import YOLO

    logger.info(f"Exporting {model_path} → {fmt} (imgsz={imgsz}, int8={int8})")
    model = YOLO(model_path)

    # Map friendly names
    format_map = {
        "pt":          "torchscript",  # actually pt is just the file itself
        "onnx":        "onnx",
        "torchscript": "torchscript",
        "tflite":      "tflite",
        "coreml":      "coreml",
        "engine":      "engine",
        "openvino":    "openvino",
    }

    output_dir = os.path.dirname(model_path)

    # For pt format, rename/copy best.pt → {project_name}.pt
    if fmt == "pt":
        dest = os.path.join(output_dir, f"{project_name}.pt")
        if os.path.realpath(model_path) != os.path.realpath(dest):
            shutil.copy2(model_path, dest)
        size_mb = os.path.getsize(dest) / 1024 / 1024
        return {
            "format":       "pt",
            "output_path":  dest,
            "file_size_mb": round(size_mb, 2),
        }

    if fmt == "hef":
        return _export_hef(model_path, imgsz, project_name, hw_arch, data)

    # ── OpenVINO — exports a directory (IR: .xml + .bin); zip it for download ──
    if fmt == "openvino":
        ov_kwargs = dict(format="openvino", imgsz=imgsz, half=half)
        if int8:
            ov_kwargs["int8"] = True
            # INT8 needs calibration images; ultralytics reads them from data.yaml.
            if data and os.path.isfile(data):
                ov_kwargs["data"] = data
            else:
                logger.warning("OpenVINO INT8 requested but no dataset.yaml — "
                               "calibration may fall back to defaults.")
        ov_dir = str(model.export(**ov_kwargs))
        if not os.path.isdir(ov_dir):
            # Some versions return the .xml path; use its parent dir.
            ov_dir = os.path.dirname(ov_dir)
        suffix = "openvino_int8" if int8 else "openvino"
        zip_base = os.path.join(output_dir, f"{project_name}_{suffix}")
        if os.path.isfile(zip_base + ".zip"):
            os.remove(zip_base + ".zip")
        shutil.make_archive(zip_base, "zip", ov_dir)
        zip_path = zip_base + ".zip"
        size_mb = os.path.getsize(zip_path) / 1024 / 1024
        logger.info(f"OpenVINO export complete: {zip_path} ({size_mb:.1f} MB)")
        return {
            "format":       "openvino" + ("-int8" if int8 else ""),
            "output_path":  zip_path,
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
            shutil.move(exported_path, named_path)
        exported_path = named_path

    size_mb = os.path.getsize(exported_path) / 1024 / 1024
    logger.info(f"Export complete: {exported_path} ({size_mb:.1f} MB)")

    return {
        "format":       fmt,
        "output_path":  exported_path,
        "file_size_mb": round(size_mb, 2),
    }


def _export_hef(model_path: str, imgsz: int, project_name: str, hw_arch: str, data: str) -> dict:
    """Compile a trained YOLO → Hailo .hef via the dedicated venv-hailo interpreter.

    ultralytics 8.4.127's `hailo` export runs the full Dataflow Compiler pipeline (ONNX →
    parse → INT8 optimise/calibrate → compile), handling the YOLO-specific end nodes for
    detect/segment. It needs tensorflow 2.18 + numpy 1.26.4, which are incompatible with the
    main venv's torch/onnx stack — so it runs OUT OF PROCESS in /opt/venv-hailo
    (HAILO_PYTHON_EXE). Linux/Docker only: the DFC is an x86_64 Linux wheel, absent from the
    Windows .exe. `hw_arch` is passed as ultralytics' `name` (hailo8 / hailo8l).
    """
    hpy = os.environ.get("HAILO_PYTHON_EXE", "")
    if not hpy or not os.path.isfile(hpy):
        raise RuntimeError(
            "Hailo export environment not found (HAILO_PYTHON_EXE). HEF export is available in "
            "the Docker build only — the Hailo Dataflow Compiler is an x86_64 Linux package and "
            "is not bundled in the Windows .exe."
        )
    if not data or not os.path.isfile(data):
        raise RuntimeError(
            "HEF export needs a dataset.yaml for INT8 calibration (Hailo recommends ≥1024 "
            "images). Build the dataset on the Split page first, then export to Hailo."
        )
    arch = hw_arch if hw_arch in ("hailo8", "hailo8l") else "hailo8l"
    out_dir = os.path.dirname(model_path)
    stem = os.path.splitext(os.path.basename(model_path))[0]

    # ultralytics writes <stem>_hailo_model/ next to the .pt; run it in the hailo venv.
    # The stored dataset.yaml usually carries a STALE absolute `path` (a Windows path, or an
    # old id-only folder name) — its train/val are relative, so rewrite `path` to the yaml's
    # own directory first, or calibration images won't resolve on Linux.
    code = (
        "import os, yaml\n"
        "from ultralytics import YOLO\n"
        f"base = os.path.dirname(os.path.abspath(r'{data}'))\n"
        f"d = yaml.safe_load(open(r'{data}', encoding='utf-8', errors='replace')) or {{}}\n"
        "d['path'] = base\n"
        # Calibrate on ALL of the project's images (train+val+test), not just the val split —
        # Hailo recommends >=1024 representative images, so use every image available.
        "splits = [s for s in ('images/train','images/val','images/test') "
        "if os.path.isdir(os.path.join(base, s))]\n"
        "d['val'] = splits or d.get('val')\n"
        f"fixed = os.path.join(r'{out_dir}', '_hailo_calib.yaml')\n"
        "yaml.safe_dump(d, open(fixed, 'w', encoding='utf-8'), allow_unicode=True)\n"
        f"YOLO(r'{model_path}').export(format='hailo', data=fixed, "
        f"name='{arch}', imgsz={int(imgsz)})\n"
    )
    logger.info(f"HEF: compiling via {hpy} (arch={arch}, imgsz={imgsz}, calib={data})")
    # The Hailo optimiser's INT8 calibration + quantization-aware fine-tuning runs on
    # TensorFlow — point XLA at the bundled CUDA nvcc (libdevice + ptxas) so it JITs on the
    # GPU instead of dying with "libdevice not found" or crawling on CPU. TF falls back to CPU
    # on its own if no GPU is visible. (The final Hailo COMPILE/allocation is CPU-only by
    # design regardless — it is a graph-placement step, not tensor math.)
    nvcc_dir = os.path.dirname(os.path.dirname(hpy)) + "/lib/python3.12/site-packages/nvidia/cuda_nvcc"
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    # The Hailo compiler reads USER/HOME (temp + cache dirs); the app runs as root with a bare
    # environment, so provide them or the compile stage dies with KeyError: 'USER'.
    env.setdefault("USER", "root")
    env.setdefault("HOME", "/root")
    if os.path.isdir(nvcc_dir):
        env["XLA_FLAGS"] = f"--xla_gpu_cuda_data_dir={nvcc_dir}"
        env["PATH"] = f"{nvcc_dir}/bin:" + env.get("PATH", "")
    result = subprocess.run([hpy, "-c", code], capture_output=True, text=True, cwd=out_dir, env=env)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "")[-1800:]
        raise RuntimeError(f"Hailo export failed:\n{tail}")

    hailo_dir = os.path.join(out_dir, f"{stem}_hailo_model")
    hefs = []
    for d in (hailo_dir, out_dir):
        if os.path.isdir(d):
            hefs += [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".hef")]
    if not hefs:
        raise RuntimeError("Hailo export finished but no .hef was produced.")
    hef_path = max(hefs, key=os.path.getmtime)

    named = os.path.join(out_dir, f"{project_name}.hef")
    if os.path.realpath(hef_path) != os.path.realpath(named):
        shutil.move(hef_path, named)
        hef_path = named

    size_mb = os.path.getsize(hef_path) / 1024 / 1024
    logger.info(f"HEF: done → {hef_path} ({size_mb:.1f} MB)")
    return {"format": "hef", "output_path": hef_path, "file_size_mb": round(size_mb, 2)}
