"""
PaddleOCR sidecar runtime — discovery, language registry, and subprocess env.

Paddle lives in its OWN interpreter, never this one. Three reasons, all of them
hard blockers rather than preferences:

  * protobuf: paddle pins 3.20.x, while onnx / openvino / nncf require 4.x+.
    One venv cannot satisfy both.
  * CUDA: paddlepaddle-gpu 2.6.1 ships CUDA 12.0 DLLs, torch 2.11 ships 12.8.
    Loading both into one Windows process is a known crash.
  * `pip install paddleocr` does not ship tools/train.py — a source tree is
    required regardless, and it is driven by CLI, not by import.

So: training and export are `subprocess.Popen` into the sidecar. Auto-label and
inference use rapidocr-onnxruntime / onnxruntime, which are pure ONNX Runtime and
live happily in the main venv.

**Never `import paddle` from the FastAPI process.**
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from core.config import BASE_DIR, settings

# ── Paths ─────────────────────────────────────────────────────────────────────

def _ocr_config_dir() -> Path:
    """Base ymls + languages.json.

    Frozen builds get two candidates: a copy next to the exe (BASE_DIR — editable by
    the user, wins) and the read-only copy PyInstaller unpacks into _MEIPASS.
    """
    candidates = [Path(BASE_DIR) / "config" / "ocr"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "config" / "ocr")
    for c in candidates:
        if (c / "languages.json").is_file():
            return c
    return candidates[0]


#: Base ymls + languages.json. Bundled into the frozen exe by VisionForge.spec.
OCR_CONFIG_DIR = _ocr_config_dir()

#: Where fetch_ppocr_pretrain.py drops the warm-start checkpoints.
PRETRAIN_DIR = Path(settings.models_dir) / "ocr" / "pretrain"

_LANG_CACHE: Optional[Dict[str, Dict[str, Any]]] = None
_LANG_MTIME: float = 0.0


def paddleocr_dir() -> str:
    """Absolute path to the PaddleOCR source tree (the one holding tools/train.py).

    The vendored tree is NOT bundled into the exe (it is useless without paddle, which
    is also not bundled). The frozen build instead ships it inside the sidecar, at
    paddle_runtime/PaddleOCR — so fall back to that when the configured path is absent.
    """
    configured = Path(settings.paddleocr_dir)
    if (configured / "tools" / "train.py").is_file():
        return str(configured.resolve())
    sidecar = Path(BASE_DIR) / "paddle_runtime" / "PaddleOCR"
    if (sidecar / "tools" / "train.py").is_file():
        return str(sidecar.resolve())
    return str(configured.resolve())     # non-existent: runtime_status() reports it


def _repair_venv_home(interp: str) -> None:
    """Point the sidecar venv's pyvenv.cfg `home` at the bundled base python.

    A venv is NOT relocatable: pyvenv.cfg records an *absolute* `home`, and on Windows the
    Scripts\\python.exe launcher execs `home\\python.exe`. The build machine's home is
    C:\\PYTHON312; on a target box that path does not exist, so the launcher aborts with
    "No Python at '...python.exe'" and the training subprocess dies before paddle is ever
    imported — Windows returns **exit code 103**, identically for CPU and GPU (so it looks
    like a CUDA/Blackwell failure but is not).

    The frozen build ships a minimal base interpreter at paddle_runtime/pybase. The install
    directory differs per machine, so rewrite `home` to its absolute path for THIS machine
    on every launch. No-op in a source checkout (no pybase → the real base python exists).
    """
    try:
        p = Path(interp)
        root = p.parent.parent if p.parent.name in ("Scripts", "bin") else p.parent
        pybase = root / "pybase"
        base_exe = pybase / ("python.exe" if os.name == "nt" else "bin/python")
        if not base_exe.is_file():
            return                                  # source checkout: leave real base alone
        cfg = root / "pyvenv.cfg"
        want = str(pybase.resolve())
        # utf-8-sig: the PowerShell build writes this file with a BOM; without stripping it
        # the first line reads "﻿home" and the match below fails, so repair would append
        # a SECOND home line instead of replacing the stale one. Write back clean (no BOM).
        old = cfg.read_text(encoding="utf-8-sig") if cfg.is_file() else ""
        out, seen = [], False
        for ln in old.splitlines():
            if ln.strip().lower().startswith("home") and "=" in ln:
                out.append(f"home = {want}"); seen = True
            else:
                out.append(ln)
        if not seen:
            out.insert(0, f"home = {want}")
        new = "\n".join(out) + "\n"
        if new != old:
            cfg.write_text(new, encoding="utf-8")
            logger.info(f"Repaired sidecar pyvenv.cfg home -> {want}")
    except Exception as exc:
        logger.warning(f"Could not repair sidecar venv home: {exc}")


def resolve_paddle_python() -> Optional[str]:
    """Locate the sidecar interpreter.

    Order: explicit setting → frozen-exe sibling → source-tree .venv-paddle.
    Returns None when no sidecar is installed; callers surface that as a
    "PaddleOCR runtime not configured" message rather than crashing. Everything
    except training/export keeps working without it.
    """
    explicit = (settings.paddle_python_exe or "").strip()
    if explicit:
        return explicit if os.path.isfile(explicit) else None

    exe = "python.exe" if os.name == "nt" else "python"
    scripts = "Scripts" if os.name == "nt" else "bin"
    for cand in (
        # The proper venv interpreter lives in Scripts/ (Windows) or bin/ (POSIX) — check it
        # FIRST. A copy placed at the venv root reports the wrong sys.prefix (the venv's
        # PARENT), so it can't import paddle: "ModuleNotFoundError: No module named 'paddle'".
        Path(BASE_DIR) / "paddle_runtime" / scripts / exe,     # frozen: proper venv layout
        Path(BASE_DIR) / "paddle_runtime" / exe,               # frozen: legacy root copy (fallback)
        Path(BASE_DIR) / ".venv-paddle" / scripts / exe,       # source checkout
    ):
        if cand.is_file():
            # Frozen sidecars are non-relocatable venvs; fix the recorded base-python path
            # for this machine or the interpreter can't even start (exit 103). No-op in dev.
            _repair_venv_home(str(cand))
            return str(cand)
    return None


def resolve_paddle_export_python() -> Optional[str]:
    """Interpreter for model EXPORT (dygraph checkpoint → inference model → ONNX).

    Export runs PaddleOCR's classic tools/export_model.py, which does NOT work under paddle
    3.x's PIR static export (it dies with "argument must be Value, but got Variable" all over
    the backbone/head). So when a dedicated paddle-2.6.1 export venv is present we export there
    — CPU is fine, export is not GPU-bound — while TRAINING stays on the paddle-3.x GPU venv
    for Blackwell/sm_120.

    Order: explicit setting → frozen/source sibling export venv → the training interpreter.
    Falling back to training keeps the Windows .exe working unchanged (it is on paddle 2.6.1
    for everything, so it needs no split).
    """
    explicit = (settings.paddle_export_python_exe or "").strip()
    if explicit:
        return explicit if os.path.isfile(explicit) else resolve_paddle_python()

    exe = "python.exe" if os.name == "nt" else "python"
    scripts = "Scripts" if os.name == "nt" else "bin"
    for cand in (
        Path(BASE_DIR) / "paddle_runtime_export" / scripts / exe,   # frozen sibling
        Path(BASE_DIR) / ".venv-paddle-export" / scripts / exe,     # source checkout
    ):
        if cand.is_file():
            _repair_venv_home(str(cand))
            return str(cand)
    return resolve_paddle_python()             # no export venv → same interpreter as training


def resolve_paddle2onnx(py: str) -> List[str]:
    """Command prefix for paddle2onnx, preferring the console script next to `py`."""
    scripts = Path(py).parent / ("Scripts" if os.name == "nt" else "bin")
    for cand in (Path(py).parent / "paddle2onnx.exe", scripts / "paddle2onnx.exe",
                 Path(py).parent / "paddle2onnx", scripts / "paddle2onnx"):
        if cand.is_file():
            return [str(cand)]
    found = shutil.which("paddle2onnx")
    if found:
        return [found]
    return [py, "-m", "paddle2onnx"]     # last resort: the module entry point


# ── Subprocess environment ────────────────────────────────────────────────────

def _default_cuda_dirs(py: str) -> List[str]:
    """CUDA/cuDNN/cuBLAS dirs paddle needs to dlopen at import.

    paddlepaddle-gpu does not bundle cuDNN/cuBLAS; it dlopen()s them at import and dies
    with a bare "DLL load failed" (Windows) / "cannot open shared object" (Linux) if they
    are not discoverable. The nvidia-* pip packages install them under the sidecar venv's
    site-packages, so derive from `py` rather than hard-coding a location — the layout
    just differs by OS.
    """
    base = Path(py).parent.parent
    if os.name == "nt":
        # Windows nvidia-* wheels put their DLLs under nvidia/<pkg>/bin. Bundling these
        # into the sidecar venv makes paddle self-contained — it no longer needs a
        # system CUDA toolkit on the target machine (that absence is what makes OCR
        # training exit 103 on a fresh box). The Program Files path stays as a fallback.
        site = base / "Lib" / "site-packages" / "nvidia"
        return [
            str(site / "cudnn" / "bin"),
            str(site / "cublas" / "bin"),
            str(site / "cuda_runtime" / "bin"),
            str(site / "cuda_nvrtc" / "bin"),
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin",
        ]
    # POSIX: .../lib/pythonX.Y/site-packages/nvidia/<pkg>/lib
    dirs: List[str] = []
    for sp in base.glob("lib/python*/site-packages/nvidia"):
        for pkg in ("cudnn", "cublas", "cuda_runtime", "cuda_nvrtc"):
            dirs.append(str(sp / pkg / "lib"))
    return dirs


def paddle_env(py: str) -> Dict[str, str]:
    """os.environ + unbuffered stdout + the CUDA lib dirs on the loader's search path.

    Windows finds DLLs via PATH; Linux/macOS find .so via LD_LIBRARY_PATH — prepend to
    whichever the OS uses. PYTHONUNBUFFERED is what makes live log streaming possible at
    all — without it paddle's stdout is block-buffered through the pipe and the UI shows
    nothing for minutes, then everything at once.
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    configured = [p.strip() for p in (settings.paddle_cuda_paths or "").split(";") if p.strip()]
    for d in (configured or _default_cuda_dirs(py)):
        d = os.path.normpath(d)
        if os.path.isdir(d) and d not in env.get(var, ""):
            env[var] = d + os.pathsep + env.get(var, "")
    return env


# ── Language registry ─────────────────────────────────────────────────────────

def load_languages(refresh: bool = False) -> Dict[str, Dict[str, Any]]:
    """Parse config/ocr/languages.json (keys starting with '_' are comments).

    Cached, but keyed on the file's mtime: uvicorn's reloader only watches .py files, so
    without this an edited registry (e.g. a newly added language) would stay invisible
    until the server was restarted.
    """
    global _LANG_CACHE, _LANG_MTIME
    path = OCR_CONFIG_DIR / "languages.json"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    if _LANG_CACHE is not None and not refresh and mtime == _LANG_MTIME:
        return _LANG_CACHE
    _LANG_MTIME = mtime
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        _LANG_CACHE = {k: v for k, v in raw.items() if not k.startswith("_")}
    except Exception as exc:
        logger.error(f"OCR language registry unreadable ({path}): {exc}")
        _LANG_CACHE = {}
    return _LANG_CACHE


def get_language(lang: str) -> Dict[str, Any]:
    langs = load_languages()
    if lang not in langs:
        raise KeyError(f"Unknown OCR language '{lang}'. Known: {sorted(langs)}")
    return langs[lang]


def base_yml_path(lang: str) -> Path:
    return OCR_CONFIG_DIR / get_language(lang)["base_yml"]


def dict_path(lang: str) -> Path:
    """Absolute path to the language's charset file inside the vendored tree."""
    return Path(paddleocr_dir()) / get_language(lang)["dict"]


def pretrained_prefix(lang: str) -> Path:
    """Extension-less checkpoint path for `Global.pretrained_model`.

    Paddle appends '.pdparams' itself, so this deliberately has no suffix.
    """
    return PRETRAIN_DIR / get_language(lang)["pretrained"]["prefix"]


def pretrained_available(lang: str) -> bool:
    try:
        return pretrained_prefix(lang).with_suffix(".pdparams").is_file()
    except KeyError:
        return False


# ── Detection (shared across languages) ───────────────────────────────────────
# Text detection is language-agnostic, so it is not a language entry — it lives under
# "_det" in the registry and is loaded directly from the raw JSON.

def det_meta() -> Dict[str, Any]:
    path = OCR_CONFIG_DIR / "languages.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("_det", {}) or {}
    except Exception:
        return {}


def det_base_yml_path() -> Path:
    return OCR_CONFIG_DIR / det_meta().get("base_yml", "det_ppocrv4_mobile.yml")


def det_pretrained_prefix() -> Optional[Path]:
    pre = det_meta().get("pretrained") or {}
    prefix = pre.get("prefix")
    return (PRETRAIN_DIR / prefix) if prefix else None


def det_pretrained_available() -> bool:
    p = det_pretrained_prefix()
    return bool(p and p.with_suffix(".pdparams").is_file())


# ── Health ────────────────────────────────────────────────────────────────────

def runtime_status() -> Dict[str, Any]:
    """Everything the UI needs to show a green/red check and a useful error."""
    py = resolve_paddle_python()
    pdir = Path(paddleocr_dir())
    langs = load_languages()

    lang_status = {
        code: {
            "label": meta.get("label", code),
            "pretrained_available": pretrained_available(code),
            "base_yml_exists": (OCR_CONFIG_DIR / meta["base_yml"]).is_file(),
            "dict_exists": (pdir / meta["dict"]).is_file(),
        }
        for code, meta in langs.items()
    }

    has_train = (pdir / "tools" / "train.py").is_file()
    return {
        "paddle_python_exe": py or "",
        "paddle_python_found": bool(py),
        "paddleocr_dir": str(pdir),
        "paddleocr_dir_valid": has_train,
        "pretrain_dir": str(PRETRAIN_DIR),
        "languages": lang_status,
        "det": {
            "pretrained_available": det_pretrained_available(),
            "base_yml_exists": det_base_yml_path().is_file(),
        },
        # Training/export need the sidecar. Annotating, auto-labelling, converting
        # and ONNX inference do not — so the UI can stay useful without it.
        "can_train": bool(py) and has_train,
    }
