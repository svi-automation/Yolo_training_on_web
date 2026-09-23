# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for VisionForge (onedir, GPU/CUDA torch, browser UI).

Build:  pyinstaller VisionForge.spec --noconfirm
Output: dist/VisionForge/VisionForge.exe  (+ _internal/)
"""
import os
from PyInstaller.utils.hooks import collect_all

PROJECT_ROOT = os.path.abspath(os.getcwd())

datas = []
binaries = []
hiddenimports = []

# Heavy / data-carrying packages: grab code, native libs (incl. CUDA dlls),
# and bundled data files (yaml configs, icons, model defaults, translations).
_COLLECT = [
    "torch", "torchvision",
    "ultralytics",
    "labelme", "osam", "imgviz",  # labelme deps with bundled data (clip vocab, icons)
    "onnxruntime", "onnx", "onnxsim", "onnxslim",
    "openvino", "nncf",
    "cv2",
    "sahi",
    # OCR auto-label + inference. Ships .onnx models + config.yaml as package data —
    # without collect_all these are missing from the frozen build and OCR breaks.
    # NOT paddle: paddle runs only in the sidecar interpreter (paddle_runtime/), never
    # in this process, so its 2 GB of CUDA DLLs stay out of the bundle.
    "rapidocr_onnxruntime",
    "skimage", "scipy", "sklearn",
    "pandas", "matplotlib",
    "PyQt5",
    "pydantic", "pydantic_settings",
    "sqlmodel", "sqlalchemy", "aiosqlite",
    "fastapi", "starlette", "uvicorn", "jinja2", "multipart", "websockets",
    "claude_agent_sdk", "mcp",
    "yaml", "loguru", "httpx", "aiofiles", "PIL",
]

# Some onnx pure-python subpackages (reference ops, backend tests) segfault
# PyInstaller's isolated import probe (access violation) and are not needed for
# ONNX export. Drop any hidden import that descends into them.
_BAD_PREFIXES = ("onnx.reference", "onnx.backend", "onnx.tools")

def _drop_bad(mods):
    return [m for m in mods if not m.startswith(_BAD_PREFIXES)]

for _pkg in _COLLECT:
    try:
        _d, _b, _h = collect_all(_pkg)
        datas += _d
        binaries += _b
        hiddenimports += _drop_bad(_h)
    except Exception as exc:  # package not installed / optional
        print(f"[spec] collect_all('{_pkg}') skipped: {exc}")

# App data: web frontend + default config. .env is read from next to the exe at
# runtime (BASE_DIR), so it is intentionally NOT bundled.
datas += [
    (os.path.join(PROJECT_ROOT, "frontend"), "frontend"),
    (os.path.join(PROJECT_ROOT, "config"), "config"),
]

# Lazily-imported submodules that static analysis can miss.
hiddenimports += [
    "uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto", "uvicorn.lifespan.on",
    "aiosqlite", "sqlalchemy.dialects.sqlite.aiosqlite",
]

excludes = [
    "tkinter", "PyQt5.QtWebEngine", "PyQt5.QtWebEngineWidgets",
    "onnx.reference", "onnx.backend", "onnx.tools",  # crash import probe; unused
]

block_cipher = None

a = Analysis(
    ["vf_entry.py"],
    pathex=[PROJECT_ROOT, os.path.join(PROJECT_ROOT, "backend")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisionForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,          # keep console: server logs + crash traces visible
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VisionForge",
)
