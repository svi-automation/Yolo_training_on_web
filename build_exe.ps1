# VisionForge - build standalone .exe (onedir + CUDA torch + all libs)
# Usage:  .\build_exe.ps1
$ErrorActionPreference = "Stop"

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) { $venvPy = "python" }

Write-Host "[1/3] Ensuring PyInstaller is installed..." -ForegroundColor Cyan
& $venvPy -m pip install --quiet --upgrade pyinstaller

Write-Host "[2/3] Cleaning previous build..." -ForegroundColor Cyan
Remove-Item -Recurse -Force "$PSScriptRoot\build", "$PSScriptRoot\dist" -ErrorAction SilentlyContinue

Write-Host "[3/3] Building (this takes a while; torch+CUDA is large)..." -ForegroundColor Cyan
& $venvPy -m PyInstaller "$PSScriptRoot\VisionForge.spec" --noconfirm --clean

$exe = Join-Path $PSScriptRoot "dist\VisionForge\VisionForge.exe"
if (-not (Test-Path $exe)) {
    Write-Host "`nBUILD FAILED - VisionForge.exe not found." -ForegroundColor Red
    exit 1
}

# ── Strip DLLs that must NOT ship ────────────────────────────────────────────
# 1. PyQt5 ships its own MSVC runtime (14.26) under Qt5\bin. PyInstaller loads it
#    early, and Windows then refuses to map the newer copy torch needs — c10.dll's
#    DllMain fails with "WinError 1114", so `import torch` dies and the app shows
#    no GPU and cannot train. Deleting them makes every module use the one runtime.
# 2. nvcuda.dll belongs to the installed NVIDIA *driver*. Shipping the build
#    machine's copy breaks CUDA on any machine with a different driver version.
Write-Host "[4/6] Removing conflicting runtime DLLs..." -ForegroundColor Cyan
$internal = Join-Path $PSScriptRoot "dist\VisionForge\_internal"
$qtBin    = Join-Path $internal "PyQt5\Qt5\bin"
$stripped = 0
foreach ($dll in @("MSVCP140.dll","MSVCP140_1.dll","MSVCP140_2.dll",
                   "VCRUNTIME140.dll","VCRUNTIME140_1.dll","CONCRT140.dll")) {
    $p = Join-Path $qtBin $dll
    if (Test-Path $p) { Remove-Item $p -Force; $stripped++ }
}
$nv = Join-Path $internal "nvcuda.dll"
if (Test-Path $nv) { Remove-Item $nv -Force; $stripped++; Write-Host "  removed bundled nvcuda.dll (driver-owned)" }
Write-Host ("Stripped {0} conflicting DLL(s)" -f $stripped) -ForegroundColor Green

Write-Host "[5/6] Bundling YOLO models..." -ForegroundColor Cyan
# trainer.py resolves pretrained weights at BASE_DIR\data\models\pretrained\<name>.pt
# (BASE_DIR = exe dir when frozen). Ship the root *.pt there so training works offline.
$preDir = Join-Path $PSScriptRoot "dist\VisionForge\data\models\pretrained"
New-Item -ItemType Directory -Force -Path $preDir | Out-Null
$pts = Get-ChildItem -Path $PSScriptRoot -Filter *.pt -File
foreach ($pt in $pts) {
    Copy-Item $pt.FullName -Destination $preDir -Force
    # Also drop next to exe so ultralytics' CWD lookup / default model finds it.
    Copy-Item $pt.FullName -Destination (Join-Path $PSScriptRoot "dist\VisionForge") -Force
}
# mobileclip2_b.ts (torchscript) next to exe.
Get-ChildItem -Path $PSScriptRoot -Filter *.ts -File | ForEach-Object {
    Copy-Item $_.FullName -Destination (Join-Path $PSScriptRoot "dist\VisionForge") -Force
}
Write-Host ("Bundled {0} model(s) -> {1}" -f $pts.Count, $preDir) -ForegroundColor Green

# ── PaddleOCR sidecar ────────────────────────────────────────────────────────
# Paddle cannot go in the PyInstaller bundle: its protobuf 3.20 conflicts with the
# onnx/openvino in the main venv, and its CUDA 12.0 DLLs conflict with torch's 12.8 in
# one process. Instead it ships as a self-contained runtime folder next to the exe, and
# resolve_paddle_python() finds it at paddle_runtime\python.exe. Without it, labeling /
# auto-label / convert / ONNX inference still work; only training and export need it.
Write-Host "[6/6] Staging PaddleOCR sidecar..." -ForegroundColor Cyan
$distRoot   = Join-Path $PSScriptRoot "dist\VisionForge"
$sidecarSrc = Join-Path $PSScriptRoot ".venv-paddle"
$sidecarDst = Join-Path $distRoot "paddle_runtime"

if (Test-Path $sidecarSrc) {
    # 1. the paddle interpreter + its site-packages
    Copy-Item -Recurse -Force $sidecarSrc $sidecarDst
    # Do NOT copy Scripts\python.exe to the venv root: moved out of Scripts\ it reports the
    # wrong sys.prefix (the venv's parent) and can't import paddle. resolve_paddle_python()
    # uses Scripts\python.exe directly. Remove any stale root copy from an older build.
    Remove-Item (Join-Path $sidecarDst "python.exe") -Force -ErrorAction SilentlyContinue

    # 1b. Bundle a minimal base python so the venv is PORTABLE. A venv is not relocatable:
    #     pyvenv.cfg records an absolute 'home' (this build box's C:\PYTHON312) and the
    #     Scripts\python.exe launcher execs home\python.exe. On a target machine that path is
    #     absent -> launcher aborts ("No Python at ...") and OCR training dies before paddle
    #     even loads: Windows exit code 103, for CPU and GPU alike. Ship the base runtime
    #     inside the sidecar (pybase\) and repoint 'home' to it. paddle_env._repair_venv_home
    #     rewrites the absolute path for the real install dir at runtime.
    $cfg = Join-Path $sidecarDst "pyvenv.cfg"
    $baseHome = $null
    if (Test-Path $cfg) {
        $hm = Select-String -Path $cfg -Pattern '^\s*home\s*=\s*(.+?)\s*$' | Select-Object -First 1
        if ($hm) { $baseHome = $hm.Matches[0].Groups[1].Value }
    }
    if (-not $baseHome -or -not (Test-Path (Join-Path $baseHome "python.exe"))) {
        $baseHome = Split-Path -Parent ((Get-Command python).Source)   # fall back to build python
    }
    $pybase = Join-Path $sidecarDst "pybase"
    New-Item -ItemType Directory -Force -Path $pybase | Out-Null
    foreach ($f in @("python.exe","pythonw.exe","python312.dll","python3.dll",
                     "vcruntime140.dll","vcruntime140_1.dll")) {
        $src = Join-Path $baseHome $f
        if (Test-Path $src) { Copy-Item $src -Destination $pybase -Force }
    }
    Copy-Item -Recurse -Force (Join-Path $baseHome "DLLs") (Join-Path $pybase "DLLs")
    # stdlib only — the venv keeps its own Lib\site-packages (paddle + deps live there)
    $pybaseLib = Join-Path $pybase "Lib"
    New-Item -ItemType Directory -Force -Path $pybaseLib | Out-Null
    Copy-Item -Recurse -Force (Join-Path $baseHome "Lib\*") $pybaseLib
    Remove-Item -Recurse -Force (Join-Path $pybaseLib "site-packages") -ErrorAction SilentlyContinue
    # repoint 'home' to the bundled base (runtime rewrites the machine-specific absolute path).
    # Write UTF-8 WITHOUT BOM: Set-Content -Encoding utf8 on PS 5.1 prepends a BOM, which turns
    # the first line into "﻿home" so the runtime repair's line match fails. Use .NET directly.
    if (Test-Path $cfg) {
        $out = (Get-Content $cfg) | ForEach-Object {
            if ($_ -match '^\s*home\s*=') { "home = $pybase" } else { $_ }
        }
        [System.IO.File]::WriteAllLines($cfg, $out, (New-Object System.Text.UTF8Encoding($false)))
    }
    Write-Host "  bundled portable base python -> $pybase" -ForegroundColor Green

    # 2. the vendored PaddleOCR source (holds tools/train.py)
    Copy-Item -Recurse -Force (Join-Path $PSScriptRoot "third_party\PaddleOCR") `
                              (Join-Path $sidecarDst "PaddleOCR")

    # 3. the warm-start checkpoints, so training works offline
    $preOcr = Join-Path $PSScriptRoot "data\models\ocr\pretrain"
    if (Test-Path $preOcr) {
        $preDst = Join-Path $distRoot "data\models\ocr\pretrain"
        New-Item -ItemType Directory -Force -Path $preDst | Out-Null
        Copy-Item -Recurse -Force "$preOcr\*" $preDst
    }
    Write-Host "Sidecar staged -> $sidecarDst" -ForegroundColor Green
} else {
    Write-Host "WARNING: .venv-paddle not found — OCR training/export will be unavailable" -ForegroundColor Yellow
    Write-Host "  Build it first:  python -m venv .venv-paddle; .venv-paddle\Scripts\pip install -r requirements-paddle.txt" -ForegroundColor Yellow
}

Write-Host "`nDONE -> $exe" -ForegroundColor Green
Write-Host "Ship the whole 'dist\VisionForge\' folder. Double-click VisionForge.exe to run." -ForegroundColor Green
