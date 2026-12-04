# VisionForge — GPU container (YOLO + OCR/Paddle sidecar)
#
# Two Python venvs in one image, on purpose (see backend/core/paddle_env.py):
#   /opt/venv         main app + torch cu128  (self-contained CUDA 12.8 via pip wheels)
#   /opt/venv-paddle  PaddleOCR sidecar        (paddlepaddle-gpu 3.2.2, CUDA 12.9, sm_120)
# They never share a process, so cu128 (torch) and cu129 (paddle) coexist fine.
#
# Base is Ubuntu 24.04, whose stock python3 IS 3.12 — the version every pin in
# requirements.txt was resolved against. (22.04 ships 3.10, where several pinned wheels
# have no cp310 build; deadsnakes would fix that but is an extra failure point.)
# CUDA 12.8 + cuDNN matches torch's cu128 wheels. The paddle sidecar wants CUDA 12.9/cuDNN 9
# (paddle 3.x) — it gets those from pip inside its own venv, found via LD_LIBRARY_PATH
# (paddle_env.py). torch (cu128) and paddle (cu129) never share a process, so both coexist.
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Stock python3 (= 3.12 on 24.04) — no PPA needed. Drop NVIDIA's apt repo lists first:
# their signing key rotates and an expired one makes `apt-get update` fail (exit 100).
# torch and paddle come from pip, so the CUDA apt repo is never needed. Plus the runtime
# libs opencv needs (libGL/libglib) and a font for the OCR text-overlay fallback.
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list && \
    apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev python3-pip \
        libgl1 libglib2.0-0 libgomp1 fonts-dejavu-core \
        ca-certificates curl git && \
    rm -rf /var/lib/apt/lists/*

# pip cache mounts (RUN --mount=type=cache,target=/root/.cache/pip): wheels survive a
# rebuild, so touching requirements.txt or a cancelled build does not re-download the multi-GB
# CUDA stack. The cache lives in BuildKit, not in the image. Each pip step unsets the global
# PIP_NO_CACHE_DIR (kept in ENV only so the apt layer above stays cached).
# ── Main venv: torch (cu128, has sm_120 for Blackwell) + app requirements ────────────
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    unset PIP_NO_CACHE_DIR && \
    python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip && \
    /opt/venv/bin/pip install \
        torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 && \
    /opt/venv/bin/pip install -r /tmp/requirements.txt

# ── Paddle sidecar venv: paddle 3.x (CUDA 12.9) — Blackwell / sm_120 support ──────────
# The Windows .exe stays on paddle 2.6.1 (no sm_120 wheel exists for Windows). On LINUX the
# cu129 build DOES carry sm_120 kernels, so this is what unlocks OCR GPU training on RTX 50 /
# RTX PRO 6000. Verified: PaddleOCR's classic tools/train.py (SVTR_LCNet) trains UNCHANGED
# under paddle 3.2.2 — no source changes to the vendored PaddleOCR needed.
#
# Differences from the 2.6.1 stack: paddle 3.x needs cuDNN 9 (not 8) and imports setuptools
# at import time. It dlopen()s cuDNN/cuBLAS at runtime; paddle_env.py globs
# site-packages/nvidia/*/lib onto LD_LIBRARY_PATH so the pip-installed pair is found. opencv
# is headless here (the container has no GUI). The rest mirrors requirements-paddle.txt's
# PaddleOCR deps; the paddle/cuDNN pins there are Windows-2.6.1-specific so we install
# explicitly instead of via that file.
RUN --mount=type=cache,target=/root/.cache/pip \
    unset PIP_NO_CACHE_DIR && \
    python3 -m venv /opt/venv-paddle && \
    /opt/venv-paddle/bin/pip install --upgrade pip setuptools wheel && \
    /opt/venv-paddle/bin/pip install paddlepaddle-gpu==3.2.2 \
        -i https://www.paddlepaddle.org.cn/packages/stable/cu129/ && \
    /opt/venv-paddle/bin/pip install \
        "nvidia-cudnn-cu12~=9.0" "nvidia-cublas-cu12" paddle2onnx \
        numpy==1.26.4 opencv-python-headless opencv-contrib-python-headless \
        shapely scikit-image pyclipper lmdb tqdm rapidfuzz cython pyyaml \
        requests albumentations albucore packaging

# ── Paddle EXPORT venv: paddle 2.6.1 (CPU) — the classic export path ──────────────────
# PaddleOCR's tools/export_model.py (dygraph ckpt → inference model → ONNX) does NOT run
# under paddle 3.x's PIR static export: it dies with "argument must be Value, but got
# Variable" all through the backbone/head. paddle 2.6.1 exports the very same checkpoints
# cleanly (the .pdparams format is compatible across 2.6↔3.2), and export is CPU-bound so it
# needs no GPU. So training uses the 3.x GPU venv above; export uses this 2.6.1 CPU venv
# (paddle_env.resolve_paddle_export_python + PADDLE_EXPORT_PYTHON_EXE below). paddle2onnx is
# pinned to 1.3.1 — newer releases refuse paddle < 3.0.
RUN --mount=type=cache,target=/root/.cache/pip \
    unset PIP_NO_CACHE_DIR && \
    python3 -m venv /opt/venv-paddle-exp && \
    /opt/venv-paddle-exp/bin/pip install --upgrade pip setuptools wheel && \
    /opt/venv-paddle-exp/bin/pip install paddlepaddle==2.6.1 \
        -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html && \
    /opt/venv-paddle-exp/bin/pip install "paddle2onnx==1.3.1" \
        numpy==1.26.4 opencv-python-headless opencv-contrib-python-headless \
        shapely scikit-image pyclipper lmdb tqdm rapidfuzz cython pyyaml \
        requests albumentations albucore packaging

# ── Hailo HEF export venv (py3.12): compile a trained YOLO → Hailo-8 .hef ─────────────
# Ultralytics 8.4.127 has a `hailo` export format that drives the Hailo Dataflow Compiler
# (ONNX → parse → INT8 calibrate → HEF). The DFC pins tensorflow 2.18 / numpy 1.26.4, which
# clash with the main venv's torch/onnx stack, so it gets its OWN venv (same python 3.12).
# torch here is the CPU build — HEF compile is not GPU-bound, and it keeps this venv ~2 GB
# rather than pulling cu128 twice. The DFC wheel is vendored (licensed; not on PyPI). DFC is
# installed LAST so its exact numpy/onnx pins win.
COPY vendor/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl /tmp/wheels/
RUN --mount=type=cache,target=/root/.cache/pip \
    unset PIP_NO_CACHE_DIR && \
    # Office proxy 403s apt's user agent over plain http; https gets through.
    sed -i 's|http://|https://|g' /etc/apt/sources.list.d/ubuntu.sources && \
    apt-get update && apt-get install -y --no-install-recommends graphviz && \
    rm -rf /var/lib/apt/lists/* && \
    python3 -m venv /opt/venv-hailo && \
    /opt/venv-hailo/bin/pip install --upgrade pip && \
    /opt/venv-hailo/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    /opt/venv-hailo/bin/pip install "ultralytics==8.4.127" && \
    /opt/venv-hailo/bin/pip install /tmp/wheels/hailo_dataflow_compiler-3.34.0-py3-none-linux_x86_64.whl && \
    /opt/venv-hailo/bin/pip install nvidia-cuda-nvcc-cu12 && \
    rm -rf /tmp/wheels

# SFTP to the cameras. requirements.txt lists it too (for .venv / the .exe); this line keeps
# older requirements files working and is a no-op otherwise.
RUN --mount=type=cache,target=/root/.cache/pip \
    unset PIP_NO_CACHE_DIR && \
    /opt/venv/bin/pip install "paramiko==3.5.1"

# ── App code ─────────────────────────────────────────────────────────────────────────
WORKDIR /app
COPY backend/ /app/backend/
COPY frontend/ /app/frontend/
COPY config/ /app/config/
COPY third_party/ /app/third_party/
COPY vf_entry.py /app/vf_entry.py
COPY migrate_db_paths.py /app/migrate_db_paths.py
# SAM weights for click-to-segment annotation (bundled so there is no slow GitHub download at
# click time; the endpoint prefers /app/models/<name>). sam2_b is the default (sharper masks);
# mobile_sam stays as a lighter fallback selectable via SAM_MODEL.
COPY vendor/sam2_b.pt /app/models/sam2_b.pt
COPY vendor/mobile_sam.pt /app/models/mobile_sam.pt
COPY docker-entrypoint.sh /app/docker-entrypoint.sh
# strip any CRLF (edited on Windows) so the shebang works, then make it executable
RUN sed -i 's/\r$//' /app/docker-entrypoint.sh && chmod +x /app/docker-entrypoint.sh

# data/, visionforge.db and .env are provided by the host via bind mounts (compose).
ENV HOST=0.0.0.0 \
    PORT=8842 \
    DEBUG=false \
    PADDLE_PYTHON_EXE=/opt/venv-paddle/bin/python \
    PADDLE_EXPORT_PYTHON_EXE=/opt/venv-paddle-exp/bin/python \
    HAILO_PYTHON_EXE=/opt/venv-hailo/bin/python \
    PADDLEOCR_DIR=/app/third_party/PaddleOCR \
    YOLO_AUTOINSTALL=false \
    YOLO_OFFLINE=false \
    PYTHONUNBUFFERED=1

EXPOSE 8842

# Entrypoint migrates DB paths (idempotent) then execs the CMD.
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["/opt/venv/bin/python", "backend/main.py"]
