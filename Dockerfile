FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# opencv-python (ultralytics dependency) needs these on slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyPI torch wheels bundle the CUDA runtime, so the image is GPU-ready (~9 GB).
# For a CPU-only server, pre-install CPU wheels to cut the image to ~3 GB:
#   RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY backend/ backend/
COPY frontend/ frontend/
COPY config/ config/

# Keep ultralytics settings inside the persisted data volume
ENV DEBUG=false \
    YOLO_CONFIG_DIR=/app/data/.ultralytics

EXPOSE 8000

WORKDIR /app/backend
# Single worker is required: training state lives in-process (TrainingManager)
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
