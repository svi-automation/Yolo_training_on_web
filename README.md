# VisionForge 🔬
### LabelMe + YOLO Annotation & Training Pipeline

A complete end-to-end pipeline for image annotation with LabelMe and model training with YOLOv8/v11.

---

## 📁 Project Structure

```
visionforge/
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── api/
│   │   ├── __init__.py
│   │   ├── projects.py          # Project CRUD endpoints
│   │   ├── images.py            # Image upload & management
│   │   ├── annotations.py       # Annotation endpoints
│   │   ├── training.py          # Training control endpoints
│   │   └── export.py            # Model export endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # App configuration & settings
│   │   └── database.py          # SQLite database setup
│   ├── services/
│   │   ├── __init__.py
│   │   ├── labelme_service.py   # LabelMe launch & JSON parsing
│   │   ├── converter.py         # LabelMe JSON → YOLO format converter
│   │   ├── trainer.py           # YOLO training orchestrator
│   │   └── exporter.py          # Model export (ONNX, TFLite, etc.)
│   └── utils/
│       ├── __init__.py
│       ├── file_utils.py        # File helpers
│       └── image_utils.py       # Image processing helpers
├── frontend/
│   ├── templates/
│   │   └── index.html           # Main dashboard HTML
│   └── static/
│       ├── css/
│       │   └── style.css        # Dashboard styles
│       └── js/
│           ├── app.js           # Main app logic
│           ├── pipeline.js      # Pipeline step manager
│           ├── training.js      # Training monitor (WebSocket)
│           └── annotations.js   # Annotation manager
├── scripts/
│   ├── setup.sh                 # One-command setup script
│   └── infer.py                 # Standalone inference script
├── config/
│   └── default_config.yaml      # Default training config
├── data/
│   ├── images/                  # Raw input images
│   ├── annotations/             # LabelMe JSON files
│   ├── datasets/                # Converted YOLO datasets
│   └── models/                  # Saved model weights
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Clone and enter project
cd visionforge

# 2. Run setup (creates venv, installs deps)
bash scripts/setup.sh

# 3. Activate environment
source venv/bin/activate

# 4. Start the app
cd backend && python main.py
```

Then open **http://localhost:8000** in your browser.

---

## 🐳 Deploy with Docker (Windows main server)

Run VisionForge as a service on a central Windows machine; clients use it from
their browsers over the LAN.

### 1. Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) with the **WSL2 backend** (default on Windows 10/11)
- For GPU training: a recent NVIDIA Windows driver is all you need — Docker Desktop
  ships the container toolkit. Verify with:
  ```powershell
  docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
  ```

### 2. Configure

```powershell
copy .env.example .env
```

Edit `.env` and set at least:

| Variable | Purpose |
|----------|---------|
| `APP_PASSWORD` | Login password clients must enter (empty = no login) |
| `SECRET_KEY` | Random string signing the session cookie — generate with `python -c "import secrets; print(secrets.token_hex(32))"` |
| `BROWSE_HOST_DIR` | Windows folder clients may browse for training images, with **forward slashes**, e.g. `D:/training-images` |

### 3. Start

```powershell
docker compose up -d --build
```

- Open Windows Defender Firewall for inbound TCP 8000 (or let Docker Desktop do it when prompted).
- Clients open `http://<server-ip>:8000`, log in, and work in the browser.
- Check GPU visibility inside the app via **Train → GPU info** (`/api/training/gpu-info`).

### Notes

- All projects, images, datasets, models, and the database persist in the `vf-data`
  Docker volume — they survive container rebuilds and server reboots
  (`restart: unless-stopped` brings the app back up automatically).
- The container runs **one worker by design**: live training state is held in-process.
- The container is headless, so the **Launch LabelMe** button is disabled there.
  Annotators install LabelMe on their own machines
  (`pip install -r requirements-labelme.txt`), annotate locally, then use
  **Annotate → Upload LabelMe JSONs** in the web UI.
- Traffic is plain HTTP on the LAN. If you need TLS, put a reverse proxy
  (e.g. Caddy or nginx) in front — the app is `wss`-ready.
- Works on fully-offline LANs: web fonts are loaded asynchronously from
  Google's CDN when internet is available and silently fall back to system
  fonts when it isn't (page loads are never blocked either way).
- GPU-less server? Shrink the image from ~9 GB to ~3 GB by switching to CPU torch
  wheels (see the comment in `Dockerfile`).

---

## 📂 Import images from a server folder

Instead of uploading from their own disk, clients can pick images that already
live on the server (e.g. a shared capture folder or NAS mount):

1. Set `IMAGE_BROWSE_DIR` (native run) or `BROWSE_HOST_DIR` (Docker) in `.env`.
2. On the **Images** page, click **📂 Import from Server**.
3. Navigate folders, tick images (or whole folders — optionally including
   subfolders), and click **Import selected**.

Selected files are **copied** into the project's own image directory, so the
source folder is never modified (it's mounted read-only in Docker). Browsing is
sandboxed — clients can never see anything outside the configured folder.

---

## 🔐 Access control

Set `APP_PASSWORD` in `.env` and every page and API call (including the live
training WebSocket) requires login with that shared password. Leave it empty to
keep the app open (e.g. on a trusted single-user machine).

---

## 🔄 Pipeline Workflow

```
1. Create Project → 2. Add Images (upload or import from server folder)
→ 3. Annotate (LabelMe locally + upload JSONs, or launch on the server)
→ 4. Convert to YOLO → 5. Train YOLOv8 → 6. Export Model
```

---

## ⚙️ Requirements

- Python 3.9+
- CUDA-capable GPU (recommended, CPU works too)
- LabelMe (`pip install labelme`)
- Ultralytics YOLO (`pip install ultralytics`)

---

## 📦 Supported Export Formats

| Format | Use Case |
|--------|----------|
| `.pt` | PyTorch inference |
| `ONNX` | Cross-platform |
| `TensorRT` | NVIDIA GPU optimized |
| `TFLite` | Mobile / Edge |
| `CoreML` | Apple devices |

---

## 🎛 Training Config (config/default_config.yaml)

Edit `config/default_config.yaml` to customize training hyperparameters.

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/projects` | List all projects |
| POST | `/api/projects` | Create new project |
| POST | `/api/images/upload` | Upload images |
| GET | `/api/browse/list?path=` | Browse the server image folder |
| POST | `/api/browse/import` | Import server images into a project |
| POST | `/api/annotations/upload/{id}` | Upload LabelMe JSON files |
| POST | `/api/annotations/convert` | Convert to YOLO |
| POST | `/api/training/start` | Start training |
| GET | `/api/training/status` | Get training status |
| WS | `/ws/training/{id}` | Live training stream |
| POST | `/api/auth/login` | Log in (when `APP_PASSWORD` is set) |
| POST | `/api/export` | Export model |

---

## 🧪 Inference Example

```python
from scripts.infer import run_inference

results = run_inference(
    model_path="data/models/best.pt",
    image_path="my_image.jpg",
    conf=0.5
)
```
