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

## 🔄 Pipeline Workflow

```
1. Create Project → 2. Upload Images → 3. Annotate (LabelMe)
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
| POST | `/api/annotations/convert` | Convert to YOLO |
| POST | `/api/training/start` | Start training |
| GET | `/api/training/status` | Get training status |
| WS | `/ws/training/{id}` | Live training stream |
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
