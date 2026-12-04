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

## 📈 MLflow tracking (optional)

Off by default — with no tracking URI set, training behaves exactly as before.
When on, every YOLO run is logged to an MLflow server: all training arguments,
per-epoch metrics, the plots, `results.csv`, `args.yaml` and `weights/` (`best.pt`,
`last.pt`). One experiment per project (its `{id}_{name}` folder), one run per
training (`V1`, `V2`, …).

Each run is tagged so it can be traced back:

| tag | meaning |
|---|---|
| `visionforge.run_id` | the `trainingrun` row in VisionForge's database |
| `visionforge.status` | `done` / `stopped` / `failed` |
| `dataset.sha256` | hash of the label files + image names/sizes — changes when the data does |
| `dataset.labels`, `dataset.images` | counts |

`best/metrics/...` is the score of `best.pt` re-validated after the last epoch — the
weights that actually ship.

**1. Run a server** on a machine the training PC can reach (full `mlflow` package,
in its own environment — not VisionForge's):

```bash
pip install mlflow
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 0.0.0.0 --port 5000
```

`--artifacts-destination` makes clients upload weights through the server, so no
shared drive is needed. Private-network IPs are accepted by default; if clients
reach it by a hostname, add `--allowed-hosts <name>`.

**2. Point VisionForge at it** — in `.env`, or the environment (`docker-compose.yml`
has the line commented out):

```
MLFLOW_TRACKING_URI=http://<mlflow-host>:5000
```

Training only needs the client, `mlflow-skinny`, which is in `requirements.txt`.

**3. Open runs from VisionForge.** Each tracked YOLO run in the training page's run
table gets an **MLflow ↗** button that opens that run in MLflow in a new tab. Runs
MLflow never saw get no button; with MLflow off or down the table is unchanged.

If browsers reach MLflow at a different address than training does — typically
Docker, where training uses the service name — set that address too:

```
MLFLOW_UI_URL=http://<host-ip>:5000
```

MLflow itself has no login: anyone who can reach its address can browse and
delete runs. Keep it on the internal network, or behind a proxy that adds auth.

**A server that is down never costs a training.** It is probed before the run; if it
does not answer, the run trains without tracking and says so in its log. If it goes
away mid-run, the first failed call turns tracking off for that run and training
carries on.

Ultralytics has its own MLflow logger, enabled by default and dormant only while
mlflow is not installed. It is unguarded and fails the run when no server is
configured, so VisionForge removes it from every trainer — local, subprocess and
remote GPU worker alike.

Not tracked yet: runs on the remote GPU worker (`REMOTE_GPU_URL`), and the frozen
`.exe` until `mlflow-skinny` is added to `VisionForge.spec` (it trains normally, just
without tracking).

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
