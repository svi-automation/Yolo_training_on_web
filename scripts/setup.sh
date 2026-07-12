#!/bin/bash
# VisionForge — One-Command Setup Script
set -e

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   VisionForge Setup                  ║"
echo "║   LabelMe + YOLO Pipeline            ║"
echo "╚══════════════════════════════════════╝"
echo ""

# ── Check Python ──────────────────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 is required. Install from https://python.org"
  exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "✅ Python $PYTHON_VERSION found"

# ── Create virtual environment ────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "📁 Project directory: $PROJECT_DIR"
cd "$PROJECT_DIR"

if [ ! -d "venv" ]; then
  echo "🔧 Creating virtual environment..."
  python3 -m venv venv
fi

echo "🔧 Activating virtual environment..."
source venv/bin/activate

# ── Install dependencies ──────────────────────────────────────────────────
echo "📦 Installing dependencies..."
pip install --upgrade pip -q
# Includes the LabelMe desktop GUI (Docker uses plain requirements.txt instead)
pip install -r requirements-labelme.txt

# ── Check GPU ─────────────────────────────────────────────────────────────
echo ""
GPU_INFO=$(python3 -c "import torch; print('GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU — will use CPU')" 2>/dev/null || echo "Could not detect GPU")
echo "🖥  $GPU_INFO"

# ── Setup .env ────────────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "⚙️  Created .env from .env.example (edit as needed)"
fi

# ── Create data directories ───────────────────────────────────────────────
mkdir -p data/{images,annotations,datasets,models}
echo "📂 Data directories ready"

# ── Verify LabelMe ────────────────────────────────────────────────────────
if python3 -c "import labelme" 2>/dev/null; then
  LABELME_VER=$(python3 -c "import labelme; print(labelme.__version__)")
  echo "✅ LabelMe $LABELME_VER installed"
else
  echo "⚠️  LabelMe not found — installing..."
  pip install labelme -q
fi

# ── Verify Ultralytics ────────────────────────────────────────────────────
if python3 -c "import ultralytics" 2>/dev/null; then
  YOLO_VER=$(python3 -c "import ultralytics; print(ultralytics.__version__)")
  echo "✅ Ultralytics $YOLO_VER installed"
else
  echo "⚠️  Ultralytics not found — installing..."
  pip install ultralytics -q
fi

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   ✅ Setup complete!                 ║"
echo "╠══════════════════════════════════════╣"
echo "║                                      ║"
echo "║   To start the app:                  ║"
echo "║   source venv/bin/activate           ║"
echo "║   cd backend && python main.py       ║"
echo "║                                      ║"
echo "║   Then open:                         ║"
echo "║   http://localhost:8000              ║"
echo "║                                      ║"
echo "╚══════════════════════════════════════╝"
echo ""
