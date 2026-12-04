"""
VisionForge — Main FastAPI Application
"""
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from loguru import logger
import sys
import os

# Stop Ultralytics from pip-installing missing export deps at runtime (onnxslim,
# onnxruntime-gpu). Impossible inside the frozen .exe and slow elsewhere — the
# needed packages are bundled. Must be set before ultralytics is imported.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

# Add backend dir to path
sys.path.insert(0, os.path.dirname(__file__))

from core.config import settings
from core.database import init_db
from api import projects, images, annotations, training, export, inference, settings as settings_api, project_io, anomaly_training, ocr_training, auth as auth_api, jobs as jobs_api

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="VisionForge",
    description="LabelMe + YOLO Annotation & Training Pipeline",
    version="1.0.0",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Auth gate ─────────────────────────────────────────────────────────────────
# The app binds 0.0.0.0, so without this every /api route is reachable by anyone on the
# network — including DELETE. One place to enforce it, so a new router cannot forget.
# Only the cookie SIGNATURE is checked here (cheap); routes that care about identity or
# ownership take Depends(current_user), which also verifies the user still exists.
_PUBLIC_PATHS = {"/", "/health", "/favicon.ico",
                 "/api/auth/login", "/api/auth/logout",
                 "/api/auth/signup", "/api/auth/signup-allowed",
                 "/api/auth/reset-request", "/api/auth/reset-password"}


@app.middleware("http")
async def require_auth(request: Request, call_next):
    path = request.url.path
    if (path in _PUBLIC_PATHS
            or path.startswith("/static/")
            or request.method == "OPTIONS"):     # CORS preflight carries no cookie
        return await call_next(request)

    if path.startswith("/api/") or path.startswith("/ws"):
        from fastapi.responses import JSONResponse
        from core.auth import COOKIE_NAME, read_session
        token = request.cookies.get(COOKIE_NAME)
        if not token or read_session(token) is None:
            return JSONResponse({"detail": "Not signed in"}, status_code=401)

    return await call_next(request)

# ── Static files & templates ──────────────────────────────────────────────────
if getattr(sys, "frozen", False):
    # Frozen: frontend/ is bundled under the PyInstaller extraction dir.
    FRONTEND_DIR = os.path.join(sys._MEIPASS, "frontend")  # type: ignore[attr-defined]
else:
    FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(FRONTEND_DIR, "templates"))

# ── API Routers ───────────────────────────────────────────────────────────────
app.include_router(projects.router,    prefix="/api/projects",    tags=["Projects"])
app.include_router(images.router,      prefix="/api/images",      tags=["Images"])
app.include_router(annotations.router, prefix="/api/annotations", tags=["Annotations"])
app.include_router(training.router,    prefix="/api/training",    tags=["Training"])
app.include_router(export.router,      prefix="/api/export",      tags=["Export"])
app.include_router(inference.router,   prefix="/api/inference",   tags=["Inference"])
app.include_router(settings_api.router, prefix="/api/settings",   tags=["Settings"])
app.include_router(project_io.router,      prefix="/api/projects",    tags=["Project I/O"])
app.include_router(anomaly_training.router, prefix="/api/anomaly",     tags=["Anomaly"])
app.include_router(ocr_training.router,     prefix="/api/ocr",         tags=["OCR"])
app.include_router(auth_api.router,         prefix="/api/auth",        tags=["Auth"])
app.include_router(jobs_api.router,         prefix="/api/jobs",        tags=["Jobs"])

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_dashboard(request: Request):
    # no-store on the shell HTML so a bumped ?v= on the script tags always takes effect.
    # Without it the browser can serve a cached index.html that still points at the old
    # app.js, and bug fixes silently never load.
    return templates.TemplateResponse(request, "index.html",
                                      headers={"Cache-Control": "no-store"})

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}

# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    logger.info("🚀 VisionForge starting up...")
    await init_db()
    # Create required directories
    for path in [settings.images_dir, settings.annotations_dir,
                 settings.datasets_dir, settings.models_dir]:
        os.makedirs(path, exist_ok=True)

    # ── First-run admin account ──────────────────────────────────────────────
    from core.auth import claim_ownerless_projects, ensure_default_admin
    from core.database import AsyncSessionLocal as _ASL
    async with _ASL() as session:
        pw = await ensure_default_admin(session)

        # Projects made before accounts existed have no owner. Give them to the admin —
        # otherwise they belong to nobody, and every new sign-up would see all of them.
        claimed = await claim_ownerless_projects(session)
        if claimed:
            logger.info(f"Assigned {claimed} ownerless project(s) to the admin account")

        if pw:
            logger.warning("=" * 62)
            logger.warning("  First run — admin account created")
            logger.warning(f"     username: admin")
            logger.warning(f"     password: {pw}")
            logger.warning("  Shown once. Change it from the Users page after signing in.")
            logger.warning("=" * 62)

    # ── Clean up runs left mid-flight by a previous session ──
    # In-progress state lives in the trainer's memory, so a restart orphans these rows.
    # OCR export also runs out-of-process, hence the extra 'exporting' status.
    from core.database import AsyncSessionLocal, TrainingRun, AnomalyRun, OCRRun
    from sqlmodel import select
    from datetime import datetime
    from pathlib import Path
    stale_statuses = {
        TrainingRun: ("running",),
        AnomalyRun: ("running",),
        OCRRun: ("running", "exporting"),
    }

    def _finished(model_cls, run) -> bool:
        """Did this orphaned run actually finish before the restart? If a usable checkpoint
        exists it did — the crash was AFTER training, between save and the DB commit — so it
        should heal to 'done', not 'interrupted'. Without this, a run whose server was
        restarted right after it completed is wrongly shown as interrupted."""
        out = getattr(run, "output_dir", "") or ""
        if not out:
            return False
        if model_cls is OCRRun:
            return (Path(out) / "best_accuracy.pdparams").is_file()
        if model_cls is TrainingRun:                       # YOLO: weights/best.pt
            return (Path(out) / "weights" / "best.pt").is_file() or (Path(out) / "best.pt").is_file()
        return False                                       # anomaly: onnx set separately

    async with AsyncSessionLocal() as session:
        for model_cls, statuses in stale_statuses.items():
            result = await session.execute(
                select(model_cls).where(model_cls.status.in_(statuses))
            )
            stuck = result.scalars().all()
            if stuck:
                healed = 0
                for run in stuck:
                    done = _finished(model_cls, run)
                    run.status = "done" if done else "interrupted"
                    run.finished_at = datetime.utcnow()
                    healed += done
                    session.add(run)
                await session.commit()
                logger.warning(f"Swept {len(stuck)} stuck {model_cls.__name__} run(s): "
                               f"{healed} healed to 'done', {len(stuck) - healed} 'interrupted'")

    # Self-heal: import any on-disk images a project's folder has but the DB is missing. This
    # recovers projects whose ImageRecords were dropped (e.g. by the old reconcile running on
    # un-migrated Windows paths) — the files and annotations are still on disk. Existing rows
    # are matched by filename and left untouched, so nothing is duplicated; a clean install
    # with everything already in the DB adds nothing and costs one listdir per project.
    try:
        from api.images import _import_missing_from_disk
        from core.database import Project as _Project
        async with AsyncSessionLocal() as session:
            projects = (await session.execute(select(_Project))).scalars().all()
            imported = 0
            for p in projects:
                imported += await _import_missing_from_disk(p, session)
            if imported:
                logger.warning(f"Imported {imported} on-disk image(s) missing from the DB")
    except Exception as e:
        logger.warning(f"Startup disk-import skipped: {e}")

    # Load remote GPU URL from DB into in-process settings
    try:
        from api.settings import GPU_WORKER_KEY, _get
        async with AsyncSessionLocal() as session:
            gpu_url = await _get(session, GPU_WORKER_KEY)
            if gpu_url:
                settings.remote_gpu_url = gpu_url
                logger.info(f"Remote GPU worker: {gpu_url}")
    except Exception as e:
        logger.warning(f"Could not load GPU worker URL from DB: {e}")

    # Load PaddleOCR sidecar paths from DB into in-process settings
    try:
        from api.settings import load_paddle_settings
        from core import paddle_env
        async with AsyncSessionLocal() as session:
            await load_paddle_settings(session)
        probe = paddle_env.runtime_status()
        if probe["can_train"]:
            logger.info(f"PaddleOCR sidecar: {probe['paddle_python_exe']}")
        else:
            logger.info("PaddleOCR sidecar not found — OCR training/export disabled "
                        "(labeling, auto-label, convert and ONNX inference still work)")
    except Exception as e:
        logger.warning(f"Could not load PaddleOCR settings: {e}")

    # Training concurrency is now gated by free GPU VRAM (services/job_queue.py) — no setting.
    try:
        from services.job_queue import job_queue
        logger.info(f"Training queue: VRAM-gated, GPU total {job_queue._total_vram_gb():.0f} GB")
    except Exception as e:
        logger.warning(f"Could not read GPU total VRAM: {e}")

    logger.info(f"✅ Server ready at http://{settings.host}:{settings.port}")

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        reload_excludes=[".venv", "data", "*.pt", "*.db"],
        log_level="info",
    )
