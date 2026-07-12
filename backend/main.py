"""
VisionForge — Main FastAPI Application
"""
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from loguru import logger
import sys
import os

# Add backend dir to path
sys.path.insert(0, os.path.dirname(__file__))

from core.config import settings
from core.database import init_db
from core.auth import SESSION_COOKIE, is_authenticated
from api import projects, images, annotations, training, export, inference, browse, auth

# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="VisionForge",
    description="LabelMe + YOLO Annotation & Training Pipeline",
    version="1.0.0",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
# The frontend is served by this same app, so CORS is only needed when an
# external origin must call the API (set CORS_ORIGINS in .env).
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# ── Static files & templates ──────────────────────────────────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(FRONTEND_DIR, "templates"))

# ── Auth middleware ───────────────────────────────────────────────────────────
AUTH_EXEMPT_PREFIXES = ("/static/", "/api/auth/")
AUTH_EXEMPT_EXACT = {"/health", "/favicon.ico"}


class AuthMiddleware:
    """Pure ASGI middleware enforcing the shared-password session.

    Deliberately not BaseHTTPMiddleware: that wrapper re-streams every
    response body (including static files) through an in-memory channel and
    can stall responses under concurrent load.
    """

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and settings.app_password:
            path = scope["path"]
            exempt = path in AUTH_EXEMPT_EXACT or any(path.startswith(p) for p in AUTH_EXEMPT_PREFIXES)
            if not exempt:
                request = Request(scope)
                if not is_authenticated(request.cookies.get(SESSION_COOKIE)):
                    if path.startswith("/api/"):
                        response = JSONResponse({"detail": "Not authenticated"}, status_code=401)
                    else:
                        response = templates.TemplateResponse(request, "login.html", status_code=401)
                    await response(scope, receive, send)
                    return
        await self.asgi_app(scope, receive, send)


app.add_middleware(AuthMiddleware)

# ── API Routers ───────────────────────────────────────────────────────────────
app.include_router(projects.router,    prefix="/api/projects",    tags=["Projects"])
app.include_router(images.router,      prefix="/api/images",      tags=["Images"])
app.include_router(annotations.router, prefix="/api/annotations", tags=["Annotations"])
app.include_router(training.router,    prefix="/api/training",    tags=["Training"])
app.include_router(export.router,      prefix="/api/export",      tags=["Export"])
app.include_router(inference.router,   prefix="/api/inference",   tags=["Inference"])
app.include_router(browse.router,      prefix="/api/browse",      tags=["Browse"])
app.include_router(auth.router,        prefix="/api/auth",        tags=["Auth"])

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(request, "index.html")

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}

# ── Startup ───────────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    logger.info("🚀 VisionForge starting up...")
    if settings.app_password and settings.secret_key == "change-me-in-production":
        logger.warning(
            "⚠️  APP_PASSWORD is set but SECRET_KEY is still the default! "
            "Set a random SECRET_KEY in .env (python -c \"import secrets; print(secrets.token_hex(32))\")"
        )
    await init_db()
    # Create required directories
    for path in [settings.images_dir, settings.annotations_dir,
                 settings.datasets_dir, settings.models_dir]:
        os.makedirs(path, exist_ok=True)

    # ── Clean up any runs stuck in 'running' state from a previous session ──
    from core.database import AsyncSessionLocal, TrainingRun
    from sqlmodel import select
    from datetime import datetime
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(TrainingRun).where(TrainingRun.status == "running")
        )
        stuck = result.scalars().all()
        if stuck:
            for run in stuck:
                run.status = "interrupted"
                run.finished_at = datetime.utcnow()
                session.add(run)
            await session.commit()
            logger.warning(f"Marked {len(stuck)} stuck training run(s) as 'interrupted' (server was restarted)")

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
