"""
Global application settings — key/value pairs stored in AppSetting.

Currently used for the Anthropic API key consumed by the LabelMe Claude dock.
"""
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from core.auth import current_user
from core.database import get_session, AppSetting, User

router = APIRouter()

CLAUDE_KEY   = "anthropic_api_key"
GPU_WORKER_KEY = "remote_gpu_url"
PADDLE_DIR_KEY  = "paddleocr_dir"
PADDLE_PY_KEY   = "paddle_python_exe"
PADDLE_CUDA_KEY = "paddle_cuda_paths"

#: Settings loaded from AppSetting into the in-process `settings` object at startup.
PADDLE_KEYS = (PADDLE_DIR_KEY, PADDLE_PY_KEY, PADDLE_CUDA_KEY)


class ClaudeKeyPayload(BaseModel):
    api_key: str


def _mask(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 12:
        return "*" * len(key)
    return f"{key[:7]}…{key[-4:]}"


async def _get(session: AsyncSession, key: str) -> str:
    row = await session.get(AppSetting, key)
    return row.value if row else ""


async def _set(session: AsyncSession, key: str, value: str) -> None:
    row = await session.get(AppSetting, key)
    if row is None:
        row = AppSetting(key=key, value=value)
    else:
        row.value = value
        row.updated_at = datetime.utcnow()
    session.add(row)
    await session.commit()


@router.get("/claude-key")
async def get_claude_key(session: AsyncSession = Depends(get_session)):
    """Return whether a key is configured and a masked preview (never the full key)."""
    key = await _get(session, CLAUDE_KEY)
    return {"configured": bool(key), "masked": _mask(key)}


@router.put("/claude-key")
async def put_claude_key(payload: ClaudeKeyPayload,
                         session: AsyncSession = Depends(get_session)):
    key = payload.api_key.strip()
    if key and not key.startswith("sk-ant-"):
        raise HTTPException(status_code=400,
                            detail="Anthropic API keys start with 'sk-ant-'")
    await _set(session, CLAUDE_KEY, key)
    return {"status": "saved", "configured": bool(key), "masked": _mask(key)}


@router.delete("/claude-key")
async def delete_claude_key(session: AsyncSession = Depends(get_session)):
    await _set(session, CLAUDE_KEY, "")
    return {"status": "cleared"}


async def get_claude_api_key(session: AsyncSession) -> str:
    """Helper for other backend modules (e.g. labelme launch)."""
    return await _get(session, CLAUDE_KEY)


class GpuWorkerPayload(BaseModel):
    remote_gpu_url: str


@router.get("/gpu-worker")
async def get_gpu_worker(session: AsyncSession = Depends(get_session)):
    url = await _get(session, GPU_WORKER_KEY)
    return {"remote_gpu_url": url}


@router.put("/gpu-worker")
async def put_gpu_worker(payload: GpuWorkerPayload,
                         session: AsyncSession = Depends(get_session)):
    url = payload.remote_gpu_url.strip().rstrip("/")
    await _set(session, GPU_WORKER_KEY, url)
    # Also update the in-process settings so training uses it immediately
    from core.config import settings as _settings
    _settings.remote_gpu_url = url
    return {"status": "saved", "remote_gpu_url": url}


# ── PaddleOCR sidecar (OCR projects) ─────────────────────────────────────────

class PaddlePayload(BaseModel):
    paddleocr_dir: str = ""
    paddle_python_exe: str = ""
    paddle_cuda_paths: str = ""


@router.get("/paddleocr")
async def get_paddleocr(session: AsyncSession = Depends(get_session)):
    """Current sidecar config plus a health probe (what the UI shows a check/cross for)."""
    from core import paddle_env
    return {
        "paddleocr_dir": await _get(session, PADDLE_DIR_KEY),
        "paddle_python_exe": await _get(session, PADDLE_PY_KEY),
        "paddle_cuda_paths": await _get(session, PADDLE_CUDA_KEY),
        "status": paddle_env.runtime_status(),
    }


@router.put("/paddleocr")
async def put_paddleocr(payload: PaddlePayload,
                        session: AsyncSession = Depends(get_session)):
    from core.config import settings as _settings
    from core import paddle_env

    values = {
        PADDLE_DIR_KEY: payload.paddleocr_dir.strip(),
        PADDLE_PY_KEY: payload.paddle_python_exe.strip(),
        PADDLE_CUDA_KEY: payload.paddle_cuda_paths.strip(),
    }
    for key, value in values.items():
        await _set(session, key, value)
        # Empty means "fall back to the default" — don't clobber the default with "".
        if value:
            setattr(_settings, key, value)

    paddle_env.load_languages(refresh=True)
    return {"status": "saved", "config": values, "probe": paddle_env.runtime_status()}


async def load_paddle_settings(session: AsyncSession) -> None:
    """Copy persisted sidecar paths into the in-process settings. Called at startup."""
    from core.config import settings as _settings
    for key in PADDLE_KEYS:
        value = await _get(session, key)
        if value:
            setattr(_settings, key, value)

# Concurrent-training slots are no longer a fixed setting — the job queue admits runs based on
# free GPU VRAM (services/job_queue.py). The old /concurrency endpoints were removed.
