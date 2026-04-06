"""
Database models and initialization using SQLModel + aiosqlite
"""
from datetime import datetime
from typing import Optional, List
from sqlmodel import Field, SQLModel, create_engine, Session
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text as sqlalchemy_text
from loguru import logger

from core.config import settings

# ── Engine ────────────────────────────────────────────────────────────────────
async_engine = create_async_engine(settings.database_url, echo=False)
AsyncSessionLocal = sessionmaker(async_engine, class_=AsyncSession, expire_on_commit=False)


# ── Models ────────────────────────────────────────────────────────────────────

class Project(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    description: str = ""
    labels: str = ""                 # JSON list of label names
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    status: str = "created"          # created | annotating | training | done


class ImageRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id")
    filename: str
    filepath: str
    width: int = 0
    height: int = 0
    annotated: bool = False
    annotation_path: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class TrainingRun(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id")
    model_variant: str = "yolov8s"
    epochs: int = 100
    batch_size: int = 16
    imgsz: int = 640
    dataset_path: str = ""
    output_dir: str = ""
    status: str = "pending"          # pending | running | done | failed | stopped
    current_epoch: int = 0
    best_map: float = 0.0
    config_json: Optional[str] = None  # full TrainingConfig serialized as JSON
    created_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: Optional[datetime] = None
    error_message: Optional[str] = None


# ── Init ─────────────────────────────────────────────────────────────────────
_MIGRATIONS = [
    "ALTER TABLE trainingrun ADD COLUMN config_json TEXT",
]

async def init_db():
    async with async_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        # Run any additive migrations (safe to re-run — silently ignored if column exists)
        for sql in _MIGRATIONS:
            try:
                await conn.execute(sqlalchemy_text(sql))
            except Exception:
                pass  # column already exists
    logger.info("✅ Database initialized")


# ── Session dependency ────────────────────────────────────────────────────────
async def get_session():
    async with AsyncSessionLocal() as session:
        yield session
