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

class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True)
    password_hash: str = ""          # pbkdf2$rounds$salt$dk — see core/auth.py
    role: str = "user"               # admin | user
    active: bool = True
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Project(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(index=True)
    # NULL = a project that predates accounts. Visible to everyone rather than to nobody.
    owner_id: Optional[int] = Field(default=None, foreign_key="user.id", index=True)
    description: str = ""
    labels: str = ""                 # JSON list of label names
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    status: str = "created"          # created | annotating | training | done
    ai_model_path: Optional[str] = None  # path to .pt weights for AI auto-label
    # Chosen at creation and immutable afterwards: the annotations, dataset layout and
    # run tables of the two types are not interchangeable, so switching would orphan
    # everything already produced.
    task_type: str = "detection"     # detection | ocr
    ocr_lang: str = "en"             # OCR projects only — key into config/ocr/languages.json
    # OCR projects only. Exported .onnx chosen for this project's read pipeline. NULL for
    # either half means "auto": newest exported run of that kind, else the stock RapidOCR
    # model. Kept as paths, not run ids, so a hand-placed model outside the run tree works.
    ocr_det_model_path: Optional[str] = None
    ocr_rec_model_path: Optional[str] = None
    # JSON of DBNet post-processing overrides for the det model (unclip_ratio, box_thresh,
    # thresh, limit_side_len, limit_type). NULL = the defaults in services/ocr_autolabel,
    # which mirror config/ocr/det_ppocrv4_mobile.yml. This is what tunes how tightly the
    # boxes hug the text, so it belongs to the project, not to a run.
    ocr_det_params: Optional[str] = None
    # Folder on this machine (typically a mount of the Pi's capture directory) that this
    # project pulls new images from. Remembered so the picker reopens where you left it.
    pi_images_dir: Optional[str] = None
    # SFTP details for this project's camera, as JSON: host, port, user and an
    # ENCRYPTED password (see core/pi_sftp.py). One column rather than five: they are only
    # ever read and written together, and nothing queries on them.
    pi_sftp: Optional[str] = None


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


class AppSetting(SQLModel, table=True):
    key: str = Field(primary_key=True)
    value: str = ""
    updated_at: datetime = Field(default_factory=datetime.utcnow)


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
    # Calibration for the pre-run estimates, measured on completion and read back to estimate
    # future runs on THIS machine: avg seconds/epoch, train-image count, peak GPU memory (MB)
    # and the actual batch size used (may differ from batch_size when AutoBatch/-1 was chosen).
    sec_per_epoch: Optional[float] = None
    train_images: Optional[int] = None
    peak_vram_mb: Optional[float] = None
    actual_batch: Optional[int] = None


class AnomalyRun(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id")
    backbone: str = "mobilenet_v3_small"
    imgsz: int = 224
    epochs: int = 100
    batch_size: int = 16
    lr: float = 0.001
    output_dir: str = ""
    status: str = "pending"          # pending | running | done | failed | stopped | interrupted
    current_epoch: int = 0
    best_loss: float = 999.0
    anomaly_threshold: Optional[float] = None
    onnx_path: Optional[str] = None   # set once the autoencoder is exported to ONNX
    config_json: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: Optional[datetime] = None
    error_message: Optional[str] = None


class OCRRun(SQLModel, table=True):
    """A PaddleOCR text-recognition training run.

    Parallels TrainingRun/AnomalyRun. Unlike those, the work happens in a separate
    interpreter (see core/paddle_env.py), so `config_path` — the generated yml — is
    the run's real source of truth and is re-read verbatim at export time.
    """
    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id")
    run_name: str = "rec"
    kind: str = "rec"                # rec (recognition) | det (text detection)
    lang: str = "en"
    epochs: int = 150
    batch_size: int = 4
    rec_height: int = 48             # MUST match the sampler, eval resize and ONNX sidecar
    rec_width: int = 320
    max_text_length: int = 50
    learning_rate: float = 0.0001
    pretrained_model: str = ""       # cold-start ckpt, or a prior run's best_accuracy
    dataset_dir: str = ""
    config_path: str = ""            # the generated yml — reproduces the run exactly
    output_dir: str = ""             # = Global.save_model_dir (absolute)
    status: str = "pending"          # pending|running|exporting|done|failed|stopped|interrupted
    current_epoch: int = 0
    best_acc: float = 0.0
    best_norm_edit_dis: float = 0.0
    onnx_path: Optional[str] = None
    config_json: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: Optional[datetime] = None
    error_message: Optional[str] = None


# ── Init ─────────────────────────────────────────────────────────────────────
# SQLModel.metadata.create_all creates NEW tables but cannot add a column to an
# existing one, so every added column needs a line here. Additive and idempotent:
# re-running on an up-to-date DB is a no-op.
_MIGRATIONS = [
    "ALTER TABLE trainingrun ADD COLUMN config_json TEXT",
    "ALTER TABLE project ADD COLUMN ai_model_path TEXT",
    "ALTER TABLE project ADD COLUMN task_type TEXT DEFAULT 'detection'",
    "ALTER TABLE project ADD COLUMN ocr_lang TEXT DEFAULT 'en'",
    # NULL for everything that already exists — those stay visible to all, rather than
    # silently disappearing the moment accounts are switched on.
    "ALTER TABLE project ADD COLUMN owner_id INTEGER",
    "ALTER TABLE ocrrun ADD COLUMN kind TEXT DEFAULT 'rec'",
    "ALTER TABLE project ADD COLUMN ocr_det_model_path TEXT",
    "ALTER TABLE project ADD COLUMN ocr_rec_model_path TEXT",
    "ALTER TABLE project ADD COLUMN ocr_det_params TEXT",
    "ALTER TABLE project ADD COLUMN pi_images_dir TEXT",
    "ALTER TABLE project ADD COLUMN pi_sftp TEXT",
    "ALTER TABLE anomalyrun ADD COLUMN onnx_path TEXT",
    "ALTER TABLE trainingrun ADD COLUMN sec_per_epoch REAL",
    "ALTER TABLE trainingrun ADD COLUMN train_images INTEGER",
    "ALTER TABLE trainingrun ADD COLUMN peak_vram_mb REAL",
    "ALTER TABLE trainingrun ADD COLUMN actual_batch INTEGER",
]

async def init_db():
    async with async_engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        # Run any additive migrations (safe to re-run — no-op if the column exists)
        for sql in _MIGRATIONS:
            try:
                await conn.execute(sqlalchemy_text(sql))
            except Exception as exc:
                # Almost always "duplicate column name" on an already-migrated DB. Log
                # at debug rather than swallowing silently: a genuine failure here would
                # otherwise resurface later as a baffling "no such column" at query time.
                logger.debug(f"migration skipped [{sql}]: {exc}")
    logger.info("✅ Database initialized")


# ── Session dependency ────────────────────────────────────────────────────────
async def get_session():
    async with AsyncSessionLocal() as session:
        yield session


async def set_run_status(model_cls, run_id: int, status: str, finished: bool = False) -> None:
    """Flip a run row's status from outside a request (the job queue worker).

    Opens its own session on purpose: the request that enqueued the job is long gone by
    the time the job actually starts.
    """
    async with AsyncSessionLocal() as db:
        run = await db.get(model_cls, run_id)
        if not run:
            return
        run.status = status
        if finished:
            run.finished_at = datetime.utcnow()
        db.add(run)
        await db.commit()
