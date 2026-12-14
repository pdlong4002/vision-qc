"""SQLite tables (SQLModel). Images and memory banks live on disk; rows store paths
relative to `settings.data_dir` / `settings.models_dir` so the project folder can move.

Schema is owned by Alembic (backend/migrations): the app runs `upgrade head` on startup.
New column/table: change the model, then `python -m alembic revision --autogenerate` (in backend/).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect
from sqlmodel import Field, SQLModel, create_engine

from app.schemas.product import ProductStatus

MIGRATIONS = Path(__file__).resolve().parents[1] / "migrations"
BASELINE = "0001"  # the schema that create_all produced before Alembic was added


def _now() -> datetime:
    return datetime.now(UTC)


class ProductRow(SQLModel, table=True):
    __tablename__ = "products"
    id: str = Field(primary_key=True)
    name: str
    description: str | None = None
    status: ProductStatus = ProductStatus.created
    threshold: float
    error: str | None = None
    bank_path: str | None = None  # relative to models_dir
    # patchcore | zero_shot (WinCLIP, while there are fewer than min_good_images photos)
    detector: str = "patchcore"
    auto_crop: bool = False  # crop the product out of a plain background before scoring
    # reference image shown as the product's picture (None: the first one); no FK: the two
    # tables would reference each other
    cover_image_id: int | None = None
    created_at: datetime = Field(default_factory=_now)


class ReferenceImage(SQLModel, table=True):
    __tablename__ = "reference_images"
    id: int | None = Field(default=None, primary_key=True)
    product_id: str = Field(foreign_key="products.id", index=True)
    filename: str
    path: str  # relative to data_dir
    in_model: bool = False  # already used by a build (full: bank or hold-out; incremental: added)
    vet_score: float | None = None  # score against a bank without this photo (set by builds)
    source_inspection_id: int | None = None  # added from history as a confirmed false alarm
    created_at: datetime = Field(default_factory=_now)


class Inspection(SQLModel, table=True):
    __tablename__ = "inspections"
    id: int | None = Field(default=None, primary_key=True)
    product_id: str = Field(foreign_key="products.id", index=True)
    path: str  # inspected image, relative to data_dir
    score: float
    threshold: float
    is_defect: bool
    feedback: str | None = None  # user label: false_alarm | missed (None: not reviewed)
    ai_description: str | None = None  # cached Gemini description (DefectDescription JSON)
    created_at: datetime = Field(default_factory=_now)


class ChatMessage(SQLModel, table=True):
    """One turn of the Gemini chat about an inspection."""

    __tablename__ = "chat_messages"
    id: int | None = Field(default=None, primary_key=True)
    inspection_id: int = Field(foreign_key="inspections.id", index=True)
    role: str  # user | model
    text: str  # what the UI shows
    parts: str  # the turn's parts as JSON, sent back unchanged in later requests
    created_at: datetime = Field(default_factory=_now)


class BuildJob(SQLModel, table=True):
    __tablename__ = "build_jobs"
    id: int | None = Field(default=None, primary_key=True)
    product_id: str = Field(foreign_key="products.id", index=True)
    status: ProductStatus = ProductStatus.building
    mode: str = "full"  # full | incremental
    num_images: int = 0
    error: str | None = None
    started_at: datetime = Field(default_factory=_now)
    finished_at: datetime | None = None


def make_engine(db_path: Path) -> Engine:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # builds run in a worker thread -> allow cross-thread use (one Session per call)
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    migrate(engine)
    return engine


def migrate(engine: Engine) -> None:
    """Bring the DB to the latest schema, keeping existing data."""
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        tables = inspect(conn).get_table_names()
        if "products" in tables and "alembic_version" not in tables:
            command.stamp(cfg, BASELINE)  # DB from before Alembic: same schema as the baseline
        command.upgrade(cfg, "head")
