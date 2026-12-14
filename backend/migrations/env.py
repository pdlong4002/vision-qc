"""Alembic env: SQLModel metadata; uses the app's connection when run from app/db.py."""

from alembic import context
from sqlalchemy import create_engine
from sqlmodel import SQLModel

import app.db  # noqa: F401 - registers the tables on SQLModel.metadata
from app.core.config import settings

config = context.config
target_metadata = SQLModel.metadata


def _run(connection) -> None:
    # batch mode: SQLite can't ALTER most columns in place
    context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


connection = config.attributes.get("connection")
if connection is not None:
    _run(connection)
else:  # CLI
    engine = create_engine(f"sqlite:///{settings.data_dir / 'vision_qc.db'}")
    with engine.connect() as conn:
        _run(conn)
        conn.commit()
