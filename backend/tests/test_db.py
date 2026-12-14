from sqlalchemy import inspect
from sqlmodel import Session, SQLModel, create_engine, select

from app.db import ProductRow, make_engine


def test_fresh_db_is_created_by_migrations(tmp_path):
    engine = make_engine(tmp_path / "new.db")
    tables = set(inspect(engine).get_table_names())
    expected = {"products", "reference_images", "inspections", "build_jobs", "alembic_version"}
    assert expected <= tables


def test_pre_alembic_db_keeps_its_data(tmp_path):
    # a DB made the old way (create_all at the 0001 schema, no alembic_version), with a row
    path = tmp_path / "old.db"
    old = create_engine(f"sqlite:///{path}")
    SQLModel.metadata.create_all(old)
    with old.begin() as conn:
        for table, col in (  # columns added after 0001
            ("products", "auto_crop"),
            ("products", "cover_image_id"),
            ("products", "detector"),
            ("reference_images", "vet_score"),
            ("reference_images", "source_inspection_id"),
            ("inspections", "feedback"),
            ("inspections", "ai_description"),
        ):
            conn.exec_driver_sql(f"ALTER TABLE {table} DROP COLUMN {col}")
        conn.exec_driver_sql("DROP TABLE chat_messages")  # tables added after 0001
        conn.exec_driver_sql(
            "INSERT INTO products (id, name, status, threshold, created_at)"
            " VALUES ('p1', 'cashew', 'ready', 1.5, '2026-11-21 00:00:00')"
        )
    old.dispose()

    engine = make_engine(path)  # stamps the baseline, then upgrades
    make_engine(path)  # second start: already versioned, no-op
    assert "alembic_version" in inspect(engine).get_table_names()
    with Session(engine) as s:
        assert s.exec(select(ProductRow.name, ProductRow.auto_crop)).all() == [("cashew", False)]
