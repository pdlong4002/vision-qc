"""reference vetting score and inspection feedback

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-24 16:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
import sqlmodel
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("reference_images", schema=None) as batch_op:
        batch_op.add_column(sa.Column("vet_score", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("source_inspection_id", sa.Integer(), nullable=True))
    with op.batch_alter_table("inspections", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("feedback", sqlmodel.sql.sqltypes.AutoString(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("inspections", schema=None) as batch_op:
        batch_op.drop_column("feedback")
    with op.batch_alter_table("reference_images", schema=None) as batch_op:
        batch_op.drop_column("source_inspection_id")
        batch_op.drop_column("vet_score")
