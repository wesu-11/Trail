"""store answer retrieved chunk ids as UUID array

Revision ID: 0002_contract_fixes
Revises: 0001_initial
Create Date: 2026-12-12 01:00:00

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0002_contract_fixes"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "answers",
        sa.Column(
            "retrieved_chunk_ids_uuid",
            postgresql.ARRAY(sa.Uuid()),
            nullable=True,
        ),
    )
    op.execute(
        "UPDATE answers "
        "SET retrieved_chunk_ids_uuid = ARRAY("
        "SELECT jsonb_array_elements_text(retrieved_chunk_ids)"
        ")::uuid[]"
    )
    op.alter_column(
        "answers",
        "retrieved_chunk_ids_uuid",
        nullable=False,
    )
    op.drop_column("answers", "retrieved_chunk_ids")
    op.alter_column(
        "answers",
        "retrieved_chunk_ids_uuid",
        new_column_name="retrieved_chunk_ids",
    )


def downgrade() -> None:
    op.add_column(
        "answers",
        sa.Column(
            "retrieved_chunk_ids_json",
            postgresql.JSONB(),
            nullable=True,
        ),
    )
    op.execute(
        "UPDATE answers "
        "SET retrieved_chunk_ids_json = "
        "to_jsonb(retrieved_chunk_ids::text[])"
    )
    op.alter_column(
        "answers",
        "retrieved_chunk_ids_json",
        nullable=False,
    )
    op.drop_column("answers", "retrieved_chunk_ids")
    op.alter_column(
        "answers",
        "retrieved_chunk_ids_json",
        new_column_name="retrieved_chunk_ids",
    )
