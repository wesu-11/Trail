"""store document processing metadata and enforce embedding constraints

Revision ID: 0003_schema_consistency
Revises: 0002_contract_fixes
Create Date: 2026-12-12 02:00:00

"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0003_schema_consistency"
down_revision: str | None = "0002_contract_fixes"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column(
            "parser_name",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "parser_version",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "warnings",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "embedding_model",
            sa.String(length=255),
            nullable=False,
            server_default=sa.text("'all-MiniLM-L6-v2'"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "embedding_revision",
            sa.String(length=255),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "embedding_dim",
            sa.SmallInteger(),
            nullable=False,
            server_default=sa.text("384"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "embedding_normalized",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("true"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "chunking_version",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("'v1'"),
        ),
    )
    op.add_column(
        "documents",
        sa.Column(
            "index_version",
            sa.String(length=255),
            nullable=False,
            server_default=sa.text("'unknown'"),
        ),
    )
    op.execute(
        "UPDATE documents AS d "
        "SET index_version = p.index_version "
        "FROM papers AS p "
        "WHERE p.id = d.paper_id"
    )
    for column in (
        "parser_name",
        "parser_version",
        "warnings",
        "embedding_model",
        "embedding_revision",
        "embedding_dim",
        "embedding_normalized",
        "chunking_version",
        "index_version",
    ):
        op.alter_column("documents", column, server_default=None)

    op.execute(
        "UPDATE papers "
        "SET status = 'failed', "
        "error = COALESCE(error, 'missing_pdf: PDF URL is required.') "
        "WHERE status = 'ready' "
        "AND (pdf_url IS NULL OR length(trim(pdf_url)) = 0)"
    )
    op.create_check_constraint(
        "embedding_dim",
        "documents",
        "embedding_dim = 384",
    )
    op.create_check_constraint(
        "embedding_model",
        "documents",
        "embedding_model = 'all-MiniLM-L6-v2'",
    )
    op.create_check_constraint(
        "embedding_model",
        "chunks",
        "embedding_model = 'all-MiniLM-L6-v2'",
    )
    op.create_check_constraint(
        "ready_requires_pdf_url",
        "papers",
        "status <> 'ready' OR (pdf_url IS NOT NULL AND length(trim(pdf_url)) > 0)",
    )


def downgrade() -> None:
    op.drop_constraint("ready_requires_pdf_url", "papers", type_="check")
    op.drop_constraint("embedding_model", "chunks", type_="check")
    op.drop_constraint("embedding_model", "documents", type_="check")
    op.drop_constraint("embedding_dim", "documents", type_="check")
    for column in (
        "index_version",
        "chunking_version",
        "embedding_normalized",
        "embedding_dim",
        "embedding_revision",
        "embedding_model",
        "warnings",
        "parser_version",
        "parser_name",
    ):
        op.drop_column("documents", column)
