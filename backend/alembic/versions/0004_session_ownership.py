"""add anonymous research sessions and per-session paper ownership

Revision ID: 0004_session_ownership
Revises: 0003_schema_consistency
Create Date: 2026-12-16 00:00:00

Adds the ``research_sessions`` table (hashed cookie token + sliding
inactivity timestamps) and a nullable ``session_id`` foreign key
(``ON DELETE CASCADE``) to papers and every dependent record: documents,
chunks, queries, answers and citations. The papers unique constraint moves
from ``(source, external_id)`` to ``(session_id, source, external_id)`` so
each browser session can own its own copy of the same arXiv paper.

Existing production rows keep ``session_id IS NULL``: the API never matches
NULL-session papers, so legacy records stay invisible to every new session
instead of being exposed to all of them. They can be purged manually with
``DELETE FROM papers WHERE session_id IS NULL`` (cascades to dependents)
once operators confirm they are no longer needed.

Downgrade restores the global ``(source, external_id)`` uniqueness and
therefore fails if duplicate per-session copies of a paper exist; delete
those copies (or accept keeping the last one per paper) before downgrading.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0004_session_ownership"
down_revision: str | None = "0003_schema_consistency"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_DEPENDENT_TABLES = ("documents", "chunks", "queries", "answers", "citations")


def upgrade() -> None:
    op.create_table(
        "research_sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "last_seen_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_research_sessions"),
        sa.UniqueConstraint("token_hash", name="uq_research_sessions_token_hash"),
    )
    op.create_index(
        "ix_research_sessions_last_seen_at", "research_sessions", ["last_seen_at"]
    )

    for table in ("papers", *_DEPENDENT_TABLES):
        op.add_column(table, sa.Column("session_id", sa.Uuid(), nullable=True))
        op.create_foreign_key(
            f"fk_{table}_session_id_research_sessions",
            table,
            "research_sessions",
            ["session_id"],
            ["id"],
            ondelete="CASCADE",
        )
        op.create_index(f"ix_{table}_session_id", table, ["session_id"])

    # Backfill dependent ownership from their paper (a no-op for legacy
    # NULL-session papers, kept for completeness).
    op.execute(
        "UPDATE documents SET session_id = papers.session_id "
        "FROM papers WHERE documents.paper_id = papers.id"
    )
    op.execute(
        "UPDATE chunks SET session_id = papers.session_id "
        "FROM papers WHERE chunks.paper_id = papers.id"
    )
    op.execute(
        "UPDATE queries SET session_id = papers.session_id "
        "FROM papers WHERE queries.paper_id = papers.id"
    )
    op.execute(
        "UPDATE answers SET session_id = queries.session_id "
        "FROM queries WHERE answers.query_id = queries.id"
    )
    op.execute(
        "UPDATE citations SET session_id = answers.session_id "
        "FROM answers WHERE citations.answer_id = answers.id"
    )

    op.drop_constraint("uq_papers_source_external_id", "papers", type_="unique")
    op.create_unique_constraint(
        "uq_papers_session_source_external_id",
        "papers",
        ["session_id", "source", "external_id"],
    )


def downgrade() -> None:
    op.drop_constraint("uq_papers_session_source_external_id", "papers", type_="unique")
    op.create_unique_constraint(
        "uq_papers_source_external_id", "papers", ["source", "external_id"]
    )
    for table in reversed(("papers", *_DEPENDENT_TABLES)):
        op.drop_index(f"ix_{table}_session_id", table_name=table)
        op.drop_constraint(
            f"fk_{table}_session_id_research_sessions", table, type_="foreignkey"
        )
        op.drop_column(table, "session_id")
    op.drop_index("ix_research_sessions_last_seen_at", table_name="research_sessions")
    op.drop_table("research_sessions")
