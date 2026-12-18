"""add cosine HNSW index for chunk embeddings

Revision ID: 0006_chunks_embedding_hnsw
Revises: 0005_ingestion_jobs
Create Date: 2026-12-17 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0006_chunks_embedding_hnsw"
down_revision: str | None = "0005_ingestion_jobs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Concurrent creation avoids a long write-blocking table lock on databases
    # that already contain the v4 chunk corpus. HNSW uses cosine distance, the
    # same <=> operator used by PgVectorRetriever.
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunks_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)"
        )
    definition = (
        op.get_bind()
        .exec_driver_sql(
            "SELECT indexdef FROM pg_indexes "
            "WHERE schemaname = current_schema() "
            "AND indexname = 'ix_chunks_embedding_hnsw'"
        )
        .scalar_one_or_none()
    )
    if definition is None or (
        "USING hnsw (embedding vector_cosine_ops)" not in definition
    ):
        raise RuntimeError(
            "ix_chunks_embedding_hnsw exists with an incompatible definition"
        )


def downgrade() -> None:
    # Keep downgrade transactional so a later migration failure cannot leave
    # the Alembic revision at 0006 with its index already removed.
    op.execute("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw")
