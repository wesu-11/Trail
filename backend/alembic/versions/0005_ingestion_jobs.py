"""add durable ingestion job queue and the queued paper status

Revision ID: 0005_ingestion_jobs
Revises: 0004_session_ownership
Create Date: 2026-12-17 00:00:00

Adds the ``ingestion_jobs`` table: the PostgreSQL-backed queue consumed by
the in-process ingestion worker with ``FOR UPDATE SKIP LOCKED`` claiming,
lease-based crash recovery and a fencing ``lease_token``.  A partial unique
index allows at most one active (``queued``/``running``) job per paper, so
duplicate submissions are rejected by the database.

Papers gain the ``queued`` status (enqueued but not yet claimed);
``processing`` now means a worker holds the job.  Papers left in
``processing`` by pre-queue workers (whose state was in-memory only) are
marked ``failed`` with an explanatory error: they can be retried through
the normal retry endpoint, which creates a fresh job.

Downgrade converts ``queued`` papers back to ``failed`` (the pre-queue
schema has no queued state; an interrupted queued paper was never started)
and drops the jobs table.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0005_ingestion_jobs"
down_revision: str | None = "0004_session_ownership"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_QUEUED_CHECK = "status IN ('queued', 'processing', 'ready', 'failed')"
_LEGACY_CHECK = "status IN ('processing', 'ready', 'failed')"


def _drop_papers_status_check() -> None:
    """Drop the papers status check (stored as ``ck_papers_status``).

    Match on the constraint text via raw SQL so we are not dependent on
    SQLAlchemy's naming-convention reflection mangling.
    """
    op.execute(
        "ALTER TABLE papers DROP CONSTRAINT IF EXISTS ck_papers_status"
    )


def upgrade() -> None:
    _drop_papers_status_check()
    # Name "status" renders to ck_papers_status under the naming convention,
    # matching both the model metadata and the 0001-created constraint.
    op.create_check_constraint("status", "papers", _QUEUED_CHECK)
    op.execute(
        "UPDATE papers "
        "SET status = 'failed', "
        "error = 'interrupted_by_upgrade: ingestion was interrupted by a "
        "deployment before job tracking existed; retry to resume', "
        "processing_started_at = NULL "
        "WHERE status = 'processing'"
    )

    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("paper_id", sa.Uuid(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("force", sa.Boolean(), nullable=False),
        sa.Column("target_index_version", sa.String(length=255), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column(
            "run_after",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("lease_token", sa.BigInteger(), nullable=False),
        sa.Column("claimed_by", sa.String(length=128), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "enqueued_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("processing_time_ms", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="status",
        ),
        sa.CheckConstraint(
            "(status = 'running') = (lease_expires_at IS NOT NULL)",
            name="lease_consistency",
        ),
        sa.CheckConstraint(
            "attempts >= 0 AND max_attempts >= 1 AND attempts <= max_attempts",
            name="attempts_bounds",
        ),
        sa.ForeignKeyConstraint(
            ["paper_id"],
            ["papers.id"],
            name="fk_ingestion_jobs_paper_id_papers",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["research_sessions.id"],
            name="fk_ingestion_jobs_session_id_research_sessions",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_jobs"),
    )
    op.create_index(
        "uq_ingestion_jobs_active_paper",
        "ingestion_jobs",
        ["paper_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_index(
        "ix_ingestion_jobs_claim",
        "ingestion_jobs",
        ["priority", "run_after", "enqueued_at"],
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "ix_ingestion_jobs_lease",
        "ingestion_jobs",
        ["lease_expires_at"],
        postgresql_where=sa.text("status = 'running'"),
    )
    op.create_index(
        "ix_ingestion_jobs_paper",
        "ingestion_jobs",
        ["paper_id", "enqueued_at"],
    )
    op.create_index("ix_ingestion_jobs_session_id", "ingestion_jobs", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_ingestion_jobs_session_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_paper", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_lease", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_claim", table_name="ingestion_jobs")
    op.drop_index("uq_ingestion_jobs_active_paper", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")

    op.execute(
        "UPDATE papers SET status = 'failed' WHERE status = 'queued'"
    )
    _drop_papers_status_check()
    # Re-create the legacy check (without ``queued``) using raw SQL.
    # Use the exact format from 0003_schema_consistency so PostgreSQL
    # parses it cleanly and the constraint name stays as ``ck_papers_status``.
    _legacy_sql = (
        "ALTER TABLE papers ADD CONSTRAINT ck_papers_status "
        "CHECK (((status)::text = ANY ("
        "(ARRAY['processing'::character varying, 'ready'::character varying, 'failed'::character varying])::text[])))"
    )
    op.execute(_legacy_sql)
