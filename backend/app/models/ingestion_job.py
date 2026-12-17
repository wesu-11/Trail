from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

if TYPE_CHECKING:
    from app.models.paper import Paper
    from app.models.session import ResearchSession

_ACTIVE_WHERE = text("status IN ('queued', 'running')")


class IngestionJob(Base):
    """One durable unit of PDF ingestion work for a paper.

    The job row is the queue: PostgreSQL is the broker.  A worker claims a
    ``queued`` job with a short transaction (``FOR UPDATE SKIP LOCKED`` on
    PostgreSQL), stamps it ``running`` with a lease and a fencing token
    (``lease_token`` increments on every claim), then does all slow work
    (download/extract/embed) with no database transaction open.  Terminal
    writes are fenced on ``lease_token`` so a reclaimed job can never
    overwrite a newer attempt's result.

    ``session_id`` is denormalized from the paper for cheap ownership
    filters and cascade cleanup; the paper row remains the ownership
    authority for every read/write.
    """

    __tablename__ = "ingestion_jobs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
    )
    # Nullable only to mirror legacy NULL-session papers (which the API
    # never matches); session-owned jobs always carry the owner's id.
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False, default="ingest")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    force: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    target_index_version: Mapped[str] = mapped_column(String(255), nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    run_after: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Fencing generation: incremented on every claim; terminal writes must
    # match the token the worker claimed with.
    lease_token: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    claimed_by: Mapped[str | None] = mapped_column(String(128))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    enqueued_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_error_code: Mapped[str | None] = mapped_column(String(64))
    # Sanitized "code: message" detail (truncated); never secrets or text.
    last_error: Mapped[str | None] = mapped_column(Text)
    processing_time_ms: Mapped[int | None] = mapped_column(Integer)

    paper: Mapped[Paper] = relationship(back_populates="ingestion_jobs")
    session: Mapped[ResearchSession | None] = relationship()

    __table_args__ = (
        # At most one active job per paper: duplicate submissions and a
        # running job plus a forced re-ingest are rejected by the database,
        # not by application checks.  Partial so terminal history (retries,
        # old successes) is retained.  ``sqlite_where`` mirrors the partial
        # predicate for the SQLite test databases.
        Index(
            "uq_ingestion_jobs_active_paper",
            "paper_id",
            unique=True,
            postgresql_where=_ACTIVE_WHERE,
            sqlite_where=_ACTIVE_WHERE,
        ),
        Index(
            "ix_ingestion_jobs_claim",
            "priority",
            "run_after",
            "enqueued_at",
            postgresql_where=text("status = 'queued'"),
            sqlite_where=text("status = 'queued'"),
        ),
        Index(
            "ix_ingestion_jobs_lease",
            "lease_expires_at",
            postgresql_where=text("status = 'running'"),
            sqlite_where=text("status = 'running'"),
        ),
        Index("ix_ingestion_jobs_paper", "paper_id", "enqueued_at"),
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')",
            name="status",
        ),
        CheckConstraint(
            "(status = 'running') = (lease_expires_at IS NOT NULL)",
            name="lease_consistency",
        ),
        CheckConstraint(
            "attempts >= 0 AND max_attempts >= 1 AND attempts <= max_attempts",
            name="attempts_bounds",
        ),
    )
