from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base, JSONBType

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.ingestion_job import IngestionJob
    from app.models.query import Query
    from app.models.session import ResearchSession


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # Owning anonymous browser session. Nullable only so pre-session legacy
    # rows survive the migration; the API never matches NULL-session papers,
    # so legacy records stay invisible to every new session.
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="arxiv")
    external_id: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[Any]] = mapped_column(JSONBType, nullable=False, default=list)
    published_at: Mapped[date | None] = mapped_column(Date)
    year: Mapped[int | None] = mapped_column(Integer)
    venue: Mapped[str | None] = mapped_column(Text)
    doi: Mapped[str | None] = mapped_column(Text)
    pdf_url: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")
    error: Mapped[str | None] = mapped_column(Text)
    index_version: Mapped[str] = mapped_column(String(255), nullable=False)
    processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    session: Mapped[ResearchSession | None] = relationship(back_populates="papers")
    document: Mapped[Document | None] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        uselist=False,
    )
    queries: Mapped[list[Query]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
    )
    ingestion_jobs: Mapped[list[IngestionJob]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        # One copy of a paper per session: different sessions may each own
        # their own row for the same arXiv paper.
        UniqueConstraint(
            "session_id",
            "source",
            "external_id",
            name="uq_papers_session_source_external_id",
        ),
        CheckConstraint(
            "status IN ('queued', 'processing', 'ready', 'failed')",
            name="status",
        ),
        CheckConstraint(
            "status <> 'ready' OR (pdf_url IS NOT NULL AND length(trim(pdf_url)) > 0)",
            name="ready_requires_pdf_url",
        ),
        Index("ix_papers_status", "status"),
        Index("ix_papers_title", "title"),
        Index("ix_papers_index_version", "index_version"),
    )
