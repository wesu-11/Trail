from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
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

from app.db import Base

if TYPE_CHECKING:
    from app.models.answer import Answer
    from app.models.chunk import Chunk
    from app.models.session import ResearchSession


class Citation(Base):
    __tablename__ = "citations"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    answer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("answers.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    claim_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False
    )
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    char_start: Mapped[int | None] = mapped_column(Integer)
    char_end: Mapped[int | None] = mapped_column(Integer)
    support_status: Mapped[str] = mapped_column(String(16), nullable=False)
    verification_method: Mapped[str] = mapped_column(
        String(64), nullable=False, default="quote_match"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    answer: Mapped[Answer] = relationship(back_populates="citations")
    session: Mapped[ResearchSession | None] = relationship()
    chunk: Mapped[Chunk] = relationship(back_populates="citations")

    __table_args__ = (
        CheckConstraint(
            "support_status IN ('verified', 'unsupported')",
            name="support_status",
        ),
        UniqueConstraint(
            "answer_id",
            "claim_index",
            "chunk_id",
            name="uq_citations_answer_id_claim_index_chunk_id",
        ),
        Index("ix_citations_answer_id", "answer_id"),
        Index("ix_citations_chunk_id", "chunk_id"),
        Index("ix_citations_answer_id_claim_index", "answer_id", "claim_index"),
    )
