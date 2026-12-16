from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base, JSONBType, UUIDArray

if TYPE_CHECKING:
    from app.models.citation import Citation
    from app.models.query import Query
    from app.models.session import ResearchSession


class Answer(Base):
    __tablename__ = "answers"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    query_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("queries.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    answer_text: Mapped[str] = mapped_column(Text, nullable=False)
    answer_json: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    index_version: Mapped[str] = mapped_column(String(255), nullable=False)
    chunking_version: Mapped[str] = mapped_column(String(64), nullable=False)
    verification_status: Mapped[str] = mapped_column(String(16), nullable=False)
    retrieved_chunk_ids: Mapped[list[uuid.UUID]] = mapped_column(
        UUIDArray, nullable=False, default=list
    )
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    query: Mapped[Query] = relationship(back_populates="answer")
    session: Mapped[ResearchSession | None] = relationship()
    citations: Mapped[list[Citation]] = relationship(
        back_populates="answer",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint(
            "verification_status IN ('verified', 'partial', 'insufficient', 'failed')",
            name="verification_status",
        ),
        Index("ix_answers_query_id", "query_id"),
        Index("ix_answers_created_at", "created_at"),
        Index("ix_answers_verification_status", "verification_status"),
    )
