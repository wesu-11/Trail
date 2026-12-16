from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import DateTime, ForeignKey, Text, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base, JSONBType

if TYPE_CHECKING:
    from app.models.answer import Answer
    from app.models.paper import Paper
    from app.models.session import ResearchSession


class Query(Base):
    __tablename__ = "queries"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    params: Mapped[dict[str, Any] | None] = mapped_column(JSONBType)

    paper: Mapped[Paper] = relationship(back_populates="queries")
    session: Mapped[ResearchSession | None] = relationship()
    answer: Mapped[Answer | None] = relationship(
        back_populates="query",
        cascade="all, delete-orphan",
        uselist=False,
    )
