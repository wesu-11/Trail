from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, Index, String, Uuid, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

if TYPE_CHECKING:
    from app.models.paper import Paper


class ResearchSession(Base):
    """An anonymous browser-session library owner.

    The browser holds an opaque random token in an HttpOnly cookie; only its
    SHA-256 hash is stored here, so a database leak does not reveal usable
    session credentials and the internal session id is never sent to clients.
    ``last_seen_at`` drives sliding 24-hour inactivity expiry.
    """

    __tablename__ = "research_sessions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    papers: Mapped[list[Paper]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
    )

    __table_args__ = (Index("ix_research_sessions_last_seen_at", "last_seen_at"),)
