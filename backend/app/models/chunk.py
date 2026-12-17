from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base, JSONBType, Vector384

if TYPE_CHECKING:
    from app.models.citation import Citation
    from app.models.document import Document
    from app.models.paper import Paper
    from app.models.session import ResearchSession


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    paper_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("papers.id", ondelete="CASCADE"), nullable=False
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str | None] = mapped_column(Text)
    section_level: Mapped[int | None] = mapped_column(Integer)
    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)
    char_start: Mapped[int | None] = mapped_column(Integer)
    char_end: Mapped[int | None] = mapped_column(Integer)
    token_count: Mapped[int | None] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector384, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_revision: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    embedding_normalized: Mapped[bool] = mapped_column(Boolean, nullable=False)
    index_version: Mapped[str] = mapped_column(String(255), nullable=False)
    chunking_version: Mapped[str] = mapped_column(String(64), nullable=False)
    quality_flags: Mapped[dict[str, Any] | None] = mapped_column(JSONBType)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column("metadata", JSONBType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="chunks")
    session: Mapped[ResearchSession | None] = relationship()
    paper: Mapped[Paper] = relationship()
    citations: Mapped[list[Citation]] = relationship(
        back_populates="chunk",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_chunks_document_id_chunk_index"
        ),
        CheckConstraint("embedding_dim = 384", name="embedding_dim"),
        CheckConstraint(
            "embedding_model = 'all-MiniLM-L6-v2'",
            name="embedding_model",
        ),
        Index("ix_chunks_paper_id", "paper_id"),
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_paper_id_index_version", "paper_id", "index_version"),
        # HNSW index for approximate cosine similarity search.
        # Used by pgvector's <=> operator when available; falls back to
        # sequential scan if the index is absent or incompatible.
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )
