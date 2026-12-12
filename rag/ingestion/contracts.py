"""Shared ingestion contracts.

The canonical definitions live in ``backend/app/interfaces.py`` (``IngestionRequest``,
``ChunkDraft``, ``IngestionResult`` and ``IngestionError``).  The backend depends on
the ``rag`` package, not the other way around, so this module imports the canonical
contract when the backend is importable and otherwise falls back to a field-for-field
mirror.  The mirror exists only so the ingestion package can be tested in isolation;
it must never diverge from the backend contract (``test_contracts.py`` checks parity
whenever the backend is importable).
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

try:  # pragma: no cover - depends on the surrounding checkout
    from app.interfaces import (  # type: ignore[import-not-found]
        ChunkDraft,
        IngestionError,
        IngestionRequest,
        IngestionResult,
    )

    CONTRACT_SOURCE = "backend"
except ImportError:  # pragma: no cover - exercised only in isolated checkouts
    CONTRACT_SOURCE = "mirror"

    class IngestionError(Exception):
        """Mirror of ``app.interfaces.IngestionError``."""

        def __init__(
            self,
            message: str,
            *,
            code: str = "pipeline_failed",
            retryable: bool = False,
            details: dict[str, Any] | None = None,
        ) -> None:
            super().__init__(message)
            self.message = message
            self.code = code
            self.retryable = retryable
            self.details = details or {}

    @dataclass(slots=True)
    class IngestionRequest:
        paper_id: uuid.UUID
        document_id: uuid.UUID
        external_id: str
        pdf_url: str
        title: str
        authors: list[Any]
        data_dir: str
        deadline_seconds: float
        cancel_event: threading.Event | None = field(default=None, repr=False)

        @property
        def cancelled(self) -> bool:
            return self.cancel_event is not None and self.cancel_event.is_set()

        def raise_if_cancelled(self) -> None:
            if self.cancelled:
                raise IngestionError(
                    "Ingestion was cancelled.",
                    code="ingestion_cancelled",
                    retryable=True,
                )

    @dataclass(slots=True)
    class ChunkDraft:
        chunk_index: int
        text: str
        embedding: list[float]
        section_path: str | None = None
        section_level: int | None = None
        page_start: int | None = None
        page_end: int | None = None
        char_start: int | None = None
        char_end: int | None = None
        token_count: int | None = None
        quality_flags: dict[str, Any] | None = None
        metadata: dict[str, Any] | None = None

    @dataclass(slots=True)
    class IngestionResult:
        storage_path: str
        content_hash: str
        chunks: list[ChunkDraft]
        embedding_model: str
        embedding_revision: str
        embedding_dim: int
        embedding_normalized: bool
        index_version: str
        chunking_version: str
        page_count: int | None = None
        references: list[Any] = field(default_factory=list)
        warnings: list[str] = field(default_factory=list)
        processing_time_ms: int | None = None
        parser_name: str | None = None
        parser_version: str | None = None


__all__ = [
    "CONTRACT_SOURCE",
    "ChunkDraft",
    "IngestionError",
    "IngestionRequest",
    "IngestionResult",
]
