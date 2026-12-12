"""Shared ingestion contracts.

The canonical definitions live in ``backend/app/interfaces.py``.  The backend
depends on the ``rag`` package, so ``rag`` must not define a parallel copy of the
contract: doing so silently drifts.  This module therefore imports the backend
contract directly and fails loudly when the backend package is not importable.

In the monorepo the backend package is on the path (``backend/app``); a standalone
rag checkout must add it explicitly, for example
``PYTHONPATH=../backend python -m pytest``.
"""

from __future__ import annotations

from app.interfaces import (
    ChunkDraft,
    IngestionError,
    IngestionRequest,
    IngestionResult,
)

CONTRACT_SOURCE = "backend"

__all__ = [
    "CONTRACT_SOURCE",
    "ChunkDraft",
    "IngestionError",
    "IngestionRequest",
    "IngestionResult",
]
