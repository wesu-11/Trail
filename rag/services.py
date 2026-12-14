"""Composition root for the RAG services.

The backend loads this module through ``RAG_SERVICES_FACTORY`` (default
``rag.services:build_services``) and expects a ``RagServices`` bundle with
``ingestion``, ``retriever``, ``context_builder``, ``generator`` and
``validator``.  This module wires the real implementations together; it does
not add another orchestrator -- ``QAService`` and ``SearchService`` in the
backend keep owning the request flow and persistence.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from app.interfaces import RagServices
from sqlalchemy.orm import Session

from rag.context import TrailContextBuilder
from rag.embeddings import MiniLMEmbedder
from rag.generation import (
    GEMINI_API_KEY_ENV,
    GeminiLLMProvider,
    MockLLMProvider,
)
from rag.ingestion.factory import build_pipeline
from rag.retrieval import PgVectorRetriever
from rag.validation import TrailCitationValidator

logger = logging.getLogger("trail.rag.services")

SessionFactory = Callable[[], Session]


def build_generator(settings: Any):
    provider = str(getattr(settings, "llm_provider", "gemini")).strip().lower()
    if provider == "mock":
        return MockLLMProvider()
    if provider == "gemini":
        if os.environ.get(GEMINI_API_KEY_ENV, "").strip():
            return GeminiLLMProvider.from_settings(settings)
        logger.warning(
            "Gemini is selected but %s is not set; generation is unavailable.",
            GEMINI_API_KEY_ENV,
        )
    from app.providers import UnavailableGenerator

    return UnavailableGenerator()


def build_services(
    settings: Any,
    *,
    session_factory: SessionFactory | None = None,
    embedder: Any | None = None,
    generator: Any | None = None,
) -> RagServices:
    """Build the RAG service bundle.

    ``session_factory``, ``embedder`` and ``generator`` are injectable so tests
    can bind the retriever to the application's own SQLite session and use
    deterministic fakes without touching the production defaults.
    """

    embedder = embedder or MiniLMEmbedder.from_settings(settings)
    if session_factory is None:
        from app.db import create_engine_and_session_factory

        _, session_factory = create_engine_and_session_factory(settings.database_url)

    return RagServices(
        ingestion=build_pipeline(settings, embedder=embedder),
        retriever=PgVectorRetriever(
            embedder=embedder,
            session_factory=session_factory,
        ),
        context_builder=TrailContextBuilder(),
        generator=generator or build_generator(settings),
        validator=TrailCitationValidator(),
    )


__all__ = ["build_generator", "build_services"]
