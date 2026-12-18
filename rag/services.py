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
    """Build the generator from backend *settings* only.

    ``gemini`` + a configured ``gemini_api_key`` -> ``GeminiLLMProvider``.
    ``gemini`` without a key -> ``UnavailableGenerator`` (clear 503/degraded
    readiness, never a silent mock fallback).  ``mock`` is honored only when
    explicitly selected via ``LLM_PROVIDER=mock`` (test/dev injection), and
    callers/tests can still inject any fake via ``build_services(generator=...)``.
    The key is read from settings, never from the process environment, and never logged.
    """

    provider = (
        str(getattr(settings, "llm_provider", "gemini") or "gemini").strip().lower()
    )
    if provider == "mock":
        return MockLLMProvider()
    if provider == "gemini":
        try:
            return GeminiLLMProvider.from_settings(settings)
        except Exception as exc:  # noqa: BLE001 - missing key must degrade, not crash boot
            from app.interfaces import GenerationError

            if not isinstance(exc, GenerationError):
                raise
            logger.warning(
                "Gemini generation is unavailable (%s); %s is not configured "
                "in backend settings.",
                exc.code,
                GEMINI_API_KEY_ENV,
            )
            from app.providers import UnavailableGenerator

            return UnavailableGenerator(
                "Gemini generation is unavailable: GEMINI_API_KEY is not set "
                "in backend settings.",
                details={
                    "provider": "gemini",
                    "missing": GEMINI_API_KEY_ENV,
                    "code": "provider_not_configured",
                },
            )
    from app.providers import UnavailableGenerator

    return UnavailableGenerator(
        f"LLM provider {provider!r} is not supported.",
        details={"provider": provider, "code": "provider_not_configured"},
    )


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
    # Paths and model identity only — never secrets or settings values.
    logger.info(
        "Embedding model configured: model=%s revision=%s resolved_cache_dir=%r "
        "data_dir=%r warm_up=%s",
        getattr(embedder, "model_name", None),
        getattr(embedder, "revision", None),
        getattr(embedder, "cache_dir", None),
        getattr(settings, "data_dir", None),
        getattr(settings, "embedding_warm_up", True),
    )
    if session_factory is None:
        from app.db import create_engine_and_session_factory

        _, session_factory = create_engine_and_session_factory(settings.database_url)

    # Budget the prompt with the real tokenizer when the embedder exposes one
    # (exact, injection-safe, no extra dependency); else keep the documented
    # approximation.  The counter only measures text -- it never truncates.
    token_counter = getattr(embedder, "count_input_tokens", None)
    context_builder = (
        TrailContextBuilder(token_counter=token_counter)
        if callable(token_counter)
        else TrailContextBuilder()
    )
    return RagServices(
        ingestion=build_pipeline(settings, embedder=embedder),
        retriever=PgVectorRetriever(
            embedder=embedder,
            session_factory=session_factory,
        ),
        context_builder=context_builder,
        generator=generator or build_generator(settings),
        validator=TrailCitationValidator(),
    )


__all__ = ["build_generator", "build_services"]
