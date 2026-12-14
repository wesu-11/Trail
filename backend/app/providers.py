from __future__ import annotations

import importlib
import logging
from typing import Any

from app.config import Settings
from app.discovery import ArxivDiscoveryProvider
from app.errors import ServiceUnavailableError
from app.interfaces import (
    AppServices,
    ContextBundle,
    IngestionRequest,
    IngestionResult,
    RagServices,
    RetrievedChunk,
    ValidationResult,
)

logger = logging.getLogger("trail.providers")


def _unavailable(name: str) -> ServiceUnavailableError:
    return ServiceUnavailableError(
        f"{name} is not configured. Provide a RAG implementation via "
        "RAG_SERVICES_FACTORY.",
        details={"component": name},
    )


class UnavailableIngestion:
    def process(self, request: IngestionRequest) -> IngestionResult:
        raise _unavailable("ingestion")


class UnavailableRetriever:
    def retrieve(
        self,
        question: str,
        paper_ids: list,
        limit: int,
        index_version: str,
    ) -> list[RetrievedChunk]:
        raise _unavailable("retriever")


class UnavailableContextBuilder:
    def build(
        self,
        chunks: list[RetrievedChunk],
        question: str,
        *,
        token_budget: int = 6000,
        max_chunks: int = 8,
    ) -> ContextBundle:
        raise _unavailable("context_builder")


class UnavailableGenerator:
    """Generator placeholder that fails clearly instead of faking an answer.

    ``reason``/``details`` let a composition root say *why* generation is
    unavailable (e.g. ``GEMINI_API_KEY`` is not set) without ever including a
    secret value.  ``service_availability`` identifies this type as
    ``"unavailable"`` so ``/health/rag`` reports degraded readiness.
    """

    provider_name = "unavailable"
    model_name = "unavailable"

    def __init__(
        self,
        reason: str | None = None,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.reason = reason
        self.details = dict(details or {})

    def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        if self.reason:
            raise ServiceUnavailableError(
                self.reason,
                details={"component": "generator", **self.details},
            )
        raise _unavailable("generator")


class UnavailableValidator:
    def validate(
        self,
        model_output: dict[str, Any],
        retrieved_chunks: list[RetrievedChunk],
    ) -> ValidationResult:
        raise _unavailable("validator")


def unavailable_rag_services() -> RagServices:
    return RagServices(
        ingestion=UnavailableIngestion(),
        retriever=UnavailableRetriever(),
        context_builder=UnavailableContextBuilder(),
        generator=UnavailableGenerator(),
        validator=UnavailableValidator(),
    )


def load_rag_services(settings: Settings) -> RagServices:
    path = settings.rag_services_factory.strip()
    if not path:
        logger.warning("RAG services are unavailable: RAG_SERVICES_FACTORY is empty.")
        return unavailable_rag_services()
    module_name, separator, attribute = path.partition(":")
    if not separator:
        logger.warning(
            "RAG services are unavailable: factory %r must use "
            "'module:attribute' syntax.",
            path,
        )
        return unavailable_rag_services()
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        logger.warning(
            "RAG services are unavailable: cannot import module %r.",
            module_name,
            exc_info=True,
        )
        return unavailable_rag_services()
    factory = getattr(module, attribute, None)
    if not callable(factory):
        logger.warning(
            "RAG services are unavailable: %r has no callable %r.",
            module_name,
            attribute,
        )
        return unavailable_rag_services()
    produced = factory(settings)
    if isinstance(produced, RagServices):
        return produced
    try:
        return RagServices(
            ingestion=produced.ingestion,
            retriever=produced.retriever,
            context_builder=produced.context_builder,
            generator=produced.generator,
            validator=produced.validator,
        )
    except AttributeError as exc:
        raise RuntimeError(
            "RAG services factory must return RagServices or an object with "
            "ingestion, retriever, context_builder, generator, and validator."
        ) from exc


def build_app_services(settings: Settings) -> AppServices:
    discovery = ArxivDiscoveryProvider(
        settings.arxiv_base_url,
        timeout_seconds=settings.arxiv_timeout_seconds,
        connect_timeout_seconds=settings.arxiv_connect_timeout_seconds,
        max_retries=settings.arxiv_max_retries,
        user_agent=settings.arxiv_user_agent,
        min_request_interval_seconds=settings.arxiv_min_request_interval_seconds,
    )
    return AppServices(discovery=discovery, rag=load_rag_services(settings))


__all__ = [
    "UnavailableContextBuilder",
    "UnavailableGenerator",
    "UnavailableIngestion",
    "UnavailableRetriever",
    "UnavailableValidator",
    "build_app_services",
    "load_rag_services",
    "service_availability",
    "unavailable_rag_services",
]


def service_availability(services: AppServices) -> dict[str, str]:
    components = {
        "discovery": services.discovery,
        "ingestion": services.rag.ingestion,
        "retriever": services.rag.retriever,
        "context_builder": services.rag.context_builder,
        "generator": services.rag.generator,
        "validator": services.rag.validator,
    }
    unavailable_types = (
        UnavailableIngestion,
        UnavailableRetriever,
        UnavailableContextBuilder,
        UnavailableGenerator,
        UnavailableValidator,
    )
    return {
        name: "unavailable" if isinstance(component, unavailable_types) else "ok"
        for name, component in components.items()
    }
