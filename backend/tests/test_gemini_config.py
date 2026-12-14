"""Missing-credential behaviour: degraded readiness, clear errors, no mock.

These tests never require a real Gemini key or a live LLM call.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The RAG package lives at the repository root, beside ``backend/``; backend
# test runs only put ``backend/`` on sys.path, so add the root explicitly.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.errors import ServiceUnavailableError  # noqa: E402
from app.interfaces import AppServices, RagServices  # noqa: E402
from app.main import create_app  # noqa: E402


def _settings_without_key(**kwargs) -> Settings:
    return Settings(
        database_url="sqlite://",
        rag_services_factory="",
        llm_provider="gemini",
        gemini_api_key=None,
        **kwargs,
    )


def test_build_generator_without_key_is_unavailable_not_mock() -> None:
    from rag.generation import MockLLMProvider
    from rag.services import build_generator

    generator = build_generator(_settings_without_key())

    assert generator.provider_name == "unavailable"
    assert not isinstance(generator, MockLLMProvider)
    with pytest.raises(ServiceUnavailableError) as excinfo:
        generator.generate_structured("prompt", {})
    assert excinfo.value.status_code == 503
    assert "GEMINI_API_KEY" in excinfo.value.message
    assert excinfo.value.details["missing"] == "GEMINI_API_KEY"


def test_build_generator_with_key_is_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    # The process environment must be irrelevant: settings carry the key.
    monkeypatch.setenv("GEMINI_API_KEY", "environment-value-must-be-ignored")
    from rag.generation import GeminiLLMProvider
    from rag.services import build_generator

    generator = build_generator(
        Settings(llm_provider="gemini", gemini_api_key="settings-secret")
    )
    assert isinstance(generator, GeminiLLMProvider)
    assert generator.api_key == "settings-secret"
    assert "settings-secret" not in repr(generator)
    assert "settings-secret" not in repr(vars(generator).values())


def test_build_generator_mock_only_when_explicitly_selected() -> None:
    from rag.generation import MockLLMProvider
    from rag.services import build_generator

    generator = build_generator(Settings(llm_provider="mock", gemini_api_key=None))
    assert isinstance(generator, MockLLMProvider)


def test_health_rag_degraded_when_gemini_key_missing(bundle) -> None:
    from rag.services import build_generator

    settings = _settings_without_key()
    services = AppServices(
        discovery=bundle.discovery,
        rag=RagServices(
            ingestion=bundle.ingestion,
            retriever=bundle.retriever,
            context_builder=bundle.context_builder,
            generator=build_generator(settings),
            validator=bundle.validator,
        ),
    )
    application = create_app(
        settings=settings, services=services, session_factory=lambda: None
    )
    with TestClient(application) as client:
        liveness = client.get("/api/v1/health")
        readiness = client.get("/api/v1/health/rag")

    assert liveness.status_code == 200
    assert readiness.status_code == 503
    body = readiness.json()
    assert body["status"] == "degraded"
    assert body["services"]["generator"] == "unavailable"
    assert body["services"]["retriever"] == "ok"


def test_ask_with_unavailable_generator_is_503_not_mock_answer(
    client, bundle, ready_paper
) -> None:
    from app.providers import UnavailableGenerator

    # The app captured the FakeGenerator instance; make it fail the way an
    # unavailable (missing-credential) generator does.
    _ = UnavailableGenerator  # exercised directly in the tests above
    bundle.generator.error = ServiceUnavailableError(
        "Gemini generation is unavailable: GEMINI_API_KEY is not set "
        "in backend settings.",
        details={"missing": "GEMINI_API_KEY"},
    )
    response = client.post(
        "/api/v1/ask",
        json={"paper_id": ready_paper["paper_id"], "question": "What dropout?"},
    )
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["error"]["message"]
    assert "dropout rate of 0.5" not in response.text
