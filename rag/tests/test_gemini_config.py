"""Gemini credential handling in the provider layer (no live LLM calls)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import httpx
import pytest
from app.interfaces import ANSWER_SCHEMA, GenerationError
from pydantic import SecretStr

from rag.generation import GeminiLLMProvider, MockLLMProvider
from rag.services import build_generator


@pytest.mark.parametrize("key", ["", "   ", None])
def test_gemini_provider_rejects_missing_key(key):
    with pytest.raises(GenerationError) as excinfo:
        GeminiLLMProvider(key)
    assert excinfo.value.code == "provider_not_configured"
    assert excinfo.value.retryable is False
    assert "GEMINI_API_KEY" in excinfo.value.message


def test_gemini_provider_accepts_secret_str_and_masks_it():
    provider = GeminiLLMProvider(SecretStr("top-secret"))
    assert provider.api_key == "top-secret"
    assert "top-secret" not in repr(provider)
    assert "top-secret" not in repr(list(vars(provider).values()))


def test_from_settings_ignores_process_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-environment-only")
    with pytest.raises(GenerationError) as excinfo:
        GeminiLLMProvider.from_settings(
            SimpleNamespace(llm_model="gemini-x", gemini_api_key=None)
        )
    assert excinfo.value.code == "provider_not_configured"
    assert "from-environment-only" not in str(excinfo.value.details)


def test_from_settings_accepts_secret_str_settings():
    provider = GeminiLLMProvider.from_settings(
        SimpleNamespace(
            llm_model="gemini-x", gemini_api_key=SecretStr("settings-secret")
        )
    )
    assert provider.api_key == "settings-secret"


def test_build_generator_missing_key_is_unavailable_never_mock(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-environment-only")
    settings = SimpleNamespace(
        llm_provider="gemini", llm_model="gemini-x", gemini_api_key=None
    )
    generator = build_generator(settings)
    assert generator.provider_name == "unavailable"
    assert not isinstance(generator, MockLLMProvider)
    with pytest.raises(Exception) as excinfo:  # ServiceUnavailableError (503)
        generator.generate_structured("prompt", ANSWER_SCHEMA)
    assert "GEMINI_API_KEY" in str(excinfo.value)


def test_build_generator_with_settings_key_builds_gemini():
    settings = SimpleNamespace(
        llm_provider="gemini",
        llm_model="gemini-x",
        gemini_api_key=SecretStr("settings-secret"),
    )
    generator = build_generator(settings)
    assert isinstance(generator, GeminiLLMProvider)
    assert "settings-secret" not in repr(generator)


def test_build_generator_mock_only_when_explicit():
    settings = SimpleNamespace(llm_provider="mock", llm_model="x", gemini_api_key=None)
    assert isinstance(build_generator(settings), MockLLMProvider)


def test_upstream_error_body_is_redacted(caplog):
    secret = "leaked-secret-123"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": 400, "message": f"bad key {secret} rejected"}},
        )

    provider = GeminiLLMProvider(secret, transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.ERROR, logger="trail.rag.generation"):
        with pytest.raises(GenerationError) as excinfo:
            provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert secret not in str(excinfo.value.details)
    assert secret not in caplog.text
    assert "[redacted]" in str(excinfo.value.details)
