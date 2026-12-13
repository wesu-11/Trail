from __future__ import annotations

import json
import uuid

import httpx
import pytest
from app.interfaces import ANSWER_SCHEMA, GenerationError

from rag.generation import (
    GEMINI_API_KEY_ENV,
    GeminiLLMProvider,
    MockLLMProvider,
    validate_model_output,
)
from rag.tests.helpers import valid_output

CHUNK_ID = uuid.uuid4()


def _gemini_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={"candidates": [{"content": {"parts": [{"text": payload["text"]}]}}]},
    )


def _gemini(handler, *, key="test-key", model="gemini-test"):
    return GeminiLLMProvider(
        key,
        model=model,
        transport=httpx.MockTransport(handler),
    )


# -- schema validation ----------------------------------------------------


def test_valid_output_passes():
    output = valid_output(CHUNK_ID)
    assert validate_model_output(output, ANSWER_SCHEMA) == output


def test_insufficient_output_passes():
    output = {
        "answer": "",
        "claims": [],
        "insufficient_evidence": True,
        "reason": "not in paper",
    }
    assert validate_model_output(output, ANSWER_SCHEMA) == output


def test_missing_field_is_rejected():
    output = valid_output(CHUNK_ID)
    del output["reason"]
    with pytest.raises(GenerationError) as excinfo:
        validate_model_output(output, ANSWER_SCHEMA)
    assert excinfo.value.code == "invalid_model_output"


def test_extra_field_is_rejected():
    output = valid_output(CHUNK_ID)
    output["page"] = 4
    with pytest.raises(GenerationError) as excinfo:
        validate_model_output(output, ANSWER_SCHEMA)
    assert "page" in excinfo.value.details["unexpected"]


def test_wrong_field_type_is_rejected():
    output = valid_output(CHUNK_ID)
    output["insufficient_evidence"] = "no"
    with pytest.raises(GenerationError):
        validate_model_output(output, ANSWER_SCHEMA)


def test_claim_extra_field_is_rejected():
    output = valid_output(CHUNK_ID)
    output["claims"][0]["page"] = 4
    with pytest.raises(GenerationError):
        validate_model_output(output, ANSWER_SCHEMA)


def test_claim_missing_field_is_rejected():
    output = valid_output(CHUNK_ID)
    del output["claims"][0]["quote"]
    with pytest.raises(GenerationError):
        validate_model_output(output, ANSWER_SCHEMA)


def test_non_dict_output_is_rejected():
    with pytest.raises(GenerationError):
        validate_model_output(["not", "a", "dict"], ANSWER_SCHEMA)


# -- mock provider --------------------------------------------------------


def test_mock_provider_returns_configured_output():
    provider = MockLLMProvider(valid_output(CHUNK_ID))
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"][0]["chunk_id"] == str(CHUNK_ID)
    assert provider.calls[0]["prompt"] == "prompt"


def test_mock_provider_defaults_to_insufficient():
    result = MockLLMProvider().generate_structured("prompt", ANSWER_SCHEMA)
    assert result["insufficient_evidence"] is True
    assert result["claims"] == []


def test_mock_provider_invalid_output_raises():
    provider = MockLLMProvider({"answer": "x"})
    with pytest.raises(GenerationError):
        provider.generate_structured("prompt", ANSWER_SCHEMA)


def test_mock_provider_error_propagates():
    provider = MockLLMProvider(error=GenerationError("down", code="provider_error"))
    with pytest.raises(GenerationError):
        provider.generate_structured("prompt", ANSWER_SCHEMA)


# -- gemini adapter -------------------------------------------------------


def test_gemini_requires_api_key():
    with pytest.raises(GenerationError) as excinfo:
        GeminiLLMProvider("")
    assert excinfo.value.code == "provider_not_configured"


def test_gemini_from_settings_reads_environment(monkeypatch):
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "env-key")
    provider = GeminiLLMProvider.from_settings(
        type("S", (), {"llm_model": "gemini-x"})()
    )
    assert provider.api_key == "env-key"
    assert provider.model_name == "gemini-x"


def test_gemini_parses_valid_structured_response():
    payload = {"text": json.dumps(valid_output(CHUNK_ID))}
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _gemini_response(payload)

    result = _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"][0]["chunk_id"] == str(CHUNK_ID)
    assert len(requests) == 1
    assert "key=" not in str(requests[0].url)
    assert "test-key" not in str(requests[0].url)
    assert requests[0].headers["x-goog-api-key"] == "test-key"
    assert requests[0].url.path.endswith("models/gemini-test:generateContent")


def test_gemini_retries_once_on_invalid_json():
    payloads = [{"text": "not json"}, {"text": json.dumps(valid_output(CHUNK_ID))}]
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = payloads[calls["count"]]
        calls["count"] += 1
        return _gemini_response(payload)

    result = _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2


def test_gemini_gives_up_after_one_retry():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return _gemini_response({"text": "still not json"})

    with pytest.raises(GenerationError) as excinfo:
        _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "invalid_model_output"
    assert calls["count"] == 2


def test_gemini_retries_server_errors():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(500, json={"error": "boom"})
        return _gemini_response({"text": json.dumps(valid_output(CHUNK_ID))})

    result = _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2


def test_gemini_does_not_retry_client_errors():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(400, json={"error": "bad request"})

    with pytest.raises(GenerationError):
        _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert calls["count"] == 1


def test_gemini_malformed_response_shape_is_retried_then_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    with pytest.raises(GenerationError):
        _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
