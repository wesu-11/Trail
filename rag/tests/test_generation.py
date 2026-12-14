from __future__ import annotations

import json
import logging
import uuid
from types import SimpleNamespace

import httpx
import pytest
from app.interfaces import ANSWER_SCHEMA, GenerationError

from rag.generation import (
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_MODEL,
    GEMINI_API_KEY_ENV,
    GeminiLLMProvider,
    MockLLMProvider,
    generate_content_url,
    normalize_model_name,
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


def test_gemini_from_settings_reads_settings_not_environment(monkeypatch):
    # Even with a different value in the process environment, the provider
    # must use the key carried by backend settings -- generation never reads
    # os.environ directly.
    monkeypatch.setenv(GEMINI_API_KEY_ENV, "environment-key-must-be-ignored")
    provider = GeminiLLMProvider.from_settings(
        SimpleNamespace(llm_model="gemini-x", gemini_api_key="settings-key")
    )
    assert provider.api_key == "settings-key"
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


# -- endpoint construction and model selection -----------------------------


def test_base_url_is_the_v1beta_gemini_api():
    assert DEFAULT_GEMINI_BASE_URL == (
        "https://generativelanguage.googleapis.com/v1beta"
    )


def test_default_model_is_a_real_model_id():
    assert DEFAULT_MODEL != "gemini"
    assert "/" not in DEFAULT_MODEL
    assert DEFAULT_MODEL.startswith("gemini-")


def test_generate_content_url_construction():
    assert generate_content_url(
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-3.5-flash-lite",
    ) == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:generateContent"
    )


def test_generate_content_url_normalizes_base_and_model():
    url = generate_content_url("https://host/v1beta/", "models/gemini-x")
    assert url == "https://host/v1beta/models/gemini-x:generateContent"
    assert "models/models/" not in url


def test_generate_content_url_requires_a_model():
    from app.interfaces import GenerationError

    with pytest.raises(GenerationError) as excinfo:
        generate_content_url("https://host/v1beta", "models/")
    assert excinfo.value.code == "provider_not_configured"


def test_normalize_model_name():
    assert normalize_model_name("gemini-x") == "gemini-x"
    assert normalize_model_name("models/gemini-x") == "gemini-x"
    assert normalize_model_name("models/models/gemini-x") == "gemini-x"
    assert normalize_model_name("  ") == ""


def test_request_path_has_no_double_models_prefix():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _gemini_response({"text": json.dumps(valid_output(CHUNK_ID))})

    _gemini(handler, model="models/gemini-test").generate_structured(
        "prompt", ANSWER_SCHEMA
    )
    assert seen[0].url.path == "/v1beta/models/gemini-test:generateContent"


def test_from_settings_uses_and_normalizes_configured_model():
    provider = GeminiLLMProvider.from_settings(
        SimpleNamespace(
            llm_model="models/gemini-3.5-flash-lite", gemini_api_key="settings-key"
        )
    )
    assert provider.model_name == "gemini-3.5-flash-lite"


def test_from_settings_defaults_when_model_is_empty():
    provider = GeminiLLMProvider.from_settings(
        SimpleNamespace(llm_model="", gemini_api_key="settings-key")
    )
    assert provider.model_name == DEFAULT_MODEL


# -- provider error handling ----------------------------------------------


def test_gemini_404_preserves_google_error_body(caplog):
    body = {
        "error": {
            "code": 404,
            "message": "models/gemini:generateContent is not found",
            "status": "NOT_FOUND",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json=body)

    with caplog.at_level(logging.ERROR, logger="trail.rag.generation"):
        with pytest.raises(GenerationError) as excinfo:
            _gemini(handler, key="secret-key").generate_structured(
                "prompt", ANSWER_SCHEMA
            )

    error = excinfo.value
    assert error.code == "provider_error"
    assert error.retryable is False
    assert error.details["status"] == 404
    assert error.details["error_status"] == "NOT_FOUND"
    assert "not found" in error.details["error_message"]
    # Google's error is logged and preserved, but the key never leaks.
    assert "NOT_FOUND" in caplog.text
    assert "secret-key" not in caplog.text
    assert "secret-key" not in str(error.details)


def test_gemini_404_is_not_retried():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(404, json={"error": {"code": 404}})

    with pytest.raises(GenerationError):
        _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert calls["count"] == 1


def test_gemini_server_error_preserves_body_and_is_retried():
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(
                503,
                json={"error": {"code": 503, "status": "UNAVAILABLE"}},
            )
        return _gemini_response({"text": json.dumps(valid_output(CHUNK_ID))})

    result = _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2


def test_gemini_non_json_error_body_is_preserved():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="upstream proxy said no")

    with pytest.raises(GenerationError) as excinfo:
        _gemini(handler).generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.details["status"] == 400
    assert "upstream proxy said no" in excinfo.value.details["body"]
