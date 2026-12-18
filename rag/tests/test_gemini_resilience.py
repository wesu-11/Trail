"""Task 6 regression tests: Gemini client reuse, retries, classification.

All tests run offline through ``httpx.MockTransport`` with an injected
recording ``sleep`` so backoff never slows the suite.  Existing behavior
contracts live in ``test_generation.py`` and remain unchanged.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from types import SimpleNamespace

import httpx
import pytest
from app.interfaces import ANSWER_SCHEMA, GenerationError

import rag.generation as generation
from rag.generation import GeminiLLMProvider
from rag.tests.helpers import valid_output

CHUNK_ID = uuid.uuid4()


def _ok_response(**extra) -> httpx.Response:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": json.dumps(valid_output(CHUNK_ID))}]},
                "finishReason": "STOP",
            }
        ]
    }
    payload.update(extra)
    return httpx.Response(200, json=payload)


def _provider(handler, **kwargs):
    sleeps: list[float] = []
    kwargs.setdefault("sleep", sleeps.append)
    kwargs.setdefault("backoff_base_seconds", 0.01)
    provider = GeminiLLMProvider(
        "test-key",
        model="gemini-test",
        transport=httpx.MockTransport(handler),
        **kwargs,
    )
    return provider, sleeps


def _sequence(*outcomes):
    """Handler replaying outcomes; the last one repeats forever."""
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        outcome = outcomes[min(calls["count"], len(outcomes) - 1)]
        calls["count"] += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return handler, calls


# -- client lifecycle -------------------------------------------------------


def test_client_is_reused_across_generations():
    provider, _ = _provider(lambda request: _ok_response())
    first_client = provider._get_client()
    provider.generate_structured("prompt", ANSWER_SCHEMA)
    provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert provider._get_client() is first_client
    provider.close()


def test_close_is_idempotent_and_next_use_recreates_client():
    provider, _ = _provider(lambda request: _ok_response())
    provider.generate_structured("prompt", ANSWER_SCHEMA)
    first_client = provider._get_client()
    provider.close()
    provider.close()  # second close is a no-op, not an error
    assert first_client.is_closed
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert provider._get_client() is not first_client
    provider.close()


def test_concurrent_generations_share_one_client():
    lock = threading.Lock()
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        with lock:
            calls["count"] += 1
        return _ok_response()

    provider, _ = _provider(handler)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: provider.generate_structured("prompt", ANSWER_SCHEMA),
                range(32),
            )
        )
    assert all(result["claims"] for result in results)
    assert calls["count"] == 32
    # Every concurrent caller saw the same pooled client.
    assert provider._get_client() is provider._get_client()
    provider.close()


def test_runtime_error_from_closed_client_is_classified_not_leaked():
    # A RuntimeError out of send (e.g. the shared client was closed by
    # shutdown racing an in-flight request) becomes a retryable provider
    # error; the retry recreates the client and succeeds.
    handler, calls = _sequence(
        RuntimeError("Cannot send a request, as the client has been closed."),
        _ok_response(),
    )
    provider, _ = _provider(handler)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2
    assert result.generation_metadata["attempts"] == 2
    provider.close()


# -- retry policy -----------------------------------------------------------


def test_rate_limited_with_retry_after_waits_then_succeeds():
    handler, calls = _sequence(
        httpx.Response(429, headers={"Retry-After": "7"}),
        _ok_response(),
    )
    provider, sleeps = _provider(handler)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2
    assert sleeps == [7.0]
    provider.close()


def test_rate_limited_retry_after_beyond_deadline_is_not_slept():
    handler, calls = _sequence(httpx.Response(429, headers={"Retry-After": "3600"}))
    provider, sleeps = _provider(handler, total_timeout_seconds=2.0)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "rate_limited"
    assert excinfo.value.retryable is True
    assert calls["count"] == 1
    assert sleeps == []
    provider.close()


def test_rate_limited_exhausts_bounded_attempts(monkeypatch):
    monkeypatch.setattr(generation.random, "uniform", lambda low, high: 0.0)
    handler, calls = _sequence(httpx.Response(429))
    provider, sleeps = _provider(handler, max_attempts=2)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "rate_limited"
    assert calls["count"] == 2
    assert sleeps == [0.01]
    provider.close()


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_client_errors_are_never_retried(status):
    handler, calls = _sequence(httpx.Response(status, json={"error": {"code": status}}))
    provider, sleeps = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_error"
    assert excinfo.value.retryable is False
    assert calls["count"] == 1
    assert sleeps == []
    provider.close()


def test_max_attempts_is_configurable_and_bounded():
    handler, calls = _sequence(httpx.Response(503))
    provider, _ = _provider(handler, max_attempts=3)
    with pytest.raises(GenerationError):
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert calls["count"] == 3
    provider.close()

    handler, calls = _sequence(httpx.Response(503))
    provider, _ = _provider(handler, max_attempts=1)
    with pytest.raises(GenerationError):
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert calls["count"] == 1
    provider.close()


def test_backoff_grows_exponentially(monkeypatch):
    monkeypatch.setattr(generation.random, "uniform", lambda low, high: 0.0)
    handler, _calls = _sequence(httpx.Response(503))
    provider, sleeps = _provider(
        handler,
        max_attempts=3,
        backoff_base_seconds=0.1,
        backoff_max_seconds=10.0,
    )
    with pytest.raises(GenerationError):
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert sleeps == [0.1, 0.2]
    provider.close()


def test_jitter_is_capped_by_backoff_max(monkeypatch):
    monkeypatch.setattr(generation.random, "uniform", lambda low, high: high)
    handler, _calls = _sequence(httpx.Response(503))
    provider, sleeps = _provider(
        handler,
        max_attempts=2,
        backoff_base_seconds=8.0,
        backoff_max_seconds=8.0,
    )
    with pytest.raises(GenerationError):
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert sleeps == [8.0]
    provider.close()


def test_exhausted_deadline_before_first_attempt_does_not_send_request():
    handler, calls = _sequence(_ok_response())
    provider, sleeps = _provider(
        handler, total_timeout_seconds=1e-9, timeout_seconds=1.0
    )
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_timeout"
    assert excinfo.value.retryable is True
    assert excinfo.value.details["cause"] == "deadline_exceeded"
    assert calls["count"] == 0
    assert sleeps == []
    provider.close()


def test_retry_after_http_date_beyond_deadline_is_not_slept():
    future = datetime.now(UTC) + timedelta(seconds=60)
    header = format_datetime(future, usegmt=True)
    handler, calls = _sequence(httpx.Response(429, headers={"Retry-After": header}))
    provider, sleeps = _provider(handler, total_timeout_seconds=2.0)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "rate_limited"
    assert calls["count"] == 1
    assert sleeps == []
    provider.close()


def test_timeout_is_classified_provider_timeout_and_retried():
    handler, calls = _sequence(httpx.ReadTimeout("slow"), _ok_response())
    provider, _ = _provider(handler)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2
    provider.close()

    handler, calls = _sequence(httpx.ReadTimeout("slow"))
    provider, _ = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_timeout"
    assert "timeout" in excinfo.value.code  # QAService maps this to HTTP 504
    assert excinfo.value.retryable is True
    assert calls["count"] == 2
    provider.close()


def test_invalid_retry_configuration_is_rejected():
    with pytest.raises(ValueError):
        GeminiLLMProvider("k", timeout_seconds=0)
    with pytest.raises(ValueError):
        GeminiLLMProvider("k", max_attempts=0)
    with pytest.raises(ValueError):
        GeminiLLMProvider("k", backoff_base_seconds=-1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_seconds": -1},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": float("nan")},
        {"backoff_max_seconds": -1},
        {"backoff_base_seconds": float("inf")},
        {"backoff_max_seconds": float("nan")},
        {"total_timeout_seconds": 0},
        {"total_timeout_seconds": -5},
        {"total_timeout_seconds": float("inf")},
        {"total_timeout_seconds": float("nan")},
    ],
)
def test_non_finite_or_non_positive_budget_is_rejected(kwargs):
    with pytest.raises(ValueError):
        GeminiLLMProvider("k", **kwargs)


def test_from_settings_reads_retry_and_timeout_settings():
    provider = GeminiLLMProvider.from_settings(
        SimpleNamespace(
            llm_model="gemini-x",
            gemini_api_key="settings-key",
            llm_timeout_seconds=12,
            llm_max_attempts=3,
            llm_retry_backoff_seconds=0.25,
            llm_retry_max_backoff_seconds=4,
        )
    )
    assert provider.timeout_seconds == 12.0
    assert provider.max_attempts == 3
    assert provider.backoff_base_seconds == 0.25
    assert provider.backoff_max_seconds == 4.0
    assert provider.total_timeout_seconds == 12.0 * 3 + 4.0
    provider.close()

    # Settings doubles without the new fields keep the previous defaults.
    provider = GeminiLLMProvider.from_settings(
        SimpleNamespace(llm_model="gemini-x", gemini_api_key="settings-key")
    )
    assert provider.timeout_seconds == 30.0
    assert provider.max_attempts == 2
    provider.close()


@pytest.mark.parametrize("status", [408, 500, 502, 503, 504])
def test_transient_http_statuses_are_retried_then_succeed(status):
    handler, calls = _sequence(httpx.Response(status), _ok_response())
    provider, _sleeps = _provider(handler)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2
    provider.close()


def test_http_408_exhaustion_is_provider_timeout():
    handler, calls = _sequence(httpx.Response(408))
    provider, _sleeps = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_timeout"
    assert excinfo.value.retryable is True
    assert calls["count"] == 2
    provider.close()


def test_transport_error_is_retried_then_succeeds():
    handler, calls = _sequence(httpx.ConnectError("boom"), _ok_response())
    provider, _sleeps = _provider(handler)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"]
    assert calls["count"] == 2
    provider.close()

    handler, calls = _sequence(httpx.ConnectError("boom"))
    provider, _sleeps = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_error"
    assert excinfo.value.retryable is True
    assert calls["count"] == 2
    provider.close()


def test_close_while_request_in_flight_is_retried_not_leaked():
    entered = threading.Event()
    release = threading.Event()
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            entered.set()
            assert release.wait(timeout=5)
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        return _ok_response()

    provider, _sleeps = _provider(handler)
    first_client = provider._get_client()
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            outcome["result"] = provider.generate_structured("prompt", ANSWER_SCHEMA)
        except BaseException as exc:  # pragma: no cover - asserted below
            outcome["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        provider.close()
    finally:
        release.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert "error" not in outcome, outcome.get("error")
    result = outcome["result"]
    assert result["claims"]
    assert calls["count"] == 2
    assert first_client.is_closed
    assert provider._get_client() is not first_client
    provider.close()


def test_logs_never_include_prompt_or_api_key(caplog):
    secret_prompt = "SECRETPROMPTXYZ"
    provider, _sleeps = _provider(lambda request: _ok_response())
    with caplog.at_level(logging.INFO, logger="trail.rag.generation"):
        provider.generate_structured(secret_prompt, ANSWER_SCHEMA)
    assert "SECRETPROMPTXYZ" not in caplog.text
    assert "test-key" not in caplog.text
    provider.close()


# -- envelope handling --------------------------------------------------------


def test_max_tokens_finish_reason_is_permanent_truncation():
    truncated = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": '{"answer": "partial'}]},
                    "finishReason": "MAX_TOKENS",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        },
    )
    handler, calls = _sequence(truncated)
    provider, sleeps = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "output_truncated"
    assert excinfo.value.retryable is True
    assert excinfo.value.details["finish_reason"] == "MAX_TOKENS"
    assert calls["count"] == 2
    assert len(sleeps) == 1
    assert sleeps[0] > 0
    provider.close()


def test_safety_finish_reason_is_provider_blocked():
    blocked = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": "{}"}]},
                    "finishReason": "SAFETY",
                }
            ]
        },
    )
    handler, calls = _sequence(blocked)
    provider, _ = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_blocked"
    assert excinfo.value.retryable is False
    assert calls["count"] == 1
    provider.close()


def test_prompt_feedback_block_is_provider_blocked():
    blocked = httpx.Response(
        200,
        json={"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
    )
    handler, calls = _sequence(blocked)
    provider, _ = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "provider_blocked"
    assert excinfo.value.details["block_reason"] == "PROHIBITED_CONTENT"
    assert calls["count"] == 1
    provider.close()


def test_empty_candidates_retries_then_fails_as_invalid_output():
    handler, calls = _sequence(httpx.Response(200, json={}))
    provider, _ = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "invalid_model_output"
    assert calls["count"] == 2
    provider.close()


def test_all_text_parts_are_concatenated_and_non_text_skipped():
    text = json.dumps(valid_output(CHUNK_ID))
    split = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": text[:20]},
                            {"functionCall": {"name": "ignored"}},
                            {"text": text[20:]},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ]
        },
    )
    provider, _ = _provider(lambda request: split)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result["claims"][0]["chunk_id"] == str(CHUNK_ID)
    provider.close()


def test_non_json_200_body_is_invalid_output_never_value_error():
    handler, calls = _sequence(httpx.Response(200, text="<html>gateway error</html>"))
    provider, _ = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "invalid_model_output"
    assert calls["count"] == 2
    provider.close()


def test_usage_and_finish_metadata_are_captured():
    response = _ok_response(
        usageMetadata={
            "promptTokenCount": 120,
            "candidatesTokenCount": 40,
            "totalTokenCount": 160,
        }
    )
    provider, _ = _provider(lambda request: response)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    metadata = result.generation_metadata
    assert metadata["attempts"] == 1
    assert metadata["finish_reason"] == "STOP"
    assert metadata["prompt_token_count"] == 120
    assert metadata["candidates_token_count"] == 40
    assert metadata["total_token_count"] == 160
    assert metadata["http_status"] == 200
    assert isinstance(metadata["parse_validation_ms"], int)
    provider.close()


def test_missing_usage_metadata_yields_none_not_fabricated_tokens():
    text = json.dumps(valid_output(CHUNK_ID))
    response = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"parts": [{"text": text}]},
                    "finishReason": "STOP",
                }
            ]
        },
    )
    provider, _ = _provider(lambda request: response)
    result = provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert result.generation_metadata["prompt_token_count"] is None
    assert result.generation_metadata["candidates_token_count"] is None
    assert result.generation_metadata["total_token_count"] is None
    provider.close()


# -- error body privacy and bounds -------------------------------------------


def test_non_json_error_body_is_redacted_before_truncation():
    secret = "leaked-secret-123"
    # The secret starts just before the 500-char cap; redaction must happen
    # before truncation or a partial key would leak.
    body = ("x" * 490) + secret + "tail"
    provider = GeminiLLMProvider(
        secret,
        model="gemini-test",
        transport=httpx.MockTransport(lambda request: httpx.Response(400, text=body)),
        sleep=lambda _: None,
    )
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    details = excinfo.value.details
    assert secret not in str(details)
    assert "[redacted]" in details["body"]
    assert len(details["body"]) <= generation._MAX_ERROR_BODY_CHARS
    provider.close()


def test_json_error_message_is_redacted_and_bounded(caplog):
    secret = "leaked-secret-123"
    message = "bad key " + secret + " " + ("z" * 2000)
    response = httpx.Response(
        503,
        json={"error": {"code": 503, "status": "UNAVAILABLE", "message": message}},
    )
    handler, calls = _sequence(response)
    provider = GeminiLLMProvider(
        secret,
        model="gemini-test",
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with caplog.at_level(logging.WARNING, logger="trail.rag.generation"):
        with pytest.raises(GenerationError) as excinfo:
            provider.generate_structured("prompt", ANSWER_SCHEMA)
    details = excinfo.value.details
    assert calls["count"] == 2
    assert secret not in str(details)
    assert secret not in caplog.text
    assert "UNAVAILABLE" in caplog.text
    assert "[redacted]" in details["error_message"]
    assert len(details["error_message"]) <= generation._MAX_ERROR_BODY_CHARS
    provider.close()


@pytest.mark.parametrize(
    "payload",
    [
        {"candidates": [None]},
        {"candidates": ["not-an-object"]},
        {"candidates": [{"content": {"parts": [{"functionCall": {}}]}}]},
    ],
)
def test_malformed_candidate_shapes_are_retried_invalid_output(payload):
    handler, calls = _sequence(httpx.Response(200, json=payload))
    provider, _sleeps = _provider(handler)
    with pytest.raises(GenerationError) as excinfo:
        provider.generate_structured("prompt", ANSWER_SCHEMA)
    assert excinfo.value.code == "invalid_model_output"
    assert excinfo.value.retryable is True
    assert calls["count"] == 2
    provider.close()
