"""Provider-independent structured generation.

The core only knows the ``LLMProvider`` protocol from ``app.interfaces``:
``generate_structured(prompt, schema, temperature=..., max_tokens=...)`` returns
a plain dictionary that matches ``ANSWER_SCHEMA``.  Two implementations are
provided:

* ``MockLLMProvider`` -- deterministic output for tests and local development.
* ``GeminiLLMProvider`` -- the Gemini REST adapter (via ``httpx``).

Every provider output is validated against the schema by
``validate_model_output`` before it can reach citation validation.  Invalid
structured output is a *provider failure* (``GenerationError``), never an
evidence abstention.  API keys arrive through backend settings
(``gemini_api_key``, a ``SecretStr``) and are passed in explicitly; this module
never reads the process environment and never logs a key.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from app.interfaces import GenerationError

logger = logging.getLogger("trail.rag.generation")

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
# The Gemini API (v1beta) mounts models under /models/{model}:generateContent.
GEMINI_API_VERSION = "v1beta"
DEFAULT_GEMINI_BASE_URL = (
    f"https://generativelanguage.googleapis.com/{GEMINI_API_VERSION}"
)
# Current Flash-Lite model, as recommended by the Gemini docs for new
# projects.  Override with LLM_MODEL (backend setting ``llm_model``) when a
# different model is available to the account.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# Default generation budget: at most 2 attempts (1 initial + 1 retry), as
# before.  Backend settings (``llm_max_attempts``) may override it within a
# small validated range; retries are always bounded and never sleep past the
# total deadline below.
MAX_ATTEMPTS = 2
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
DEFAULT_BACKOFF_MAX_SECONDS = 8.0
# Per-phase timeout caps (the read timeout is ``timeout_seconds``).  These
# mirror the arXiv discovery provider's split so a slow connect/write/pool
# wait cannot masquerade as a generation timeout.
_CONNECT_TIMEOUT_SECONDS = 5.0
_WRITE_TIMEOUT_SECONDS = 10.0
_POOL_TIMEOUT_SECONDS = 5.0
# Bounded shared-client pool: this process serves low Ask concurrency on a
# 2-vCPU host, so 10 connections are ample and keep socket memory negligible
# next to the embedding model.
_POOL_MAX_CONNECTIONS = 10
_POOL_MAX_KEEPALIVE_CONNECTIONS = 10
# Transient HTTP statuses worth another attempt.  429 is handled separately
# (rate limiting) but is likewise retryable subject to ``Retry-After``.
_RETRYABLE_STATUSES = frozenset({408, 500, 502, 503, 504})
# finishReason values that mean the provider refused/blocked the output.
# Retrying the identical prompt cannot fix these, so they are permanent.
_BLOCKING_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)
_MODEL_PREFIX = "models/"
_MAX_ERROR_BODY_CHARS = 500

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def normalize_model_name(model: str) -> str:
    """Return the bare model ID.

    The Models API returns resource names like ``models/gemini-3.5-flash-lite``;
    accepting them must not produce ``/models/models/...`` in the URL.
    """

    value = (model or "").strip()
    while value.startswith(_MODEL_PREFIX):
        value = value[len(_MODEL_PREFIX) :]
    return value.strip("/")


def generate_content_url(base_url: str, model: str) -> str:
    """Build the generateContent endpoint for ``model``."""

    normalized = normalize_model_name(model)
    if not normalized:
        raise GenerationError(
            "A Gemini model ID is required.",
            code="provider_not_configured",
            retryable=False,
        )
    return f"{base_url.rstrip('/')}/models/{normalized}:generateContent"


def validate_model_output(
    output: Any,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Strictly validate a provider dictionary against the answer schema.

    Only the fields declared in the schema are allowed; the schema Trail uses
    sets ``additionalProperties: False``.  A violation raises
    ``GenerationError`` so the caller can classify it as a provider failure and
    retry (or fail the request) instead of treating it as an abstention.
    """

    if not isinstance(output, dict):
        raise GenerationError(
            "The model output is not a JSON object.",
            code="invalid_model_output",
            retryable=True,
            details={"type": type(output).__name__},
        )

    properties: dict[str, Any] = schema.get("properties", {})
    required = list(schema.get("required", []))
    missing = [name for name in required if name not in output]
    if missing:
        raise GenerationError(
            "The model output is missing required fields.",
            code="invalid_model_output",
            retryable=True,
            details={"missing": missing},
        )
    if schema.get("additionalProperties") is False:
        extra = [name for name in output if name not in properties]
        if extra:
            raise GenerationError(
                "The model output contains undeclared fields.",
                code="invalid_model_output",
                retryable=True,
                details={"unexpected": extra},
            )

    for name, value in output.items():
        expected = properties.get(name)
        if expected is not None:
            _check_type(name, value, expected)

    claims = output.get("claims")
    if claims:
        claim_schema = properties.get("claims", {}).get("items", {})
        claim_properties = claim_schema.get("properties", {})
        claim_required = list(claim_schema.get("required", []))
        for index, claim in enumerate(claims):
            if not isinstance(claim, dict):
                raise GenerationError(
                    "A claim is not a JSON object.",
                    code="invalid_model_output",
                    retryable=True,
                    details={"claim_index": index},
                )
            missing_claim = [name for name in claim_required if name not in claim]
            if missing_claim:
                raise GenerationError(
                    "A claim is missing required fields.",
                    code="invalid_model_output",
                    retryable=True,
                    details={"claim_index": index, "missing": missing_claim},
                )
            if claim_schema.get("additionalProperties") is False:
                extra_claim = [name for name in claim if name not in claim_properties]
                if extra_claim:
                    raise GenerationError(
                        "A claim contains undeclared fields.",
                        code="invalid_model_output",
                        retryable=True,
                        details={
                            "claim_index": index,
                            "unexpected": extra_claim,
                        },
                    )
            for name, value in claim.items():
                expected = claim_properties.get(name)
                if expected is not None:
                    _check_type(f"claims[{index}].{name}", value, expected)

    return output


def _check_type(name: str, value: Any, expected: dict[str, Any]) -> None:
    declared = expected.get("type")
    if declared is None:
        return
    options = declared if isinstance(declared, list) else [declared]
    if not any(_matches(option, value) for option in options):
        raise GenerationError(
            f"The model output field {name!r} has the wrong type.",
            code="invalid_model_output",
            retryable=True,
            details={
                "field": name,
                "expected": declared,
                "actual": type(value).__name__,
            },
        )


def _matches(option: str, value: Any) -> bool:
    if option == "string":
        return isinstance(value, str)
    if option == "boolean":
        return isinstance(value, bool)
    if option == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if option == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if option == "array":
        return isinstance(value, list)
    if option == "object":
        return isinstance(value, dict)
    if option == "null":
        return value is None
    return True


class MockLLMProvider:
    """Deterministic provider for tests and local development."""

    provider_name = "mock"
    model_name = "mock-structured"

    def __init__(
        self,
        output: dict[str, Any] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.output = output
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "prompt": prompt,
                "schema": schema,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.error is not None:
            raise self.error
        output = self.output
        if output is None:
            output = {
                "answer": "",
                "claims": [],
                "insufficient_evidence": True,
                "reason": "The mock provider has no configured answer.",
            }
        return validate_model_output(output, schema)


def _secret_value(value: Any) -> str:
    """Return the plain value of a ``str``/``SecretStr``-like input (never logged)."""

    if value is None:
        return ""
    get_secret_value = getattr(value, "get_secret_value", None)
    if callable(get_secret_value):
        return str(get_secret_value()).strip()
    return str(value).strip()


def _wrap_secret(text: str) -> Any:
    """Wrap ``text`` in a pydantic ``SecretStr`` when pydantic is available.

    The backend always provides pydantic; the fallback keeps this module
    importable in a minimal RAG-only environment.  Either way the value is
    stored privately and is never included in a repr.
    """

    try:
        from pydantic import SecretStr
    except ImportError:  # pragma: no cover - backend env always has pydantic
        return text
    return SecretStr(text)


def _api_key_from_settings(settings: Any) -> str:
    """Extract the Gemini key from backend *settings* (never the process environment).

    Supports real ``Settings`` objects (``gemini_api_key`` as ``SecretStr``,
    or a ``get_gemini_api_key()`` accessor) and simple test doubles carrying
    a plain string under either attribute name.
    """

    raw = getattr(settings, "gemini_api_key", None)
    if raw is not None:
        return _secret_value(raw)
    getter = getattr(settings, "get_gemini_api_key", None)
    if callable(getter):
        return _secret_value(getter())
    return ""


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header (delta-seconds or HTTP date)."""

    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _token_count(usage: Any, key: str) -> int | None:
    """Return an integer token count from ``usageMetadata``, or ``None``."""

    if not isinstance(usage, dict):
        return None
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


class _ModelOutput(dict):
    """A validated model-output dict carrying generation metadata.

    The ``LLMProvider`` protocol returns a plain ``dict`` matching
    ``ANSWER_SCHEMA``; adding metadata keys to that dict would fail strict
    schema validation.  Instead the provider attaches a
    ``generation_metadata`` attribute (attempts, finish reason, token usage,
    parse/validation duration) that callers may read with ``getattr`` and
    persist for diagnostics.  It is not part of the dict's JSON content.
    """

    generation_metadata: dict[str, Any]


class GeminiLLMProvider:
    """Gemini REST adapter.

    Requires an API key supplied explicitly (normally
    ``Settings.gemini_api_key``, a ``SecretStr``).  A missing/empty key raises
    ``GenerationError(code="provider_not_configured")`` -- there is no silent
    fallback to a mock provider.

    The provider owns one long-lived, thread-safe ``httpx.Client`` with a
    bounded connection pool, created lazily and reused across requests and
    retries (the Ask pipeline is synchronous and runs in a threadpool, so a
    shared sync client -- not an async one -- is the reuse mechanism that
    fits this codebase).  Call :meth:`close` from the application lifespan
    to release pooled connections at shutdown; closing is idempotent and a
    later call recreates the client.
    """

    provider_name = "gemini"

    def __init__(
        self,
        api_key: Any,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = MAX_ATTEMPTS,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
        total_timeout_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        key = _secret_value(api_key)
        if not key:
            raise GenerationError(
                "Gemini generation is unavailable: GEMINI_API_KEY is not set. "
                "Configure gemini_api_key in backend settings (see .env.example).",
                code="provider_not_configured",
                retryable=False,
                details={"missing": GEMINI_API_KEY_ENV, "provider": "gemini"},
            )
        timeout_value = float(timeout_seconds)
        if not math.isfinite(timeout_value) or timeout_value <= 0:
            raise ValueError(
                "timeout_seconds must be a finite value greater than zero."
            )
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        backoff_base_value = float(backoff_base_seconds)
        backoff_max_value = float(backoff_max_seconds)
        if (
            not math.isfinite(backoff_base_value)
            or not math.isfinite(backoff_max_value)
            or backoff_base_value < 0
            or backoff_max_value < 0
        ):
            raise ValueError("Retry backoff seconds must be finite and not negative.")
        if total_timeout_seconds is not None:
            total_value = float(total_timeout_seconds)
            if not math.isfinite(total_value) or total_value <= 0:
                raise ValueError(
                    "total_timeout_seconds must be a finite value greater than zero."
                )
        else:
            total_value = timeout_value * int(max_attempts) + backoff_max_value
        self._api_key = _wrap_secret(key)
        self.model_name = normalize_model_name(model) or DEFAULT_MODEL
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_value
        self.max_attempts = int(max_attempts)
        self.backoff_base_seconds = backoff_base_value
        self.backoff_max_seconds = backoff_max_value
        # Hard cap for one logical generation, retries and backoff included.
        # The default leaves room for every attempt at the per-attempt
        # timeout plus one maximum backoff, mirroring the discovery provider.
        self.total_timeout_seconds = total_value
        self.transport = transport
        self._sleep = sleep or time.sleep
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()

    @property
    def api_key(self) -> str:
        """The configured key as plain text (for the auth header only).

        Stored internally as a masked ``SecretStr``; callers must never log
        this value.
        """

        return _secret_value(self._api_key)

    def __repr__(self) -> str:  # never include the key
        return f"GeminiLLMProvider(model_name={self.model_name!r})"

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> GeminiLLMProvider:
        return cls(
            _api_key_from_settings(settings),
            model=getattr(settings, "llm_model", DEFAULT_MODEL) or DEFAULT_MODEL,
            timeout_seconds=float(
                getattr(settings, "llm_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
            ),
            max_attempts=int(getattr(settings, "llm_max_attempts", MAX_ATTEMPTS)),
            backoff_base_seconds=float(
                getattr(
                    settings,
                    "llm_retry_backoff_seconds",
                    DEFAULT_BACKOFF_BASE_SECONDS,
                )
            ),
            backoff_max_seconds=float(
                getattr(
                    settings,
                    "llm_retry_max_backoff_seconds",
                    DEFAULT_BACKOFF_MAX_SECONDS,
                )
            ),
            transport=transport,
        )

    # -- client lifecycle ---------------------------------------------------
    def _get_client(self) -> httpx.Client:
        """Return the shared pooled client, creating it on first use.

        ``httpx.Client`` is thread-safe, so concurrent Ask requests may use
        the returned client simultaneously; the lock only guards creation.
        A client closed by :meth:`close` (application shutdown) is replaced
        on the next call, matching the discovery provider's lifecycle.
        """

        with self._client_lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(
                    timeout=self._attempt_timeout(self.timeout_seconds),
                    transport=self.transport,
                    limits=httpx.Limits(
                        max_connections=_POOL_MAX_CONNECTIONS,
                        max_keepalive_connections=_POOL_MAX_KEEPALIVE_CONNECTIONS,
                    ),
                )
            return self._client

    def close(self) -> None:
        """Close the shared client and its pooled connections (idempotent)."""

        with self._client_lock:
            client, self._client = self._client, None
        if client is not None:
            client.close()

    def __enter__(self) -> GeminiLLMProvider:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _attempt_timeout(self, remaining_seconds: float) -> httpx.Timeout:
        read = min(self.timeout_seconds, max(0.001, remaining_seconds))
        return httpx.Timeout(
            read,
            connect=min(_CONNECT_TIMEOUT_SECONDS, read),
            write=min(_WRITE_TIMEOUT_SECONDS, read),
            pool=min(_POOL_TIMEOUT_SECONDS, read),
        )

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        # Jitter is part of the backoff, so the configured maximum is a hard
        # ceiling rather than a cap on only the deterministic component.
        backoff = min(
            self.backoff_base_seconds * (2**attempt) + random.uniform(0.0, 0.5),
            self.backoff_max_seconds,
        )
        if retry_after is None:
            return backoff
        return max(retry_after, backoff)

    def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Generate one structured answer with bounded, backed-off retries.

        Retries happen only for transient failures (timeouts, connection
        errors, 408/429/5xx, malformed/truncated-shape output) and never for
        permanent ones (missing/invalid credentials, other 4xx, safety
        blocks).  ``MAX_TOKENS`` truncation IS retryable with a bounded
        number of attempts (max ``max_attempts``), and each retry's per-attempt
        timeout is clamped to the remaining deadline.  ``Retry-After`` is
        honoured but a wait that would reach or pass the total deadline is
        skipped, and each attempt's per-phase timeout is clamped to the
        remaining budget.
        """

        deadline = time.monotonic() + self.total_timeout_seconds
        started = time.monotonic()
        last_error: GenerationError | None = None
        for attempt in range(self.max_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if last_error is None:
                    last_error = GenerationError(
                        "The Gemini request timed out.",
                        code="provider_timeout",
                        retryable=True,
                        details={
                            "cause": "deadline_exceeded",
                            "attempt": attempt + 1,
                        },
                    )
                break
            try:
                raw, envelope = self._request(
                    prompt,
                    schema,
                    temperature,
                    max_tokens,
                    timeout=self._attempt_timeout(remaining),
                )
                parse_started = time.monotonic()
                parsed = _parse_json(raw)
                validated = validate_model_output(parsed, schema)
                parse_ms = int((time.monotonic() - parse_started) * 1000)
                result = _ModelOutput(validated)
                result.generation_metadata = {
                    "attempts": attempt + 1,
                    "finish_reason": envelope.get("finish_reason"),
                    "prompt_token_count": envelope.get("prompt_token_count"),
                    "candidates_token_count": envelope.get("candidates_token_count"),
                    "total_token_count": envelope.get("total_token_count"),
                    "http_status": 200,
                    "parse_validation_ms": parse_ms,
                }
                logger.info(
                    "gemini_generation model=%s attempts=%d finish_reason=%s "
                    "prompt_tokens=%s output_tokens=%s duration_ms=%d",
                    self.model_name,
                    attempt + 1,
                    envelope.get("finish_reason"),
                    envelope.get("prompt_token_count"),
                    envelope.get("candidates_token_count"),
                    int((time.monotonic() - started) * 1000),
                )
                return result
            except GenerationError as exc:
                last_error = exc
                if not exc.retryable or attempt + 1 >= self.max_attempts:
                    self._log_generation_failure(exc, attempt + 1, started)
                    raise
                retry_after = exc.details.get("retry_after_seconds")
                delay = self._retry_delay(
                    attempt,
                    retry_after if isinstance(retry_after, (int, float)) else None,
                )
                if delay >= deadline - time.monotonic():
                    break
                logger.warning(
                    "Retrying Gemini generation after %s in %.2fs (%s)",
                    exc.code,
                    delay,
                    exc.details,
                )
                self._sleep(delay)
            except httpx.TimeoutException as exc:
                last_error = GenerationError(
                    "The Gemini request timed out.",
                    code="provider_timeout",
                    retryable=True,
                    details={"cause": type(exc).__name__, "attempt": attempt + 1},
                )
                if attempt + 1 >= self.max_attempts:
                    self._log_generation_failure(last_error, attempt + 1, started)
                    raise last_error from exc
                delay = self._retry_delay(attempt, None)
                if delay >= deadline - time.monotonic():
                    break
                logger.warning("Retrying Gemini request after timeout in %.2fs", delay)
                self._sleep(delay)
            except httpx.HTTPError as exc:
                last_error = GenerationError(
                    "The Gemini request failed.",
                    code="provider_error",
                    retryable=True,
                    details={"cause": type(exc).__name__, "attempt": attempt + 1},
                )
                if attempt + 1 >= self.max_attempts:
                    self._log_generation_failure(last_error, attempt + 1, started)
                    raise last_error from exc
                delay = self._retry_delay(attempt, None)
                if delay >= deadline - time.monotonic():
                    break
                logger.warning(
                    "Retrying Gemini request after %s in %.2fs",
                    type(exc).__name__,
                    delay,
                )
                self._sleep(delay)
        if last_error is not None:
            self._log_generation_failure(last_error, self.max_attempts, started)
            raise last_error
        raise GenerationError(
            "The Gemini provider failed.",
            code="provider_error",
            retryable=False,
        )

    @staticmethod
    def _log_generation_failure(
        error: GenerationError, attempts: int, started: float
    ) -> None:
        """One content-free summary when generation finally fails.

        Only classification and safe metadata: never the prompt, response
        text or upstream error body (those stay on the exception/logged
        separately where appropriate).
        """

        logger.error(
            "gemini_generation_failed code=%s retryable=%s attempts=%d "
            "elapsed_ms=%d finish_reason=%s prompt_tokens=%s output_tokens=%s",
            error.code,
            error.retryable,
            attempts,
            int((time.monotonic() - started) * 1000),
            error.details.get("finish_reason"),
            error.details.get("prompt_token_count"),
            error.details.get("candidates_token_count"),
        )

    def _redact_text(self, text: str) -> str:
        """Replace the API key in upstream text (if somehow echoed)."""

        key = self.api_key
        return text.replace(key, "[redacted]") if key else text

    def _redact_details(self, details: dict[str, Any]) -> dict[str, Any]:
        """Strip the API key from any upstream error text before logging/raising."""

        def scrub(value: Any) -> Any:
            if isinstance(value, str):
                return self._redact_text(value)
            if isinstance(value, dict):
                return {k: scrub(v) for k, v in value.items()}
            if isinstance(value, list):
                return [scrub(item) for item in value]
            return value

        return {name: scrub(value) for name, value in details.items()}

    def _request(
        self,
        prompt: str,
        schema: dict[str, Any],
        temperature: float,
        max_tokens: int | None,
        *,
        timeout: httpx.Timeout,
    ) -> tuple[str, dict[str, Any]]:
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"{prompt}\n\nRespond with JSON matching this "
                                f"schema:\n{json.dumps(schema)}"
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        if max_tokens is not None:
            payload["generationConfig"]["maxOutputTokens"] = max_tokens
        url = generate_content_url(self.base_url, self.model_name)
        # The API key travels in the authentication header, never in the URL,
        # so it cannot leak through request logs or error messages.
        headers = {"x-goog-api-key": self.api_key}
        try:
            response = self._get_client().post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
        except RuntimeError as exc:
            # The shared client was closed concurrently (shutdown racing an
            # in-flight request).  Classify it instead of leaking a bare
            # RuntimeError as a 500; the retry path recreates the client.
            raise GenerationError(
                "The Gemini request failed.",
                code="provider_error",
                retryable=True,
                details={"cause": "RuntimeError"},
            ) from exc
        status = response.status_code
        if status == 429 or status in _RETRYABLE_STATUSES or status >= 500:
            details = self._redact_details(
                _error_details(response, redact=self._redact_text)
            )
            retry_after = _retry_after_seconds(response.headers.get("Retry-After"))
            if retry_after is not None:
                details["retry_after_seconds"] = retry_after
            logger.warning("Gemini transient error: %s", details)
            if status == 429:
                message = "The Gemini provider is rate limited."
                code = "rate_limited"
            elif status == 408:
                message = "The Gemini provider timed out."
                code = "provider_timeout"
            else:
                message = "The Gemini provider returned a transient error."
                code = "provider_error"
            raise GenerationError(
                message,
                code=code,
                retryable=True,
                details=details,
            )
        if status >= 400:
            details = self._redact_details(
                _error_details(response, redact=self._redact_text)
            )
            # Log Google's actual error so a 404 (bad model ID or endpoint)
            # is diagnosable.  Headers and the API key are never logged.
            # Permanent failures (auth, bad model, malformed request) are
            # never retried: retrying cannot fix configuration.
            logger.error(
                "Gemini rejected the request for model %s: %s",
                self.model_name,
                details,
            )
            raise GenerationError(
                "The Gemini provider rejected the request.",
                code="provider_error",
                retryable=False,
                details=details,
            )
        if status != 200:
            details = self._redact_details(
                _error_details(response, redact=self._redact_text)
            )
            logger.error(
                "Gemini returned unexpected status %d for model %s: %s",
                status,
                self.model_name,
                details,
            )
            raise GenerationError(
                "The Gemini provider returned an unexpected response.",
                code="provider_error",
                retryable=False,
                details=details,
            )
        try:
            data = response.json()
        except ValueError as exc:
            # A 200 with a non-JSON body (e.g. an edge/gateway error page)
            # is a malformed provider response, never an unclassified 500.
            raise GenerationError(
                "The Gemini response was not valid JSON.",
                code="invalid_model_output",
                retryable=True,
                details={"status": status, "cause": "ValueError"},
            ) from exc
        return self._extract_text(data)

    def _extract_text(self, data: Any) -> tuple[str, dict[str, Any]]:
        """Validate the Gemini envelope and return (text, metadata).

        Inspects ``promptFeedback`` and the first candidate's
        ``finishReason`` before touching the text: safety blocks and
        ``MAX_TOKENS`` truncation are permanent, distinctly-coded failures,
        not malformed JSON to be retried identically.  All text parts are
        concatenated (non-text parts are skipped) rather than assuming
        ``parts[0]`` holds the whole answer.
        """

        envelope: dict[str, Any] = {
            "finish_reason": None,
            "prompt_token_count": None,
            "candidates_token_count": None,
            "total_token_count": None,
        }
        if not isinstance(data, dict):
            raise GenerationError(
                "The Gemini response has an unexpected shape.",
                code="invalid_model_output",
                retryable=True,
                details={"keys": []},
            )
        usage = data.get("usageMetadata")
        envelope["prompt_token_count"] = _token_count(usage, "promptTokenCount")
        envelope["candidates_token_count"] = _token_count(usage, "candidatesTokenCount")
        envelope["total_token_count"] = _token_count(usage, "totalTokenCount")

        feedback = data.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise GenerationError(
                "The Gemini provider blocked the request.",
                code="provider_blocked",
                retryable=False,
                details={
                    "block_reason": feedback["blockReason"],
                    "prompt_token_count": envelope["prompt_token_count"],
                    "candidates_token_count": envelope["candidates_token_count"],
                    "total_token_count": envelope["total_token_count"],
                },
            )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GenerationError(
                "The Gemini response has an unexpected shape.",
                code="invalid_model_output",
                retryable=True,
                details={
                    "keys": sorted(data),
                    "prompt_token_count": envelope["prompt_token_count"],
                    "candidates_token_count": envelope["candidates_token_count"],
                    "total_token_count": envelope["total_token_count"],
                },
            )
        candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        finish_reason = candidate.get("finishReason")
        if isinstance(finish_reason, str):
            envelope["finish_reason"] = finish_reason
        usage_details = {
            "finish_reason": envelope["finish_reason"],
            "prompt_token_count": envelope["prompt_token_count"],
            "candidates_token_count": envelope["candidates_token_count"],
            "total_token_count": envelope["total_token_count"],
        }
        if finish_reason == "MAX_TOKENS":
            raise GenerationError(
                "The Gemini response was truncated at the maximum output tokens.",
                code="output_truncated",
                retryable=True,
                details=usage_details,
            )
        if finish_reason in _BLOCKING_FINISH_REASONS:
            raise GenerationError(
                "The Gemini provider blocked the generated output.",
                code="provider_blocked",
                retryable=False,
                details=usage_details,
            )
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        texts = [
            part["text"]
            for part in (parts if isinstance(parts, list) else [])
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if not texts:
            raise GenerationError(
                "The Gemini response contained no text output.",
                code="invalid_model_output",
                retryable=True,
                details=usage_details,
            )
        return "".join(texts), envelope


def _clean_error_text(text: str, redact: Callable[[str], str] | None = None) -> str:
    """Redact before truncating so a secret cannot leak by straddling the cap."""

    if redact is not None:
        text = redact(text)
    return " ".join(text.split())[:_MAX_ERROR_BODY_CHARS]


def _error_details(
    response: httpx.Response,
    *,
    redact: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Extract Google's error fields from a failed response, without secrets."""

    details: dict[str, Any] = {"status": response.status_code}
    raw_text = response.text
    try:
        body = json.loads(raw_text)
    except ValueError:
        text = _clean_error_text(raw_text, redact)
        if text:
            details["body"] = text
        return details

    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        for key in ("code", "status", "message"):
            value = error.get(key)
            if value is None:
                continue
            if isinstance(value, str):
                value = _clean_error_text(value, redact)
            elif not isinstance(value, (int, float, bool)):
                value = _clean_error_text(str(value), redact)
            details[f"error_{key}"] = value
    else:
        raw_body = json.dumps(body) if isinstance(body, (dict, list)) else str(body)
        text = _clean_error_text(raw_body, redact)
        if text:
            details["body"] = text
    return details


def _parse_json(raw: str) -> Any:
    cleaned = _CODE_FENCE_RE.sub("", raw.strip()).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GenerationError(
            "The model did not return valid JSON.",
            code="invalid_model_output",
            retryable=True,
            details={"position": exc.pos},
        ) from exc


__all__ = [
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_MODEL",
    "GEMINI_API_KEY_ENV",
    "GEMINI_API_VERSION",
    "GeminiLLMProvider",
    "MockLLMProvider",
    "generate_content_url",
    "normalize_model_name",
    "validate_model_output",
]
