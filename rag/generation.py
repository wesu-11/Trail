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
evidence abstention.  API keys are read from the environment only.
"""

from __future__ import annotations

import json
import logging
import os
import re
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
MAX_ATTEMPTS = 2  # one retry at most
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


class GeminiLLMProvider:
    """Gemini REST adapter.  Requires ``GEMINI_API_KEY`` in the environment."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise GenerationError(
                "The Gemini provider requires an API key.",
                code="provider_not_configured",
                retryable=False,
            )
        self.api_key = api_key
        self.model_name = normalize_model_name(model) or DEFAULT_MODEL
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> GeminiLLMProvider:
        api_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
        return cls(
            api_key,
            model=getattr(settings, "llm_model", DEFAULT_MODEL) or DEFAULT_MODEL,
            timeout_seconds=getattr(settings, "llm_timeout_seconds", 30.0),
            transport=transport,
        )

    def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        last_error: GenerationError | None = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                raw = self._request(prompt, schema, temperature, max_tokens)
                parsed = _parse_json(raw)
                return validate_model_output(parsed, schema)
            except GenerationError as exc:
                last_error = exc
                if not exc.retryable or attempt + 1 >= MAX_ATTEMPTS:
                    raise
                logger.warning(
                    "Retrying Gemini generation after %s (%s)",
                    exc.code,
                    exc.details,
                )
            except httpx.HTTPError as exc:
                last_error = GenerationError(
                    "The Gemini request failed.",
                    code="provider_error",
                    retryable=True,
                    details={"cause": type(exc).__name__},
                )
                if attempt + 1 >= MAX_ATTEMPTS:
                    raise last_error from exc
                logger.warning("Retrying Gemini request after %s", type(exc).__name__)
        raise last_error or GenerationError(
            "The Gemini provider failed.",
            code="provider_error",
            retryable=False,
        )

    def _request(
        self,
        prompt: str,
        schema: dict[str, Any],
        temperature: float,
        max_tokens: int | None,
    ) -> str:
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
        with httpx.Client(
            timeout=self.timeout_seconds, transport=self.transport
        ) as client:
            response = client.post(
                url,
                headers=headers,
                json=payload,
            )
            if response.status_code >= 500:
                details = _error_details(response)
                logger.warning("Gemini server error: %s", details)
                raise GenerationError(
                    "The Gemini provider returned a server error.",
                    code="provider_error",
                    retryable=True,
                    details=details,
                )
            if response.status_code >= 400:
                details = _error_details(response)
                # Log Google's actual error so a 404 (bad model ID or endpoint)
                # is diagnosable.  Headers and the API key are never logged.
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
            data = response.json()
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError(
                "The Gemini response has an unexpected shape.",
                code="invalid_model_output",
                retryable=True,
                details={"keys": sorted(data) if isinstance(data, dict) else []},
            ) from exc


def _error_details(response: httpx.Response) -> dict[str, Any]:
    """Extract Google's error fields from a failed response, without secrets."""

    details: dict[str, Any] = {"status": response.status_code}
    try:
        body = response.json()
    except ValueError:
        text = " ".join(response.text.split())[:_MAX_ERROR_BODY_CHARS]
        if text:
            details["body"] = text
        return details

    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        for key in ("code", "status", "message"):
            if error.get(key) is not None:
                details[f"error_{key}"] = error[key]
    else:
        text = " ".join(str(body).split())[:_MAX_ERROR_BODY_CHARS]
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
