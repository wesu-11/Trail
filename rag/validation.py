"""Citation validation.

Every claim produced by the LLM is checked mechanically against the chunks that
were actually retrieved:

1. The structured output must match ``ANSWER_SCHEMA`` exactly.  A structural
   violation raises ``GenerationError`` -- it is a provider failure, not an
   evidence abstention.
2. The cited chunk ID must be one of the retrieved chunks.
3. The quote must be a normalized substring of that chunk's stored text.  The
   *returned* quote is the exact source substring, never the model's wording,
   so it is always verifiable against the stored evidence.
4. Quotes must be 10..1000 normalized characters and must not contain URLs.

The resulting ``ValidationResult`` is either ``verified`` (all claims valid),
``partial`` (some claims dropped) or ``insufficient`` (no claim could be
verified).  The model's answer prose is never returned for partial or
insufficient results: the answer text is rebuilt from verified claims only.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from app.interfaces import (
    ANSWER_SCHEMA,
    ClaimResult,
    GenerationError,
    RetrievedChunk,
    ValidatedCitation,
    ValidationResult,
)

from rag.generation import validate_model_output

logger = logging.getLogger("trail.rag.validation")

INSUFFICIENT_MESSAGE = (
    "The paper does not contain enough evidence to answer this question."
)
MIN_QUOTE_CHARS = 10
MAX_QUOTE_CHARS = 1000

_URL_RE = re.compile(r"https?://", re.IGNORECASE)
_HYPHEN_MAP = {
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2212": "-",  # minus sign
}


def _canonical_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace, map hyphen variants and lower-case, keeping a map.

    ``positions[i]`` is the original index of the character that produced the
    canonical character at index ``i``.  The mapping lets a match in canonical
    space be translated back to an exact substring of the original text.
    """

    chars: list[str] = []
    positions: list[int] = []
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if character.isspace():
            end = index
            while end < length and text[end].isspace():
                end += 1
            chars.append(" ")
            positions.append(index)
            index = end
            continue
        mapped = _HYPHEN_MAP.get(character, character).lower()
        for lowered in mapped:
            chars.append(lowered)
            positions.append(index)
        index += 1
    return "".join(chars), positions


def canonical_text(text: str) -> str:
    return _canonical_with_map(text)[0]


def find_source_span(haystack: str, needle: str) -> tuple[int, int] | None:
    """Return the exact ``(start, end)`` span in ``haystack`` matching ``needle``.

    Matching is done on canonical text (whitespace collapsed, hyphen variants
    mapped, lower-cased).  The returned span indexes the *original* haystack so
    the caller stores real source text.
    """

    canonical_haystack, positions = _canonical_with_map(haystack)
    canonical_needle = canonical_text(needle)
    if not canonical_needle:
        return None
    offset = canonical_haystack.find(canonical_needle)
    if offset < 0:
        return None
    start = positions[offset]
    end = positions[offset + len(canonical_needle) - 1] + 1
    return start, end


class TrailCitationValidator:
    """Citation validator implementing the ``CitationValidator`` protocol."""

    def validate(
        self,
        model_output: dict[str, Any],
        retrieved_chunks: list[RetrievedChunk],
    ) -> ValidationResult:
        parsed = validate_model_output(model_output, ANSWER_SCHEMA)
        chunk_map = {chunk.chunk_id: chunk for chunk in retrieved_chunks}

        if parsed["insufficient_evidence"]:
            return ValidationResult(
                answer_text=INSUFFICIENT_MESSAGE,
                verification_status="insufficient",
                insufficient_evidence=True,
                warnings=["model_reported_insufficient_evidence"],
            )

        raw_claims = parsed["claims"]
        if not raw_claims:
            raise GenerationError(
                "The model returned no claims without marking insufficient evidence.",
                code="invalid_model_output",
                retryable=True,
            )

        claims: list[ClaimResult] = []
        citations: list[ValidatedCitation] = []
        verified_texts: list[str] = []
        dropped = 0
        warnings: list[str] = []

        for claim_index, claim in enumerate(raw_claims):
            text = claim["text"].strip()
            quote = claim["quote"]
            chunk_id = _parse_chunk_id(claim["chunk_id"])
            chunk = chunk_map.get(chunk_id) if chunk_id else None

            reason = self._claim_problem(text, quote, chunk)
            if reason is not None:
                dropped += 1
                warnings.append(f"claim_dropped:{reason}")
                claims.append(
                    ClaimResult(
                        text=text,
                        chunk_id=chunk_id if chunk is not None else None,
                        verified=False,
                        reason=reason,
                    )
                )
                continue

            span = find_source_span(chunk.text, quote)
            assert span is not None  # _claim_problem already checked
            source_quote = chunk.text[span[0] : span[1]]
            claims.append(
                ClaimResult(text=text, chunk_id=chunk_id, verified=True)
            )
            verified_texts.append(text)
            citations.append(
                ValidatedCitation(
                    chunk_id=chunk_id,
                    claim_index=claim_index,
                    quote=source_quote,
                    support_status="verified",
                    verification_method="normalized_quote_match",
                )
            )

        if not verified_texts:
            return ValidationResult(
                answer_text=INSUFFICIENT_MESSAGE,
                verification_status="insufficient",
                insufficient_evidence=True,
                claims=claims,
                citations=[],
                warnings=[*warnings, "no_valid_claims"],
                dropped_claim_count=dropped,
            )

        status = "verified" if dropped == 0 else "partial"
        # Rebuild from verified claims only; the model's prose is never reused.
        answer_text = " ".join(verified_texts)
        return ValidationResult(
            answer_text=answer_text,
            verification_status=status,
            insufficient_evidence=False,
            claims=claims,
            citations=citations,
            warnings=warnings,
            dropped_claim_count=dropped,
        )

    @staticmethod
    def _claim_problem(
        text: str,
        quote: str,
        chunk: RetrievedChunk | None,
    ) -> str | None:
        if not text:
            return "empty_claim_text"
        if chunk is None:
            return "chunk_not_retrieved"
        if not quote.strip():
            return "empty_quote"
        canonical_quote = canonical_text(quote)
        if len(canonical_quote) < MIN_QUOTE_CHARS:
            return "quote_too_short"
        if len(canonical_quote) > MAX_QUOTE_CHARS:
            return "quote_too_long"
        if _URL_RE.search(quote) or _URL_RE.search(text):
            return "url_in_claim"
        if find_source_span(chunk.text, quote) is None:
            return "quote_not_found"
        return None


def _parse_chunk_id(value: Any) -> uuid.UUID | None:
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


__all__ = [
    "INSUFFICIENT_MESSAGE",
    "MAX_QUOTE_CHARS",
    "MIN_QUOTE_CHARS",
    "TrailCitationValidator",
    "canonical_text",
    "find_source_span",
]
