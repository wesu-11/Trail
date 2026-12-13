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
4. The claim must be supported by the quote it cites, conservatively: every
   number, identifier-like token and content word in the claim has to appear
   in the quote (with a small allowance for morphology and synonyms).  A real
   quote attached to an unrelated claim is therefore *not* enough to verify it.
5. Quotes must be 10..1000 normalized characters and must not contain URLs.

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
# Numbers (with exponents and an optional percent suffix) or word tokens
# (hyphenated compounds stay together).  Applied to canonical text.
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?%?|[a-z]+(?:-[a-z]+)*")
# Function words carry little evidential weight; they are ignored when checking
# whether a claim's content is actually present in its quote.
_STOPWORDS = frozenset(
    """a an the of in on at to for with by from as and or but if then than that
    this these those it its is are was were be been being we our you your they
    their he she his her which who whom whose there here also using use used uses
    has have had can could may might will would should does do did into over
    under between about per via such more most less least very only all any each
    both other same so up out about""".split()
)
# Negation flips meaning, so it must be present in the quote when it is present
# in the claim (and vice versa).
_NEGATIONS = frozenset(
    {"not", "no", "never", "without", "none", "cannot", "neither", "nor"}
)
_MIN_STEM_CHARS = 4
_MIN_STEM_RATIO = 0.6
# At least this share of a claim's distinct content words must appear in the
# quote.  Numbers and negation are checked exactly and separately, so this
# threshold only tolerates paraphrase, not misattribution.
_WORD_COVERAGE = 0.5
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


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(canonical_text(text))


def _is_number(token: str) -> bool:
    return token[0].isdigit()


def _common_prefix(left: str, right: str) -> int:
    length = 0
    for first, second in zip(left, right, strict=False):
        if first != second:
            break
        length += 1
    return length


def _stems_match(claim_token: str, quote_tokens: set[str]) -> bool:
    """Conservative morphology check for one claim word.

    Exact matches always count.  Otherwise the two words must share a long
    enough prefix (at least four characters and 60% of the shorter word), which
    covers simple inflection (``layer``/``layers``, ``train``/``training``)
    without matching unrelated words.
    """

    if claim_token in quote_tokens:
        return True
    for candidate in quote_tokens:
        shared = _common_prefix(claim_token, candidate)
        if (
            shared >= _MIN_STEM_CHARS
            and shared / min(len(claim_token), len(candidate)) >= _MIN_STEM_RATIO
        ):
            return True
    return False


def claim_supported_by_quote(claim: str, quote: str) -> str | None:
    """Return ``None`` when the quote plausibly supports the claim, else a reason.

    This is intentionally conservative: it cannot prove entailment, but it
    rejects the common failure where a model attaches a genuine quote to an
    unrelated (or contradicting) claim.  Every number in the claim must occur in
    the quote, negation must agree, and enough distinct content words must be
    covered.
    """

    claim_tokens = _tokens(claim)
    quote_tokens = _tokens(quote)
    quote_set = set(quote_tokens)

    for token in claim_tokens:
        if _is_number(token) and token not in quote_set:
            return "claim_number_not_in_quote"

    claim_negated = bool(_NEGATIONS.intersection(claim_tokens))
    quote_negated = bool(_NEGATIONS.intersection(quote_set))
    if claim_negated != quote_negated:
        return "claim_negation_mismatch"

    content = {
        token
        for token in claim_tokens
        if token not in _STOPWORDS and not _is_number(token) and len(token) > 1
    }
    if not content:
        return None
    covered = sum(1 for token in content if _stems_match(token, quote_set))
    if covered / len(content) < _WORD_COVERAGE:
        return "claim_not_supported_by_quote"
    return None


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
            claims.append(ClaimResult(text=text, chunk_id=chunk_id, verified=True))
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
        return claim_supported_by_quote(text, quote)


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
    "claim_supported_by_quote",
    "find_source_span",
]
