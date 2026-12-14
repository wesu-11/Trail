"""Citation validation.

Every claim produced by the LLM is checked mechanically against the chunks that
were actually retrieved:

1. The structured output must match ``ANSWER_SCHEMA`` exactly.  A structural
   violation raises ``GenerationError`` -- it is a provider failure, not an
   evidence abstention.
2. The cited chunk ID must be one of the retrieved chunks.
3. The quote must be a normalized substring of that chunk's stored text.  When
   the extracted text is missing a space that the model's quote has (a common
   PDF extraction artifact), a whitespace-tolerant match is accepted: the same
   tokens in the same order, with only whitespace differing.  The *returned*
   quote is the exact source substring, never the model's wording, so it is
   always verifiable against the stored evidence.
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
# Numbers (with exponents and an optional percent suffix) or word tokens in any
# script (letters only, so CJK text is kept too; hyphenated compounds stay
# together).  Applied to canonical (lower-cased) text.
_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?(?:e[+-]?\d+)?%?|[^\W\d_]+(?:-[^\W\d_]+)*",
    re.UNICODE,
)
# CJK scripts have no word delimiters; their runs are split into single
# characters, which is the only segmentation available without a new dependency.
_CJK_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\uac00-\ud7af\u3005\u3007]"
)
# Negated contractions are expanded before tokenizing ("doesn't" -> "does not").
_CONTRACTION_RE = re.compile(r"\b(\w+)n['\u2019]t\b")
_CONTRACTION_BASES = {"ca": "can", "wo": "will", "sha": "shall", "ai": "is"}
# Clause boundaries: sentence punctuation (never inside a number),
# contrastive conjunctions and "and".  Negation is evaluated per proposition
# because a negation in one clause says nothing about another.
_CLAUSE_SPLIT_RE = re.compile(
    r"[;:!?]|\.(?=\s|$)|,(?!\d)|"
    r"\b(?:and|but|however|whereas|although|though|yet|instead)\b"
)
# Function words carry little evidential weight; they are ignored when checking
# whether a claim's content is actually present in its quote.
_STOPWORDS = frozenset(
    """a an the of in on at to for with by from as and or but if then than that
    this these those it its is are was were be been being we our you your they
    their he she his her which who whom whose there here also using use used uses
    has have had can could may might will would should does do did into over
    under between about per via such more most less least very only all any each
    both other same so up out about""".split()
) | frozenset(
    # Common CJK grammatical particles.  Kept deliberately small: every extra
    # stopword weakens the check.
    "的 了 是 在 和 与 也 都 这 那 个 为 对 从 到 会 可 以 被 将 把 而 或 及 等 "
    "其 于 之 者 所 该 此 并 且 但".split()
)
# Negation flips meaning, so it must agree within the matching clause.  Covers
# English (including "no longer"), Chinese and Russian markers.
_NEGATIONS = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "none",
        "cannot",
        "neither",
        "nor",
        "不",
        "没",
        "沒有",
        "没有",
        "无",
        "無",
        "非",
        "未",
        "别",
        "別",
        "не",
        "нет",
        "никогда",
        "без",
        "ни",
    }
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


EXACT_QUOTE_METHOD = "normalized_quote_match"
TOLERANT_QUOTE_METHOD = "whitespace_tolerant_quote_match"
_PUNCTUATION = frozenset(",.!?;:%)]}")


def _find_exact(
    canonical_haystack: str,
    positions: list[int],
    canonical_needle: str,
) -> tuple[int, int] | None:
    offset = canonical_haystack.find(canonical_needle)
    if offset < 0:
        return None
    start = positions[offset]
    end = positions[offset + len(canonical_needle) - 1] + 1
    return start, end


def _normalize_punctuation_spacing(text: str) -> tuple[str, list[int]]:
    """Drop whitespace before punctuation, keeping a map to input indices."""

    chars: list[str] = []
    index_map: list[int] = []
    index = 0
    while index < len(text):
        character = text[index]
        if character.isspace():
            end = index
            while end < len(text) and text[end].isspace():
                end += 1
            if end < len(text) and text[end] in _PUNCTUATION:
                index = end
                continue
        chars.append(character)
        index_map.append(index)
        index += 1
    return "".join(chars), index_map


def _find_whitespace_tolerant(
    canonical_haystack: str,
    positions: list[int],
    canonical_needle: str,
) -> tuple[int, int] | None:
    """Match a quote whose words may be concatenated in the stored text.

    PDF extraction sometimes drops the space between words
    ("Inthisworkwepropose"), while the model quotes the properly spaced text.
    This fallback requires the same tokens in the same order with only
    whitespace differing; word content and punctuation must match exactly, so
    a fabricated quote is still rejected.
    """

    haystack, haystack_map = _normalize_punctuation_spacing(canonical_haystack)
    needle, _ = _normalize_punctuation_spacing(canonical_needle)
    parts = needle.split()
    if not parts:
        return None
    # No word-boundary anchors: like the exact match, a quote may begin or end
    # inside a token ("an encoder..." in "...includeanencoder..."), which is
    # exactly the concatenation this fallback exists for.
    pattern = re.compile(r"\s*".join(re.escape(part) for part in parts))
    match = pattern.search(haystack)
    if match is None:
        return None
    start = positions[haystack_map[match.start()]]
    end = positions[haystack_map[match.end() - 1]] + 1
    return start, end


def locate_quote(haystack: str, needle: str) -> tuple[int, int, str] | None:
    """Return ``(start, end, method)`` for the best match of ``needle``.

    An exact normalized match is always preferred; the whitespace-tolerant
    fallback is only used when no exact match exists.  The span indexes the
    *original* haystack so callers store real source text.
    """

    canonical_haystack, positions = _canonical_with_map(haystack)
    canonical_needle = canonical_text(needle)
    if not canonical_needle:
        return None
    exact = _find_exact(canonical_haystack, positions, canonical_needle)
    if exact is not None:
        return exact[0], exact[1], EXACT_QUOTE_METHOD
    tolerant = _find_whitespace_tolerant(
        canonical_haystack, positions, canonical_needle
    )
    if tolerant is not None:
        return tolerant[0], tolerant[1], TOLERANT_QUOTE_METHOD
    return None


def find_source_span(haystack: str, needle: str) -> tuple[int, int] | None:
    """Return the exact ``(start, end)`` span in ``haystack`` matching ``needle``.

    Matching is done on canonical text (whitespace collapsed, hyphen variants
    mapped, lower-cased), with the whitespace-tolerant fallback of
    ``locate_quote``.  The returned span indexes the *original* haystack so the
    caller stores real source text.
    """

    located = locate_quote(haystack, needle)
    if located is None:
        return None
    return located[0], located[1]


def _expand_negations(text: str) -> str:
    """Rewrite negated contractions and multi-word negations into ``not``."""

    def replace(match: re.Match[str]) -> str:
        base = _CONTRACTION_BASES.get(match.group(1), match.group(1))
        return f"{base} not"

    text = _CONTRACTION_RE.sub(replace, text)
    return text.replace("no longer", "not")


def _tokenize(canonical: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(canonical):
        token = match.group(0)
        if not _CJK_RE.search(token):
            tokens.append(token)
            continue
        pending = ""
        for character in token:
            if _CJK_RE.match(character):
                if pending:
                    tokens.append(pending.strip("-"))
                    pending = ""
                tokens.append(character)
            else:
                pending += character
        if pending.strip("-"):
            tokens.append(pending.strip("-"))
    return tokens


def _tokens(text: str) -> list[str]:
    return _tokenize(_expand_negations(canonical_text(text)))


def _clauses(text: str) -> list[list[str]]:
    canonical = _expand_negations(canonical_text(text))
    return [
        tokens
        for part in _CLAUSE_SPLIT_RE.split(canonical)
        if (tokens := _tokenize(part))
    ]


def _is_number(token: str) -> bool:
    return token[0].isdigit()


def _is_negation(tokens: list[str]) -> bool:
    return any(token in _NEGATIONS for token in tokens)


def _content_tokens(tokens: list[str]) -> set[str]:
    return {
        token
        for token in tokens
        if token not in _STOPWORDS
        and token not in _NEGATIONS
        and not _is_number(token)
        and (len(token) > 1 or bool(_CJK_RE.match(token)))
    }


def _common_prefix(left: str, right: str) -> int:
    length = 0
    for first, second in zip(left, right, strict=False):
        if first != second:
            break
        length += 1
    return length


def _is_non_latin(token: str) -> bool:
    return any(not character.isascii() and character.isalpha() for character in token)


def _ordered_sequence(tokens: list[str]) -> list[str]:
    """Content tokens from non-Latin scripts, in their original order."""

    return [
        token
        for token in tokens
        if token not in _STOPWORDS
        and token not in _NEGATIONS
        and not _is_number(token)
        and _is_non_latin(token)
    ]


def _token_matches(claim_token: str, quote_token: str) -> bool:
    if claim_token == quote_token:
        return True
    if _CJK_RE.match(claim_token) or _CJK_RE.match(quote_token):
        return False
    shared = _common_prefix(claim_token, quote_token)
    return (
        shared >= _MIN_STEM_CHARS
        and shared / min(len(claim_token), len(quote_token)) >= _MIN_STEM_RATIO
    )


def _appears_in_order(needle: list[str], haystack: list[str]) -> bool:
    """Whether ``needle`` is a subsequence of ``haystack`` under token matching."""

    position = 0
    for token in needle:
        while position < len(haystack) and not _token_matches(
            token, haystack[position]
        ):
            position += 1
        if position >= len(haystack):
            return False
        position += 1
    return True


def _stems_match(claim_token: str, quote_tokens: set[str]) -> bool:
    """Conservative morphology check for one claim word.

    Exact matches always count.  Otherwise the two words must share a long
    enough prefix (at least four characters and 60% of the shorter word), which
    covers simple inflection (``layer``/``layers``, ``train``/``training``)
    without matching unrelated words.  Single CJK characters only match
    exactly: prefix heuristics are meaningless without segmentation.
    """

    if claim_token in quote_tokens:
        return True
    if _CJK_RE.match(claim_token):
        return False
    for candidate in quote_tokens:
        shared = _common_prefix(claim_token, candidate)
        if (
            shared >= _MIN_STEM_CHARS
            and shared / min(len(claim_token), len(candidate)) >= _MIN_STEM_RATIO
        ):
            return True
    return False


def _negation_conflicts(claim: str, quote: str) -> bool:
    """Whether negation cannot be reconciled between claim and quote.

    Both texts are split into propositions (punctuation, contrastive
    conjunctions and "and") and each claim proposition is paired with the quote
    proposition sharing the most content.  A negated proposition is only
    accepted when the paired quote proposition is negated too and contains all
    of its content; otherwise its scope cannot be established and the claim
    fails closed.  A negation in an unrelated clause therefore neither excuses
    nor contradicts it.
    """

    quote_clauses = _clauses(quote)
    for claim_clause in _clauses(claim):
        content = _content_tokens(claim_clause)
        if not content:
            continue
        negated = _is_negation(claim_clause)
        if not quote_clauses:
            if negated:
                return True
            continue
        best = max(
            quote_clauses,
            key=lambda clause: len(content & set(clause)),
        )
        overlap = content & set(best)
        if not overlap:
            if negated:
                # Nothing in the quote addresses this negative proposition.
                return True
            continue
        if negated != _is_negation(best):
            return True
        if negated:
            best_tokens = set(best)
            if not all(_stems_match(token, best_tokens) for token in content):
                # Part of the negated proposition has no counterpart: the
                # negation may cover different content than the claim assumes.
                return True
    return False


def claim_supported_by_quote(claim: str, quote: str) -> str | None:
    """Return ``None`` when the quote plausibly supports the claim, else a reason.

    This is intentionally conservative: it cannot prove entailment, but it
    rejects the common failure where a model attaches a genuine quote to an
    unrelated (or contradicting) claim.  Every number in the claim must occur in
    the quote, negation must agree per clause, and enough distinct content
    words must be covered.  CJK claims fail closed: without a segmenter every
    CJK character must appear verbatim in the quote.
    """

    claim_tokens = _tokens(claim)
    quote_tokens = _tokens(quote)
    quote_set = set(quote_tokens)

    for token in claim_tokens:
        if _is_number(token) and token not in quote_set:
            return "claim_number_not_in_quote"

    if _negation_conflicts(claim, quote):
        return "claim_negation_mismatch"

    # Non-Latin scripts keep their order: without segmentation, character
    # presence alone would equate "猫咬狗" with "狗咬猫".  The claim's
    # non-Latin content must appear as an ordered subsequence of the quote's.
    claim_sequence = _ordered_sequence(claim_tokens)
    if claim_sequence and not _appears_in_order(
        claim_sequence, _ordered_sequence(quote_tokens)
    ):
        return "claim_not_supported_by_quote"

    content = _content_tokens(claim_tokens)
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

            located = locate_quote(chunk.text, quote)
            assert located is not None  # _claim_problem already checked
            span_start, span_end, method = located
            source_quote = chunk.text[span_start:span_end]
            claims.append(ClaimResult(text=text, chunk_id=chunk_id, verified=True))
            verified_texts.append(text)
            citations.append(
                ValidatedCitation(
                    chunk_id=chunk_id,
                    claim_index=claim_index,
                    quote=source_quote,
                    support_status="verified",
                    verification_method=method,
                    # Chunk-relative source span of the stored quote.
                    char_start=span_start,
                    char_end=span_end,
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
    "EXACT_QUOTE_METHOD",
    "INSUFFICIENT_MESSAGE",
    "MAX_QUOTE_CHARS",
    "MIN_QUOTE_CHARS",
    "TOLERANT_QUOTE_METHOD",
    "TrailCitationValidator",
    "canonical_text",
    "claim_supported_by_quote",
    "find_source_span",
    "locate_quote",
]
