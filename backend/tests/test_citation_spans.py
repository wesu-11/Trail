"""Citation coordinate contract: validator spans are chunk-relative.

``ValidatedCitation.char_start/char_end`` from the validator index the cited
chunk's text.  The QA service converts them to document offsets before
persistence/API responses; chunk-relative values must never leak into those.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

from app.interfaces import ValidatedCitation
from app.services.qa_service import QAService

QUOTE = "dropout rate of 0.5"
TEXT = (
    "We use a dropout rate of 0.5 in the encoder. "
    "Later we use a dropout rate of 0.5 in the decoder."
)
SECOND = TEXT.index(QUOTE, TEXT.index(QUOTE) + 1)


def _service() -> QAService:
    return QAService.__new__(QAService)


def _citation(start: int | None, end: int | None) -> ValidatedCitation:
    return ValidatedCitation(
        chunk_id=uuid.uuid4(),
        claim_index=0,
        quote=QUOTE,
        support_status="verified",
        char_start=start,
        char_end=end,
    )


def _chunk(char_start: int | None) -> SimpleNamespace:
    return SimpleNamespace(text=TEXT, char_start=char_start)


def test_validator_span_at_second_occurrence_becomes_document_offset() -> None:
    citation = _citation(SECOND, SECOND + len(QUOTE))
    located = _service()._locate_citation(citation, _chunk(char_start=1000))
    assert located.char_start == 1000 + SECOND
    assert located.char_end == 1000 + SECOND + len(QUOTE)


def test_unknown_chunk_offset_yields_none_not_chunk_relative() -> None:
    citation = _citation(SECOND, SECOND + len(QUOTE))
    located = _service()._locate_citation(citation, _chunk(char_start=None))
    assert located.char_start is None
    assert located.char_end is None


def test_invalid_span_with_ambiguous_quote_yields_none() -> None:
    # The quote occurs twice: guessing the first occurrence would mislocate
    # the citation, so offsets are None instead.
    citation = _citation(0, 5)
    located = _service()._locate_citation(citation, _chunk(char_start=1000))
    assert located.char_start is None
    assert located.char_end is None


def test_missing_span_with_ambiguous_quote_yields_none() -> None:
    citation = _citation(None, None)
    located = _service()._locate_citation(citation, _chunk(char_start=1000))
    assert located.char_start is None
    assert located.char_end is None


def test_invalid_span_falls_back_only_when_quote_is_unique() -> None:
    citation = _citation(0, 5)
    chunk = SimpleNamespace(
        text="We use a dropout rate of 0.5 in the encoder.", char_start=1000
    )
    located = _service()._locate_citation(citation, chunk)
    first = chunk.text.index(QUOTE)
    assert located.char_start == 1000 + first
    assert located.char_end == 1000 + first + len(QUOTE)


def test_missing_span_falls_back_when_quote_is_unique() -> None:
    citation = _citation(None, None)
    chunk = SimpleNamespace(
        text="We use a dropout rate of 0.5 in the encoder.", char_start=1000
    )
    located = _service()._locate_citation(citation, chunk)
    first = chunk.text.index(QUOTE)
    assert located.char_start == 1000 + first
