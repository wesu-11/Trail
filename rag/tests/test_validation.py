from __future__ import annotations

import uuid

import pytest
from app.interfaces import GenerationError

from rag.tests.helpers import make_chunk
from rag.validation import INSUFFICIENT_MESSAGE, TrailCitationValidator

CHUNK_TEXT = "We use a dropout rate of 0.5 in every layer of the encoder."


@pytest.fixture
def chunk():
    return make_chunk(text=CHUNK_TEXT)


@pytest.fixture
def validator():
    return TrailCitationValidator()


def _output(claims, *, insufficient=False, answer="Model answer prose."):
    return {
        "answer": answer,
        "claims": claims,
        "insufficient_evidence": insufficient,
        "reason": None,
    }


def test_valid_claim_is_verified(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "The dropout rate is 0.5.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "dropout rate of 0.5",
                }
            ]
        ),
        [chunk],
    )
    assert result.verification_status == "verified"
    assert result.insufficient_evidence is False
    assert len(result.claims) == 1
    assert result.claims[0].verified is True
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.support_status == "verified"
    assert citation.claim_index == 0
    # The stored quote is the exact source substring.
    assert citation.quote in chunk.text


def test_whitespace_and_case_differences_still_match(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "Dropout is used.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "DROPOUT   rate of 0.5",
                }
            ]
        ),
        [chunk],
    )
    assert result.verification_status == "verified"
    assert result.citations[0].quote == "dropout rate of 0.5"


def test_unknown_chunk_id_is_dropped(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "Claim.",
                    "chunk_id": str(uuid.uuid4()),
                    "quote": "dropout rate of 0.5",
                }
            ]
        ),
        [chunk],
    )
    assert result.verification_status == "insufficient"
    assert result.insufficient_evidence is True
    assert result.citations == []
    assert result.claims[0].reason == "chunk_not_retrieved"


def test_invalid_uuid_is_dropped(validator, chunk):
    result = validator.validate(
        _output([{"text": "Claim.", "chunk_id": "not-a-uuid", "quote": "x" * 20}]),
        [chunk],
    )
    assert result.verification_status == "insufficient"
    assert result.claims[0].chunk_id is None


def test_quote_not_in_chunk_is_dropped(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "Claim.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "this sentence is absent from the source",
                }
            ]
        ),
        [chunk],
    )
    assert result.verification_status == "insufficient"
    assert result.claims[0].reason == "quote_not_found"


def test_url_in_quote_is_dropped(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "See the paper.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "https://arxiv.org/abs/2401.00001",
                }
            ]
        ),
        [chunk],
    )
    assert result.claims[0].reason == "url_in_claim"


def test_short_quote_is_dropped(validator, chunk):
    result = validator.validate(
        _output([{"text": "Claim.", "chunk_id": str(chunk.chunk_id), "quote": "0.5"}]),
        [chunk],
    )
    assert result.claims[0].reason == "quote_too_short"


def test_empty_claim_text_is_dropped(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "   ",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "dropout rate of 0.5",
                }
            ]
        ),
        [chunk],
    )
    assert result.claims[0].reason == "empty_claim_text"


def test_partial_answer_never_returns_model_prose(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "The dropout rate is 0.5.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "dropout rate of 0.5",
                },
                {
                    "text": "The model uses twelve layers.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "twelve layers of attention",
                },
            ],
            answer="The dropout rate is 0.5 and the model uses twelve layers.",
        ),
        [chunk],
    )
    assert result.verification_status == "partial"
    assert result.insufficient_evidence is False
    assert result.dropped_claim_count == 1
    # Only the verified claim text appears; unsupported prose is gone.
    assert result.answer_text == "The dropout rate is 0.5."
    assert "twelve layers" not in result.answer_text
    assert len(result.citations) == 1


def test_all_claims_dropped_is_insufficient_not_partial(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "Unsupported claim.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "not in the chunk at all",
                }
            ]
        ),
        [chunk],
    )
    assert result.verification_status == "insufficient"
    assert result.insufficient_evidence is True
    assert result.answer_text == INSUFFICIENT_MESSAGE
    assert result.citations == []


def test_model_reported_insufficient_evidence(validator, chunk):
    result = validator.validate(_output([], insufficient=True), [chunk])
    assert result.verification_status == "insufficient"
    assert result.insufficient_evidence is True
    assert result.answer_text == INSUFFICIENT_MESSAGE


def test_no_claims_without_insufficient_flag_is_provider_failure(validator, chunk):
    with pytest.raises(GenerationError) as excinfo:
        validator.validate(_output([]), [chunk])
    assert excinfo.value.code == "invalid_model_output"


def test_schema_violation_raises_instead_of_abstaining(validator, chunk):
    output = _output(
        [
            {
                "text": "Claim.",
                "chunk_id": str(chunk.chunk_id),
                "quote": "dropout rate of 0.5",
                "page": 4,
            }
        ]
    )
    with pytest.raises(GenerationError):
        validator.validate(output, [chunk])


# -- adversarial claim-to-evidence checks ---------------------------------


def _claim(validator, chunk, text, quote):
    return validator.validate(
        _output(
            [
                {
                    "text": text,
                    "chunk_id": str(chunk.chunk_id),
                    "quote": quote,
                }
            ]
        ),
        [chunk],
    )


def test_real_quote_attached_to_unrelated_claim_is_not_verified(validator, chunk):
    # The quote exists verbatim in the chunk but says nothing about layers.
    result = _claim(
        validator,
        chunk,
        "The model uses twelve attention layers.",
        "dropout rate of 0.5",
    )
    assert result.verification_status == "insufficient"
    assert result.claims[0].verified is False
    assert result.claims[0].reason == "claim_not_supported_by_quote"
    assert result.citations == []


def test_fabricated_number_is_not_verified(validator, chunk):
    result = _claim(validator, chunk, "The dropout rate is 0.3.", "dropout rate of 0.5")
    assert result.claims[0].reason == "claim_number_not_in_quote"
    assert result.verification_status == "insufficient"


def test_number_must_appear_verbatim(validator, chunk):
    result = _claim(
        validator, chunk, "Dropout is applied to all 12 layers.", "dropout rate of 0.5"
    )
    assert result.claims[0].reason == "claim_number_not_in_quote"


def test_negated_claim_against_positive_quote_is_rejected(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "Dropout was not used in the encoder.",
        "dropout rate of 0.5 in every layer",
    )
    assert result.claims[0].reason == "claim_negation_mismatch"
    assert result.verification_status == "insufficient"


def test_paraphrase_with_matching_content_is_verified(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "A dropout rate of 0.5 was applied in each encoder layer.",
        "dropout rate of 0.5 in every layer",
    )
    assert result.verification_status == "verified"
    assert result.claims[0].verified is True


def test_plural_and_inflection_are_tolerated(validator):
    source = make_chunk(
        text="The optimizer updates parameters with Adam during training."
    )
    result = _claim(
        validator,
        source,
        "The optimizer updated the parameter with Adam.",
        "optimizer updates parameters with Adam",
    )
    assert result.verification_status == "verified"


def test_one_supported_and_one_hallucinated_claim_is_partial(validator, chunk):
    result = validator.validate(
        _output(
            [
                {
                    "text": "The dropout rate is 0.5.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "dropout rate of 0.5",
                },
                {
                    "text": "The model has twelve layers.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "in every layer of the encoder",
                },
            ]
        ),
        [chunk],
    )
    assert result.verification_status == "partial"
    assert result.dropped_claim_count == 1
    assert result.answer_text == "The dropout rate is 0.5."
    assert len(result.citations) == 1


def test_claim_supported_by_quote_is_directly_testable():
    from rag.validation import claim_supported_by_quote

    assert claim_supported_by_quote("Dropout is 0.5.", "dropout rate of 0.5") is None
    assert (
        claim_supported_by_quote("Dropout is 0.7.", "dropout rate of 0.5")
        == "claim_number_not_in_quote"
    )
    assert (
        claim_supported_by_quote("Accuracy was 90%.", "dropout rate of 0.5")
        == "claim_number_not_in_quote"
    )
