from __future__ import annotations

import re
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


# -- clause-level negation and contractions --------------------------------


def test_negated_contraction_is_not_verified_against_positive_quote(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "The encoder doesn't use dropout.",
        "dropout rate of 0.5 in every layer",
    )
    assert result.claims[0].reason == "claim_negation_mismatch"
    assert result.verification_status == "insufficient"


def test_negation_in_another_clause_does_not_verify_contradiction(validator):
    source = make_chunk(
        text=(
            "We do not use dropout in the decoder; "
            "the encoder uses dropout in every layer."
        )
    )
    # The claim contradicts the clause that actually talks about the encoder,
    # even though the quote contains a negation elsewhere.
    result = _claim(
        validator,
        source,
        "Dropout is not used in the encoder.",
        "We do not use dropout in the decoder; the encoder uses dropout",
    )
    assert result.claims[0].reason == "claim_negation_mismatch"
    assert result.verification_status == "insufficient"


def test_negation_in_another_clause_does_not_reject_supported_claim(validator):
    source = make_chunk(
        text=(
            "We do not use dropout in the decoder; "
            "the encoder uses dropout in every layer."
        )
    )
    result = _claim(
        validator,
        source,
        "The encoder uses dropout.",
        "We do not use dropout in the decoder; the encoder uses dropout",
    )
    assert result.verification_status == "verified"


def test_negation_in_matching_clause_is_verified(validator):
    source = make_chunk(
        text=(
            "We do not use dropout in the decoder; "
            "the encoder uses dropout in every layer."
        )
    )
    result = _claim(
        validator,
        source,
        "Dropout is not used in the decoder.",
        "We do not use dropout in the decoder; the encoder uses dropout",
    )
    assert result.verification_status == "verified"


def test_no_longer_counts_as_negation(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "Dropout is no longer used.",
        "dropout rate of 0.5 in every layer",
    )
    assert result.claims[0].reason == "claim_negation_mismatch"


# -- non-Latin claims ------------------------------------------------------


def test_unrelated_chinese_claim_is_not_auto_verified(validator, chunk):
    # No Chinese token occurs in the English quote: the claim must not pass
    # just because tokenization found nothing to check.
    result = _claim(
        validator,
        chunk,
        "该模型有十二层注意力。",
        "dropout rate of 0.5",
    )
    assert result.claims[0].reason == "claim_not_supported_by_quote"
    assert result.verification_status == "insufficient"


def test_chinese_claim_cannot_verify_on_a_shared_latin_word_only(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "该模型有十二层 dropout。",
        "dropout rate of 0.5",
    )
    assert result.claims[0].reason == "claim_not_supported_by_quote"


def test_chinese_claim_matching_chinese_quote_is_verified(validator):
    source = make_chunk(text="本模型使用了 Dropout 和 Adam 优化器。")
    result = _claim(validator, source, "本模型使用了 dropout。", "本模型使用了 Dropout")
    assert result.verification_status == "verified"


def test_chinese_negation_is_detected(validator):
    source = make_chunk(text="模型使用了 dropout。")
    result = _claim(validator, source, "模型不使用 dropout。", "模型使用了 dropout")
    assert result.claims[0].reason == "claim_negation_mismatch"


def test_unrelated_cyrillic_claim_is_not_auto_verified(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "Модель использует двенадцать слоёв внимания.",
        "dropout rate of 0.5",
    )
    assert result.claims[0].reason == "claim_not_supported_by_quote"


def test_cyrillic_claim_matching_cyrillic_quote_is_verified(validator):
    source = make_chunk(text="Мы используем dropout со скоростью 0.5 в каждом слое.")
    result = _claim(
        validator,
        source,
        "Мы используем dropout 0.5.",
        "Мы используем dropout со скоростью 0.5",
    )
    assert result.verification_status == "verified"


def test_cyrillic_word_order_is_preserved(validator):
    # Same words, reversed roles: "the dog bites the cat" is not "the cat bites
    # the dog", even though every word appears in the quote.
    source = make_chunk(text="Кошка кусает собаку на улице.")
    result = _claim(
        validator,
        source,
        "Собака кусает кошку.",
        "Кошка кусает собаку",
    )
    assert result.claims[0].reason == "claim_not_supported_by_quote"
    assert result.verification_status == "insufficient"


def test_cyrillic_negation_is_detected(validator):
    source = make_chunk(text="Модель использует dropout.")
    result = _claim(
        validator, source, "Модель не использует dropout.", "Модель использует dropout"
    )
    assert result.claims[0].reason == "claim_negation_mismatch"


# -- CJK character order ---------------------------------------------------


def test_cjk_character_order_is_preserved(validator):
    # 猫咬狗 (the cat bites the dog) must not match 狗咬猫 (the dog bites the cat).
    source = make_chunk(text="在这个故事里，狗咬了猫，猫就逃跑了。")
    result = _claim(validator, source, "猫咬狗。", "狗咬了猫，猫就逃跑了")
    assert result.claims[0].reason == "claim_not_supported_by_quote"
    assert result.verification_status == "insufficient"


def test_cjk_subsequence_with_interleaved_characters_is_verified(validator):
    source = make_chunk(text="猫轻轻地咬了狗一口，然后跑开了。")
    result = _claim(validator, source, "猫咬狗。", "猫轻轻地咬了狗一口，然后跑开了")
    assert result.verification_status == "verified"


# -- "and" compounds and negation ------------------------------------------


def test_and_compound_supported_positive_with_unrelated_negative_is_rejected(
    validator, chunk
):
    result = _claim(
        validator,
        chunk,
        "Dropout is used and the moon is not blue.",
        "dropout rate of 0.5",
    )
    assert result.claims[0].reason == "claim_negation_mismatch"
    assert result.verification_status == "insufficient"


def test_and_compound_contradicted_claim_with_valid_clause_is_rejected(
    validator, chunk
):
    result = _claim(
        validator,
        chunk,
        "Dropout is not used and the encoder has layers.",
        "dropout rate of 0.5 in every layer of the encoder",
    )
    assert result.claims[0].reason == "claim_negation_mismatch"
    assert result.verification_status == "insufficient"


@pytest.mark.parametrize(
    "claim",
    [
        "Dropout is used and the moon is not blue.",
        "The moon is not blue and dropout is used.",
        "Dropout is not used and the encoder has layers.",
        "The encoder has layers and dropout is not used.",
    ],
)
def test_and_compound_mixed_polarity_is_rejected_in_both_orders(
    validator, chunk, claim
):
    result = _claim(
        validator,
        chunk,
        claim,
        "dropout rate of 0.5 in every layer of the encoder",
    )
    assert result.claims[0].verified is False
    assert result.verification_status == "insufficient"


def test_and_compound_with_both_clauses_supported_is_verified(validator):
    source = make_chunk(text="We use dropout and Adam as the optimizer.")
    result = _claim(
        validator,
        source,
        "Dropout is used and the optimizer is Adam.",
        "We use dropout and Adam as the optimizer",
    )
    assert result.verification_status == "verified"


@pytest.mark.parametrize(
    "claim",
    [
        "The encoder uses dropout and the model is not deep.",
        "The model is not deep and the encoder uses dropout.",
    ],
)
def test_and_compound_contradiction_is_not_masked_by_another_clause(validator, claim):
    # The quote contains a negation (decoder) and all claim words, so a global
    # negation check would accept the contradicted "not deep" claim.
    quote = (
        "We do not use dropout in the decoder; "
        "the encoder uses dropout and the model is deep"
    )
    source = make_chunk(text=f"{quote}.")
    result = _claim(validator, source, claim, quote)
    assert result.claims[0].verified is False
    assert result.verification_status == "insufficient"


# -- Attention Is All You Need: extraction spacing vs model quotes ---------

# The PDF text layer of 1706.03762 often has no spaces between words, which is
# what the extractor stores.  Gemini quotes the properly spaced text.
ATTENTION_CONCATENATED = (
    "Thedominantsequencetransductionmodelsarebasedoncomplexrecurrent"
    "orconvolutionalneuralnetworksthatincludeanencoderandadecoder."
)
ATTENTION_SPACED = (
    "The dominant sequence transduction models are based on complex recurrent "
    "or convolutional neural networks that include an encoder and a decoder."
)


def test_spaced_quote_matches_concatenated_extraction(validator):
    source = make_chunk(text=ATTENTION_CONCATENATED)
    result = _claim(
        validator,
        source,
        "Sequence transduction models use recurrent or convolutional networks "
        "with an encoder and a decoder.",
        ATTENTION_SPACED,
    )
    assert result.verification_status == "verified"
    citation = result.citations[0]
    assert citation.verification_method == "whitespace_tolerant_quote_match"
    # The citation is the exact source span, not the model's spaced wording.
    assert citation.quote in source.text
    assert " " not in citation.quote
    assert citation.char_start is not None and citation.char_end is not None
    assert source.text[citation.char_start : citation.char_end] == citation.quote


def test_quote_tolerates_space_before_punctuation(validator):
    source = make_chunk(
        text=(
            "We employ a residual connection around each sub-layer , "
            "followed by layer normalization ."
        )
    )
    result = _claim(
        validator,
        source,
        "Residual connections and layer normalization are used.",
        "residual connection around each sub-layer, followed by layer normalization.",
    )
    assert result.verification_status == "verified"
    citation = result.citations[0]
    assert citation.quote.endswith("normalization .")


def test_exact_match_is_preferred_over_tolerant_match(validator):
    source = make_chunk(text=ATTENTION_SPACED)
    result = _claim(
        validator,
        source,
        "Sequence transduction models use recurrent or convolutional networks "
        "with an encoder and a decoder.",
        ATTENTION_SPACED,
    )
    assert result.verification_status == "verified"
    assert result.citations[0].verification_method == "normalized_quote_match"


def test_tolerant_match_still_rejects_a_fabricated_number(validator):
    source = make_chunk(text=ATTENTION_CONCATENATED)
    result = _claim(
        validator,
        source,
        "The model stacks 12 encoder layers.",
        "The model stacks 12 encoder layers",
    )
    assert result.claims[0].reason == "quote_not_found"
    assert result.verification_status == "insufficient"


def test_tolerant_match_requires_the_same_word_order(validator):
    source = make_chunk(
        text="the encoder and a decoder that include convolutional networks"
    )
    result = _claim(
        validator,
        source,
        "Convolutional networks include an encoder.",
        "networks convolutional include encoder",
    )
    assert result.claims[0].reason == "quote_not_found"


def test_tolerant_match_cannot_drop_punctuation(validator):
    source = make_chunk(text="We describe the models, which use attention.")
    result = _claim(
        validator,
        source,
        "The models use attention.",
        "the models which use attention",
    )
    assert result.claims[0].reason == "quote_not_found"


def test_locate_quote_reports_the_matching_method():
    from rag.validation import locate_quote

    exact = locate_quote("the model uses attention.", "model uses attention")
    assert exact is not None and exact[2] == "normalized_quote_match"
    tolerant = locate_quote("themodelusesattention.", "model uses attention")
    assert tolerant is not None and tolerant[2] == "whitespace_tolerant_quote_match"
    assert locate_quote("nothing here.", "model uses attention") is None


ATTENTION_FUNCTION_SPACED = (
    "An attention function can be described as mapping a query and a set of "
    "key-value pairs to an output"
)
ATTENTION_FUNCTION_CONCATENATED = (
    "Anattentionfunctioncanbedescribedasmappingaqueryandasetofkey-valuepairstoanoutput"
)


def test_attention_function_passage_from_concatenated_text(validator):
    source = make_chunk(text=ATTENTION_FUNCTION_CONCATENATED)
    result = _claim(
        validator,
        source,
        "Attention maps a query and key-value pairs to an output.",
        ATTENTION_FUNCTION_SPACED,
    )
    assert result.verification_status == "verified"
    citation = result.citations[0]
    assert citation.verification_method == "whitespace_tolerant_quote_match"
    # The stored quote is the exact (unspaced) source span.
    assert citation.quote in source.text
    assert " " not in citation.quote


def test_particular_attention_passage_with_line_break_spacing(validator):
    source = make_chunk(
        text=(
            'Wecallourparticularattention "Scaled Dot-Product Attention" '
            "(Figure 2). The input consists of queries and keys"
        )
    )
    result = _claim(
        validator,
        source,
        "The authors call their mechanism Scaled Dot-Product Attention.",
        'we call our particular attention "scaled dot-product attention"',
    )
    assert result.verification_status == "verified"
    assert result.citations[0].verification_method == (
        "whitespace_tolerant_quote_match"
    )


def test_tolerant_match_rejects_changed_content_in_the_same_passage(validator):
    source = make_chunk(text=ATTENTION_FUNCTION_CONCATENATED)
    result = _claim(
        validator,
        source,
        "Attention maps a query and key-value pairs to a loss.",
        "An attention function can be described as mapping a query and a set "
        "of key-value pairs to a loss",
    )
    assert result.claims[0].reason == "quote_not_found"
    assert result.verification_status == "insufficient"


# -- exact Attention Is All You Need source passage ------------------------
#
# "How does the paper define an attention function, and how is its output
#  computed from the values?"
#
# The sentence explaining the weighted sum is split across pages 3-4 by the
# Figure 2 float.  Before the fix the figure band sat between "weighted sum"
# and "of the values", so a contiguous Gemini quote of the sentence could never
# match the chunk.

ATTENTION_SOURCE_LINES = {
    3: [
        (681.2, "3.2 Attention"),
        (
            701.3,
            "An attention function can be described as mapping a query and a set "
            "of key-value pairs to an output,",
        ),
        (
            712.2,
            "where the query, keys, values, and output are all vectors. The "
            "output is computed as a weighted sum",
        ),
    ],
    4: [
        (70.9, "Scaled Dot-Product Attention"),
        (70.9, "Multi-Head Attention"),
        (
            274.2,
            "Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head "
            "Attention consists of several",
        ),
        (285.1, "attention layers running in parallel."),
        (
            316.9,
            "of the values, where the weight assigned to each value is computed "
            "by a compatibility function of the",
        ),
        (327.8, "query with the corresponding key."),
    ],
}

WEIGHTED_SUM_QUOTE = (
    "The output is computed as a weighted sum of the values, where the weight "
    "assigned to each value is computed by a compatibility function of the "
    "query with the corresponding key."
)


def _attention_extraction():
    from rag.ingestion.types import Line, PageText, RawExtraction

    pages = [
        PageText(
            number=number,
            width=612.0,
            height=792.0,
            lines=[
                Line(text=text, page=number, x0=108.0, x1=504.0, top=top, size=10.0)
                for top, text in lines
            ],
        )
        for number, lines in ATTENTION_SOURCE_LINES.items()
    ]
    return RawExtraction(
        pages=pages, parser_name="test", parser_version="1", warnings=[]
    )


def test_attention_weighted_sum_claim_is_verified_end_to_end():
    from rag.ingestion.chunking import SectionAwareChunker
    from rag.ingestion.config import IngestionConfig
    from rag.ingestion.structure import build_structured_document
    from rag.tests.helpers import make_chunk

    document = build_structured_document(_attention_extraction())
    # The interrupted sentence is contiguous in the document text (modulo the
    # line break that normalization collapses).
    assert re.search(r"weighted sum\s+of the values", document.text)

    chunks = SectionAwareChunker(IngestionConfig()).chunk(document)
    span = next(chunk for chunk in chunks if "weighted sum" in chunk.text)
    retrieved = make_chunk(
        text=span.text,
        section_path=span.section_path,
        page_start=span.page_start,
        page_end=span.page_end,
    )

    output = {
        "answer": "Attention maps a query and key-value pairs to an output.",
        "claims": [
            {
                "text": (
                    "The output is a weighted sum of the values, weighted by a "
                    "compatibility function of the query and key."
                ),
                "chunk_id": str(retrieved.chunk_id),
                "quote": WEIGHTED_SUM_QUOTE,
            }
        ],
        "insufficient_evidence": False,
        "reason": None,
    }
    result = TrailCitationValidator().validate(output, [retrieved])

    assert result.verification_status == "verified"
    assert result.insufficient_evidence is False
    citation = result.citations[0]
    # Exact source span, preserved chunk ID and metadata.
    assert citation.quote in span.text
    assert citation.chunk_id == retrieved.chunk_id
    assert retrieved.section_path == "3.2 Attention"
    assert retrieved.page_start == 3
    assert retrieved.page_end == 4
    # The quote is the exact source slice, so its offset is well-defined.
    assert span.text[span.text.find(citation.quote) :][: len(citation.quote)] == (
        citation.quote
    )


# -- source spans and quote selection --------------------------------------


def test_verified_citation_records_the_source_span(validator, chunk):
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
    citation = result.citations[0]
    assert citation.char_start is not None and citation.char_end is not None
    assert chunk.text[citation.char_start : citation.char_end] == citation.quote


def test_tolerant_citation_span_is_the_exact_source_text(validator):
    source = make_chunk(text=ATTENTION_CONCATENATED)
    result = _claim(
        validator,
        source,
        "Sequence transduction models use recurrent or convolutional networks.",
        "The dominant sequence transduction models are based on complex "
        "recurrent or convolutional",
    )
    citation = result.citations[0]
    assert citation.verification_method == "whitespace_tolerant_quote_match"
    assert source.text[citation.char_start : citation.char_end] == citation.quote


def test_ellipsis_quote_is_rejected(validator, chunk):
    result = _claim(
        validator,
        chunk,
        "Dropout is used in every layer.",
        "dropout rate of 0.5 ... in every layer",
    )
    assert result.claims[0].reason == "quote_not_found"
    assert result.verification_status == "insufficient"


def test_quote_stitched_from_two_chunks_is_rejected(validator):
    first = make_chunk(text="The encoder uses dropout in every layer.")
    second = make_chunk(text="The decoder uses layer normalization.")
    result = validator.validate(
        _output(
            [
                {
                    "text": "The encoder uses dropout and the decoder uses layer "
                    "normalization.",
                    "chunk_id": str(first.chunk_id),
                    "quote": "The encoder uses dropout in every layer. The decoder "
                    "uses layer normalization",
                }
            ]
        ),
        [first, second],
    )
    assert result.claims[0].reason == "quote_not_found"
    assert result.citations == []


def test_quote_from_another_chunk_is_rejected(validator):
    cited = make_chunk(text="The optimizer is Adam.")
    other = make_chunk(text="We use a dropout rate of 0.5 in every layer.")
    result = validator.validate(
        _output(
            [
                {
                    "text": "Dropout is 0.5.",
                    "chunk_id": str(cited.chunk_id),
                    "quote": "dropout rate of 0.5",
                }
            ]
        ),
        [cited, other],
    )
    assert result.claims[0].reason == "quote_not_found"


def test_claim_quote_must_come_from_its_assigned_chunk(validator):
    first = make_chunk(text="We train with Adam for 100 epochs.")
    second = make_chunk(text="We use a batch size of 1024 images.")
    result = validator.validate(
        _output(
            [
                {
                    "text": "Training uses batches of 1024 images.",
                    "chunk_id": str(first.chunk_id),
                    "quote": "We use a batch size of 1024 images",
                }
            ]
        ),
        [first, second],
    )
    # The quote exists in a retrieved chunk, but not in the one the claim cites.
    assert result.claims[0].reason == "quote_not_found"
    assert result.verification_status == "insufficient"
