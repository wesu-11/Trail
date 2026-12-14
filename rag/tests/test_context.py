from __future__ import annotations

from rag.context import INSTRUCTIONS, TrailContextBuilder
from rag.tests.helpers import make_chunk


def test_empty_candidates_return_empty_context():
    bundle = TrailContextBuilder().build([], "What dropout rate was used?")
    assert bundle.prompt == ""
    assert bundle.chunks == []
    assert "no_candidate_chunks" in bundle.warnings


def test_prompt_contains_question_sources_and_exact_text():
    chunk = make_chunk(text="We use a dropout rate of 0.5.")
    bundle = TrailContextBuilder().build([chunk], "What dropout rate was used?")

    assert "What dropout rate was used?" in bundle.prompt
    assert INSTRUCTIONS in bundle.prompt
    assert str(chunk.chunk_id) in bundle.prompt
    assert "section=3 Method" in bundle.prompt
    assert "pages=4-4" in bundle.prompt
    assert "We use a dropout rate of 0.5." in bundle.prompt
    assert bundle.chunks == [chunk]
    assert bundle.estimated_tokens > 0


def test_max_chunks_is_enforced():
    chunks = [
        make_chunk(text=f"Distinct passage number {index}.") for index in range(5)
    ]
    bundle = TrailContextBuilder().build(chunks, "question", max_chunks=2)
    assert len(bundle.chunks) == 2
    assert "max_chunks_reached" in bundle.warnings


def test_token_budget_is_enforced():
    chunks = [make_chunk(text="word " * 400) for _ in range(3)]
    bundle = TrailContextBuilder().build(
        chunks, "question", token_budget=600, max_chunks=8
    )
    assert len(bundle.chunks) < 3
    assert "token_budget_reached" in bundle.warnings


def test_exact_duplicate_text_is_removed():
    first = make_chunk(text="Same passage exactly.", score=0.9)
    second = make_chunk(text="Same passage exactly.", score=0.5)
    bundle = TrailContextBuilder().build([first, second], "question")
    assert bundle.chunks == [first]
    assert "overlapping_chunks_removed" in bundle.warnings


def test_overlapping_chunk_is_removed():
    long_text = "Sentence one. Sentence two. Sentence three. Sentence four."
    shorter = "Sentence one. Sentence two. Sentence three."
    kept = make_chunk(text=long_text, section_path="1 Intro", score=0.9)
    overlapping = make_chunk(text=shorter, section_path="1 Intro", score=0.8)
    bundle = TrailContextBuilder().build([kept, overlapping], "question")
    assert bundle.chunks == [kept]
    assert "overlapping_chunks_removed" in bundle.warnings


def test_no_usable_chunks_when_budget_too_small():
    bundle = TrailContextBuilder().build(
        [make_chunk(text="A long passage " * 50)], "question", token_budget=10
    )
    assert bundle.prompt == ""
    assert bundle.chunks == []
    assert "no_usable_chunks" in bundle.warnings


def test_prompt_states_exact_quote_rules():
    chunk = make_chunk(text="We use a dropout rate of 0.5.")
    prompt = TrailContextBuilder().build([chunk], "What dropout rate?").prompt
    # The quote rules the validator enforces must be stated to the model.
    assert "verbatim" in prompt
    assert "contiguous" in prompt
    assert "no ellipses" in prompt
    assert "one claim per source" in prompt
