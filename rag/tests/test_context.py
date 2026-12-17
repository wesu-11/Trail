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


# -- Task 7: coverage-preserving selection ------------------------------------


def test_same_vocabulary_different_passage_is_not_deduplicated():
    # Identical word sets (Jaccard 1.0) but a different passage: a bag-of-words
    # overlap rule would discard the second chunk even though it says the
    # opposite thing.
    first = make_chunk(text="The cat sat on the mat.", score=0.9)
    second = make_chunk(text="The mat sat on the cat.", score=0.8)
    bundle = TrailContextBuilder().build([first, second], "question")
    assert [chunk.chunk_id for chunk in bundle.chunks] == [
        first.chunk_id,
        second.chunk_id,
    ]
    assert "overlapping_chunks_removed" not in bundle.warnings


def test_overlap_dedup_keeps_chunk_with_a_unique_number():
    kept = make_chunk(
        text="We train for 100 epochs with batch size 32 and Adam on the full dataset.",
        score=0.9,
    )
    redundant = make_chunk(
        text="We train for 100 epochs with batch size 32 and Adam.",
        score=0.8,
    )
    unique_number = make_chunk(
        text="We train for 100 epochs with batch size 64 and Adam.",
        score=0.7,
    )
    bundle = TrailContextBuilder().build(
        [kept, redundant, unique_number], "question", max_chunks=8
    )
    ids = [chunk.chunk_id for chunk in bundle.chunks]
    assert kept.chunk_id in ids
    assert unique_number.chunk_id in ids
    assert redundant.chunk_id not in ids
    assert "overlapping_chunks_removed" in bundle.warnings


def test_section_diversity_promotes_unrepresented_section():
    method_a = make_chunk(text="Method detail A.", section_path="3 Method", score=0.9)
    method_b = make_chunk(text="Method detail B.", section_path="3 Method", score=0.8)
    method_c = make_chunk(text="Method detail C.", section_path="3 Method", score=0.7)
    method_d = make_chunk(text="Method detail D.", section_path="3 Method", score=0.6)
    results = make_chunk(
        text="Accuracy improved by 4 points.", section_path="5 Results", score=0.5
    )
    bundle = TrailContextBuilder().build(
        [method_a, method_b, method_c, method_d, results], "question", max_chunks=4
    )
    ids = [chunk.chunk_id for chunk in bundle.chunks]
    assert results.chunk_id in ids
    assert "section_diversity_promoted" in bundle.warnings


def test_token_budget_is_an_upper_bound_on_the_rendered_prompt():
    chunks = [
        make_chunk(text=f"Passage {index}: " + "word " * 20, score=0.9 - index * 0.1)
        for index in range(3)
    ]
    builder = TrailContextBuilder(token_counter=len)
    generous = builder.build(chunks, "question", token_budget=10_000, max_chunks=8)
    exact_budget = generous.estimated_tokens
    at_budget = builder.build(
        chunks, "question", token_budget=exact_budget, max_chunks=8
    )
    assert len(at_budget.chunks) == len(generous.chunks)
    assert at_budget.estimated_tokens <= exact_budget
    under_budget = builder.build(
        chunks, "question", token_budget=exact_budget - 1, max_chunks=8
    )
    assert len(under_budget.chunks) < len(generous.chunks)
    assert under_budget.estimated_tokens <= exact_budget - 1


def test_token_counter_receives_every_rendered_piece():
    calls: list[str] = []

    def counting(text: str) -> int:
        calls.append(text)
        return len(text)

    chunk = make_chunk(text="We use a dropout rate of 0.5.")
    TrailContextBuilder(token_counter=counting).build([chunk], "What dropout?")
    joined = "".join(calls)
    assert INSTRUCTIONS in joined or any(INSTRUCTIONS in call for call in calls)
    assert "What dropout?" in joined
    assert chunk.text in joined
