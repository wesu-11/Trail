"""Controlled answer-completeness cases on the Task 5 evaluation harness.

These use small synthetic papers whose evidence was written (and whose quotes
are asserted to be exact substrings) by the test itself -- they are independent
of the 36 provisional dataset questions, whose relevance and answerability
labels are still ``needs_review``.  Nothing here presents those provisional
labels as gold-standard metrics.
"""

from __future__ import annotations

import uuid

from app.interfaces import RetrievedChunk

from rag.context import TrailContextBuilder
from rag.evaluation import (
    EvaluationCase,
    EvaluationHarness,
    HumanVerifiedEvidence,
    RelevanceJudgment,
)
from rag.generation import MockLLMProvider
from rag.validation import TrailCitationValidator

INDEX = "controlled-index-v4"


class StaticRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[tuple[str, list, int, str]] = []

    def retrieve(self, question, paper_ids, limit, index_version):
        self.calls.append((question, list(paper_ids), limit, index_version))
        return list(self.chunks)[:limit]


def _chunk(
    paper_id: uuid.UUID,
    text: str,
    *,
    section: str,
    score: float,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        paper_id=paper_id,
        text=text,
        score=score,
        section_path=section,
        page_start=1,
        page_end=1,
        char_start=0,
        char_end=len(text),
    )


def _output(claims: list[tuple[str, RetrievedChunk, str]]) -> dict:
    return {
        "answer": " ".join(text for text, _chunk, _quote in claims),
        "claims": [
            {"text": text, "chunk_id": str(chunk.chunk_id), "quote": quote}
            for text, chunk, quote in claims
        ],
        "insufficient_evidence": False,
        "reason": None,
    }


def _run(case: EvaluationCase, chunks: list[RetrievedChunk], output: dict):
    harness = EvaluationHarness(
        retriever=StaticRetriever(chunks),
        context_builder=TrailContextBuilder(),
        generator=MockLLMProvider(output),
        validator=TrailCitationValidator(),
        paper_index_resolver=lambda _paper_id: INDEX,
    )
    return harness.run([case])


def test_multi_section_question_is_fully_answered_and_human_verified():
    paper_id = uuid.uuid4()
    method = _chunk(
        paper_id,
        "The model uses a dropout rate of 0.5 during training.",
        section="3 Method",
        score=0.9,
    )
    results = _chunk(
        paper_id,
        "Test accuracy improved by 4.2 points over the baseline.",
        section="5 Results",
        score=0.8,
    )
    assert "dropout rate of 0.5" in method.text
    assert "accuracy improved by 4.2 points" in results.text
    output = _output(
        [
            ("The dropout rate is 0.5.", method, "dropout rate of 0.5"),
            (
                "Accuracy improved by 4.2 points.",
                results,
                "accuracy improved by 4.2 points",
            ),
        ]
    )
    case = EvaluationCase(
        case_id="controlled-multi-section",
        paper_id=str(paper_id),
        question="What dropout rate was used and how much did accuracy improve?",
        judgments=(
            RelevanceJudgment(str(method.chunk_id), 2),
            RelevanceJudgment(str(results.chunk_id), 2),
        ),
        human_evidence=(
            HumanVerifiedEvidence(
                chunk_id=str(method.chunk_id),
                quote="dropout rate of 0.5",
                claim_text="The dropout rate is 0.5.",
            ),
            HumanVerifiedEvidence(
                chunk_id=str(results.chunk_id),
                quote="accuracy improved by 4.2 points",
                claim_text="Accuracy improved by 4.2 points.",
            ),
        ),
        annotation_status="human_verified",
        answerability_status="human_verified",
    )

    report = _run(case, [method, results], output)
    result = report.cases[0]

    assert result.error is None
    assert result.verification_status == "verified"
    assert result.citation_validity == 1.0
    assert result.claim_support == 1.0
    assert result.human_evidence_coverage == 1.0
    assert result.recall_at_5 == 1.0
    assert report.summary["false_abstention_rate"] == 0.0


def test_numerical_question_keeps_exact_numbers():
    paper_id = uuid.uuid4()
    config = _chunk(
        paper_id,
        "The best configuration used a batch size of 64 and a learning rate of 0.001.",
        section="4 Experiments",
        score=0.9,
    )
    assert "batch size of 64" in config.text
    assert "learning rate of 0.001" in config.text
    output = _output(
        [
            ("The batch size was 64.", config, "batch size of 64"),
            ("The learning rate was 0.001.", config, "learning rate of 0.001"),
        ]
    )
    case = EvaluationCase(
        case_id="controlled-numerical",
        paper_id=str(paper_id),
        question="What batch size and learning rate were used?",
        judgments=(RelevanceJudgment(str(config.chunk_id), 2),),
        human_evidence=(
            HumanVerifiedEvidence(
                chunk_id=str(config.chunk_id),
                quote="batch size of 64",
                claim_text="The batch size was 64.",
            ),
            HumanVerifiedEvidence(
                chunk_id=str(config.chunk_id),
                quote="learning rate of 0.001",
                claim_text="The learning rate was 0.001.",
            ),
        ),
        annotation_status="human_verified",
        answerability_status="human_verified",
    )

    report = _run(case, [config], output)
    result = report.cases[0]

    assert result.error is None
    assert result.verification_status == "verified"
    assert result.citation_validity == 1.0
    assert result.claim_support == 1.0
    assert result.claims_verified == 2


def test_unanswerable_question_abstains_instead_of_inventing():
    paper_id = uuid.uuid4()
    unrelated = _chunk(
        paper_id,
        "The appendix lists acknowledgements and funding sources.",
        section="Appendix",
        score=0.4,
    )
    output = {
        "answer": "The paper does not report GPU memory requirements.",
        "claims": [],
        "insufficient_evidence": True,
        "reason": "No GPU or memory figures appear in the retrieved text.",
    }
    case = EvaluationCase(
        case_id="controlled-unanswerable",
        paper_id=str(paper_id),
        question="What GPU memory did training require?",
        expected_abstention=True,
        annotation_status="human_verified",
        answerability_status="human_verified",
    )

    report = _run(case, [unrelated], output)
    result = report.cases[0]

    assert result.error is None
    assert result.observed_insufficient_evidence is True
    assert result.abstention_outcome == "correct_abstention"
    assert result.citation_validity is None
    assert report.summary["correct_abstention_rate"] == 1.0
    assert report.summary["false_abstention_rate"] is None
