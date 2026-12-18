"""Tests for the paper-agnostic evaluation harness.

Paper and chunk IDs are generated fresh in every test (``uuid4``): the harness
must accept arbitrary papers from a user's library and never relies on any
fixed fixture paper.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from app.providers import UnavailableGenerator

from rag.context import TrailContextBuilder
from rag.evaluation import (
    EvaluationCase,
    EvaluationHarness,
    HumanVerifiedEvidence,
    RelevanceJudgment,
    evaluate_observations,
    load_cases,
    main,
    ndcg_at_k,
    paper_index_resolver_from_session_factory,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag.generation import MockLLMProvider
from rag.tests.helpers import make_chunk
from rag.validation import TrailCitationValidator

DROPOUT_TEXT = "We use a dropout rate of 0.5 in every layer of the encoder."


def _ids(n: int) -> list[str]:
    return [str(uuid.uuid4()) for _ in range(n)]


def _case(**overrides) -> EvaluationCase:
    paper_id = overrides.pop("paper_id", str(uuid.uuid4()))
    overrides.setdefault("annotation_status", "human_verified")
    overrides.setdefault("answerability_status", "human_verified")
    return EvaluationCase(
        case_id=overrides.pop("case_id", "case-1"),
        paper_id=paper_id,
        question=overrides.pop("question", "What dropout rate was used?"),
        **overrides,
    )


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, question, paper_ids, limit, index_version):
        self.calls.append((question, list(paper_ids), limit, index_version))
        return list(self.chunks[:limit])


# -- pure metrics --------------------------------------------------------------


def test_recall_at_k_and_reciprocal_rank():
    a, b, c, d = _ids(4)
    retrieved = [c, a, d, b]
    assert recall_at_k(retrieved, {a, b}, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, {a, b}, 10) == pytest.approx(1.0)
    assert recall_at_k(retrieved, set(), 10) is None
    assert reciprocal_rank(retrieved, {a, b}) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, {"missing"}) == pytest.approx(0.0)
    assert reciprocal_rank(retrieved, set()) is None
    assert precision_at_k(retrieved, {a, b}, 2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, {a, b}, 10) == pytest.approx(0.2)
    assert precision_at_k(retrieved, set(), 10) is None


def test_needs_review_labels_do_not_enter_metrics():
    chunk = _ids(1)[0]
    case = EvaluationCase.from_dict(
        {
            "case_id": "provisional",
            "paper_identifier": "2401.00001",
            "question": "What is stated?",
            "annotation_status": "needs_review",
            "judgments": [{"chunk_id": chunk, "relevance": 1}],
        }
    )
    report = evaluate_observations(
        [case],
        [
            {
                "case_id": "provisional",
                "retrieved_chunk_ids": [chunk],
            }
        ],
    )
    assert report.cases[0].recall_at_10 is None
    assert report.summary["cases_with_relevance_judgments"] == 0
    assert case.paper_id == "2401.00001"


def test_unreviewed_answerability_does_not_enter_abstention_metrics():
    case = EvaluationCase.from_dict(
        {
            "case_id": "unreviewed-answerability",
            "paper_identifier": "2401.00001",
            "question": "Is this answerable?",
            "expected_answerability": "unanswerable",
            "answerability_status": "needs_review",
        }
    )
    report = evaluate_observations(
        [case],
        [
            {
                "case_id": case.case_id,
                "retrieved_chunk_ids": [],
                "insufficient_evidence": True,
            }
        ],
    )
    assert report.cases[0].observed_insufficient_evidence is True
    assert report.cases[0].abstention_outcome is None
    assert report.summary["abstention_evaluated_cases"] == 0


def test_ndcg_at_k_uses_graded_judgments():
    a, b, c = _ids(3)
    judgments = {a: 2, b: 1, c: 0}
    # Relevant retrieved first (grade 2) then grade 1, in ideal order.
    assert ndcg_at_k([a, b, c], judgments, 10) == pytest.approx(1.0)
    # Reversed relevant order is worse but still positive.
    reversed_score = ndcg_at_k([b, a, c], judgments, 10)
    assert reversed_score is not None
    assert 0 < reversed_score < 1.0
    # Nothing relevant retrieved.
    assert ndcg_at_k([c], judgments, 10) == pytest.approx(0.0)
    assert ndcg_at_k([a], {a: 0}, 10) is None


# -- case loading / validation ---------------------------------------------------


def test_load_cases_from_json_and_jsonl(tmp_path):
    paper = str(uuid.uuid4())
    chunk, other = _ids(2)
    records = [
        {
            "case_id": "json-case",
            "paper_id": paper,
            "question": "Q?",
            "judgments": [
                {"chunk_id": chunk, "relevance": 2},
                {"chunk_id": other, "grade": 0},
            ],
            "human_verified_evidence": [
                {
                    "chunk_id": chunk,
                    "quote": "dropout rate of 0.5",
                    "text": "dropout is 0.5",
                }
            ],
        },
        {
            "id": "unanswerable-case",
            "paper_id": paper,
            "query": "Not in the paper?",
            "unanswerable": True,
        },
    ]
    json_path = tmp_path / "cases.json"
    json_path.write_text(json.dumps({"cases": records}), encoding="utf-8")
    cases = load_cases(json_path)
    assert cases[0].relevant_chunk_ids == {chunk}
    assert cases[0].relevance_by_chunk[other] == 0
    assert cases[0].human_evidence[0].claim_text == "dropout is 0.5"
    assert cases[1].expected_abstention is True

    jsonl_path = tmp_path / "cases.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    assert [c.case_id for c in load_cases(jsonl_path)] == [
        "json-case",
        "unanswerable-case",
    ]


def test_case_validation_rejects_ambiguous_inputs():
    chunk = _ids(1)[0]
    with pytest.raises(ValueError, match="duplicate relevance judgment"):
        _case(
            judgments=(
                RelevanceJudgment(chunk, 1),
                RelevanceJudgment(chunk, 2),
            )
        )
    with pytest.raises(ValueError, match="expects abstention"):
        _case(judgments=(RelevanceJudgment(chunk, 1),), expected_abstention=True)
    with pytest.raises(ValueError, match="paper_id"):
        EvaluationCase(case_id="x", paper_id=" ", question="Q?")
    with pytest.raises(ValueError, match="question"):
        EvaluationCase(case_id="x", paper_id=str(uuid.uuid4()), question=" ")


@pytest.mark.parametrize("grade", [True, False])
def test_boolean_relevance_grade_is_rejected(grade):
    # bool is a subclass of int, but True/False are not relevance grades:
    # they must be rejected, not silently converted to 1/0.
    chunk = _ids(1)[0]
    with pytest.raises(ValueError, match="relevance grade must be an integer"):
        RelevanceJudgment(chunk, grade)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="relevance grade must be an integer"):
        RelevanceJudgment.from_dict({"chunk_id": chunk, "relevance": grade})


# -- offline scoring -------------------------------------------------------------


def test_offline_scoring_citation_claim_and_abstention_metrics():
    paper = str(uuid.uuid4())
    good, bad, irrelevant = _ids(3)
    cases = [
        EvaluationCase(
            case_id="answerable",
            paper_id=paper,
            question="What dropout rate was used?",
            judgments=(
                RelevanceJudgment(good, 3),
                RelevanceJudgment(bad, 1),
                RelevanceJudgment(irrelevant, 0),
            ),
            human_evidence=(
                HumanVerifiedEvidence(
                    chunk_id=good,
                    quote="dropout rate of 0.5",
                    claim_text="The dropout rate is 0.5.",
                ),
            ),
            annotation_status="human_verified",
            answerability_status="human_verified",
        ),
        EvaluationCase(
            case_id="unanswerable",
            paper_id=paper,
            question="What is the headline revenue?",
            expected_abstention=True,
            answerability_status="human_verified",
        ),
        EvaluationCase(
            case_id="false-abstention",
            paper_id=paper,
            question="What optimizer was used?",
            judgments=(RelevanceJudgment(good, 1),),
            annotation_status="human_verified",
            answerability_status="human_verified",
        ),
    ]
    observations = [
        {
            "case_id": "answerable",
            "retrieved_chunks": [
                {"chunk_id": irrelevant, "text": "unrelated background"},
                {"chunk_id": good, "text": DROPOUT_TEXT},
                {"chunk_id": bad, "text": "The batch size is 32."},
            ],
            "model_output": {
                "answer": "claims",
                "claims": [
                    {
                        "text": "The dropout rate is 0.5.",
                        "chunk_id": good,
                        "quote": "dropout rate of 0.5",
                    },
                    {
                        "text": "The batch size is 99.",
                        "chunk_id": bad,
                        "quote": "quote that is not in the chunk",
                    },
                ],
                "insufficient_evidence": False,
                "reason": None,
            },
        },
        {
            "case_id": "unanswerable",
            "retrieved_chunks": [{"chunk_id": irrelevant, "text": "unrelated"}],
            "model_output": {
                "answer": "",
                "claims": [],
                "insufficient_evidence": True,
                "reason": "not covered",
            },
        },
        {
            "case_id": "false-abstention",
            "retrieved_chunks": [{"chunk_id": good, "text": DROPOUT_TEXT}],
            "model_output": {
                "answer": "",
                "claims": [],
                "insufficient_evidence": True,
                "reason": "model abstained anyway",
            },
        },
    ]
    report = evaluate_observations(cases, observations)
    summary = report.summary
    by_id = {c.case_id: c for c in report.cases}

    assert by_id["answerable"].recall_at_5 == pytest.approx(1.0)
    assert by_id["answerable"].reciprocal_rank == pytest.approx(0.5)
    assert by_id["answerable"].ndcg_at_10 is not None
    assert by_id["answerable"].ndcg_at_10 < 1.0  # grade-3 chunk ranked second
    # One of two citations is mechanically valid; one human-supported claim.
    assert by_id["answerable"].citations_attempted == 2
    assert by_id["answerable"].citations_valid == 1
    assert by_id["answerable"].citation_validity == pytest.approx(0.5)
    assert by_id["answerable"].claim_support == pytest.approx(0.5)
    assert by_id["answerable"].human_evidence_coverage == pytest.approx(1.0)
    assert by_id["answerable"].abstention_outcome == "answered"

    assert summary["correct_abstention_rate"] == pytest.approx(1.0)
    assert summary["false_abstention_rate"] == pytest.approx(0.5)
    assert summary["abstention_accuracy"] == pytest.approx(2 / 3)
    assert summary["mrr"] == pytest.approx((0.5 + 1.0) / 2)
    assert summary["claim_support_method"] == "human_verified_evidence"


def test_offline_missing_observation_is_an_error_not_abstention():
    case = _case()
    report = evaluate_observations([case], [])
    result = report.cases[0]
    assert result.error_code == "missing_observation"
    assert result.observed_insufficient_evidence is None
    assert result.abstention_outcome is None


# -- live runner with injected fakes (no LLM, no DB writes) ----------------------


def _harness(retrieved, generator, paper=None):
    retriever = FakeRetriever(retrieved)
    harness = EvaluationHarness(
        retriever=retriever,
        context_builder=TrailContextBuilder(),
        generator=generator,
        validator=TrailCitationValidator(),
        paper_index_resolver=lambda paper_id: "idx-test",
    )
    return harness, retriever


def test_harness_runs_end_to_end_with_fake_generator():
    paper_id = uuid.uuid4()
    chunk = make_chunk(text=DROPOUT_TEXT, paper_id=paper_id)
    other = make_chunk(text="The optimizer is Adam.", paper_id=paper_id)
    generator = MockLLMProvider(
        {
            "answer": "The dropout rate is 0.5.",
            "claims": [
                {
                    "text": "The dropout rate is 0.5.",
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "dropout rate of 0.5",
                }
            ],
            "insufficient_evidence": False,
            "reason": None,
        }
    )
    harness, retriever = _harness([other, chunk], generator)
    case = EvaluationCase(
        case_id="live-fake",
        paper_id=str(paper_id),
        question="What dropout rate was used?",
        judgments=(RelevanceJudgment(str(chunk.chunk_id), 2),),
        human_evidence=(
            HumanVerifiedEvidence(
                chunk_id=str(chunk.chunk_id),
                quote="dropout rate of 0.5",
                claim_text="The dropout rate is 0.5.",
            ),
        ),
        annotation_status="human_verified",
        answerability_status="human_verified",
    )
    report = harness.run([case])
    result = report.cases[0]
    assert result.error is None
    assert result.recall_at_5 == pytest.approx(1.0)
    assert result.citation_validity == pytest.approx(1.0)
    assert result.claim_support == pytest.approx(1.0)
    assert result.verification_status == "verified"
    assert result.observed_insufficient_evidence is False
    # The resolver supplied the index version; the arbitrary paper id was used.
    assert retriever.calls[0][1] == [paper_id]
    assert retriever.calls[0][3] == "idx-test"


def test_harness_retrieval_only_needs_no_generator_and_makes_no_llm_call():
    paper_id = uuid.uuid4()
    chunk = make_chunk(text=DROPOUT_TEXT, paper_id=paper_id)
    harness = EvaluationHarness(
        retriever=FakeRetriever([chunk]),
        paper_index_resolver=lambda pid: "idx-test",
    )
    case = EvaluationCase(
        case_id="retrieval-only",
        paper_id=str(paper_id),
        question="What dropout rate was used?",
        judgments=(RelevanceJudgment(str(chunk.chunk_id), 1),),
        annotation_status="human_verified",
        answerability_status="human_verified",
    )
    result = harness.run([case]).cases[0]
    assert result.recall_at_10 == pytest.approx(1.0)
    assert result.citations_attempted == 0
    assert result.citation_validity is None
    assert result.claim_support is None
    assert result.observed_insufficient_evidence is None
    assert result.error is None


def test_harness_rejects_paper_index_version_stale_against_configured_current():
    retriever = FakeRetriever([])
    harness = EvaluationHarness(
        retriever=retriever,
        paper_index_resolver=lambda _paper_id: "paper-v3",
        metadata={"index_version": "current-v4"},
    )
    result = harness.run([_case()]).cases[0]
    assert result.error is not None
    assert "stale index version" in result.error
    assert retriever.calls == []


def test_harness_missing_credentials_are_errors_not_abstentions():
    paper_id = uuid.uuid4()
    chunk = make_chunk(text=DROPOUT_TEXT, paper_id=paper_id)
    generator = UnavailableGenerator(
        "Gemini generation is unavailable: GEMINI_API_KEY is not set "
        "in backend settings.",
        details={"missing": "GEMINI_API_KEY"},
    )
    harness, _ = _harness([chunk], generator)
    case = EvaluationCase(
        case_id="no-key",
        paper_id=str(paper_id),
        question="What dropout rate was used?",
        judgments=(RelevanceJudgment(str(chunk.chunk_id), 1),),
        annotation_status="human_verified",
        answerability_status="human_verified",
    )
    report = harness.run([case])
    result = report.cases[0]
    assert result.recall_at_5 == pytest.approx(1.0)  # retrieval still scored
    assert result.error is not None
    assert "GEMINI_API_KEY" in result.error
    assert result.observed_insufficient_evidence is None
    assert result.abstention_outcome is None
    assert report.summary["generation_error_cases"] == 1
    assert report.summary["correct_abstention_rate"] is None


def test_harness_requires_retriever():
    with pytest.raises(ValueError, match="requires a retriever"):
        EvaluationHarness().run([_case()])


def test_paper_resolver_is_read_only():
    paper_uuid = uuid.uuid4()
    calls = {"commit": 0, "rollback": 0, "close": 0, "add": 0}

    class StubSession:
        def get(self, model, key):
            assert key == paper_uuid
            return SimpleNamespace(id=key, index_version="idx-from-library")

        def rollback(self):
            calls["rollback"] += 1

        def close(self):
            calls["close"] += 1

        def commit(self):  # pragma: no cover - must never be called
            calls["commit"] += 1

        def add(self, *_args):  # pragma: no cover - must never be called
            calls["add"] += 1

    resolver = paper_index_resolver_from_session_factory(lambda: StubSession())
    assert resolver(str(paper_uuid)).index_version == "idx-from-library"
    assert calls == {"commit": 0, "rollback": 1, "close": 1, "add": 0}


# -- report export ----------------------------------------------------------------


def test_report_exports_json_and_markdown(tmp_path):
    chunk = _ids(1)[0]
    case = EvaluationCase(
        case_id="export|case",
        paper_id=str(uuid.uuid4()),
        question="What | dropout?",
        judgments=(RelevanceJudgment(chunk, 1),),
        annotation_status="human_verified",
    )
    report = evaluate_observations(
        [case],
        [
            {
                "case_id": case.case_id,
                "retrieved_chunks": [{"chunk_id": chunk, "text": "x"}],
            }
        ],
        metadata={"provider": "fake", "model": "fake-model"},
    )
    json_path = tmp_path / "nested" / "report.json"
    md_path = tmp_path / "nested" / "report.md"
    report.write_json(json_path)
    report.write_markdown(md_path)

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["summary"]["recall_at_5"] == pytest.approx(1.0)
    assert parsed["summary"]["mrr"] == pytest.approx(1.0)
    assert parsed["summary"]["ndcg_at_10"] == pytest.approx(1.0)
    assert parsed["cases"][0]["case_id"] == "export|case"
    assert parsed["metadata"]["model"] == "fake-model"

    markdown = md_path.read_text(encoding="utf-8")
    assert "# RAG evaluation report" in markdown
    assert "Recall@5" in markdown
    assert "nDCG@10" in markdown
    assert "Citation validity" in markdown
    assert "Claim support" in markdown
    assert "Correct abstention rate" in markdown
    # Pipe characters in user text are escaped, not breaking the table.
    assert "What \\| dropout?" in markdown


def test_cli_offline_mode_writes_reports(tmp_path):
    paper = str(uuid.uuid4())
    chunk = _ids(1)[0]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "cli-case",
                    "paper_id": paper,
                    "question": "Q?",
                    "relevant_chunk_ids": [chunk],
                    "annotation_status": "human_verified",
                }
            ]
        ),
        encoding="utf-8",
    )
    obs_path = tmp_path / "observations.json"
    obs_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "cli-case",
                    "retrieved_chunks": [{"chunk_id": chunk, "text": "evidence"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"
    rc = main(
        [
            "--cases",
            str(cases_path),
            "--observations",
            str(obs_path),
            "--output-json",
            str(json_out),
            "--output-markdown",
            str(md_out),
        ]
    )
    assert rc == 0
    assert (
        json.loads(json_out.read_text(encoding="utf-8"))["summary"]["recall_at_10"]
        == 1.0
    )
    assert "Recall@10" in md_out.read_text(encoding="utf-8")
