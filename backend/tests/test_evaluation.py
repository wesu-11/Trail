"""Evaluation harness against a real (fake-backed) library DB.

The harness must score an arbitrary library paper without persisting
queries/answers or otherwise mutating the library: the Q&A tables stay empty.
"""

from __future__ import annotations

import sys
from pathlib import Path

# The RAG package lives at the repository root, beside ``backend/``; backend
# test runs only put ``backend/`` on sys.path, so add the root explicitly.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rag.evaluation import (  # noqa: E402
    EvaluationCase,
    HumanVerifiedEvidence,
    RelevanceJudgment,
    harness_from_services,
)
from sqlalchemy import func, select  # noqa: E402

import app.models  # noqa: F401,E402  (register mappers for counts below)
from app.models import (  # noqa: E402
    Answer,
    Citation,
    Paper,
    Query,
)


def _counts(session) -> dict[str, int]:
    return {
        "papers": session.scalar(select(func.count()).select_from(Paper)),
        "queries": session.scalar(select(func.count()).select_from(Query)),
        "answers": session.scalar(select(func.count()).select_from(Answer)),
        "citations": session.scalar(select(func.count()).select_from(Citation)),
    }


def test_harness_scores_library_paper_without_mutating_library(
    client, bundle, db, db_session, ready_paper
):
    _, factory = db
    paper_id = ready_paper["paper_id"]
    chunk_id = str(bundle.retriever.chunk_id)

    before = _counts(db_session)
    assert before["queries"] == 0
    assert before["answers"] == 0

    harness = harness_from_services(
        bundle.app_services(),
        session_factory=factory,
        metadata={"provider": "fake", "model": "fake-model"},
    )
    case = EvaluationCase(
        case_id="backend-library-case",
        paper_id=paper_id,
        question="What dropout rate was used?",
        judgments=(RelevanceJudgment(chunk_id, 2),),
        human_evidence=(
            HumanVerifiedEvidence(
                chunk_id=chunk_id,
                quote="dropout rate of 0.5",
                claim_text="The model used a dropout rate of 0.5.",
            ),
        ),
        annotation_status="human_verified",
        answerability_status="human_verified",
    )
    report = harness.run([case])
    result = report.cases[0]

    assert result.error is None, result.error
    assert result.recall_at_5 == 1.0
    assert result.citation_validity == 1.0
    assert result.claim_support == 1.0
    assert report.summary["ndcg_at_10"] == 1.0

    # Read-only: no query/answer/citation rows were created and the paper
    # row is untouched apart from the fixture's original ingestion.
    after = _counts(db_session)
    assert after["queries"] == before["queries"]
    assert after["answers"] == before["answers"]
    assert after["citations"] == before["citations"]
    assert after["papers"] == before["papers"]


def test_harness_unknown_paper_is_per_case_error_not_crash(bundle, db):
    _, factory = db
    harness = harness_from_services(bundle.app_services(), session_factory=factory)
    import uuid

    case = EvaluationCase(
        case_id="missing-paper",
        paper_id=str(uuid.uuid4()),
        question="Anything?",
        judgments=(RelevanceJudgment(str(uuid.uuid4()), 1),),
    )
    result = harness.run([case]).cases[0]
    assert result.error is not None
    assert result.recall_at_5 is None
    assert result.observed_insufficient_evidence is None
