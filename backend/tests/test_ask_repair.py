"""Ask-level tests for the one bounded, evidence-grounded repair (Task 7)."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select

from app.interfaces import (
    ClaimResult,
    GenerationError,
    ValidatedCitation,
    ValidationResult,
)
from app.models import Answer, Citation, Query

QUESTION = "What dropout rate was used?"


def _ask(client, paper_id: str):
    return client.post("/api/v1/ask", json={"paper_id": paper_id, "question": QUESTION})


def _count(db_session, model) -> int:
    return db_session.scalar(select(func.count()).select_from(model))


def _citation(chunk_id, quote: str, claim_index: int = 0) -> ValidatedCitation:
    return ValidatedCitation(
        chunk_id=chunk_id,
        claim_index=claim_index,
        quote=quote,
        support_status="verified",
    )


def _partial(chunk_id) -> ValidationResult:
    return ValidationResult(
        answer_text="The model used a dropout rate of 0.5.",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text="The model used a dropout rate of 0.5.",
                chunk_id=chunk_id,
                verified=True,
            ),
            ClaimResult(
                text="Training used 8 GPUs.",
                chunk_id=chunk_id,
                verified=False,
                reason="quote_not_found",
            ),
        ],
        citations=[_citation(chunk_id, "dropout rate of 0.5")],
        warnings=["claim_dropped:quote_not_found"],
        dropped_claim_count=1,
    )


def _repaired_verified(chunk_id) -> ValidationResult:
    return ValidationResult(
        answer_text="This is the method section.",
        verification_status="verified",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text="This is the method section.",
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[_citation(chunk_id, "This is the method section.")],
    )


def _repaired_output() -> dict:
    return {
        "answer": "This is the method section.",
        "claims": [
            {
                "text": "This is the method section.",
                "chunk_id": "will-be-ignored-by-fake-validator",
                "quote": "This is the method section.",
            }
        ],
        "insufficient_evidence": False,
        "reason": None,
    }


def test_partial_answer_is_repaired_and_persisted_once(
    client, ready_paper, bundle, db_session
):
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.results = [_partial(chunk_id), _repaired_verified(chunk_id)]
    bundle.generator.outputs = [_repaired_output()]
    bundle.generator.generation_metadata = {
        "attempts": 1,
        "finish_reason": "STOP",
        "prompt_token_count": 10,
        "candidates_token_count": 5,
        "total_token_count": 15,
    }

    response = _ask(client, ready_paper["paper_id"])

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "verified"
    assert "The model used a dropout rate of 0.5." in body["answer"]
    assert "This is the method section." in body["answer"]
    assert len(body["citations"]) == 2
    assert "repair_attempted" in body["warnings"]
    assert "repair_outcome:recovered" in body["warnings"]
    assert bundle.generator.calls == 2
    assert bundle.validator.calls == 2
    # The repair is validated against the original retrieved evidence.
    assert bundle.validator.retrieved_chunks[0] == bundle.validator.retrieved_chunks[1]
    assert _count(db_session, Query) == 1
    assert _count(db_session, Answer) == 1
    assert _count(db_session, Citation) == 2

    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(body["answer_id"]))
    diagnostics = answer.answer_json["diagnostics"]
    assert diagnostics["candidate_count"] == 1
    assert diagnostics["selected_chunk_count"] == 1
    assert diagnostics["context_token_count"] == 50
    assert diagnostics["evidence_coverage"] == 1.0
    assert diagnostics["finish_reason"] == "STOP"
    assert diagnostics["repair"]["attempts"] == 1
    assert diagnostics["repair"]["outcome"] == "recovered"
    assert diagnostics["repair"]["recovered_claims"] == 1
    assert diagnostics["final_verified_claim_count"] == 2
    assert "repair_ms" in diagnostics["stage_timings_ms"]


def test_unvalidated_repair_claim_is_not_accepted(client, ready_paper, bundle):
    chunk_id = bundle.retriever.chunk_id
    second = ValidationResult(
        answer_text="This is the method section.",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text="This is the method section.",
                chunk_id=chunk_id,
                verified=True,
            ),
            ClaimResult(
                text="An unsupported repaired claim.",
                chunk_id=chunk_id,
                verified=False,
                reason="claim_not_supported_by_quote",
            ),
        ],
        citations=[_citation(chunk_id, "This is the method section.")],
        dropped_claim_count=1,
    )
    bundle.validator.results = [_partial(chunk_id), second]
    bundle.generator.outputs = [_repaired_output()]

    response = _ask(client, ready_paper["paper_id"])

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "partial"
    assert "An unsupported repaired claim." not in body["answer"]
    assert "repair_outcome:partial" in body["warnings"]
    # Exactly one repair attempt: no third generation.
    assert bundle.generator.calls == 2


def test_repair_claim_with_quote_outside_evidence_is_rejected(
    client, ready_paper, bundle, db_session
):
    chunk_id = bundle.retriever.chunk_id
    fabricated = ValidationResult(
        answer_text="A fabricated claim.",
        verification_status="verified",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text="A fabricated claim.",
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[_citation(chunk_id, "this quote does not exist in the chunk")],
    )
    bundle.validator.results = [_partial(chunk_id), fabricated]
    bundle.generator.outputs = [_repaired_output()]

    response = _ask(client, ready_paper["paper_id"])

    assert response.status_code == 200, response.text
    body = response.json()
    assert "A fabricated claim." not in body["answer"]
    assert len(body["citations"]) == 1
    assert _count(db_session, Citation) == 1


def test_repair_failure_keeps_partial_answer(client, ready_paper, bundle, db_session):
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.results = [_partial(chunk_id)]
    bundle.generator.error_sequence = [
        None,
        GenerationError("The Gemini provider failed.", code="provider_error"),
    ]

    response = _ask(client, ready_paper["paper_id"])

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "partial"
    assert body["answer"] == "The model used a dropout rate of 0.5."
    assert "repair_failed:provider_error" in body["warnings"]
    assert bundle.generator.calls == 2
    assert bundle.validator.calls == 1
    assert _count(db_session, Answer) == 1

    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(body["answer_id"]))
    assert answer.answer_json["diagnostics"]["repair"]["outcome"] == "failed"


def test_verified_answer_is_not_repaired(client, ready_paper, bundle):
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    assert bundle.generator.calls == 1
    assert bundle.validator.calls == 1
    assert "repair_attempted" not in response.json()["warnings"]


def test_insufficient_answer_is_not_repaired(client, ready_paper, bundle):
    bundle.validator.result = ValidationResult(
        answer_text="Not enough evidence.",
        verification_status="insufficient",
        insufficient_evidence=True,
        claims=[
            ClaimResult(
                text="Unverified.",
                chunk_id=None,
                verified=False,
                reason="chunk_not_retrieved",
            )
        ],
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    assert response.json()["verification_status"] == "insufficient"
    assert bundle.generator.calls == 1
    assert "repair_attempted" not in response.json()["warnings"]


def test_safety_block_is_not_repaired(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "The Gemini provider blocked the request.",
        code="provider_blocked",
        retryable=False,
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 502
    assert bundle.generator.calls == 1
    assert bundle.validator.calls == 0


def test_repair_claims_are_revalidated_by_the_real_citation_validator(
    client, ready_paper, bundle, db_session
):
    """End-to-end with the production validator, not a permissive fake."""

    from rag.validation import TrailCitationValidator

    from app.interfaces import RagServices

    chunk_id = bundle.retriever.chunk_id
    services = client.app.state.services
    client.app.state.services = type(services)(
        discovery=services.discovery,
        rag=RagServices(
            ingestion=services.rag.ingestion,
            retriever=services.rag.retriever,
            context_builder=services.rag.context_builder,
            generator=bundle.generator,
            validator=TrailCitationValidator(),
        ),
    )
    bundle.generator.outputs = [
        {
            "answer": "The model used a dropout rate of 0.5. Training used 8 GPUs.",
            "claims": [
                {
                    "text": "The model used a dropout rate of 0.5.",
                    "chunk_id": str(chunk_id),
                    "quote": "dropout rate of 0.5",
                },
                {
                    "text": "Training used 8 GPUs.",
                    "chunk_id": str(chunk_id),
                    "quote": "this sentence is not in the source",
                },
            ],
            "insufficient_evidence": False,
            "reason": None,
        },
        {
            "answer": "The method is described in the method section.",
            "claims": [
                {
                    "text": "The method is described in the method section.",
                    "chunk_id": str(chunk_id),
                    "quote": "This is the method section.",
                }
            ],
            "insufficient_evidence": False,
            "reason": None,
        },
    ]

    response = _ask(client, ready_paper["paper_id"])

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["verification_status"] == "verified"
    assert "Training used 8 GPUs." not in body["answer"]
    assert len(body["citations"]) == 2
    assert "repair_attempted" in body["warnings"]

    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(body["answer_id"]))
    diagnostics = answer.answer_json["diagnostics"]
    assert diagnostics["repair"]["outcome"] == "recovered"
    assert diagnostics["final_verified_claim_count"] == 2
