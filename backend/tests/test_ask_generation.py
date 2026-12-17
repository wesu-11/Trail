"""Task 6 Ask-level regression tests: generation failure mapping, token
persistence, stage diagnostics, duplicate-persistence prevention, and
generator HTTP-client shutdown via the FastAPI lifespan.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.interfaces import (
    ClaimResult,
    GenerationError,
    RetrievalError,
    ValidatedCitation,
    ValidationResult,
)
from app.models import Answer, Paper, Query, ResearchSession
from app.services.qa_service import QAService

QUESTION = "What dropout rate was used?"


def _ask(client, paper_id: str, question: str = QUESTION):
    return client.post("/api/v1/ask", json={"paper_id": paper_id, "question": question})


def _count(db_session, model, paper_id: str) -> int:
    return db_session.scalar(
        select(func.count())
        .select_from(model)
        .where(model.paper_id == uuid.UUID(paper_id))
    )


# -- failure classification ---------------------------------------------------


def test_ask_timeout_maps_to_504(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "The Gemini request timed out.", code="provider_timeout"
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "provider_timeout"


def test_ask_rate_limited_maps_to_429(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "The Gemini provider is rate limited.", code="rate_limited"
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "rate_limited"


def test_ask_truncated_maps_to_502_with_truncation_code(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "Truncated.", code="output_truncated", details={"finish_reason": "MAX_TOKENS"}
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "output_truncated"
    assert error["details"]["finish_reason"] == "MAX_TOKENS"


def test_ask_blocked_maps_to_502_with_blocked_code(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "Blocked.", code="provider_blocked", details={"finish_reason": "SAFETY"}
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "provider_blocked"


def test_ask_provider_not_configured_maps_to_503(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "Gemini generation is unavailable: GEMINI_API_KEY is not set.",
        code="provider_not_configured",
        details={"missing": "GEMINI_API_KEY"},
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "provider_not_configured"
    assert error["details"]["missing"] == "GEMINI_API_KEY"


def test_ask_provider_error_details_are_sanitized_for_clients(
    client, ready_paper, bundle
):
    secret = "SECRET-GEMINI-UPSTREAM-DETAIL"
    error = GenerationError(
        "The Gemini provider rejected the request.",
        code="provider_error",
        details={
            "status": 400,
            "error_code": 400,
            "error_status": "INVALID_ARGUMENT",
            "error_message": f"bad key {secret}",
            "body": f"<html>{secret}</html>",
            "finish_reason": "STOP",
            "prompt_token_count": 12,
            "candidates_token_count": 0,
            "total_token_count": 12,
            "retry_after_seconds": 2.5,
            "missing": "GEMINI_API_KEY",
        },
    )
    bundle.generator.error = error

    response = _ask(client, ready_paper["paper_id"])

    assert response.status_code == 502, response.text
    assert secret not in response.text
    body = response.json()["error"]
    assert body["code"] == "provider_error"
    details = body["details"]
    for forbidden in ("body", "error_message", "error_status", "error_code"):
        assert forbidden not in details
    assert details["finish_reason"] == "STOP"
    assert details["status"] == 400
    assert details["prompt_token_count"] == 12
    assert details["candidates_token_count"] == 0
    assert details["total_token_count"] == 12
    assert details["retry_after_seconds"] == 2.5
    assert details["missing"] == "GEMINI_API_KEY"
    # The internal exception keeps the detailed provider diagnostics for logs.
    assert secret in error.details["body"]
    assert secret in error.details["error_message"]


def test_ask_blocked_details_keep_safe_metadata(client, ready_paper, bundle):
    bundle.generator.error = GenerationError(
        "The Gemini provider blocked the generated output.",
        code="provider_blocked",
        details={
            "finish_reason": "SAFETY",
            "block_reason": "PROHIBITED_CONTENT",
            "prompt_token_count": 10,
            "candidates_token_count": 0,
            "total_token_count": 10,
            "error_message": "upstream detail must not leak",
        },
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 502, response.text
    details = response.json()["error"]["details"]
    assert details["finish_reason"] == "SAFETY"
    assert details["block_reason"] == "PROHIBITED_CONTENT"
    assert details["prompt_token_count"] == 10
    assert details["candidates_token_count"] == 0
    assert details["total_token_count"] == 10
    assert "error_message" not in details


def test_ask_embedding_too_long_maps_to_422(client, ready_paper, bundle):
    bundle.retriever.error = RetrievalError(
        "An embedding input exceeds the model's maximum length.",
        code="embedding_input_too_long",
    )
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "embedding_input_too_long"


# -- DB connection usage ------------------------------------------------------


def test_ask_releases_db_connection_before_generation(
    client, ready_paper, bundle, db_session
):
    # The ready_paper fixture's verification query opened a transaction on
    # its own session; release it, and stop the ingestion polling worker so
    # no unrelated background poll checks out a connection mid-assertion.
    from app.services.ingestion_worker import stop_all_workers

    db_session.rollback()
    stop_all_workers(grace_seconds=1.0)
    engine = client.app.state.engine
    assert engine.pool.checkedout() == 0
    checked_out_during_generation: list[int] = []
    original = bundle.generator.generate_structured

    def generate(*args, **kwargs):
        checked_out_during_generation.append(engine.pool.checkedout())
        return original(*args, **kwargs)

    bundle.generator.generate_structured = generate
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    assert checked_out_during_generation == [0]
    assert engine.pool.checkedout() == 0


# -- exactly-once persistence ---------------------------------------------------


def test_successful_ask_persists_exactly_one_query_and_answer(
    client, ready_paper, db_session
):
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    assert _count(db_session, Query, ready_paper["paper_id"]) == 1
    answer_count = db_session.scalar(
        select(func.count())
        .select_from(Answer)
        .where(
            Answer.query_id.in_(
                select(Query.id).where(
                    Query.paper_id == uuid.UUID(ready_paper["paper_id"])
                )
            )
        )
    )
    assert answer_count == 1


def test_ask_preserves_unrelated_preexisting_transaction(
    client, ready_paper, db_session
):
    paper = db_session.get(Paper, uuid.UUID(ready_paper["paper_id"]))
    now = datetime.now(UTC)
    pending = ResearchSession(
        token_hash=uuid.uuid4().hex * 2,
        created_at=now,
        last_seen_at=now,
    )
    db_session.add(pending)
    # Flush starts/uses the transaction without leaving the row in session.new;
    # QAService must not roll back this pre-existing work while releasing its
    # paper snapshot.
    db_session.flush()
    pending_id = pending.id

    service = QAService(
        db_session,
        client.app.state.services,
        client.app.state.settings,
        research_session_id=paper.session_id,
    )
    result = service.ask(paper.id, QUESTION)

    assert result.verification_status == "verified"
    persisted = db_session.scalar(
        select(func.count())
        .select_from(ResearchSession)
        .where(ResearchSession.id == pending_id)
    )
    assert persisted == 1


def test_failed_generation_persists_no_query_or_answer(
    client, ready_paper, bundle, db_session
):
    bundle.generator.error = GenerationError("down", code="provider_error")
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 502
    # Generation retries happen before the single persistence point, and a
    # failure rolls back: no orphaned Query/Answer rows for the paper.
    assert _count(db_session, Query, ready_paper["paper_id"]) == 0
    assert db_session.scalar(select(func.count()).select_from(Answer)) == 0


# -- token usage, stage timings, logging ---------------------------------------


def test_generation_metadata_and_stage_timings_are_persisted(
    client, ready_paper, bundle, db_session
):
    bundle.generator.generation_metadata = {
        "attempts": 2,
        "finish_reason": "STOP",
        "prompt_token_count": 123,
        "candidates_token_count": 45,
        "total_token_count": 168,
        "http_status": 200,
        "parse_validation_ms": 3,
    }
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    assert response.json()["verification_status"] == "verified"

    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(response.json()["answer_id"]))
    assert answer.input_tokens == 123
    assert answer.output_tokens == 45
    generation = answer.answer_json["generation"]
    assert generation["attempts"] == 2
    assert generation["finish_reason"] == "STOP"
    assert generation["total_token_count"] == 168
    timings = answer.answer_json["stage_timings_ms"]
    for stage in ("retrieval_ms", "context_ms", "generation_ms", "validation_ms"):
        assert isinstance(timings[stage], int)
        assert timings[stage] >= 0


def test_absent_generation_metadata_leaves_tokens_null(client, ready_paper, db_session):
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(response.json()["answer_id"]))
    assert answer.input_tokens is None
    assert answer.output_tokens is None
    assert "generation" not in answer.answer_json


def test_ask_log_line_has_stage_timings_without_question_text(
    client, ready_paper, db_session, caplog
):
    secret_question = "SECRETQUESTIONXYZ what dropout?"
    with caplog.at_level(logging.INFO, logger="trail.qa"):
        response = _ask(client, ready_paper["paper_id"], secret_question)
    assert response.status_code == 200, response.text
    assert "ask_completed" in caplog.text
    assert "retrieval_ms=" in caplog.text
    assert "generation_ms=" in caplog.text
    assert "SECRETQUESTIONXYZ" not in caplog.text


def test_insufficient_path_persists_retrieval_timing(
    client, ready_paper, bundle, db_session
):
    bundle.retriever.empty = True
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    assert response.json()["verification_status"] == "insufficient"
    db_session.expire_all()
    answer = db_session.get(Answer, uuid.UUID(response.json()["answer_id"]))
    assert "retrieval_ms" in answer.answer_json["stage_timings_ms"]


def test_ask_log_line_never_includes_answer_text(client, ready_paper, bundle, caplog):
    secret_answer = "SECRETANSWERXYZ"
    chunk_id = bundle.retriever.chunk_id
    bundle.validator.result = ValidationResult(
        answer_text=secret_answer,
        verification_status="verified",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text=secret_answer,
                chunk_id=chunk_id,
                verified=True,
            )
        ],
        citations=[
            ValidatedCitation(
                chunk_id=chunk_id,
                claim_index=0,
                quote="dropout rate of 0.5",
                support_status="verified",
            )
        ],
    )
    with caplog.at_level(logging.INFO, logger="trail.qa"):
        response = _ask(client, ready_paper["paper_id"], "SECRETQUESTIONXYZ")
    assert response.status_code == 200, response.text
    assert secret_answer in response.json()["answer"]
    assert "SECRETQUESTIONXYZ" not in caplog.text
    assert secret_answer not in caplog.text


# -- provenance ------------------------------------------------------------------


def test_response_provenance_matches_persisted_answer(client, ready_paper, monkeypatch):
    calls = {"count": 0}
    original = QAService._generator_identity

    def identity(self):
        calls["count"] += 1
        if calls["count"] == 1:
            return original(self)
        return ("changed", "changed-model")

    monkeypatch.setattr(QAService, "_generator_identity", identity)
    response = _ask(client, ready_paper["paper_id"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert calls["count"] == 1
    assert body["provider"] == "fake"
    assert body["model"] == "fake-model"


# -- citation compatibility -----------------------------------------------------


def test_verified_citation_still_returned_with_diagnostics(
    client, ready_paper, bundle, db_session
):
    bundle.generator.generation_metadata = {
        "attempts": 1,
        "finish_reason": "STOP",
        "prompt_token_count": 10,
        "candidates_token_count": 5,
        "total_token_count": 15,
        "http_status": 200,
        "parse_validation_ms": 1,
    }
    response = _ask(client, ready_paper["paper_id"])
    body = response.json()
    assert response.status_code == 200, response.text
    assert body["verification_status"] == "verified"
    assert len(body["citations"]) == 1
    assert body["citations"][0]["quote"] == "dropout rate of 0.5"
    assert body["citations"][0]["support_status"] == "verified"


# -- lifespan shutdown -----------------------------------------------------------


def test_generator_client_closed_on_app_shutdown(app, bundle):
    assert bundle.generator.closed is False
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
    assert bundle.generator.closed is True
