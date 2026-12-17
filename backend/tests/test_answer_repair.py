"""Unit tests for bounded, evidence-grounded answer repair (Task 7)."""

from __future__ import annotations

import uuid

from app.interfaces import ClaimResult, ValidatedCitation, ValidationResult
from app.services.answer_repair import (
    build_repair_prompt,
    merge_repair,
    should_attempt_repair,
)

CHUNK_A = uuid.uuid4()
CHUNK_B = uuid.uuid4()


def _citation(chunk_id: uuid.UUID, quote: str, claim_index: int = 0):
    return ValidatedCitation(
        chunk_id=chunk_id,
        claim_index=claim_index,
        quote=quote,
        support_status="verified",
    )


def _verified(text: str, chunk_id: uuid.UUID, quote: str) -> ValidationResult:
    return ValidationResult(
        answer_text=text,
        verification_status="verified",
        insufficient_evidence=False,
        claims=[ClaimResult(text=text, chunk_id=chunk_id, verified=True)],
        citations=[_citation(chunk_id, quote)],
    )


def _partial() -> ValidationResult:
    return ValidationResult(
        answer_text="The dropout rate is 0.5.",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(
                text="The dropout rate is 0.5.",
                chunk_id=CHUNK_A,
                verified=True,
            ),
            ClaimResult(
                text="Training used 8 GPUs.",
                chunk_id=CHUNK_B,
                verified=False,
                reason="quote_not_found",
            ),
        ],
        citations=[_citation(CHUNK_A, "dropout rate of 0.5")],
        warnings=["claim_dropped:quote_not_found"],
        dropped_claim_count=1,
    )


# -- trigger predicate ---------------------------------------------------------


def test_repair_triggered_only_for_partial_with_rejected_claim():
    assert should_attempt_repair(_partial()) is True
    assert should_attempt_repair(_partial(), enabled=False) is False
    assert should_attempt_repair(_verified("ok", CHUNK_A, "quote")) is False


def test_repair_not_triggered_for_insufficient_or_abstention():
    insufficient = ValidationResult(
        answer_text="no evidence",
        verification_status="insufficient",
        insufficient_evidence=True,
        claims=[
            ClaimResult(text="x", chunk_id=None, verified=False, reason="empty_quote")
        ],
    )
    assert should_attempt_repair(insufficient) is False
    no_rejected = ValidationResult(
        answer_text="ok",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[ClaimResult(text="ok", chunk_id=CHUNK_A, verified=True)],
        citations=[_citation(CHUNK_A, "quote")],
    )
    assert should_attempt_repair(no_rejected) is False


# -- prompt --------------------------------------------------------------------


def test_repair_prompt_reuses_evidence_and_reports_precise_failures():
    output = {
        "answer": "The dropout rate is 0.5.",
        "claims": [
            {
                "text": "The dropout rate is 0.5.",
                "chunk_id": str(CHUNK_A),
                "quote": "dropout rate of 0.5",
            },
            {
                "text": "Training used 8 GPUs.",
                "chunk_id": str(CHUNK_B),
                "quote": "not in the source",
            },
        ],
        "insufficient_evidence": False,
        "reason": None,
    }
    prompt = build_repair_prompt("ORIGINAL PROMPT WITH SOURCES", output, _partial())
    assert prompt.startswith("ORIGINAL PROMPT WITH SOURCES")
    assert "REPAIR REQUEST" in prompt
    assert "[0] VERIFIED" in prompt
    assert "[1] REJECTED reason=quote_not_found" in prompt
    assert str(CHUNK_B) in prompt
    assert "not in the source" in prompt
    assert "The dropout rate is 0.5." in prompt


def test_repair_prompt_is_bounded():
    huge_quote = "z" * 5000
    validation = ValidationResult(
        answer_text="x",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(text="x" * 5000, chunk_id=CHUNK_A, verified=True),
            ClaimResult(
                text="y" * 5000,
                chunk_id=CHUNK_B,
                verified=False,
                reason="quote_not_found",
            ),
        ],
        citations=[_citation(CHUNK_A, "q")],
    )
    output = {
        "answer": "a" * 10000,
        "claims": [
            {"text": "x", "chunk_id": str(CHUNK_A), "quote": huge_quote},
            {"text": "y", "chunk_id": str(CHUNK_B), "quote": huge_quote},
        ],
    }
    prompt = build_repair_prompt("p", output, validation)
    assert huge_quote not in prompt
    assert len(prompt) < 6000


# -- merge ---------------------------------------------------------------------


def test_merge_preserves_verified_and_adds_only_validated_repair_claims():
    repaired = ValidationResult(
        answer_text="Training used 8 GPUs. Results improved by 4 points.",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(text="Training used 8 GPUs.", chunk_id=CHUNK_B, verified=True),
            ClaimResult(
                text="Results improved by 4 points.",
                chunk_id=CHUNK_A,
                verified=False,
                reason="claim_number_not_in_quote",
            ),
        ],
        citations=[_citation(CHUNK_B, "trained on 8 GPUs", claim_index=0)],
        dropped_claim_count=1,
    )
    merged, stats = merge_repair(_partial(), repaired)

    texts = [claim.text for claim in merged.claims if claim.verified]
    assert texts[0] == "The dropout rate is 0.5."  # original verified first
    assert "Training used 8 GPUs." in texts
    assert "Results improved by 4 points." not in texts  # unvalidated repair claim
    assert [citation.claim_index for citation in merged.citations] == [0, 1]
    assert stats.recovered_claims == 1
    assert stats.unresolved_claims == 1
    assert merged.verification_status == "partial"
    assert "repair_attempted" in merged.warnings


def test_merge_duplicate_repair_claim_is_not_added_twice():
    repaired = _verified("The dropout rate is 0.5.", CHUNK_A, "dropout rate of 0.5")
    merged, stats = merge_repair(_partial(), repaired)
    verified = [claim for claim in merged.claims if claim.verified]
    assert len(verified) == 1
    assert stats.recovered_claims == 0
    assert merged.verification_status == "partial"


def test_merge_full_recovery_is_verified():
    repaired = _verified("Training used 8 GPUs.", CHUNK_B, "trained on 8 GPUs")
    merged, stats = merge_repair(_partial(), repaired)
    assert stats.unresolved_claims == 0
    assert stats.outcome == "recovered"
    assert merged.verification_status == "verified"
    assert len(merged.citations) == 2


def test_repair_abstention_cannot_erase_verified_claims():
    repaired = ValidationResult(
        answer_text="no evidence",
        verification_status="insufficient",
        insufficient_evidence=True,
        warnings=["model_reported_insufficient_evidence"],
    )
    merged, stats = merge_repair(_partial(), repaired)
    assert [claim.text for claim in merged.claims if claim.verified] == [
        "The dropout rate is 0.5."
    ]
    assert merged.insufficient_evidence is False
    assert merged.verification_status == "partial"
    assert stats.outcome == "no_improvement"
