"""Bounded, evidence-grounded repair of Ask answers.

A repair is only attempted for a *partially validated* first response: at
least one claim was verified against the retrieved evidence and at least one
was rejected.  Provider failures, safety blocks, abstentions and answers with
no verified claim are never repaired.

The repair call receives the original prompt (question plus the exact
retrieved sources), the previous structured response and the precise
validation reasons.  Its output is validated again by the same citation
validator against the same sources, and the merge below only accepts claims
that validator marked verified.  Already verified claims are preserved, so a
repair can never shrink a partial answer or turn an unsupported claim into a
supported one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.interfaces import ClaimResult, ValidatedCitation, ValidationResult

# One attempt is the whole budget: the caller performs the generation and the
# second validation, this module only decides, prompts and merges.
MAX_REPAIR_ATTEMPTS = 1
_MAX_FEEDBACK_CLAIMS = 24
_MAX_FEEDBACK_CHARS = 280
_MAX_PREVIOUS_ANSWER_CHARS = 2000
_UNRESOLVED_REASON = "unresolved_after_repair"

REPAIR_INSTRUCTIONS = """\
REPAIR REQUEST
Your previous answer was only partially accepted. Every claim is checked
mechanically against the SOURCES above; some were rejected.

Return a corrected complete JSON answer with the same shape and the SAME
SOURCES. Rules:
- Repeat every VERIFIED claim below unchanged: it is already accepted.
- For each REJECTED claim, either fix it using an exact contiguous quote from
  the cited source, or omit it when the sources do not support it.
- Add claims for parts of the question that the sources support but the
  previous answer missed. One claim per source; never stitch sources.
- Never invent a chunk_id or quote, and never quote the [SOURCE ...] headers.
- Only include a claim when its quote fully supports it.
- Do not set insufficient_evidence to true: at least one claim is already
  verified."""


@dataclass(slots=True)
class RepairStats:
    attempted: bool = False
    outcome: str = "not_attempted"
    recovered_claims: int = 0
    unresolved_claims: int = 0
    error_code: str | None = None
    finish_reason: str | None = None
    prompt_token_count: int | None = None
    candidates_token_count: int | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": MAX_REPAIR_ATTEMPTS if self.attempted else 0,
            "outcome": self.outcome,
            "recovered_claims": self.recovered_claims,
            "unresolved_claims": self.unresolved_claims,
            "error_code": self.error_code,
            "finish_reason": self.finish_reason,
            "prompt_token_count": self.prompt_token_count,
            "candidates_token_count": self.candidates_token_count,
        }


def should_attempt_repair(
    validation: ValidationResult, *, enabled: bool = True
) -> bool:
    """Only a partial answer with verified evidence is repairable."""

    if not enabled or validation.verification_status != "partial":
        return False
    if validation.insufficient_evidence or not validation.citations:
        return False
    return any(not claim.verified for claim in validation.claims)


def _bounded(value: Any, limit: int = _MAX_FEEDBACK_CHARS) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]


def build_repair_prompt(
    original_prompt: str,
    model_output: dict[str, Any] | None,
    validation: ValidationResult,
) -> str:
    """Original evidence + previous response + precise rejection feedback."""

    raw_claims = []
    if isinstance(model_output, dict) and isinstance(model_output.get("claims"), list):
        raw_claims = model_output["claims"]
    lines: list[str] = []
    for index, claim in enumerate(validation.claims[:_MAX_FEEDBACK_CLAIMS]):
        raw = raw_claims[index] if index < len(raw_claims) else {}
        if not isinstance(raw, dict):
            raw = {}
        chunk_id = raw.get("chunk_id") or (
            str(claim.chunk_id) if claim.chunk_id is not None else "unknown"
        )
        quote = _bounded(raw.get("quote"))
        text = _bounded(claim.text or raw.get("text"))
        if claim.verified:
            lines.append(f"[{index}] VERIFIED text={text!r} chunk_id={chunk_id}")
        else:
            reason = claim.reason or "unsupported"
            lines.append(
                f"[{index}] REJECTED reason={reason} text={text!r} "
                f"chunk_id={chunk_id} quote={quote!r}"
            )
    if len(validation.claims) > _MAX_FEEDBACK_CLAIMS:
        lines.append(
            f"... {len(validation.claims) - _MAX_FEEDBACK_CLAIMS} more claims omitted"
        )

    previous_answer = ""
    if isinstance(model_output, dict):
        previous_answer = _bounded(
            model_output.get("answer"), _MAX_PREVIOUS_ANSWER_CHARS
        )
    feedback = "\n".join(lines) or "(no structured claims)"
    return (
        f"{original_prompt}\n\n{REPAIR_INSTRUCTIONS}\n\n"
        f"PREVIOUS ANSWER: {previous_answer!r}\n\n"
        f"CLAIM FEEDBACK:\n{feedback}\n\n"
        "Respond with JSON only, matching the required shape."
    )


def _normalized(text: str) -> str:
    return " ".join(str(text or "").split()).lower()


def merge_repair(
    original: ValidationResult,
    repaired: ValidationResult,
) -> tuple[ValidationResult, RepairStats]:
    """Union the verified claims, reindex citations, keep unresolved markers."""

    merged_claims: list[ClaimResult] = []
    merged_citations: list[ValidatedCitation] = []
    seen_texts: set[str] = set()
    seen_quotes: list[tuple[Any, str]] = []

    def add_verified(
        claims: list[ClaimResult],
        citations: list[ValidatedCitation],
    ) -> int:
        by_claim = {citation.claim_index: citation for citation in citations}
        added = 0
        for index, claim in enumerate(claims):
            if not claim.verified:
                continue
            citation = by_claim.get(index)
            if citation is None:
                continue
            text_key = _normalized(claim.text)
            if not text_key or text_key in seen_texts:
                continue
            quote_key = _normalized(citation.quote)
            duplicate_quote = False
            for chunk_id, existing_quote in seen_quotes:
                if chunk_id != citation.chunk_id:
                    continue
                if (
                    quote_key == existing_quote
                    or quote_key in existing_quote
                    or existing_quote in quote_key
                ):
                    duplicate_quote = True
                    break
            if duplicate_quote:
                continue
            new_index = len(merged_claims)
            merged_claims.append(
                ClaimResult(
                    text=claim.text,
                    chunk_id=claim.chunk_id,
                    verified=True,
                )
            )
            merged_citations.append(
                ValidatedCitation(
                    chunk_id=citation.chunk_id,
                    claim_index=new_index,
                    quote=citation.quote,
                    support_status="verified",
                    verification_method=citation.verification_method,
                    char_start=citation.char_start,
                    char_end=citation.char_end,
                )
            )
            seen_texts.add(text_key)
            seen_quotes.append((citation.chunk_id, quote_key))
            added += 1
        return added

    add_verified(original.claims, original.citations)
    repaired_added = add_verified(repaired.claims, repaired.citations)

    original_rejected = sum(1 for claim in original.claims if not claim.verified)
    repaired_rejected = sum(1 for claim in repaired.claims if not claim.verified)
    unresolved = max(repaired_rejected, max(0, original_rejected - repaired_added))

    if unresolved == 0:
        outcome = "recovered"
    elif repaired_added > 0:
        outcome = "partial"
    else:
        outcome = "no_improvement"

    warnings = list(original.warnings)
    warnings.extend(
        warning for warning in repaired.warnings if warning.startswith("model_reported")
    )
    warnings.append("repair_attempted")
    if repaired_added:
        warnings.append(f"repair_recovered_claims:{repaired_added}")
    if unresolved:
        warnings.append(f"repair_unresolved_claims:{unresolved}")
    warnings.append(f"repair_outcome:{outcome}")

    claims: list[ClaimResult] = list(merged_claims)
    for _ in range(min(unresolved, 50)):
        claims.append(
            ClaimResult(
                text="",
                chunk_id=None,
                verified=False,
                reason=_UNRESOLVED_REASON,
            )
        )

    if not merged_claims:
        return (
            ValidationResult(
                answer_text=(
                    "The paper does not contain enough evidence to answer "
                    "this question."
                ),
                verification_status="insufficient",
                insufficient_evidence=True,
                claims=claims,
                warnings=[*warnings, "no_valid_claims"],
                dropped_claim_count=unresolved,
            ),
            RepairStats(
                attempted=True,
                outcome=outcome,
                recovered_claims=repaired_added,
                unresolved_claims=unresolved,
                warnings=warnings,
            ),
        )

    return (
        ValidationResult(
            answer_text=" ".join(claim.text for claim in merged_claims),
            verification_status="verified" if unresolved == 0 else "partial",
            insufficient_evidence=False,
            claims=claims,
            citations=merged_citations,
            warnings=warnings,
            # Placeholders carry the unresolved count; the sanitization step
            # counts them again, so do not double count here.
            dropped_claim_count=0,
        ),
        RepairStats(
            attempted=True,
            outcome=outcome,
            recovered_claims=repaired_added,
            unresolved_claims=unresolved,
            warnings=warnings,
        ),
    )


__all__ = [
    "MAX_REPAIR_ATTEMPTS",
    "REPAIR_INSTRUCTIONS",
    "RepairStats",
    "build_repair_prompt",
    "merge_repair",
    "should_attempt_repair",
]
