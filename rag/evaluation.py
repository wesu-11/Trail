"""Paper-agnostic RAG evaluation harness.

The harness scores whatever papers already exist in the user's library: every
case carries an arbitrary ``paper_id`` plus user-provided relevance judgments
and/or human-verified evidence.  Nothing about any specific paper, question,
or chunk is hardcoded here.

What the harness does and does not do
-------------------------------------
* It calls only the read-only pipeline pieces -- retriever, context builder,
  generator, citation validator -- with injected implementations.  It never
  calls ``QAService.ask`` (which persists queries/answers), never writes to
  the paper library, and the database paper resolver below only reads.
* Generation is optional and injectable.  With ``generator=None`` (or via
  :func:`evaluate_observations`) the harness is a pure retrieval/citation
  scorer and needs no live LLM call, so it is safe for normal CI.  When a
  generator is supplied, tests can inject the deterministic
  ``MockLLMProvider`` / fakes; a missing-credentials generator surfaces as a
  per-case generation error, never as an abstention or a fake answer.

Metrics (per case and averaged in the summary)
----------------------------------------------
* ``recall_at_5`` / ``recall_at_10`` -- fraction of relevant judged chunks
  (grade > 0) present in the top-k retrieved chunks.
* ``mrr`` -- reciprocal rank of the first relevant chunk (mean over cases
  with relevant judgments).
* ``ndcg`` / ``ndcg_at_10`` (and ``ndcg_at_5``) -- normalized discounted
  cumulative gain with graded relevance, gain ``2**grade - 1``.
* ``citation_validity`` -- fraction of attempted citations whose chunk was
  presented as evidence and whose quote occurs in that chunk (normalized
  quote matching, see ``rag.validation.locate_quote``).  Id-only offline
  observations can only check chunk presence.
* ``claim_support`` -- when human-verified evidence is provided, the
  fraction of attempted claims that are verified *and* matched to that
  evidence (same chunk, matching/supporting quote); otherwise the fraction
  of attempted claims mechanically/validator verified.  The summary also
  reports ``human_evidence_coverage`` (share of human evidence matched by a
  verified claim) and ``mechanical_claim_support``.
* Abstention -- ``correct_abstention_rate`` (expected-abstention cases that
  abstained), ``false_abstention_rate`` (answerable cases that abstained),
  ``abstention_precision``, ``coverage`` and overall ``abstention_accuracy``.
  Provider/missing-credential failures are errors, not abstentions.

Reports can be exported as JSON (:meth:`EvaluationReport.write_json`) and as
readable Markdown (:meth:`EvaluationReport.write_markdown`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # Lightweight contracts; present in both backend and rag test envs.
    from app.interfaces import ANSWER_SCHEMA
except ImportError:  # pragma: no cover - rag used without backend on path
    ANSWER_SCHEMA = {  # type: ignore[assignment]
        "type": "object",
        "properties": {
            "claims": {"type": "array"},
            "insufficient_evidence": {"type": "boolean"},
        },
    }

__all__ = [
    "CaseObservation",
    "CaseResult",
    "EvaluationCase",
    "EvaluationHarness",
    "EvaluationReport",
    "HumanVerifiedEvidence",
    "RelevanceJudgment",
    "evaluate_observations",
    "export_json",
    "export_markdown",
    "load_cases",
    "ndcg_at_k",
    "normalized_dcg",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "summarize_cases",
    "summarize_case_results",
]


# ---------------------------------------------------------------------------
# User-provided inputs: relevance judgments and human-verified evidence
# ---------------------------------------------------------------------------


def _coerce_str_id(value: Any, *, field_name: str) -> str:
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    return text


def _validate_grade(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"relevance grade must be an integer, got {value!r}")
    if not isinstance(value, int):
        # Accept integral floats / numeric strings from hand-written JSON.
        try:
            grade = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"relevance grade must be an integer, got {value!r}"
            ) from exc
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"relevance grade must be an integer, got {value!r}")
        value = grade
    if value < 0:
        raise ValueError("relevance grade must be >= 0")
    return int(value)


@dataclass(frozen=True, slots=True)
class RelevanceJudgment:
    """A user's relevance judgment for one chunk (grade 0 = not relevant)."""

    chunk_id: str
    relevance: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "chunk_id", _coerce_str_id(self.chunk_id, field_name="chunk_id")
        )
        object.__setattr__(self, "relevance", _validate_grade(self.relevance))

    # ``grade`` is a common alias in hand-written judgment files.
    @property
    def grade(self) -> int:
        return self.relevance

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RelevanceJudgment:
        grade = data.get("relevance", data.get("grade", 1))
        return cls(
            chunk_id=str(data.get("chunk_id", "")), relevance=_validate_grade(grade)
        )

    def to_dict(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk_id, "relevance": self.relevance}


@dataclass(frozen=True, slots=True)
class HumanVerifiedEvidence:
    """Evidence a human verified as supporting an answer to a case question."""

    chunk_id: str
    quote: str = ""
    claim_text: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "chunk_id", _coerce_str_id(self.chunk_id, field_name="chunk_id")
        )
        object.__setattr__(self, "quote", str(self.quote or ""))
        object.__setattr__(self, "claim_text", str(self.claim_text or "").strip())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HumanVerifiedEvidence:
        return cls(
            chunk_id=str(data.get("chunk_id", "")),
            quote=str(data.get("quote", "") or ""),
            claim_text=str(data.get("claim_text", data.get("text", "")) or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "quote": self.quote,
            "claim_text": self.claim_text,
        }


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One evaluation question over an arbitrary paper in the user's library."""

    case_id: str
    paper_id: str
    question: str
    judgments: tuple[RelevanceJudgment, ...] = ()
    human_evidence: tuple[HumanVerifiedEvidence, ...] = ()
    expected_abstention: bool = False
    session_id: str | None = None
    annotation_status: str = "needs_review"
    answerability_status: str = "needs_review"
    source_evidence: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "case_id", _coerce_str_id(self.case_id, field_name="case_id")
        )
        object.__setattr__(
            self, "paper_id", _coerce_str_id(self.paper_id, field_name="paper_id")
        )
        question = str(self.question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        object.__setattr__(self, "question", question)
        object.__setattr__(self, "judgments", tuple(self.judgments))
        object.__setattr__(self, "human_evidence", tuple(self.human_evidence))
        object.__setattr__(self, "source_evidence", tuple(self.source_evidence))
        if self.annotation_status not in {"needs_review", "human_verified"}:
            raise ValueError("annotation_status must be needs_review or human_verified")
        if self.answerability_status not in {"needs_review", "human_verified"}:
            raise ValueError(
                "answerability_status must be needs_review or human_verified"
            )
        seen: dict[str, int] = {}
        for judgment in self.judgments:
            if judgment.chunk_id in seen:
                raise ValueError(
                    f"duplicate relevance judgment for chunk {judgment.chunk_id!r} "
                    f"in case {self.case_id!r}"
                )
            seen[judgment.chunk_id] = judgment.relevance
        if self.expected_abstention and any(g > 0 for g in seen.values()):
            raise ValueError(
                f"case {self.case_id!r} expects abstention but has relevant judgments"
            )

    @property
    def relevance_by_chunk(self) -> dict[str, int]:
        return {j.chunk_id: j.relevance for j in self.judgments}

    @property
    def relevant_chunk_ids(self) -> set[str]:
        return {j.chunk_id for j in self.judgments if j.relevance > 0}

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, default_case_id: str | None = None
    ) -> EvaluationCase:
        case_id = str(
            data.get("case_id") or data.get("id") or default_case_id or ""
        ).strip()
        if not case_id:
            raise ValueError("each evaluation case requires a case_id")
        judgments: list[RelevanceJudgment] = []
        raw_judgments = (
            data.get("judgments")
            or data.get("relevance_judgments")
            or data.get("relevant_judgments")
            or []
        )
        for item in raw_judgments:
            if isinstance(item, Mapping):
                judgments.append(RelevanceJudgment.from_dict(item))
            else:  # bare chunk id => binary relevant judgment
                judgments.append(RelevanceJudgment(chunk_id=str(item), relevance=1))
        for key in (
            "expected_chunk_ids",
            "relevant_chunk_ids",
            "gold_chunk_ids",
            "chunk_ids",
        ):
            for chunk_id in data.get(key) or []:
                judgments.append(RelevanceJudgment(chunk_id=str(chunk_id), relevance=1))
        evidence: list[HumanVerifiedEvidence] = []
        raw_evidence = (
            data.get("human_evidence")
            or data.get("human_verified_evidence")
            or data.get("verified_evidence")
            or data.get("expected_evidence")
            or []
        )
        for item in raw_evidence:
            if isinstance(item, Mapping):
                evidence.append(HumanVerifiedEvidence.from_dict(item))
            else:
                evidence.append(HumanVerifiedEvidence(chunk_id=str(item)))
        expected_abstention = bool(
            data.get(
                "expected_abstention",
                data.get(
                    "unanswerable",
                    data.get(
                        "should_abstain",
                        str(data.get("expected_answerability", "")).lower()
                        == "unanswerable",
                    ),
                ),
            )
        )
        # A case with no relevant judgments and no evidence is an abstention
        # case only when explicitly flagged; otherwise it is retrieval-only
        # scored by whatever judgments exist (possibly none -> null metrics).
        case = cls(
            case_id=case_id,
            paper_id=str(data.get("paper_identifier") or data.get("paper_id", "")),
            question=str(data.get("question", data.get("query", ""))),
            judgments=tuple(judgments),
            human_evidence=tuple(evidence),
            expected_abstention=expected_abstention,
            session_id=str(data["session_id"]) if data.get("session_id") else None,
            annotation_status=str(data.get("annotation_status", "needs_review")),
            answerability_status=str(data.get("answerability_status", "needs_review")),
            source_evidence=tuple(data.get("source_evidence", ())),
        )
        return case

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "paper_id": self.paper_id,
            "question": self.question,
            "judgments": [j.to_dict() for j in self.judgments],
            "human_evidence": [e.to_dict() for e in self.human_evidence],
            "expected_abstention": self.expected_abstention,
        }


def load_cases(
    source: str | Path | Sequence[Mapping[str, Any]],
) -> list[EvaluationCase]:
    """Load cases from a JSON list/object or JSONL file, or from dicts in memory."""

    if isinstance(source, (str, Path)) and not _looks_like_path(str(source)):
        raise ValueError("load_cases path must be a .json/.jsonl file path")
    if isinstance(source, (str, Path)):
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        records = _parse_case_records(text, suffix=path.suffix.lower())
    else:
        records = list(source)
    cases = [
        EvaluationCase.from_dict(record, default_case_id=f"case-{index + 1}")
        for index, record in enumerate(records)
    ]
    ids = [c.case_id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case_id values in evaluation cases")
    return cases


def _looks_like_path(text: str) -> bool:
    return text.endswith((".json", ".jsonl"))


def _parse_case_records(text: str, *, suffix: str) -> list[Mapping[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []
    if suffix == ".jsonl":
        return [json.loads(line) for line in stripped.splitlines() if line.strip()]
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        # Tolerate JSONL content in a .json-named file.
        return [json.loads(line) for line in stripped.splitlines() if line.strip()]
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, Mapping) and isinstance(parsed.get("cases"), list):
        return list(parsed["cases"])
    raise ValueError(
        "evaluation case file must be a JSON list, a {'cases': [...]} object, or JSONL"
    )


# ---------------------------------------------------------------------------
# Pure metric helpers (no services, no DB, no LLM)
# ---------------------------------------------------------------------------


def _dedupe_preserving_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value)
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def recall_at_k(
    retrieved_chunk_ids: Sequence[str], relevant_chunk_ids: Iterable[str], k: int
) -> float | None:
    relevant = {str(c) for c in relevant_chunk_ids}
    if not relevant or k <= 0:
        return None
    top = _dedupe_preserving_order(retrieved_chunk_ids)[:k]
    return len(set(top) & relevant) / len(relevant)


def precision_at_k(
    retrieved_chunk_ids: Sequence[str], relevant_chunk_ids: Iterable[str], k: int
) -> float | None:
    relevant = {str(c) for c in relevant_chunk_ids}
    if not relevant or k <= 0:
        return None
    top = _dedupe_preserving_order(retrieved_chunk_ids)[:k]
    return len(set(top) & relevant) / k


def reciprocal_rank(
    retrieved_chunk_ids: Sequence[str], relevant_chunk_ids: Iterable[str]
) -> float | None:
    relevant = {str(c) for c in relevant_chunk_ids}
    if not relevant:
        return None
    for index, chunk_id in enumerate(
        _dedupe_preserving_order(retrieved_chunk_ids), start=1
    ):
        if chunk_id in relevant:
            return 1.0 / index
    return 0.0


def _gain(grade: int) -> float:
    return float((2**grade) - 1) if grade > 0 else 0.0


def ndcg_at_k(
    retrieved_chunk_ids: Sequence[str], judgments: Mapping[str, int], k: int
) -> float | None:
    if k <= 0:
        return None
    ideal_grades = sorted((g for g in judgments.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return None
    idcg = sum(
        _gain(g) / math.log2(rank + 1) for rank, g in enumerate(ideal_grades, start=1)
    )
    if idcg == 0:
        return None
    ranked = _dedupe_preserving_order(retrieved_chunk_ids)[:k]
    dcg = sum(
        _gain(int(judgments.get(chunk_id, 0))) / math.log2(rank + 1)
        for rank, chunk_id in enumerate(ranked, start=1)
    )
    return dcg / idcg


def normalized_dcg(
    retrieved_chunk_ids: Sequence[str], judgments: Mapping[str, int], k: int = 10
) -> float | None:
    return ndcg_at_k(retrieved_chunk_ids, judgments, k)


def _mean_or_none(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator > 0 else None


# ---------------------------------------------------------------------------
# Results and report
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CaseResult:
    case_id: str
    paper_id: str
    question: str
    expected_abstention: bool
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    source_evidence_matches: list[dict[str, Any]] = field(default_factory=list)
    candidate_relevance_judgments: list[dict[str, Any]] = field(default_factory=list)
    relevant_evidence_coverage: float | None = None
    recall_at_5: float | None = None
    recall_at_10: float | None = None
    precision_at_5: float | None = None
    precision_at_10: float | None = None
    reciprocal_rank: float | None = None
    ndcg_at_5: float | None = None
    ndcg_at_10: float | None = None
    citations_attempted: int = 0
    citations_valid: int = 0
    citation_validity: float | None = None
    claims_attempted: int = 0
    claims_verified: int = 0
    claims_human_supported: int = 0
    human_evidence_total: int = 0
    human_evidence_matched: int = 0
    claim_support: float | None = None
    mechanical_claim_support: float | None = None
    human_evidence_coverage: float | None = None
    observed_insufficient_evidence: bool | None = None
    abstention_outcome: str | None = None
    verification_status: str | None = None
    latency_ms: float | None = None
    error: str | None = None
    error_code: str | None = None
    # Internal marker (not serialized): did this case have relevant judgments
    # and a successful retrieval, so retrieval metrics are defined?
    has_relevant_judgments: bool = field(default=False, repr=False)

    @property
    def ndcg(self) -> float | None:
        return self.ndcg_at_10

    @property
    def mrr_contribution(self) -> float | None:
        return self.reciprocal_rank

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "paper_id": self.paper_id,
            "question": self.question,
            "expected_abstention": self.expected_abstention,
            "retrieved_chunk_ids": list(self.retrieved_chunk_ids),
            "retrieved_chunks": list(self.retrieved_chunks),
            "source_evidence_matches": list(self.source_evidence_matches),
            "candidate_relevance_judgments": list(self.candidate_relevance_judgments),
            "relevant_evidence_coverage": self.relevant_evidence_coverage,
            "recall_at_5": self.recall_at_5,
            "recall_at_10": self.recall_at_10,
            "precision_at_5": self.precision_at_5,
            "precision_at_10": self.precision_at_10,
            "reciprocal_rank": self.reciprocal_rank,
            "ndcg": self.ndcg_at_10,
            "ndcg_at_5": self.ndcg_at_5,
            "ndcg_at_10": self.ndcg_at_10,
            "citations_attempted": self.citations_attempted,
            "citations_valid": self.citations_valid,
            "citation_validity": self.citation_validity,
            "claims_attempted": self.claims_attempted,
            "claims_verified": self.claims_verified,
            "claims_human_supported": self.claims_human_supported,
            "human_evidence_total": self.human_evidence_total,
            "human_evidence_matched": self.human_evidence_matched,
            "claim_support": self.claim_support,
            "mechanical_claim_support": self.mechanical_claim_support,
            "human_evidence_coverage": self.human_evidence_coverage,
            "observed_insufficient_evidence": self.observed_insufficient_evidence,
            "abstention_outcome": self.abstention_outcome,
            "verification_status": self.verification_status,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "error_code": self.error_code,
        }


def summarize_cases(results: Sequence[CaseResult]) -> dict[str, Any]:
    """Aggregate per-case results into the summary metric mapping."""

    relevant = [r for r in results if r.has_relevant_judgments]
    citation_attempted = sum(r.citations_attempted for r in results)
    citation_valid = sum(r.citations_valid for r in results)

    mechanical = _rate(
        sum(r.claims_verified for r in results),
        sum(r.claims_attempted for r in results),
    )
    human_cases = [r for r in results if r.human_evidence_total > 0]
    if human_cases and sum(r.claims_attempted for r in human_cases) > 0:
        claim_support = _rate(
            sum(r.claims_human_supported for r in human_cases),
            sum(r.claims_attempted for r in human_cases),
        )
        claim_support_method = "human_verified_evidence"
    else:
        claim_support = mechanical
        claim_support_method = "mechanical_or_validator_verified"
    human_total = sum(r.human_evidence_total for r in results)
    human_matched = sum(r.human_evidence_matched for r in results)

    evaluated = [r for r in results if r.abstention_outcome is not None]
    expected_abs = [r for r in evaluated if r.expected_abstention]
    answerable = [r for r in evaluated if not r.expected_abstention]
    correct_abs = sum(1 for r in expected_abs if r.observed_insufficient_evidence)
    false_abs = sum(1 for r in answerable if r.observed_insufficient_evidence)
    all_abs = sum(1 for r in evaluated if r.observed_insufficient_evidence)
    correct_decisions = correct_abs + sum(
        1 for r in answerable if not r.observed_insufficient_evidence
    )
    abstention_accuracy = _rate(correct_decisions, len(evaluated))
    correct_abstention_rate = _rate(correct_abs, len(expected_abs))
    false_abstention_rate = _rate(false_abs, len(answerable))
    coverage = _rate(len(answerable) - false_abs, len(answerable))

    latencies = sorted(r.latency_ms for r in results if r.latency_ms is not None)

    def percentile(fraction: float) -> float | None:
        if not latencies:
            return None
        index = min(
            len(latencies) - 1, max(0, math.ceil(fraction * len(latencies)) - 1)
        )
        return latencies[index]

    ndcg10 = _mean_or_none(r.ndcg_at_10 for r in relevant)
    provisional_judgments = [
        (result, judgment)
        for result in results
        for judgment in result.candidate_relevance_judgments
        if judgment.get("status") == "needs_review"
    ]
    provisional_retrieved = sum(
        1
        for result, judgment in provisional_judgments
        if set(judgment.get("chunk_ids", ())) & set(result.retrieved_chunk_ids)
    )
    claim_support_rate = claim_support
    summary: dict[str, Any] = {
        "total_cases": len(results),
        "evaluated_cases": len(results),
        "cases_with_relevance_judgments": len(relevant),
        "provisional_candidate_judgments": len(provisional_judgments),
        "provisional_candidate_hits_in_retrieval": provisional_retrieved,
        "provisional_candidate_hit_rate": _rate(
            provisional_retrieved, len(provisional_judgments)
        ),
        "cases_with_human_evidence": len(human_cases),
        "answerable_cases": sum(1 for r in results if not r.expected_abstention),
        "unanswerable_cases": sum(1 for r in results if r.expected_abstention),
        "answerability_review_cases": sum(
            1
            for r in results
            if r.observed_insufficient_evidence is not None
            and r.abstention_outcome is None
        ),
        "retrieval_error_cases": sum(
            1 for r in results if r.error_code == "retrieval_error"
        ),
        "generation_error_cases": sum(
            1
            for r in results
            if r.error_code
            in {
                "generation_error",
                "provider_not_configured",
                "service_unavailable",
                "validation_error",
            }
        ),
        "error_cases": sum(1 for r in results if r.error),
        "recall_at_5": _mean_or_none(r.recall_at_5 for r in results),
        "recall_at_10": _mean_or_none(r.recall_at_10 for r in results),
        "precision_at_5": _mean_or_none(r.precision_at_5 for r in relevant),
        "precision_at_10": _mean_or_none(r.precision_at_10 for r in relevant),
        "mrr": _mean_or_none(r.reciprocal_rank for r in results),
        "ndcg": ndcg10,
        "ndcg_at_5": _mean_or_none(r.ndcg_at_5 for r in results),
        "ndcg_at_10": ndcg10,
        "citations_attempted": citation_attempted,
        "citations_valid": citation_valid,
        "citation_validity": _rate(citation_valid, citation_attempted),
        "claims_attempted": sum(r.claims_attempted for r in results),
        "claims_verified": sum(r.claims_verified for r in results),
        "claims_human_supported": sum(r.claims_human_supported for r in results),
        "claim_support": claim_support,
        "claim_support_rate": claim_support_rate,
        "claim_support_method": claim_support_method,
        "mechanical_claim_support": mechanical,
        "human_evidence_total": human_total,
        "human_evidence_matched": human_matched,
        "human_evidence_coverage": _rate(human_matched, human_total),
        "relevant_evidence_coverage": _mean_or_none(
            r.relevant_evidence_coverage for r in relevant
        ),
        "abstention_evaluated_cases": len(evaluated),
        "correct_abstentions": correct_abs,
        "false_abstentions": false_abs,
        "correct_abstention_rate": correct_abstention_rate,
        "false_abstention_rate": false_abstention_rate,
        "abstention_precision": _rate(correct_abs, all_abs),
        "abstention_rate": _rate(all_abs, len(evaluated)),
        "abstention_accuracy": abstention_accuracy,
        "coverage": coverage,
        "latency_ms_p50": percentile(0.50),
        "latency_ms_p95": percentile(0.95),
    }
    return summary


# Alias with a more explicit name.
summarize_case_results = summarize_cases


@dataclass(slots=True)
class EvaluationReport:
    cases: list[CaseResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> dict[str, Any]:
        return summarize_cases(self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": dict(self.metadata),
            "summary": self.summary,
            "cases": [c.to_dict() for c in self.cases],
        }

    def to_json_text(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json_text() + "\n", encoding="utf-8")
        return target

    def to_markdown(self) -> str:
        return render_markdown(self)

    def write_markdown(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8")
        return target


def export_json(report: EvaluationReport, path: str | Path) -> Path:
    return report.write_json(path)


def export_markdown(report: EvaluationReport, path: str | Path) -> Path:
    return report.write_markdown(path)


def _fmt(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _md_cell(text: Any) -> str:
    cleaned = " ".join(str(text).split())
    return cleaned.replace("|", "\\|")


def render_markdown(report: EvaluationReport) -> str:
    summary = report.summary
    lines: list[str] = []
    lines.append("# RAG evaluation report")
    lines.append("")
    if report.metadata:
        lines.append("## Run metadata")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("|---|---|")
        for key in sorted(report.metadata):
            lines.append(f"| {_md_cell(key)} | {_md_cell(report.metadata[key])} |")
        lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    metric_rows = [
        ("Cases", summary["total_cases"]),
        ("Cases with relevance judgments", summary["cases_with_relevance_judgments"]),
        ("Cases with human-verified evidence", summary["cases_with_human_evidence"]),
        ("Recall@5", summary["recall_at_5"]),
        ("Recall@10", summary["recall_at_10"]),
        ("Precision@5", summary["precision_at_5"]),
        ("Precision@10", summary["precision_at_10"]),
        ("MRR", summary["mrr"]),
        ("nDCG@5", summary["ndcg_at_5"]),
        ("nDCG@10", summary["ndcg_at_10"]),
        ("Citation validity", summary["citation_validity"]),
        ("Claim support", summary["claim_support"]),
        ("Mechanical claim support", summary["mechanical_claim_support"]),
        ("Human-evidence coverage", summary["human_evidence_coverage"]),
        ("Correct abstention rate", summary["correct_abstention_rate"]),
        ("False abstention rate", summary["false_abstention_rate"]),
        ("Abstention precision", summary["abstention_precision"]),
        ("Abstention accuracy", summary["abstention_accuracy"]),
        ("Coverage (answerable answered)", summary["coverage"]),
        (
            "Citations valid/attempted",
            f"{summary['citations_valid']}/{summary['citations_attempted']}",
        ),
        (
            "Claims verified/attempted",
            f"{summary['claims_verified']}/{summary['claims_attempted']}",
        ),
        ("Error cases", summary["error_cases"]),
        ("Latency p50 (ms)", summary["latency_ms_p50"]),
        ("Latency p95 (ms)", summary["latency_ms_p95"]),
    ]
    for label, value in metric_rows:
        if value is None:
            rendered = "n/a"
        elif isinstance(value, (float, int)):
            rendered = _fmt(value)
        else:
            rendered = str(value)
        lines.append(f"| {_md_cell(label)} | {_md_cell(rendered)} |")
    lines.append("")
    lines.append(f"Claim support method: `{summary['claim_support_method']}`.")
    lines.append("")
    lines.append("## Per-case results")
    lines.append("")
    lines.append(
        "| Case | Paper | Question | Recall@5 | Recall@10 | MRR (RR) | nDCG@10 | "
        "Citations | Claim support | Expected | Observed | Outcome | "
        "Status/Error | Latency (ms) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---|---:|---|---|---|---|---:|")
    for case in report.cases:
        observed = (
            "abstain"
            if case.observed_insufficient_evidence
            else ("answer" if case.observed_insufficient_evidence is False else "n/a")
        )
        status = case.verification_status or case.error_code or "retrieval-only"
        if case.error:
            status = f"{status}: {_md_cell(case.error)}"
        lines.append(
            "| "
            + " | ".join(
                [
                    _md_cell(case.case_id),
                    _md_cell(case.paper_id),
                    _md_cell(case.question),
                    _fmt(case.recall_at_5),
                    _fmt(case.recall_at_10),
                    _fmt(case.reciprocal_rank),
                    _fmt(case.ndcg_at_10),
                    _md_cell(f"{case.citations_valid}/{case.citations_attempted}"),
                    _fmt(case.claim_support),
                    "abstain" if case.expected_abstention else "answer",
                    observed,
                    _md_cell(case.abstention_outcome or "n/a"),
                    _md_cell(status),
                    _fmt(
                        round(case.latency_ms, 1)
                        if case.latency_ms is not None
                        else None
                    ),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Notes on metrics")
    lines.append("")
    lines.append(
        "- Recall@k, MRR and nDCG are averaged only over cases with relevant "
        "(grade > 0) judgments that were retrieved without error; `n/a` means "
        "the metric is not defined for that case."
    )
    lines.append(
        "- nDCG uses graded gains `2**grade - 1`, discounted by rank, against "
        "the ideal ranking of the judged chunks."
    )
    lines.append(
        "- Citation validity checks that the cited chunk was presented as "
        "evidence and that the quote occurs in that chunk."
    )
    lines.append(
        "- Claim support uses human-verified evidence when provided (the "
        "summary names the method), otherwise validator/mechanical support. "
        "Provider or missing-credential failures are recorded as errors, "
        "not as abstentions."
    )
    lines.append(
        "- This harness is read-only: it does not persist queries or answers "
        "and does not modify the paper library."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scoring one observed run (shared by the live runner and offline mode)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PresentedChunk:
    chunk_id: str
    text: str | None
    score: float | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass(slots=True)
class CaseObservation:
    """One observed run for a case (used by offline scoring and the runner)."""

    case_id: str
    retrieved_chunks: list[_PresentedChunk] = field(default_factory=list)
    presented_chunks: list[_PresentedChunk] | None = None
    model_output: dict[str, Any] | None = None
    validation_claims: list[dict[str, Any]] | None = None
    validation_citations: list[dict[str, Any]] | None = None
    verification_status: str | None = None
    observed_insufficient_evidence: bool | None = None
    error: str | None = None
    error_code: str | None = None
    latency_ms: float | None = None
    # True only when retrieval actually ran (so Recall/MRR/nDCG are defined).
    retrieval_evaluated: bool = False
    candidate_relevance_judgments: list[dict[str, Any]] = field(default_factory=list)


def _chunk_id_of(chunk: Any) -> str:
    if isinstance(chunk, Mapping):
        return str(chunk.get("chunk_id", ""))
    return str(getattr(chunk, "chunk_id", ""))


def _chunk_text_of(chunk: Any) -> str | None:
    if isinstance(chunk, Mapping):
        text = chunk.get("text")
        return str(text) if text is not None else None
    text = getattr(chunk, "text", None)
    return str(text) if text is not None else None


def _normalize_presented(chunks: Sequence[Any] | None) -> list[_PresentedChunk]:
    out: list[_PresentedChunk] = []
    seen: set[str] = set()
    for chunk in chunks or []:
        if isinstance(chunk, str):
            chunk_id, text = chunk, None
        else:
            chunk_id, text = _chunk_id_of(chunk), _chunk_text_of(chunk)
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        if isinstance(chunk, Mapping):
            score = chunk.get("score")
            start, end = chunk.get("char_start"), chunk.get("char_end")
        else:
            score = getattr(chunk, "score", None)
            start, end = (
                getattr(chunk, "char_start", None),
                getattr(chunk, "char_end", None),
            )
        out.append(
            _PresentedChunk(
                chunk_id=chunk_id,
                text=text,
                score=float(score) if isinstance(score, (int, float)) else None,
                char_start=int(start) if isinstance(start, int) else None,
                char_end=int(end) if isinstance(end, int) else None,
            )
        )
    return out


def _canonical(text: str) -> str:
    try:
        from rag.validation import canonical_text

        return canonical_text(text)
    except Exception:  # pragma: no cover - defensive fallback
        return " ".join(str(text).split()).lower()


def _quote_in_chunk(quote: str, chunk_text: str | None) -> bool | None:
    """True/False when checkable, None when the chunk text is unknown."""

    if chunk_text is None:
        return None
    if not quote.strip():
        return False
    try:
        from rag.validation import locate_quote

        return locate_quote(chunk_text, quote) is not None
    except Exception:  # pragma: no cover - defensive fallback
        return _canonical(quote) in _canonical(chunk_text)


def _claim_mechanically_supported(
    claim_text: str, quote: str, chunk_text: str | None
) -> bool:
    if _quote_in_chunk(quote, chunk_text) is not True:
        return False
    try:
        from rag.validation import claim_supported_by_quote

        return claim_supported_by_quote(claim_text, quote) is None
    except Exception:  # pragma: no cover - defensive fallback
        return bool(claim_text.strip())


def _quote_matches_human(model_quote: str, human_quote: str) -> bool:
    if not human_quote.strip():
        return True
    model_canonical = _canonical(model_quote)
    human_canonical = _canonical(human_quote)
    if not model_canonical or not human_canonical:
        return False
    return (
        model_canonical == human_canonical
        or model_canonical in human_canonical
        or human_canonical in model_canonical
    )


def _score_case(case: EvaluationCase, observation: CaseObservation) -> CaseResult:
    # Expose relevant ids for summarize_cases via a lightweight attribute hack
    # avoided here: relevance metrics are computed directly below.
    retrieved_ids = [c.chunk_id for c in observation.retrieved_chunks]
    relevant = (
        case.relevant_chunk_ids if case.annotation_status == "human_verified" else set()
    )
    grades = (
        case.relevance_by_chunk if case.annotation_status == "human_verified" else {}
    )

    presented = observation.presented_chunks or observation.retrieved_chunks
    presented_by_id = {c.chunk_id: c for c in presented}

    raw_claims: list[dict[str, Any]] = []
    if isinstance(observation.model_output, dict):
        raw = observation.model_output.get("claims") or []
        if isinstance(raw, list):
            raw_claims = [c for c in raw if isinstance(c, Mapping)]

    # Verified claims: validator output wins; otherwise mechanical support.
    verified_flags: list[bool] = []
    verified_claim_indices: set[int] = set()
    if observation.validation_claims is not None:
        for index, claim in enumerate(observation.validation_claims):
            verified = bool(claim.get("verified"))
            verified_flags.append(verified)
            if verified:
                verified_claim_indices.add(index)
    else:
        for claim in raw_claims:
            chunk = presented_by_id.get(str(claim.get("chunk_id", "")))
            verified = chunk is not None and _claim_mechanically_supported(
                str(claim.get("text", "")), str(claim.get("quote", "")), chunk.text
            )
            verified_flags.append(bool(verified))
            if verified:
                verified_claim_indices.add(len(verified_flags) - 1)

    citations_attempted = len(raw_claims)
    citations_valid = 0
    for claim in raw_claims:
        chunk = presented_by_id.get(str(claim.get("chunk_id", "")))
        if chunk is None:
            continue
        in_chunk = _quote_in_chunk(str(claim.get("quote", "")), chunk.text)
        # Id-only observations (text unknown) can only confirm chunk presence.
        if in_chunk is None or in_chunk:
            citations_valid += 1

    human_by_chunk: dict[str, list[HumanVerifiedEvidence]] = {}
    for item in case.human_evidence:
        human_by_chunk.setdefault(item.chunk_id, []).append(item)

    human_supported = 0
    matched_evidence_ids: set[int] = set()
    for index, claim in enumerate(raw_claims):
        if index not in verified_claim_indices:
            continue
        chunk_id = str(claim.get("chunk_id", ""))
        claim_text = str(claim.get("text", ""))
        quote = str(claim.get("quote", ""))
        # Prefer the validator's source quote for this claim when present.
        if observation.validation_citations:
            for citation in observation.validation_citations:
                if citation.get("claim_index") == index and citation.get("quote"):
                    quote = str(citation["quote"])
                    chunk_id = str(citation.get("chunk_id", chunk_id))
                    break
        for evidence_index, evidence in enumerate(case.human_evidence):
            if evidence.chunk_id != chunk_id:
                continue
            supported_by_human_quote = evidence.claim_text and _quote_matches_human(
                quote, evidence.quote
            )
            claim_supported_by_human = False
            if evidence.quote:
                try:
                    from rag.validation import claim_supported_by_quote

                    claim_supported_by_human = (
                        claim_supported_by_quote(claim_text, evidence.quote) is None
                    )
                except Exception:  # pragma: no cover
                    claim_supported_by_human = False
            if (
                _quote_matches_human(quote, evidence.quote)
                or supported_by_human_quote
                or claim_supported_by_human
            ):
                matched_evidence_ids.add(evidence_index)
                human_supported += 1
                break

    claims_verified = len(verified_claim_indices)
    mechanical_support = _rate(claims_verified, citations_attempted)
    if case.human_evidence:
        claim_support = _rate(human_supported, citations_attempted)
        coverage = _rate(len(matched_evidence_ids), len(case.human_evidence))
    else:
        claim_support = mechanical_support
        coverage = None

    observed = observation.observed_insufficient_evidence
    if observed is None and isinstance(observation.model_output, dict):
        value = observation.model_output.get("insufficient_evidence")
        observed = bool(value) if isinstance(value, bool) else None
    if observation.error:
        # A failed generation/validation is neither an answer nor an
        # abstention; keep retrieval metrics but do not score abstention.
        observed = None
        outcome = None
    elif observed is None:
        outcome = None
    elif case.expected_abstention:
        outcome = "correct_abstention" if observed else "missed_abstention"
    else:
        outcome = "false_abstention" if observed else "answered"
    if case.answerability_status != "human_verified":
        outcome = None

    has_relevant = bool(relevant) and observation.retrieval_evaluated
    result = CaseResult(
        case_id=case.case_id,
        paper_id=case.paper_id,
        question=case.question,
        expected_abstention=case.expected_abstention,
        retrieved_chunk_ids=retrieved_ids,
        retrieved_chunks=[
            {
                "chunk_id": c.chunk_id,
                "rank": rank,
                "score": c.score,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for rank, c in enumerate(observation.retrieved_chunks, start=1)
        ],
        source_evidence_matches=[
            {
                "source_char_start": item.get("char_start"),
                "source_char_end": item.get("char_end"),
                "matched_chunk_ids": [
                    chunk.chunk_id
                    for chunk in observation.retrieved_chunks
                    if isinstance(item.get("char_start"), int)
                    and isinstance(item.get("char_end"), int)
                    and chunk.char_start is not None
                    and chunk.char_end is not None
                    and chunk.char_start < int(item["char_end"])
                    and chunk.char_end > int(item["char_start"])
                ],
                "status": item.get("status", "needs_review"),
            }
            for item in case.source_evidence
        ],
        candidate_relevance_judgments=list(observation.candidate_relevance_judgments),
        relevant_evidence_coverage=(
            _rate(
                sum(
                    bool(x["matched_chunk_ids"])
                    for x in case.source_evidence
                    if x.get("status") == "human_verified"
                ),
                sum(
                    1
                    for x in case.source_evidence
                    if x.get("status") == "human_verified"
                ),
            )
            if case.annotation_status == "human_verified"
            and observation.retrieval_evaluated
            else None
        ),
        recall_at_5=recall_at_k(retrieved_ids, relevant, 5) if has_relevant else None,
        recall_at_10=recall_at_k(retrieved_ids, relevant, 10) if has_relevant else None,
        precision_at_5=precision_at_k(retrieved_ids, relevant, 5)
        if has_relevant
        else None,
        precision_at_10=precision_at_k(retrieved_ids, relevant, 10)
        if has_relevant
        else None,
        reciprocal_rank=reciprocal_rank(retrieved_ids, relevant)
        if has_relevant
        else None,
        ndcg_at_5=ndcg_at_k(retrieved_ids, grades, 5) if has_relevant else None,
        ndcg_at_10=ndcg_at_k(retrieved_ids, grades, 10) if has_relevant else None,
        citations_attempted=citations_attempted,
        citations_valid=citations_valid,
        citation_validity=_rate(citations_valid, citations_attempted),
        claims_attempted=citations_attempted,
        claims_verified=claims_verified,
        claims_human_supported=human_supported,
        human_evidence_total=len(case.human_evidence),
        human_evidence_matched=len(matched_evidence_ids),
        claim_support=claim_support,
        mechanical_claim_support=mechanical_support,
        human_evidence_coverage=coverage,
        observed_insufficient_evidence=observed,
        abstention_outcome=outcome,
        verification_status=observation.verification_status,
        latency_ms=observation.latency_ms,
        error=observation.error,
        error_code=observation.error_code,
        has_relevant_judgments=has_relevant,
    )
    return result


def _observation_from_record(record: Mapping[str, Any]) -> CaseObservation:
    validation_claims: list[dict[str, Any]] | None = None
    validation_citations: list[dict[str, Any]] | None = None
    validation = record.get("validation")
    if isinstance(validation, Mapping):
        if isinstance(validation.get("claims"), list):
            validation_claims = [
                dict(c) for c in validation["claims"] if isinstance(c, Mapping)
            ]
        if isinstance(validation.get("citations"), list):
            validation_citations = [
                dict(c) for c in validation["citations"] if isinstance(c, Mapping)
            ]
    if validation_claims is None and isinstance(record.get("validation_claims"), list):
        validation_claims = [
            dict(c) for c in record["validation_claims"] if isinstance(c, Mapping)
        ]
    retrieved = (
        record.get("retrieved_chunks") or record.get("retrieved_chunk_ids") or []
    )
    presented_raw = record.get("presented_chunks") or record.get("context_chunks")
    observed = record.get("insufficient_evidence")
    if not isinstance(observed, bool):
        observed = None
    return CaseObservation(
        case_id=str(record.get("case_id", "")),
        retrieved_chunks=_normalize_presented(
            list(retrieved) if isinstance(retrieved, list) else []
        ),
        presented_chunks=_normalize_presented(list(presented_raw))
        if isinstance(presented_raw, list)
        else None,
        model_output=record.get("model_output")
        if isinstance(record.get("model_output"), Mapping)
        else None,
        validation_claims=validation_claims,
        validation_citations=validation_citations,
        verification_status=str(record["verification_status"])
        if record.get("verification_status")
        else None,
        observed_insufficient_evidence=observed,
        error=str(record["error"]) if record.get("error") else None,
        error_code=str(record["error_code"]) if record.get("error_code") else None,
        latency_ms=float(record["latency_ms"])
        if isinstance(record.get("latency_ms"), (int, float))
        else None,
        retrieval_evaluated=str(record.get("error_code") or "") != "retrieval_error",
    )


def evaluate_observations(
    cases: Sequence[EvaluationCase],
    observations: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationReport:
    """Score pre-recorded observations offline (no services, no LLM, no DB)."""

    if isinstance(observations, Mapping):
        records = observations
        by_case = {
            str(k): _observation_from_record(v if isinstance(v, Mapping) else {})
            for k, v in records.items()
        }
        # Observations keyed by case may omit case_id inside the record.
        for key, observation in by_case.items():
            if not observation.case_id:
                observation.case_id = key
    else:
        by_case = {}
        for record in observations:
            observation = _observation_from_record(record)
            by_case[observation.case_id] = observation
    results: list[CaseResult] = []
    for case in cases:
        observation = by_case.get(case.case_id)
        if observation is None:
            observation = CaseObservation(
                case_id=case.case_id,
                error="no observation recorded for this case",
                error_code="missing_observation",
            )
        results.append(_score_case(case, observation))
    return EvaluationReport(
        cases=results, metadata=dict(metadata or {"mode": "offline_observations"})
    )


# ---------------------------------------------------------------------------
# Live runner over injected (read-only) services
# ---------------------------------------------------------------------------

PaperIndexResolver = Callable[[str], Any]


@dataclass(frozen=True, slots=True)
class PaperResolution:
    paper_id: uuid.UUID
    index_version: str


def _error_code_for(exc: Exception) -> str:
    code = str(getattr(exc, "code", "") or "")
    if code:
        return code
    status = getattr(exc, "status_code", None)
    if status == 503:
        return "service_unavailable"
    return type(exc).__name__


def _coerce_paper_ref(paper_id: str) -> Any:
    try:
        return uuid.UUID(paper_id)
    except (ValueError, AttributeError, TypeError):
        return paper_id


class EvaluationHarness:
    """Run cases through injected retriever/context/generator/validator.

    All service arguments are optional except ``retriever`` (needed for any
    retrieval metric).  ``generator=None`` yields a retrieval-only run.
    ``paper_index_resolver`` maps a case's arbitrary ``paper_id`` to that
    paper's current index version (a string, or an object with an
    ``index_version`` attribute); without one, ``metadata['index_version']``
    (or ``""`` for fakes that ignore it) is passed to the retriever.
    """

    def __init__(
        self,
        *,
        retriever: Any = None,
        context_builder: Any = None,
        generator: Any = None,
        validator: Any = None,
        paper_index_resolver: PaperIndexResolver | None = None,
        retrieval_limit: int = 10,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if retrieval_limit <= 0:
            raise ValueError("retrieval_limit must be positive")
        self.retriever = retriever
        self.context_builder = context_builder
        self.generator = generator
        self.validator = validator
        self.paper_index_resolver = paper_index_resolver
        self.retrieval_limit = retrieval_limit
        self.metadata: dict[str, Any] = dict(metadata or {})
        if generator is not None:
            self.metadata.setdefault(
                "provider", getattr(generator, "provider_name", None)
            )
            self.metadata.setdefault("model", getattr(generator, "model_name", None))
        self.metadata.setdefault("retrieval_limit", retrieval_limit)

    def _resolve_paper(self, case: EvaluationCase) -> tuple[Any, str]:
        if self.paper_index_resolver is None:
            return _coerce_paper_ref(case.paper_id), str(
                self.metadata.get("index_version") or ""
            )
        try:
            resolved = self.paper_index_resolver(
                case.paper_id, session_id=case.session_id
            )
        except TypeError:
            # Retain compatibility with simple injected resolvers used in callers/tests.
            resolved = self.paper_index_resolver(case.paper_id)
        if isinstance(resolved, str):
            paper_id = _coerce_paper_ref(case.paper_id)
            version = resolved
        else:
            paper_id = getattr(
                resolved,
                "paper_id",
                getattr(resolved, "id", _coerce_paper_ref(case.paper_id)),
            )
            version = str(getattr(resolved, "index_version", "") or "")
        expected = str(self.metadata.get("index_version") or "")
        if expected and version != expected:
            raise ValueError(
                f"paper {case.paper_id!r} has stale index version {version!r}; "
                f"expected {expected!r}"
            )
        if not version:
            raise ValueError(f"paper {case.paper_id!r} has no index version")
        return paper_id, version

    def run(self, cases: Sequence[EvaluationCase]) -> EvaluationReport:
        if self.retriever is None:
            raise ValueError(
                "EvaluationHarness requires a retriever; for offline scoring "
                "use evaluate_observations() instead"
            )
        return EvaluationReport(
            cases=[self._run_case(case) for case in cases],
            metadata=dict(self.metadata),
        )

    # Callable alias some callers may expect.
    __call__ = run

    def _run_case(self, case: EvaluationCase) -> CaseResult:
        started = time.perf_counter()
        observation = CaseObservation(case_id=case.case_id)
        try:
            paper_ref, index_version = self._resolve_paper(case)
        except Exception as exc:  # noqa: BLE001 - per-case isolation
            observation.error = _safe_error_message(exc, case)
            observation.error_code = _error_code_for(exc)
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        try:
            retrieved = self.retriever.retrieve(
                case.question, [paper_ref], self.retrieval_limit, index_version
            )
        except Exception as exc:  # noqa: BLE001 - per-case isolation
            observation.error = _safe_error_message(exc, case)
            observation.error_code = "retrieval_error"
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        retrieved = list(retrieved or [])
        observation.retrieved_chunks = _normalize_presented(retrieved)
        observation.retrieval_evaluated = True
        resolve_spans = getattr(
            self.paper_index_resolver, "resolve_source_chunks", None
        )
        if callable(resolve_spans) and case.source_evidence:
            try:
                observation.candidate_relevance_judgments = resolve_spans(
                    case.paper_id,
                    session_id=case.session_id,
                    index_version=index_version,
                    spans=case.source_evidence,
                )
            except Exception as exc:  # candidate labels cannot invalidate retrieval
                observation.candidate_relevance_judgments = [
                    {
                        "status": "resolution_error",
                        "error": _safe_error_message(exc, case),
                    }
                ]

        if self.generator is None:
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        if not retrieved:
            observation.observed_insufficient_evidence = True
            observation.verification_status = "insufficient"
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        if self.context_builder is None:
            observation.error = (
                "a context_builder is required when a generator is configured"
            )
            observation.error_code = "generation_error"
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        try:
            context = self.context_builder.build(retrieved, case.question)
        except Exception as exc:  # noqa: BLE001
            observation.error = _safe_error_message(exc, case)
            observation.error_code = "generation_error"
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        context_chunks = list(getattr(context, "chunks", []) or [])
        observation.presented_chunks = _normalize_presented(context_chunks)
        if not context_chunks or not str(getattr(context, "prompt", "")).strip():
            observation.observed_insufficient_evidence = True
            observation.verification_status = "insufficient"
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)

        try:
            model_output = self.generator.generate_structured(
                context.prompt, ANSWER_SCHEMA
            )
        except Exception as exc:  # noqa: BLE001 - includes missing-credential errors
            observation.error = _safe_error_message(exc, case)
            observation.error_code = _error_code_for(exc)
            observation.latency_ms = _elapsed_ms(started)
            return _score_case(case, observation)
        observation.model_output = (
            model_output if isinstance(model_output, dict) else None
        )

        if self.validator is not None:
            try:
                validation = self.validator.validate(model_output, context_chunks)
            except Exception as exc:  # noqa: BLE001
                observation.error = _safe_error_message(exc, case)
                observation.error_code = _error_code_for(exc)
                observation.latency_ms = _elapsed_ms(started)
                return _score_case(case, observation)
            observation.validation_claims = [
                {
                    "text": claim.text,
                    "chunk_id": str(claim.chunk_id) if claim.chunk_id else None,
                    "verified": bool(claim.verified),
                    "reason": claim.reason,
                }
                for claim in getattr(validation, "claims", []) or []
            ]
            observation.validation_citations = [
                {
                    "claim_index": citation.claim_index,
                    "chunk_id": str(citation.chunk_id),
                    "quote": citation.quote,
                }
                for citation in getattr(validation, "citations", []) or []
            ]
            observation.verification_status = getattr(
                validation, "verification_status", None
            )
            observation.observed_insufficient_evidence = bool(
                getattr(validation, "insufficient_evidence", False)
            )
        observation.latency_ms = _elapsed_ms(started)
        return _score_case(case, observation)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def _safe_error_message(exc: Exception, case: EvaluationCase) -> str:
    # Error messages from our providers never contain secrets; still keep them
    # bounded and single-line for the report.
    message = getattr(exc, "message", None) or str(exc)
    cleaned = " ".join(str(message).split())[:300]
    code = getattr(exc, "code", None)
    prefix = f"[{code}] " if code else ""
    return f"{prefix}{cleaned}".strip() or f"evaluation failed for case {case.case_id}"


def paper_index_resolver_from_session_factory(
    session_factory: Callable[[], Any],
) -> PaperIndexResolver:
    """Build a read-only resolver from a session factory.

    Opens a session, reads the paper row, and closes/rolls back without any
    write or commit -- evaluating a paper never mutates the library.
    """

    def resolve(paper_id: str, *, session_id: str | None = None) -> PaperResolution:
        from app.models import Paper

        session = session_factory()
        try:
            try:
                paper_uuid = uuid.UUID(str(paper_id))
            except (ValueError, TypeError):
                paper_uuid = None
            if paper_uuid is not None:
                paper = session.get(Paper, paper_uuid)
                if paper is None or (
                    session_id and str(paper.session_id) != session_id
                ):
                    raise LookupError(
                        f"paper {paper_id!r} not found for requested session"
                    )
            else:
                import re

                from sqlalchemy import func, select

                external_id = re.sub(r"^arxiv:", "", str(paper_id).strip(), flags=re.I)
                external_id = re.sub(r"v\d+$", "", external_id, flags=re.I)
                query = select(Paper).where(
                    Paper.source == "arxiv",
                    func.lower(Paper.external_id) == external_id.lower(),
                )
                if session_id:
                    query = query.where(Paper.session_id == uuid.UUID(session_id))
                matches = list(session.scalars(query).all())
                if not matches:
                    raise LookupError(
                        f"arXiv paper {paper_id!r} not found for requested session"
                    )
                if len(matches) > 1:
                    raise LookupError(
                        f"arXiv paper {paper_id!r} is ambiguous; supply session_id"
                    )
                paper = matches[0]
            return PaperResolution(
                paper_id=paper.id, index_version=str(paper.index_version)
            )
        finally:
            rollback = getattr(session, "rollback", None)
            if callable(rollback):
                rollback()
            session.close()

    def resolve_source_chunks(
        paper_id: str,
        *,
        session_id: str | None,
        index_version: str,
        spans: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        from app.models import Chunk
        from sqlalchemy import select

        resolution = resolve(paper_id, session_id=session_id)
        session = session_factory()
        try:
            chunks = list(
                session.scalars(
                    select(Chunk).where(
                        Chunk.paper_id == resolution.paper_id,
                        Chunk.index_version == index_version,
                        Chunk.session_id == uuid.UUID(session_id)
                        if session_id
                        else True,
                    )
                ).all()
            )
            judgments: list[dict[str, Any]] = []
            for evidence in spans:
                start, end = evidence.get("char_start"), evidence.get("char_end")
                if (
                    not isinstance(start, int)
                    or not isinstance(end, int)
                    or end <= start
                ):
                    continue
                matching = [
                    chunk
                    for chunk in chunks
                    if chunk.char_start is not None
                    and chunk.char_end is not None
                    and chunk.char_start < end
                    and chunk.char_end > start
                ]
                judgments.append(
                    {
                        "source_char_start": start,
                        "source_char_end": end,
                        "chunk_ids": [str(chunk.id) for chunk in matching],
                        "relevance": int(evidence.get("relevance", 1)),
                        "status": evidence.get("status", "needs_review"),
                    }
                )
            return judgments
        finally:
            rollback = getattr(session, "rollback", None)
            if callable(rollback):
                rollback()
            session.close()

    resolve.resolve_source_chunks = resolve_source_chunks  # type: ignore[attr-defined]
    return resolve


def harness_from_services(
    services: Any,
    *,
    session_factory: Callable[[], Any] | None = None,
    retrieval_limit: int = 10,
    retrieval_only: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationHarness:
    """Build a harness from an ``AppServices``-like bundle (read-only use)."""

    rag = services.rag
    run_metadata = dict(metadata or {})
    current_index_version = getattr(
        getattr(rag.retriever, "embedder", None), "index_version", None
    )
    if current_index_version:
        run_metadata.setdefault("index_version", str(current_index_version))
    resolver = (
        paper_index_resolver_from_session_factory(session_factory)
        if session_factory is not None
        else None
    )
    return EvaluationHarness(
        retriever=rag.retriever,
        context_builder=rag.context_builder,
        generator=None if retrieval_only else rag.generator,
        validator=None if retrieval_only else rag.validator,
        paper_index_resolver=resolver,
        retrieval_limit=retrieval_limit,
        metadata=run_metadata,
    )


# ---------------------------------------------------------------------------
# CLI: python -m rag.evaluation --cases cases.json [--observations obs.json]
# ---------------------------------------------------------------------------


def _load_json_records(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag.evaluation", description=__doc__)
    parser.add_argument(
        "--cases", required=True, help="JSON/JSONL file of evaluation cases"
    )
    parser.add_argument(
        "--observations", help="offline recorded observations (no DB/LLM)"
    )
    parser.add_argument("--output-json", help="write JSON report to this path")
    parser.add_argument("--output-markdown", help="write Markdown report to this path")
    parser.add_argument("--retrieval-limit", type=int, default=10)
    parser.add_argument("--retrieval-only", action="store_true", help="skip generation")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    if args.observations:
        raw = _load_json_records(Path(args.observations))
        observations: Any = (
            raw.get("observations", raw) if isinstance(raw, Mapping) else raw
        )
        report = evaluate_observations(cases, observations)
    else:
        from app.config import get_settings
        from app.db import create_engine_and_session_factory
        from app.providers import build_app_services

        from rag.embeddings import (
            MINILM_DIMENSION,
            MINILM_MODEL_NAME,
            MINILM_MODEL_REVISION,
            MiniLMEmbedder,
        )

        settings = get_settings()
        services = build_app_services(settings)
        engine, session_factory = create_engine_and_session_factory(
            settings.database_url
        )
        embedder = services.rag.retriever.embedder
        if not isinstance(embedder, MiniLMEmbedder):
            raise RuntimeError(
                "Live evaluation requires the configured MiniLMEmbedder; "
                "refusing fallback embeddings"
            )
        if (
            embedder.model_name != MINILM_MODEL_NAME
            or embedder.revision != MINILM_MODEL_REVISION
        ):
            raise RuntimeError(
                "Live evaluation requires the pinned all-MiniLM-L6-v2 revision"
            )
        if embedder.dimension != MINILM_DIMENSION or not embedder.normalized:
            raise RuntimeError(
                "Live evaluation requires normalized 384-dimensional embeddings"
            )
        with engine.connect() as connection:
            postgres_version = str(
                connection.exec_driver_sql("SELECT version()").scalar()
            )
            pgvector_version = connection.exec_driver_sql(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).scalar()
            hnsw_present = bool(
                connection.exec_driver_sql(
                    "SELECT EXISTS (SELECT 1 FROM pg_indexes "
                    "WHERE indexdef ILIKE '%USING hnsw%')"
                ).scalar()
            )
        if hnsw_present:
            raise RuntimeError(
                "Exact baseline evaluation requires a database without an HNSW index"
            )
        dataset_bytes = Path(args.cases).read_bytes()
        dataset_document = json.loads(dataset_bytes)
        dataset_version = (
            dataset_document.get("dataset_version", "unspecified")
            if isinstance(dataset_document, Mapping)
            else "unspecified"
        )
        metadata = {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "index_version": settings.index_version,
            "prompt_version": settings.prompt_version,
            "embedding_model": settings.embedding_model,
            "chunking_version": settings.chunking_version,
            "embedding_revision": embedder.revision,
            "embedding_dimensions": embedder.dimension,
            "embedding_normalized": embedder.normalized,
            "retrieval_mode": "exact_cosine_postgres",
            "retrieval_limit": args.retrieval_limit,
            "retriever_candidate_pool_factor": 4,
            "candidate_limit": args.retrieval_limit * 4,
            "postgres_version": postgres_version,
            "pgvector_version": pgvector_version,
            "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
            "dataset_version": dataset_version,
            "evaluation_timestamp_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            ),
        }
        harness = harness_from_services(
            services,
            session_factory=session_factory,
            retrieval_limit=args.retrieval_limit,
            retrieval_only=args.retrieval_only,
            metadata=metadata,
        )
        report = harness.run(cases)

    wrote = False
    if args.output_json:
        report.write_json(args.output_json)
        wrote = True
    if args.output_markdown:
        report.write_markdown(args.output_markdown)
        wrote = True
    if not wrote:
        report.write_json("evaluation-report.json")
        report.write_markdown("evaluation-report.md")
    summary = report.summary
    print(
        "evaluation complete: "
        f"cases={summary['total_cases']} recall@10={_fmt(summary['recall_at_10'])} "
        f"mrr={_fmt(summary['mrr'])} ndcg@10={_fmt(summary['ndcg_at_10'])} "
        f"citation_validity={_fmt(summary['citation_validity'])} "
        f"claim_support={_fmt(summary['claim_support'])}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via CLI tests
    raise SystemExit(main())
