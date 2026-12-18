#!/usr/bin/env python
"""Reproducible Trail benchmark suite (offline, disposable resources only).

Measures the current architecture -- in-process ingestion worker, shared
MiniLM embedder, pgvector PostgreSQL -- inside a genuine cgroup when launched
with systemd-run:

    systemd-run --scope --quiet \
        -p MemoryMax=1G -p MemorySwapMax=0 -p CPUQuota=200% -- \
        taskset -c 0,1 .venv/bin/python benchmarks/run_benchmarks.py \
        --database-url postgresql+psycopg://trail@127.0.0.1:55432/trail_test \
        --confirm-destructive --inference-concurrency 2 --output /tmp/bench.json

Important limits:
* The suite DROPS AND RECREATES the target schema.  Production/shared hosts
  are always refused; any other non-local host needs --allow-database-host
  and --confirm-destructive.  ``--force`` only skips the interactive prompt;
  it never unlocks a host.
* Gemini network latency is NOT measured (the API section uses a mock
  generator).  TestClient is in-process ASGI, not a real HTTP stack.
* PSS is a process decomposition, never container usage: the cgroup
  memory.current/peak with the verified memory.max is the deployment metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "backend")]

from benchmarks.safety import (
    UnsafeDatabaseTarget,
    assert_destructive_target,
)

DEFAULT_DB = "postgresql+psycopg://trail@127.0.0.1:55432/trail_test"
QUESTION = "What dropout rate and batch size were used in training?"
STAGE_RE = re.compile(r"stage=(\w+) ms=(\d+)")
RESULTS: dict[str, Any] = {
    "generated_at": datetime.now(UTC).isoformat(),
    "repo": str(REPO),
    "sections": {},
}


# ---------------------------------------------------------------------------
# Measurement primitives
# ---------------------------------------------------------------------------


def _cgroup_dir() -> Path | None:
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                relative = line.split("::", 1)[1].strip().lstrip("/")
                return Path("/sys/fs/cgroup") / relative
    except OSError:
        return None
    return None


def _read(path: Path, default: str = "") -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return default


def _int_pairs(text: str, wanted: set[str] | None = None) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if value.isdigit() and (wanted is None or key in wanted):
            values[key] = int(value)
    return values


def cgroup_snapshot() -> dict[str, Any]:
    directory = _cgroup_dir()
    if directory is None or not directory.exists():
        return {"available": False}
    return {
        "available": True,
        "path": str(directory),
        "memory_current_bytes": int(_read(directory / "memory.current", "0") or 0),
        "memory_peak_bytes": int(_read(directory / "memory.peak", "0") or 0),
        "memory_max": _read(directory / "memory.max", "max"),
        "memory_swap_max": _read(directory / "memory.swap.max", "max"),
        "memory_events": _int_pairs(_read(directory / "memory.events")),
        "memory_stat": _int_pairs(
            _read(directory / "memory.stat"), {"anon", "file", "kernel", "sock"}
        ),
        "cpu_max": _read(directory / "cpu.max", "max"),
        "cpu_stat": _int_pairs(_read(directory / "cpu.stat")),
    }


def smaps_snapshot() -> dict[str, int]:
    wanted = {"Rss", "Pss", "Private_Clean", "Private_Dirty", "Anonymous"}
    snapshot: dict[str, int] = {}
    try:
        for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in wanted and rest.strip():
                snapshot[f"{key.lower()}_kb"] = int(rest.split()[0])
    except OSError:
        pass
    return snapshot


def process_snapshot(label: str) -> dict[str, Any]:
    return {
        "label": label,
        "threads": threading.active_count(),
        "smaps": smaps_snapshot(),
        "cgroup": cgroup_snapshot(),
    }


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summarize_ms(values: list[float]) -> dict[str, Any]:
    return {
        "n": len(values),
        "mean_ms": round(statistics.fmean(values), 3) if values else None,
        "p50_ms": round(percentile(values, 0.50), 3),
        "p95_ms": round(percentile(values, 0.95), 3),
        "max_ms": round(max(values), 3) if values else None,
    }


def time_call(function, *args, **kwargs) -> tuple[float, Any]:
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return (time.perf_counter() - started) * 1000.0, value


class Section:
    """Context manager recording cgroup CPU/memory deltas for one section."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.results: dict[str, Any] = {}

    def __enter__(self) -> Self:
        self.before = process_snapshot(f"{self.name}:start")
        self.started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.results["wall_ms"] = round((time.perf_counter() - self.started) * 1000, 3)
        self.after = process_snapshot(f"{self.name}:end")
        before = self.before["cgroup"].get("cpu_stat", {})
        after = self.after["cgroup"].get("cpu_stat", {})
        self.results["cpu"] = {
            key: after.get(key, 0) - before.get(key, 0)
            for key in ("usage_usec", "nr_throttled", "throttled_usec")
        }
        self.results["memory"] = {
            "cgroup_peak_after_bytes": self.after["cgroup"].get("memory_peak_bytes"),
            "cgroup_current_after_bytes": self.after["cgroup"].get(
                "memory_current_bytes"
            ),
            "pss_after_kb": self.after["smaps"].get("pss_kb"),
            "rss_after_kb": self.after["smaps"].get("rss_kb"),
        }
        if exc is not None:
            self.results["error"] = f"{type(exc).__name__}: {exc}"
            return True  # one failed section must not abort the suite
        return False


def section(name: str) -> Section:
    return Section(name)


def record(name: str, values: dict[str, Any]) -> None:
    target = RESULTS["sections"].setdefault(name, {})
    target.update(values)


# ---------------------------------------------------------------------------
# Embedding concurrency
# ---------------------------------------------------------------------------

_ROLE: ContextVar[str] = ContextVar("bench_role", default="other")


class TimedSemaphore:
    """Drop-in semaphore recording acquire wait time per caller role."""

    def __init__(self, permits: int) -> None:
        self.permits = permits
        self._semaphore = threading.BoundedSemaphore(permits)
        self._lock = threading.Lock()
        self.waits: dict[str, list[float]] = {}

    def __enter__(self) -> Self:
        role = _ROLE.get()
        started = time.perf_counter()
        self._semaphore.acquire()
        waited_ms = (time.perf_counter() - started) * 1000.0
        with self._lock:
            self.waits.setdefault(role, []).append(waited_ms)
        return self

    def __exit__(self, *exc_info) -> None:
        self._semaphore.release()


def _run_with_role(role: str, function, *args, **kwargs):
    token = _ROLE.set(role)
    try:
        return function(*args, **kwargs)
    finally:
        _ROLE.reset(token)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_embedder():
    from rag.embeddings import MiniLMEmbedder

    return MiniLMEmbedder()


LONG_PAGE_LINES = [
    "We study retrieval augmented generation for scientific papers.",
    "The encoder uses eight attention heads and a hidden size of 512.",
    "We train for 100 epochs with batch size 32 and Adam at learning rate 0.001.",
    "Dropout of 0.1 is applied between sublayers during training.",
    "Accuracy improved by 4.2 points over the strong baseline.",
    "The model uses 12 layers with residual connections and layer norm.",
    "We evaluate on three benchmarks and report mean and standard deviation.",
    "Table 2 lists the ablation results for each component of the system.",
    "Our method reduces latency by 18 percent at equal retrieval quality.",
    "The appendix derives the gradient of the contrastive objective.",
]


def make_pdf(page_count: int) -> bytes:
    from rag.tests.pdf_factory import build_pdf

    pages: list[list[tuple[float, float, str, float]]] = []
    for page in range(page_count):
        entries: list[tuple[str, float]] = [
            (f"{page + 1} Section {page + 1}", 14.0),
            (
                f"We study retrieval augmented generation in experiment {page + 1}.",
                10.0,
            ),
            (LONG_PAGE_LINES[page % len(LONG_PAGE_LINES)], 10.0),
            (
                (
                    f"Training run {page + 1} used batch size {16 + page} and "
                    f"learning rate 0.00{(page % 9) + 1}."
                ),
                10.0,
            ),
            ("The encoder uses eight attention heads and a hidden size of 512.", 10.0),
            ("Dropout of 0.1 is applied between sublayers during training.", 10.0),
            (
                f"Accuracy improved by {2.0 + page / 10:.1f} points over the baseline.",
                10.0,
            ),
            (
                "We evaluate on three benchmarks and report mean and standard deviation.",
                10.0,
            ),
            (
                "Table 2 lists the ablation results for each component of the system.",
                10.0,
            ),
            ("The appendix derives the gradient of the contrastive objective.", 10.0),
        ]
        lines: list[tuple[float, float, str, float]] = []
        y = 720.0
        for text, size in entries:
            lines.append((72.0, y, text, size))
            y -= 22.0 if size > 10 else 16.0
        pages.append(lines)
    return build_pdf(pages)


class LocalDownloader:
    """Writes a local PDF where the real downloader would have saved it."""

    def __init__(self, pdf_bytes: bytes) -> None:
        self.pdf_bytes = pdf_bytes

    def download(self, url: str, destination, *, check=None):
        from rag.ingestion.types import DownloadedPdf

        if check is not None:
            check()
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.pdf_bytes)
        return DownloadedPdf(
            path=str(path),
            content_hash=hashlib.sha256(self.pdf_bytes).hexdigest(),
            size_bytes=len(self.pdf_bytes),
            source_url=url,
        )


class CollectingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class StubIngestion:
    def process(self, request):  # pragma: no cover - unused by these routes
        raise AssertionError("ingestion service is not used by benchmark routes")


class StubDiscovery:
    def search(self, query, limit, offset):
        return []

    def get_paper(self, external_id):
        return None

    def close(self) -> None:
        return None


def build_pipeline(embedder, pdf_bytes: bytes):
    from rag.ingestion.config import IngestionConfig
    from rag.ingestion.pipeline import TrailIngestionPipeline

    return TrailIngestionPipeline(
        IngestionConfig(),
        embedder=embedder,
        downloader=LocalDownloader(pdf_bytes),
        token_counter=embedder.count_tokens,
    )


def ingestion_request(data_dir: str, external_id: str):
    from app.interfaces import IngestionRequest

    return IngestionRequest(
        paper_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        external_id=external_id,
        pdf_url="http://local.test/paper.pdf",
        title="Trail Benchmark Paper",
        authors=[],
        data_dir=data_dir,
        deadline_seconds=300,
    )


def run_ingestion(pipeline, data_dir: str, external_id: str) -> dict[str, Any]:
    handler = CollectingHandler()
    logger = logging.getLogger("trail.ingestion")
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        started = time.perf_counter()
        result = pipeline.process(ingestion_request(data_dir, external_id))
        total_ms = (time.perf_counter() - started) * 1000
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    stages: dict[str, int] = {}
    for message in handler.messages:
        match = STAGE_RE.search(message)
        if match:
            stages[match.group(1)] = stages.get(match.group(1), 0) + int(match.group(2))
    return {
        "total_ms": round(total_ms, 3),
        "processing_time_ms": result.processing_time_ms,
        "chunks": len(result.chunks),
        "pages": result.page_count,
        "stage_ms": stages,
        "result": result,
    }


# ---------------------------------------------------------------------------
# Database and service helpers
# ---------------------------------------------------------------------------


def reset_schema(engine) -> None:
    from app.db import Base
    from sqlalchemy import text

    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def seed_paper(factory, settings, embedder, result, session_id=None):
    from app.models import Chunk, Document, Paper, ResearchSession

    session = factory()
    try:
        if session_id is None:
            session_id = uuid.uuid4()
            now = datetime.now(UTC)
            session.add(
                ResearchSession(
                    id=session_id,
                    token_hash=uuid.uuid4().hex * 2,
                    created_at=now,
                    last_seen_at=now,
                )
            )
        paper_id = uuid.uuid4()
        document_id = uuid.uuid4()
        session.add(
            Paper(
                id=paper_id,
                session_id=session_id,
                source="arxiv",
                external_id=f"2401.{uuid.uuid4().int % 100000:05d}",
                title="Trail Benchmark Paper",
                authors=[],
                pdf_url="https://arxiv.org/pdf/benchmark.pdf",
                status="ready",
                index_version=settings.index_version,
            )
        )
        session.add(
            Document(
                id=document_id,
                paper_id=paper_id,
                session_id=session_id,
                storage_path="/tmp/benchmark.pdf",
                content_hash="a" * 64,
                page_count=result.page_count,
                references_json=[],
                parser_name=result.parser_name,
                parser_version=result.parser_version,
                warnings=[],
                embedding_model=embedder.model_name,
                embedding_revision=embedder.revision,
                embedding_dim=embedder.dimension,
                embedding_normalized=embedder.normalized,
                chunking_version=result.chunking_version,
                index_version=settings.index_version,
                status="extracted",
            )
        )
        for draft in result.chunks:
            session.add(
                Chunk(
                    id=uuid.uuid4(),
                    document_id=document_id,
                    paper_id=paper_id,
                    session_id=session_id,
                    chunk_index=draft.chunk_index,
                    section_path=draft.section_path,
                    section_level=draft.section_level,
                    page_start=draft.page_start,
                    page_end=draft.page_end,
                    char_start=draft.char_start,
                    char_end=draft.char_end,
                    token_count=draft.token_count,
                    text=draft.text,
                    embedding=draft.embedding,
                    embedding_model=embedder.model_name,
                    embedding_revision=embedder.revision,
                    embedding_dim=embedder.dimension,
                    embedding_normalized=embedder.normalized,
                    index_version=settings.index_version,
                    chunking_version=result.chunking_version,
                    quality_flags=draft.quality_flags,
                    metadata_json=draft.metadata,
                )
            )
        session.commit()
        return paper_id, session_id
    finally:
        session.close()


def pool_stats(engine) -> dict[str, Any]:
    pool = engine.pool
    stats: dict[str, Any] = {"class": type(pool).__name__}
    for name in ("checkedout", "size", "overflow", "checkedin"):
        method = getattr(pool, name, None)
        if callable(method):
            try:
                stats[name] = method()
            except Exception:  # noqa: BLE001,S110 - dialect dependent
                pass
    return stats


def build_rag_services(embedder, factory, generator):
    from app.interfaces import RagServices

    from rag.context import TrailContextBuilder
    from rag.retrieval import PgVectorRetriever
    from rag.validation import TrailCitationValidator

    return RagServices(
        ingestion=StubIngestion(),
        retriever=PgVectorRetriever(embedder=embedder, session_factory=factory),
        context_builder=TrailContextBuilder(token_counter=embedder.count_input_tokens),
        generator=generator,
        validator=TrailCitationValidator(),
    )


def find_session_id(factory):
    from app.models import ResearchSession
    from sqlalchemy import select

    session = factory()
    try:
        return session.scalar(
            select(ResearchSession.id).order_by(ResearchSession.created_at.desc())
        )
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def section_environment() -> None:
    import torch

    snapshot = process_snapshot("environment")
    record(
        "environment",
        {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "cgroup": snapshot["cgroup"],
            "smaps_kb": snapshot["smaps"],
        },
    )


def section_cold_start() -> None:
    env = dict(os.environ, PYTHONPATH=f"{REPO}:{REPO / 'backend'}")
    commands = {
        "import_app": "import app.main",
        "import_rag": "import rag.services",
        "model_load_and_warmup": (
            "from rag.embeddings import MiniLMEmbedder;"
            "e=MiniLMEmbedder();print(round(e.warm_up(),4))"
        ),
    }
    results = {}
    with section("cold_start") as measured:
        for label, code in commands.items():
            started = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=REPO,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            results[label] = {
                "wall_ms": round((time.perf_counter() - started) * 1000, 3),
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip()[-300:],
                "stderr": proc.stderr.strip()[-300:],
            }
    record("cold_start", {**measured.results, "commands": results})


def section_embedding(embedder) -> None:
    from rag.ingestion.tokens import estimate_tokens

    passage = (
        "The encoder stacks six residual blocks with layer normalization and "
        "eight attention heads; we apply dropout 0.1 between sublayers. "
    ) * 3
    texts = [passage] * 32
    embedder.warm_up()
    with section("embedding") as measured:
        batch_ms, _ = time_call(embedder.embed_documents, texts)
        query_ms, _ = time_call(embedder.embed_query, passage)
        token_ms, token_count = time_call(embedder.count_input_tokens, passage)
        estimate_ms, estimate = time_call(estimate_tokens, passage)
        values = {
            "batch_documents": len(texts),
            "batch_ms": round(batch_ms, 3),
            "per_document_ms": round(batch_ms / len(texts), 3),
            "query_ms": round(query_ms, 3),
            "passage_tokens": token_count,
            "passage_estimate": estimate,
            "token_count_ms": round(token_ms, 4),
            "estimate_ms": round(estimate_ms, 4),
            "inference_concurrency": getattr(
                embedder._inference_semaphore, "permits", None
            ),
        }
    record("embedding", {**measured.results, **values})


def section_ingestion(embedder, data_dir: str) -> dict[str, Any]:
    shapes: dict[str, Any] = {}
    last_results: dict[str, Any] = {}
    growth: list[int | None] = []
    with section("ingestion") as measured:
        for label, pages in (("short_pdf_2_pages", 2), ("long_pdf_20_pages", 20)):
            pipeline = build_pipeline(embedder, make_pdf(pages))
            runs = [
                run_ingestion(pipeline, data_dir, f"bench-{label}-{index}")
                for index in range(3)
            ]
            shapes[label] = {
                "runs": [
                    {key: value for key, value in run.items() if key != "result"}
                    for run in runs
                ],
                "total_ms": summarize_ms([run["total_ms"] for run in runs]),
                "chunks": [run["chunks"] for run in runs],
            }
            last_results[label] = runs[-1]["result"]
        pipeline = build_pipeline(embedder, make_pdf(10))
        for index in range(6):
            run_ingestion(pipeline, data_dir, f"bench-growth-{index}")
            growth.append(smaps_snapshot().get("pss_kb"))
    record(
        "ingestion",
        {
            **measured.results,
            "shapes": shapes,
            "pss_after_each_repeat_kb": growth,
            "pss_growth_kb": (growth[-1] - growth[0]) if growth else None,
        },
    )
    return last_results


def section_database(embedder, settings, engine, factory, result) -> dict[str, Any]:
    from app.models import Chunk as ChunkModel
    from sqlalchemy import select

    from rag.retrieval import PgVectorRetriever, build_postgres_statement

    reset_schema(engine)
    paper_id, _ = seed_paper(factory, settings, embedder, result)
    session = factory()
    try:
        first_chunk = session.scalar(
            select(ChunkModel)
            .where(ChunkModel.paper_id == paper_id)
            .order_by(ChunkModel.chunk_index)
        )
        chunk_count = len(
            session.scalars(
                select(ChunkModel.id).where(ChunkModel.paper_id == paper_id)
            ).all()
        )
    finally:
        session.close()

    retriever = PgVectorRetriever(embedder=embedder, session_factory=factory)
    full_ms: list[float] = []
    retrieved = []
    for _ in range(20):
        elapsed, retrieved = time_call(
            retriever.retrieve, QUESTION, [paper_id], 10, settings.index_version
        )
        full_ms.append(elapsed)

    vector = embedder.embed_query(QUESTION)
    statement = build_postgres_statement([paper_id], settings.index_version, 10, vector)
    raw_ms: list[float] = []
    for _ in range(20):
        session = factory()
        try:
            elapsed, _rows = time_call(
                lambda session=session: session.execute(statement).all()
            )
            raw_ms.append(elapsed)
        finally:
            session.close()
    embed_ms = [time_call(embedder.embed_query, QUESTION)[0] for _ in range(20)]

    with section("database") as measured:
        values = {
            "chunk_count": chunk_count,
            "retrieved": len(retrieved),
            "retriever_ms": summarize_ms(full_ms),
            "exact_sql_ms": summarize_ms(raw_ms),
            "query_embed_ms": summarize_ms(embed_ms),
            "pool": pool_stats(engine),
        }
    record("database", {**measured.results, **values})
    return {
        "paper_id": paper_id,
        "chunk_id": first_chunk.id,
        "chunk_text": first_chunk.text,
        "retrieved": retrieved,
    }


def section_context_validation_repair(embedder, seeded) -> None:
    from app.interfaces import ClaimResult, ValidatedCitation, ValidationResult
    from app.services.answer_repair import build_repair_prompt, merge_repair

    from rag.context import TrailContextBuilder
    from rag.validation import TrailCitationValidator

    retrieved = seeded["retrieved"]
    builder = TrailContextBuilder(token_counter=embedder.count_input_tokens)
    context_ms: list[float] = []
    context = None
    for _ in range(20):
        elapsed, context = time_call(
            builder.build, retrieved, QUESTION, token_budget=6000, max_chunks=8
        )
        context_ms.append(elapsed)
    assert context is not None

    claims = [
        {
            "text": chunk.text[:160],
            "chunk_id": str(chunk.chunk_id),
            "quote": chunk.text[:160],
        }
        for chunk in context.chunks[:3]
    ]
    output = {
        "answer": " ".join(claim["text"] for claim in claims),
        "claims": claims,
        "insufficient_evidence": False,
        "reason": None,
    }
    validator = TrailCitationValidator()
    validator_ms: list[float] = []
    validation = None
    for _ in range(20):
        elapsed, validation = time_call(validator.validate, output, context.chunks)
        validator_ms.append(elapsed)
    assert validation is not None

    chunk = context.chunks[0]
    original = ValidationResult(
        answer_text="original",
        verification_status="partial",
        insufficient_evidence=False,
        claims=[
            ClaimResult(text=chunk.text[:120], chunk_id=chunk.chunk_id, verified=True),
            ClaimResult(
                text="A rejected claim with 999 units.",
                chunk_id=chunk.chunk_id,
                verified=False,
                reason="claim_number_not_in_quote",
            ),
        ],
        citations=[
            ValidatedCitation(
                chunk_id=chunk.chunk_id,
                claim_index=0,
                quote=chunk.text[:120],
                support_status="verified",
            )
        ],
        dropped_claim_count=1,
    )
    repaired = ValidationResult(
        answer_text=chunk.text[:140],
        verification_status="verified",
        insufficient_evidence=False,
        claims=[
            ClaimResult(text=chunk.text[:140], chunk_id=chunk.chunk_id, verified=True)
        ],
        citations=[
            ValidatedCitation(
                chunk_id=chunk.chunk_id,
                claim_index=0,
                quote=chunk.text[:140],
                support_status="verified",
            )
        ],
    )
    repair_ms = [time_call(merge_repair, original, repaired)[0] for _ in range(20)]
    prompt_elapsed, prompt = time_call(
        build_repair_prompt, context.prompt, output, original
    )

    with section("context_validation_repair") as measured:
        values = {
            "context_chunks": len(context.chunks),
            "context_tokens": context.estimated_tokens,
            "context_sections": sorted(
                {chunk.section_path for chunk in context.chunks if chunk.section_path}
            ),
            "context_ms": summarize_ms(context_ms),
            "validation_ms": summarize_ms(validator_ms),
            "validation_status": validation.verification_status,
            "verified_claims": sum(1 for claim in validation.claims if claim.verified),
            "rejected_claims": sum(
                1 for claim in validation.claims if not claim.verified
            ),
            "repair_merge_ms": summarize_ms(repair_ms),
            "repair_prompt_ms": round(prompt_elapsed, 3),
            "repair_prompt_chars": len(prompt),
        }
    record("context_validation_repair", {**measured.results, **values})


def section_api(embedder, settings, engine, factory, result) -> dict[str, Any]:
    from app.interfaces import AppServices
    from app.main import create_app
    from fastapi.testclient import TestClient

    from rag.generation import MockLLMProvider

    reset_schema(engine)
    generator = MockLLMProvider()
    app = create_app(
        settings=settings,
        services=AppServices(
            discovery=StubDiscovery(),
            rag=build_rag_services(embedder, factory, generator),
        ),
        session_factory=factory,
    )
    client = TestClient(app)  # no lifespan: no worker/cleanup/warm-up side effects
    try:
        response = client.get("/api/v1/library/papers")
        assert response.status_code == 200, response.text
        session_id = find_session_id(factory)
        paper_id, _ = seed_paper(
            factory, settings, embedder, result, session_id=session_id
        )
        session = factory()
        try:
            from app.models import Chunk
            from sqlalchemy import select

            chunk = session.scalar(
                select(Chunk)
                .where(Chunk.paper_id == paper_id)
                .order_by(Chunk.chunk_index)
            )
        finally:
            session.close()
        quote = chunk.text[:160]
        generator.output = {
            "answer": quote,
            "claims": [{"text": quote, "chunk_id": str(chunk.id), "quote": quote}],
            "insufficient_evidence": False,
            "reason": None,
        }
        search_ms: list[float] = []
        ask_ms: list[float] = []
        for _ in range(10):
            elapsed, response = time_call(
                client.post,
                "/api/v1/search",
                json={"paper_id": str(paper_id), "query": QUESTION},
            )
            assert response.status_code == 200, response.text
            search_ms.append(elapsed)
        for _ in range(10):
            elapsed, response = time_call(
                client.post,
                "/api/v1/ask",
                json={"paper_id": str(paper_id), "question": QUESTION},
            )
            assert response.status_code == 200, response.text
            ask_ms.append(elapsed)
        with section("api") as measured:
            values = {
                "search_ms": summarize_ms(search_ms),
                "ask_ms": summarize_ms(ask_ms),
                "ask_note": "mock generator: excludes Gemini network latency",
                "pool": pool_stats(engine),
            }
        record("api", {**measured.results, **values})
        return {
            "paper_id": paper_id,
            "session_id": session_id,
            "chunk_id": chunk.id,
            "chunk_text": chunk.text,
        }
    finally:
        client.close()


def section_concurrency(
    embedder, settings, engine, factory, seeded, data_dir, inference_concurrency
) -> None:
    from app.interfaces import AppServices
    from app.services.qa_service import QAService
    from app.services.search_service import SearchService

    from rag.generation import MockLLMProvider

    timed = TimedSemaphore(inference_concurrency)
    embedder._inference_semaphore = timed
    app_services = AppServices(
        discovery=StubDiscovery(),
        rag=build_rag_services(
            embedder,
            factory,
            MockLLMProvider(
                {
                    "answer": seeded["chunk_text"][:120],
                    "claims": [
                        {
                            "text": seeded["chunk_text"][:120],
                            "chunk_id": str(seeded["chunk_id"]),
                            "quote": seeded["chunk_text"][:120],
                        }
                    ],
                    "insufficient_evidence": False,
                    "reason": None,
                }
            ),
        ),
    )
    pool_samples: list[int] = []
    lock = threading.Lock()
    stop = threading.Event()

    def note_pool() -> None:
        try:
            value = engine.pool.checkedout()
        except Exception:  # noqa: BLE001 - dialect dependent
            return
        with lock:
            pool_samples.append(value)

    def sample_pool() -> None:
        while not stop.is_set():
            note_pool()
            time.sleep(0.005)

    def search_once() -> float:
        session = factory()
        note_pool()
        try:
            service = SearchService(
                session,
                app_services,
                settings,
                research_session_id=seeded["session_id"],
            )
            elapsed, _ = _run_with_role(
                "search", time_call, service.search, seeded["paper_id"], QUESTION, 10
            )
            return elapsed
        finally:
            session.close()

    def ask_once() -> float:
        session = factory()
        note_pool()
        try:
            service = QAService(
                session,
                app_services,
                settings,
                research_session_id=seeded["session_id"],
            )
            elapsed, _ = _run_with_role(
                "ask", time_call, service.ask, seeded["paper_id"], QUESTION
            )
            return elapsed
        finally:
            session.close()

    def run_pool(workers: int, count: int, function) -> list[float]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda _: function(), range(count)))

    sampler = threading.Thread(target=sample_pool, daemon=True)
    sampler.start()
    ingestion_durations: list[float] = []
    try:
        idle_search = run_pool(4, 16, search_once)
        idle_ask = run_pool(4, 8, ask_once)
        idle_pool_max = max(pool_samples or [0])

        pipeline = build_pipeline(embedder, make_pdf(20))
        timed.waits.clear()

        def ingest(index: int) -> dict[str, Any]:
            return _run_with_role(
                "ingestion",
                run_ingestion,
                pipeline,
                data_dir,
                f"bench-concurrent-{index}",
            )

        ingestion_threads = [
            threading.Thread(
                target=lambda index=index: ingestion_durations.append(
                    ingest(index)["total_ms"]
                ),
                daemon=True,
            )
            for index in range(2)
        ]
        for thread in ingestion_threads:
            thread.start()
        pool_samples.clear()
        busy_search = run_pool(4, 16, search_once)
        busy_ask = run_pool(2, 4, ask_once)
        busy_pool_max = max(pool_samples or [0])
        for thread in ingestion_threads:
            thread.join(timeout=300)
        ingestion_alive = any(thread.is_alive() for thread in ingestion_threads)
        waits = {role: summarize_ms(values) for role, values in timed.waits.items()}
    finally:
        stop.set()
        sampler.join(timeout=2)

    with section("concurrency") as measured:
        values = {
            "inference_concurrency": inference_concurrency,
            "idle_search_ms": summarize_ms(idle_search),
            "idle_ask_ms": summarize_ms(idle_ask),
            "idle_pool_checkedout_max": idle_pool_max,
            "during_ingestion_search_ms": summarize_ms(busy_search),
            "during_ingestion_ask_ms": summarize_ms(busy_ask),
            "during_ingestion_pool_checkedout_max": busy_pool_max,
            "during_ingestion_ingestion_ms": summarize_ms(ingestion_durations),
            "embedding_wait_ms": waits,
            "pool": pool_stats(engine),
            "ingestion_threads_still_running": ingestion_alive,
        }
    record("concurrency", {**measured.results, **values})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database-url",
        default=os.environ.get("TRAIL_BENCH_DATABASE_URL", DEFAULT_DB),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-db", action="store_true")
    parser.add_argument(
        "--allow-database-host",
        action="append",
        default=[],
        help="Explicit staging allowlist entry (repeatable).",
    )
    parser.add_argument(
        "--confirm-destructive",
        action="store_true",
        help="Confirm dropping/recreating the target schema.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Skip the interactive prompt only; never bypasses host checks.",
    )
    parser.add_argument(
        "--inference-concurrency",
        type=int,
        default=4,
        help="Embedding semaphore permits for the concurrency section.",
    )
    parser.add_argument(
        "--check-target",
        action="store_true",
        help="Validate the database target and exit without running anything.",
    )
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_db:
        try:
            target = assert_destructive_target(
                args.database_url,
                allow_hosts=tuple(args.allow_database_host),
                # --force only skips the prompt; it is never destructive
                # confirmation and can never satisfy this requirement.
                confirmed=args.confirm_destructive,
            )
        except UnsafeDatabaseTarget as exc:
            print(f"Refusing benchmark: {exc}")
            return 1
        print(
            f"Benchmark target host {target.host!r} ({target.reason}); "
            "its schema will be dropped and recreated."
        )
        if args.check_target:
            return 0
        if not (args.confirm_destructive or args.force) and args.interactive:
            answer = input("Type 'yes' to confirm: ")
            if answer.strip().lower() != "yes":
                print("Aborted by user.")
                return 1

    logging.basicConfig(level=logging.WARNING)
    data_dir = tempfile.mkdtemp(prefix="trail-bench-")
    embedder = make_embedder()

    section_environment()
    section_cold_start()
    section_embedding(embedder)
    last_results = section_ingestion(embedder, data_dir)

    if not args.skip_db:
        from app.config import Settings
        from app.db import create_engine_and_session_factory

        settings = Settings(
            database_url=args.database_url,
            data_dir=data_dir,
            rag_services_factory="",
            ingestion_worker_enabled=False,
            embedding_warm_up=False,
            index_version_override="bench-index-v4",
        )
        engine, factory = create_engine_and_session_factory(args.database_url)
        try:
            seeded = section_database(
                embedder, settings, engine, factory, last_results["long_pdf_20_pages"]
            )
            section_context_validation_repair(embedder, seeded)
            seeded.update(
                section_api(
                    embedder,
                    settings,
                    engine,
                    factory,
                    last_results["long_pdf_20_pages"],
                )
            )
            section_concurrency(
                embedder,
                settings,
                engine,
                factory,
                seeded,
                data_dir,
                args.inference_concurrency,
            )
        finally:
            engine.dispose()

    record("final", {"snapshot": process_snapshot("final")})
    text = json.dumps(RESULTS, indent=2, default=str)
    if args.output:
        args.output.write_text(text)
        print(f"wrote {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
