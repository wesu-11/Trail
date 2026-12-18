"""Measure embedding-model memory footprints (diagnostic, not a test).

Phases: parent warm-up alone, batch/concurrent embedding, then the composed
production scenario — parent already loaded, a fresh forkserver ingestion
worker (production start method and deadline runner) loads its own model
and runs PDF extraction, chunking and embedding while a monitor thread
samples parent + descendant RSS/PSS and cgroup memory throughout.

Output is JSON lines. Memory amounts are MiB (2**20 bytes). Summed PSS is
**not** cgroup usage: PSS apportions shared pages across processes, while RSS
sums double-count them. Cgroup current usage is sampled; cgroup peak is the
cumulative kernel peak since cgroup creation/reset and is never represented
as a peak for just this run. The configured cgroup limit is reported when
readable. Numbers
are host-dependent; run on a target-like host (1 CPU / 1 GiB) for production
estimates.

Usage (repo root):  python scripts/measure_embedding_memory.py [--skip-composed]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _path in (str(_REPO), str(_REPO / "backend")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _rss_mib(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _pss_mib(pid: int) -> float | None:
    total_kb = 0
    try:
        with open(f"/proc/{pid}/smaps_rollup") as handle:
            for line in handle:
                if line.startswith("Pss:"):
                    total_kb += int(line.split()[1])
    except OSError:
        return None
    return total_kb / 1024.0


def _cgroup_readings(
    bases: list[Path] | None = None,
) -> dict[str, float | str | None]:
    """Best-effort cgroup v2/v1 current, cumulative peak and limit (MiB)."""

    readings: dict[str, float | str | None] = {
        "current_mib": None,
        "cumulative_peak_mib": None,
        "limit_mib": None,
    }
    bases = bases or [Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/memory")]
    numeric = {
        "current_mib": ("memory.current", "memory.usage_in_bytes"),
        "cumulative_peak_mib": ("memory.peak", "memory.max_usage_in_bytes"),
    }
    for key, candidates in numeric.items():
        for base in bases:
            for name in candidates:
                try:
                    readings[key] = int((base / name).read_text().strip()) / 1048576
                except (OSError, ValueError):
                    continue
                break
            if readings[key] is not None:
                break
    for base in bases:
        raw: str | None = None
        for name in ("memory.max", "memory.limit_in_bytes"):
            try:
                raw = (base / name).read_text().strip()
                break
            except OSError:
                continue
        if raw is None:
            continue
        if raw == "max":
            readings["limit_mib"] = None
            break
        try:
            value = int(raw)
        except ValueError:
            continue
        # v1 unlimited sentinel is ~2^63; treat as no limit set.
        readings["limit_mib"] = None if value >= 2**60 else value / 1048576
        break
    for key, value in tuple(readings.items()):
        readings[key] = None if value is None else round(value, 1)
    readings["peak_scope"] = "cumulative_since_cgroup_creation_or_reset"
    return readings


def _descendant_pids(root: int) -> set[int]:
    """All current descendants of ``root`` via /proc/*/stat ppid links."""

    parents: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            fields = stat.rsplit(")", 1)[1].split()
            parents[int(entry.name)] = int(fields[1])  # ppid
        except (OSError, IndexError, ValueError):
            continue
    children: dict[int, list[int]] = {}
    for pid, ppid in parents.items():
        children.setdefault(ppid, []).append(pid)
    seen: set[int] = set()
    stack = list(children.get(root, []))
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    return seen


def _probe(phase: str, started: float | None = None) -> dict:
    pid = os.getpid()
    entry = {
        "phase": phase,
        "rss_mib": None if (v := _rss_mib(pid)) is None else round(v, 1),
        "pss_mib": None if (v := _pss_mib(pid)) is None else round(v, 1),
        "peak_rss_since_process_start_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "cgroup": _cgroup_readings(),
    }
    if started is not None:
        entry["elapsed_s"] = round(time.perf_counter() - started, 3)
    print(json.dumps(entry), flush=True)
    return entry


class _StubDownloader:
    """Serves the bundled sample PDF bytes without network access."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def download(self, url, destination, *, check=None):
        import hashlib
        from datetime import UTC, datetime

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.payload)
        from rag.ingestion.types import DownloadedPdf

        return DownloadedPdf(
            path=str(destination),
            content_hash=hashlib.sha256(self.payload).hexdigest(),
            size_bytes=len(self.payload),
            source_url=url,
            retrieved_at=datetime.now(UTC).isoformat(),
            content_type="application/pdf",
        )


class _TreeMonitor(threading.Thread):
    """Samples parent+descendant PSS/RSS and cgroup current while running."""

    def __init__(self, interval: float = 0.1) -> None:
        super().__init__(name="memory-monitor", daemon=True)
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_sum_pss_mib = 0.0
        self.peak_sum_rss_mib = 0.0
        self.peak_cgroup_current_sampled_mib: float | None = None
        self.descendant_pids: set[int] = set()
        self.samples = 0

    def run(self) -> None:
        root = os.getpid()
        while not self.stop_event.is_set():
            pids = {root} | _descendant_pids(root)
            self.descendant_pids |= pids - {root}
            sum_pss = sum(_pss_mib(pid) or 0.0 for pid in pids)
            sum_rss = sum(_rss_mib(pid) or 0.0 for pid in pids)
            self.peak_sum_pss_mib = max(self.peak_sum_pss_mib, sum_pss)
            self.peak_sum_rss_mib = max(self.peak_sum_rss_mib, sum_rss)
            current = _cgroup_readings()["current_mib"]
            if current is not None:
                self.peak_cgroup_current_sampled_mib = max(
                    self.peak_cgroup_current_sampled_mib or 0.0, current
                )
            self.samples += 1
            self.stop_event.wait(self.interval)


def _composed_ingestion(embedder) -> dict:
    """Production-style ingestion: loaded parent + fresh forkserver worker."""

    import tempfile
    import uuid

    from app.interfaces import IngestionRequest
    from app.services.library_service import _run_with_deadline

    from rag.ingestion.config import IngestionConfig
    from rag.ingestion.pipeline import TrailIngestionPipeline
    from rag.tests.pdf_factory import sample_paper_pdf

    started = time.perf_counter()
    monitor = _TreeMonitor()
    monitor.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = TrailIngestionPipeline(
                IngestionConfig(min_body_chars=10),
                embedder=embedder,
                downloader=_StubDownloader(sample_paper_pdf()),
                token_counter=embedder.count_tokens,
            )
            request = IngestionRequest(
                paper_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                external_id="2401.00001",
                pdf_url="https://example.test/paper.pdf",
                title="Memory Diagnostic Paper",
                authors=[],
                data_dir=tmp,
                deadline_seconds=300.0,
            )
            finished = threading.Event()
            result = _run_with_deadline(
                pipeline.process,
                request,
                300.0,
                cancel_grace_seconds=0.25,
                kill_grace_seconds=1.0,
                on_finished=finished.set,
            )
            finished.wait(10)
            chunk_count = len(result.chunks)
    finally:
        monitor.stop_event.set()
        monitor.join(timeout=10)

    cgroup = _cgroup_readings()
    entry = {
        "phase": "composed_ingestion_parent_loaded_plus_worker",
        "elapsed_s": round(time.perf_counter() - started, 3),
        "chunks": chunk_count,
        "samples": monitor.samples,
        "descendant_pids_seen": sorted(monitor.descendant_pids),
        "peak_sum_pss_mib": round(monitor.peak_sum_pss_mib, 1),
        "peak_sum_rss_mib": round(monitor.peak_sum_rss_mib, 1),
        "peak_cgroup_current_sampled_mib": (monitor.peak_cgroup_current_sampled_mib),
        "cgroup": cgroup,
        "cgroup_peak_scope": cgroup["peak_scope"],
        "pss_note": (
            "peak_sum_pss_mib sums per-process PSS across the process tree "
            "(shared pages apportioned once); it is not cgroup usage. "
            "peak_sum_rss_mib double-counts shared pages. cgroup current "
            "is sampled during this run; cumulative_peak_mib is the kernel "
            "peak since cgroup creation/reset and is not this run's peak; "
            "limit_mib is the configured cgroup limit when readable."
        ),
    }
    print(json.dumps(entry), flush=True)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-composed",
        action="store_true",
        help="only run the parent-only baseline phases",
    )
    parser.add_argument(
        "--concurrent", type=int, default=8, help="concurrent query threads"
    )
    args = parser.parse_args()

    from rag.embeddings import MiniLMEmbedder

    _probe("start")

    embedder = MiniLMEmbedder(index_version="memory-diagnostic")
    started = time.perf_counter()
    embedder.warm_up()
    _probe("warm_up", started)

    started = time.perf_counter()
    for _ in range(5):
        embedder.embed_query("What dropout rate was used?")
    _probe("warm_queries_x5", started)

    started = time.perf_counter()
    embedder.embed_documents(
        [f"Sentence {i} about dropout and optimization settings." for i in range(32)]
    )
    _probe("embed_batch_32", started)

    started = time.perf_counter()
    errors: list[BaseException] = []

    def query(index: int) -> None:
        try:
            embedder.embed_query(f"concurrent question {index}")
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [
        threading.Thread(target=query, args=(i,)) for i in range(args.concurrent)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    _probe(f"concurrent_queries_x{args.concurrent}", started)

    composed = None
    if not args.skip_composed:
        composed = _composed_ingestion(embedder)

    limitations = [
        (
            "PSS/RSS figures are per-process estimates in MiB from /proc on this host; "
            "they are not cgroup/container memory usage."
        ),
        (
            "cgroup sampled current, cumulative peak and limit are container-wide; "
            "the cumulative peak may predate this run."
        ),
    ]
    cgroup = _cgroup_readings()
    if cgroup["current_mib"] is None and cgroup["limit_mib"] is None:
        limitations.append(
            "No cgroup memory files were readable on this host; no "
            "container-limit evidence was collected."
        )
    print(
        json.dumps(
            {
                "summary": {
                    "cgroup": cgroup,
                    "cgroup_peak_scope": cgroup["peak_scope"],
                    "composed_peak_sum_pss_mib": (
                        composed["peak_sum_pss_mib"] if composed else None
                    ),
                    "composed_peak_cgroup_current_sampled_mib": (
                        composed["peak_cgroup_current_sampled_mib"]
                        if composed
                        else None
                    ),
                },
                "limitations": limitations,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
