# Ingestion Module

Status: implemented on `feature/ingestion`. Scope: arXiv metadata lookup, public PDF
download, text/structure extraction, conservative preprocessing, section-aware
chunking, and conversion into the shared `IngestionResult` contract. Embeddings,
persistence, the API and retrieval/generation are intentionally **not** implemented
here.

## Layout

```text
rag/
  pyproject.toml            pytest/ruff configuration for the rag package
  requirements.txt          pinned runtime and dev dependencies
  ingestion/
    contracts.py            re-exports the backend IngestionRequest/ChunkDraft/...
    types.py                internal domain types (Line, PageText, TextBlock, ...)
    config.py               IngestionConfig (independent of backend Settings)
    context.py              embedding-input policy (plain text vs section context)
    tokens.py               injectable tokenizer approximation
    arxiv.py                arXiv Atom metadata lookup
    download.py             streamed PDF download + validation + SHA-256
    pdf.py                  adaptive parser selection (pdfplumber vs pypdf)
    preprocess.py           ligatures, soft hyphens, whitespace, dehyphenation
    structure.py            headers/footers, headings, section tree, abstract, refs
    chunking.py             section-aware sentence chunking with overlap
    embedding.py            Embedder protocol + settings-aware unavailable default
    pipeline.py             TrailIngestionPipeline orchestration
    factory.py              build_pipeline(settings) wiring helper
  tests/                    offline fixture-based tests
```

## Contracts

The backend owns the contract. `rag/ingestion/contracts.py` imports
`ChunkDraft`, `IngestionError`, `IngestionRequest` and `IngestionResult` directly
from `backend/app/interfaces.py`; there is no local mirror and no silent fallback.
If the backend package is not importable, importing the rag package fails with a
normal `ModuleNotFoundError`. Tests assert that the contract types come from
`app.interfaces` and that their fields match the frozen contract, so parity cannot
silently drift.

Running the rag tests in an isolated worktree therefore requires the backend on the
path; `rag/pyproject.toml` already configures `pythonpath = ["../backend"]`, so the
tests run from `rag/` without extra environment variables:

```bash
cd rag
python -m pytest
```

## Pipeline

```text
IngestionRequest
  -> resolve source (request.pdf_url, else arXiv metadata; title filled if missing)
  -> download PDF (HTTP(S) only, streamed, size limit, %PDF check, retries,
                   SHA-256, atomic write; cancellation/deadline checked per chunk)
  -> extract pages (pdfplumber by default; pypdf is tried when the primary
                    extraction scores poorly and wins only if clearly better;
                    page-aware lines with bounding boxes)
  -> structure (column ordering, header/footer removal, dehyphenation,
                heading detection, nested section tree, abstract, basic references)
  -> chunk (section-aware, <=254 text tokens by default, ~10% overlap,
            abstract kept, references excluded, context tokens reserved)
  -> embed (batched; injectable Embedder; cancellation/deadline checked per batch)
  -> IngestionResult (chunk drafts + page/section/character spans + metadata)
```

Every stage is an injectable collaborator, so tests replace network access and the
embedding model with fakes. `TrailIngestionPipeline.process` is deadline- and
cancellation-aware: checks run between stages, during PDF download streaming, and
between embedding batches. It raises `IngestionError` with a stable code
(`pdf_download_failed`, `invalid_pdf_url`, `invalid_pdf`, `encrypted_pdf`,
`partial_extraction`, `no_extractable_text`, `low_extractable_text`,
`no_chunkable_text`, `embedding_failed`, `embedding_input_too_long`,
`chunk_size_exceeds_embedding_limit`, `ingestion_timeout`, `ingestion_cancelled`,
...).

## Token budget and embedding limits

`all-MiniLM-L6-v2` has a maximum sequence length of 256 tokens, including the
`[CLS]`/`[SEP]` special tokens. The default chunk text budget is therefore
`256 - 2 = 254` tokens. When the `section-context` embedding policy is used, the
chunker additionally reserves the title/section-path tokens. The pipeline verifies
every embedding input (`text + context + special tokens <= 256`) immediately
before each embedding batch and raises `embedding_input_too_long` instead of
truncating. Embedding is batched (`embedding_batch_size`, default 32) so progress
can be checked and partial failures are explicit.

When the embedder exposes the model tokenizer (`MiniLMEmbedder.count_tokens` /
`count_input_tokens`), the chunker and the final gate use it by default, so the
256-token limit is enforced against the real WordPiece segmentation including
special tokens. The approximation (about four characters per word token plus one
token per punctuation mark) remains only as a fallback for embedders without a
tokenizer. The chunking policy is `v4` (exact tokenizer default, Unicode sentence
boundaries, verified bisection of oversized words, and whitespace-preserving
spans: sentence, word and line segments partition each section run, so the
separators between chunks are covered instead of dropped). Because chunking is
part of `index_version`, papers indexed with an older chunking version (`v2`
on main, or the never-released intermediate build labelled `v3`) are not
searchable until they are re-ingested (force reprocessing).

### Index version override (`INDEX_VERSION_OVERRIDE`)

By default `index_version` is derived from the embedding model, revision,
dimension, normalization, chunking version, text-normalization version and
embedding input policy, so changing any of them invalidates stored indexes.
Setting `INDEX_VERSION_OVERRIDE` replaces that derivation entirely: the
override string is used verbatim for every paper, document and chunk, and
changes to the derived inputs no longer change `index_version`.

Operational consequences while an override is pinned:

- A chunking or embedding change alone does **not** invalidate existing
  papers: they are reused on add and remain searchable, even though their
  chunk boundaries predate the change.
- Papers ingested before and after such a change then share one
  `index_version` with different chunk boundaries; only the stored
  `chunking_version` column distinguishes them.
- To invalidate pinned indexes, rotate `INDEX_VERSION_OVERRIDE` to a new
  value (or unset it to return to the derived version) in the same deploy
  as the configuration change, then force re-ingestion.
- An empty override value is treated as unset (the derived version is used).

The override exists to pin an externally managed index identity; it is not a
substitute for versioning chunking changes.

## Embedding model lifecycle

One `MiniLMEmbedder` is built per process by `rag.services.build_services`
and shared by ingestion, Search and Ask. Loading is lazy and thread-safe:
the process-local cache (keyed by model/revision/device) loads exactly once
even under concurrent first requests, and `load_state()` exposes
loaded/load-count/last-error without triggering a load. Concurrent encodes
are bounded (`EMBEDDING_INFERENCE_CONCURRENCY`, default 2).

At FastAPI startup the lifespan starts a background warm-up thread (unless
`EMBEDDING_WARM_UP=false`): it never blocks readiness, failures are logged
and retried on first use, and a racing first request shares the same load
through the init lock. Shutdown is ordered against that thread with
separate lifecycle/init locks: `close()` marks the embedder closed without
waiting for any in-progress load/download (terminal for the instance; a
load that finishes afterwards discards its result instead of publishing
it, and a not-yet-started or lock-waiting warm-up fails with
`embedding_closed`), then the lifespan joins the warm-up threads with a
bounded timeout. No new load can start after close; a load/download already
in progress may finish later, but its result is discarded and cannot enter
the cache. A stalled warm-up cannot block lifespan shutdown indefinitely.
The settled cost measured
locally was ~2.4s cold load (dominated by torch import) and ~526 MiB RSS
once loaded.

**Known limitation (Task 3):** ingestion workers are always fresh
forkserver processes, and **every ingestion loads a separate model instance
in its worker child** (the pickled embedder drops the loaded model;
sharing a loaded torch model across fork is unsafe). The process-local
cache does not and cannot eliminate this per-ingestion reload — it only
covers the parent process (Search/Ask and in-process calls). Eliminating
the reload requires the persistent-worker/job-queue redesign planned for
Task 3; until then each ingestion pays the child's import+load (measured
~3s of the ~3.4s local warm-up in a fresh process). In the composed
scenario below (parent loaded + fresh forkserver worker running a real
ingestion) peak summed PSS measured ≈1025–1028 MiB locally. This is a
process-tree PSS estimate, not cgroup usage, so it cannot establish whether
the workload exceeds a 1 GiB deployment limit. It indicates substantial
memory pressure and leaves no basis for claiming 1 GiB safety. At most one
ingestion runs at a time (`IngestionRegistry` is globally exclusive) and
uvicorn must run exactly one worker. Do not raise these limits on a ~1 GiB
host without measuring inside a container with the actual memory cap.

Torch compute threads are capped (`EMBEDDING_TORCH_THREADS`, default auto:
CPU affinity capped at 4). Model **weights** are cached on disk separately
from in-memory reuse. To make the cache survive deploys on Railway:

1. Create a Railway **persistent volume** and mount it at an absolute path,
   e.g. `/data`.
2. Set `DATA_DIR` to that exact mount path (e.g. `DATA_DIR=/data`).
   A relative `DATA_DIR=./data` lives in the ephemeral container filesystem
   and does **not** survive deploy replacement — weights (and stored PDFs)
   are lost and re-downloaded. Do not rely on it in production.
3. Weights then land in `$DATA_DIR/huggingface`. Alternatively set
   `EMBEDDING_CACHE_DIR` to an absolute directory on the volume; a preset
   `HF_HOME`/`SENTENCE_TRANSFORMERS_HOME` is respected instead.

At startup the backend logs the resolved configuration (paths and model
identity only, never secrets), e.g. `Embedding model configured: model=…
resolved_cache_dir='/data/huggingface' data_dir='/data' …`, and each load
logs `resolved_cache_dir=…`. An unusable cache directory fails the load
with an actionable `embedding_failed` error carrying the path and a hint.
The first process on a fresh volume downloads the pinned revision once;
later deploys reuse it.

`scripts/measure_embedding_memory.py` reports process RSS/PSS and cgroup
measurements with distinct meanings. All memory values are MiB (2**20
bytes). Per-process RSS/PSS fields are current snapshots; process peak RSS
is a high-water mark since that process started. Summed process-tree RSS
double-counts shared pages. Summed process-tree PSS apportions shared pages
and is an estimate, not cgroup usage. Cgroup current usage is sampled during
the composed run; the kernel's cgroup peak is cumulative since cgroup
creation/reset and is **not** a measurement of this run. The configured
cgroup limit is reported separately when readable. Latest recorded local
run: warm-up peak RSS 601 MiB, batch-32 peak 612 MiB, 8 concurrent queries
peak 613 MiB, and composed ingestion peak summed PSS 1025–1028 MiB (RSS sum
~1280–1320 MiB, which double-counts shared pages). Those local process
measurements do not establish cgroup usage or deployment memory safety. No
cgroup files were readable on that host; run the script inside the Railway
container (or a 1 GiB-capped local container) and verify the reported limit
before making a 1 GiB safety claim.

## Parser selection

`PdfExtractor` runs pdfplumber first. pypdf is then run when pdfplumber produced
no text, failed, or its extraction scores poorly. The comparison uses measurable
defect ratios (`rag.ingestion.pdf.extraction_quality`): failed pages, broken
hyphen continuations, interrupted paragraph continuity, column jumps between
consecutive lines, stray short characters in the page margins, and glued words.
Ratios with tiny denominators are shrunk toward zero, and legitimate compound
hyphen breaks (`MLP-` + `Mixer`, `PyramidTNT-` + `S`) are not counted as defects.

The decision itself is deliberately asymmetric-aware: geometry-only signals
(column jumps, stray margin characters) can trigger a comparison but cannot
decide it, because pypdf has no coordinates to exhibit them. pypdf replaces
pdfplumber only when the signals measurable for both parsers improve by at
least 25%, or when pdfplumber's reading order is severely interleaved
(column-jump ratio at least 0.35) with shared signals no worse — and only when
pypdf retains at least 90% of the primary's extracted characters. A tie keeps
pdfplumber, whose bounding boxes are needed for column ordering and
header/footer detection. Clean documents therefore parse once.

The decision is per document, recorded in the document warnings
(`adaptive_parser_selection:<primary>-><secondary>` or `kept_primary_parser`,
plus an `adaptive_parser_comparison:` entry with both scores, the shared-signal
scores, the character coverage ratio and the decision), and the chosen parser's
name/version are persisted as before. PyramidTNT (arXiv:2201.00978) is the
motivating case: pdfplumber interleaves its columns and emits stray margin
characters, while pypdf extracts coherent prose.

## Configuration

`IngestionConfig` has the chunk size/overlap, chunking and text-normalization
versions, embedding input policy and batch size, special-token reserve, minimum
extracted text, download/arXiv timeouts, retries, page limit and acknowledgement
policy. `IngestionConfig.from_settings(settings)` reads the backend settings by
attribute name (no import of `app` beyond the contract module).

`UnavailableEmbedder.from_settings(settings)` reports the configured embedding
model, revision, dimension, normalization and index version, so pipeline metadata
is not hard-coded while the real embedding provider is still missing.

Chunk metadata records the embedding input policy, `paper_id`, `document_id` and
`external_id` for downstream provenance.

## Dependencies

Declared in `rag/pyproject.toml` (locked in `rag/uv.lock`) and mirrored in
`rag/requirements.txt`:

- `pdfplumber` - primary PDF parser (permissive license).
- `pypdf` - secondary PDF parser, selected per document when it extracts more
  coherent text (permissive license).
- `httpx` - arXiv metadata, PDF downloads and the Gemini REST call with explicit
  timeouts/retries.
- `numpy`, `sentence-transformers`, `torch` (pinned to `2.15.0`, CPU-only index) -
  the embedding stack.
- `SQLAlchemy` - retrieval and the shared ORM models.
- `pytest`, `ruff` - tests and linting; `psycopg`/`pgvector` for the PostgreSQL
  retrieval integration tests.

The backend loads this package in-process, so `backend/requirements.txt` lists the
same runtime dependencies.

## Tests

All tests are offline: arXiv responses use `httpx.MockTransport`, PDFs are generated
in-process by `rag/tests/pdf_factory.py`, and embeddings use `FakeEmbedder`. The
suite requires the backend contract on the path (see above).

```bash
cd rag
python -m pytest
ruff check .
ruff format --check .
```

`tests/test_pgvector_integration.py` runs the real pgvector retrieval paths against
PostgreSQL. It is skipped unless `TRAIL_TEST_DATABASE_URL` points at a disposable
database (the `vector` extension must be installed):

```bash
TRAIL_TEST_DATABASE_URL=postgresql+psycopg://postgres@localhost/trail_test \
    python -m pytest tests/test_pgvector_integration.py
```

## Known PDF extraction limitations

- Scanned/image-only PDFs have no text layer and fail with `no_extractable_text`;
  OCR is out of scope.
- Encrypted PDFs are rejected rather than decrypted.
- If any page fails extraction the document is rejected with `partial_extraction`
  instead of being marked ready with silently missing pages.
- Documents whose only text is a reference list produce no chunks and fail with
  `no_chunkable_text` rather than a ready paper with an empty index.
- Tables, figures and equations are extracted as plain text at best; there is no
  structured handling, and formulas may lose layout or symbols.
- Two-column ordering is heuristic. It is applied only when a clear vertical gutter
  separates the columns; mixed layouts, sidebars and floats can still be out of
  reading order (flagged with `*_two_column_layout` warnings). When the layout fools
  the detector, the extraction-quality comparison can hand the document to pypdf,
  which follows the content-stream order instead.
- pypdf provides reading order but no real coordinates: its lines are full-width
  with synthetic vertical positions, so column and margin heuristics are inactive
  for that parser and two-column detection is not reported.
- Headers/footers are removed when the same normalized line repeats on at least half
  of the pages; one-off watermarks remain. arXiv identifier stamps are removed
  explicitly.
- Headings are detected from numbering, keywords, font size, boldness and
  word-like all-caps text (all-caps counts with and without font metadata, so
  same-size caps headings survive). Context guards reject caps table headers
  (followed by table rows or numeric cells), table rows
  (`AS-MLP-T [18] 28 4.4 862 81.3`), numbered list items continued by a
  lower-case line, and citation-like lines. Unnumbered headings in unusual
  styles may still be missed, and very large title lines are treated as a
  title rather than a section.
- Front matter before the first numbered or well-known heading (authors,
  affiliations, emails) is not turned into sections, but no prose is orphaned:
  an unnumbered heading followed by body text is a real section, an inline
  abstract (`Abstract—…` body text) becomes an abstract section, and
  substantive prose before the first heading becomes a chunked front-matter
  section. Short title-page lines (names, emails) stay unsectioned.
- Tables are split on line boundaries, never mid-row. Chunk text remains an
  exact document slice, so a table longer than one chunk cannot repeat its
  header row in continuation chunks; those chunks are flagged
  `table_fragment` (persisted on the chunk and exposed in retrieval metadata).
- References are separated only when a References/Bibliography heading exists, and
  entries are grouped heuristically; unusual bibliography styles may merge entries.
- Ligature expansion covers the common Latin ligatures; mathematical alphabets and
  unusual encodings are left untouched on purpose.
- Line-break dehyphenation has three outcomes (the same rule while blocks are
  built and in `join_hyphenated_lines`, so text and metadata agree): a broken
  word drops its hyphen even when the continuation carries punctuation
  (`detec-` + `tion,`) or internal capitals (`Reti-` + `naNet`); compounds and
  proper names keep the hyphen but lose the line break (`state-of-the-art`,
  `MLP-Mixer`, `PyramidTNT-S`); other continuations keep the break.
- Character offsets refer to the normalized document text produced by this module,
  not to the raw PDF byte stream. Citation spans from the validator are
  chunk-relative (`chunk.text[start:end] == quote`); the QA service converts
  them to document offsets before persistence and API responses, emitting
  `None` when the chunk's document offset is unknown.
