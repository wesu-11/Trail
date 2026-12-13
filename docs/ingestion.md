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
    pdf.py                  pdfplumber primary, pypdf fallback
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
  -> extract pages (pdfplumber; pypdf fallback; page-aware lines with bounding boxes)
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
every embedding input (`text + context + special tokens <= 256`) and raises
`embedding_input_too_long` instead of truncating. Embedding is batched
(`embedding_batch_size`, default 32) so progress can be checked and partial
failures are explicit.

The token counter is a conservative approximation (about four characters per word
token plus one token per punctuation mark); a real tokenizer can be injected.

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
- `pypdf` - fallback parser (permissive license).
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
  reading order (flagged with `*_two_column_layout` warnings).
- Headers/footers are removed when the same normalized line repeats on at least half
  of the pages; one-off watermarks remain.
- Headings are detected from numbering, keywords, font size and boldness. Unnumbered
  headings in unusual styles may be missed, and very large title lines are treated as
  a title rather than a section.
- References are separated only when a References/Bibliography heading exists, and
  entries are grouped heuristically; unusual bibliography styles may merge entries.
- Ligature expansion covers the common Latin ligatures; mathematical alphabets and
  unusual encodings are left untouched on purpose.
- Line-break dehyphenation joins a hyphen only when the next line starts a plain
  lower-case word, so compounds such as `state-of-` + `the-art` keep their hyphen.
- Character offsets refer to the normalized document text produced by this module,
  not to the raw PDF byte stream.
