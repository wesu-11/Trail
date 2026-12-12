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
    contracts.py            shared IngestionRequest/ChunkDraft/IngestionResult types
    types.py                internal domain types (Line, PageText, TextBlock, ...)
    config.py               IngestionConfig (independent of backend Settings)
    tokens.py               injectable tokenizer approximation
    arxiv.py                arXiv Atom metadata lookup
    download.py             streamed PDF download + validation + SHA-256
    pdf.py                  pdfplumber primary, pypdf fallback
    preprocess.py           ligatures, soft hyphens, whitespace, dehyphenation
    structure.py            headers/footers, headings, section tree, abstract, refs
    chunking.py             section-aware sentence chunking with overlap
    embedding.py            Embedder protocol + unavailable default
    pipeline.py             TrailIngestionPipeline orchestration
    factory.py              build_pipeline(settings) wiring helper
  tests/                    offline fixture-based tests
```

## Pipeline

```text
IngestionRequest
  -> resolve PDF URL (request.pdf_url, else arXiv metadata by external_id)
  -> download PDF (streamed, size limit, %PDF check, retries, SHA-256, atomic write)
  -> extract pages (pdfplumber; pypdf fallback; page-aware lines with bounding boxes)
  -> structure (column ordering, header/footer removal, dehyphenation,
                heading detection, section tree, abstract, basic references)
  -> chunk (section-aware, 512-token max, ~10% overlap, abstract kept,
            references excluded)
  -> embed (injected Embedder; fails the document if any chunk fails)
  -> IngestionResult (chunk drafts + page/section/character spans + metadata)
```

Every stage is an injectable collaborator, so tests replace network access and the
embedding model with fakes. `TrailIngestionPipeline.process` is deadline- and
cancellation-aware between stages and raises `IngestionError` with a stable code
(`pdf_download_failed`, `invalid_pdf`, `encrypted_pdf`, `no_extractable_text`,
`low_extractable_text`, `embedding_failed`, `ingestion_timeout`,
`ingestion_cancelled`, ...).

## Contracts

`rag/ingestion/contracts.py` imports the canonical types from
`backend/app/interfaces.py` when the backend package is importable. In an isolated
checkout it falls back to a field-for-field mirror so the module can be tested on its
own. `test_contracts.py` asserts field parity whenever the backend is available. No
new persisted schema is introduced; chunks are produced as `ChunkDraft` objects with
the fields the backend `Chunk` model already expects.

The `Embedder` seam exposes `model_name`, `revision`, `dimension`, `normalized`,
`index_version` and `embed_documents(texts)`. The embeddings workstream supplies a
real implementation; `UnavailableEmbedder` fails clearly until then.

## Configuration

`IngestionConfig` has the chunk size/overlap, chunking and text-normalization
versions, embedding input policy, minimum extracted text, download/arXiv timeouts,
retries and size limits. `IngestionConfig.from_settings(settings)` reads the backend
settings by attribute name (no import of `app`).

## Dependencies

Added in `rag/requirements.txt` (all already named in the architecture decisions):

- `pdfplumber` - primary PDF parser (permissive license).
- `pypdf` - fallback parser (permissive license).
- `httpx` - arXiv metadata and PDF downloads with explicit timeouts/retries.
- `pytest`, `ruff` - tests and linting.

No embedding, database or web-framework dependency is added.

## Tests

All tests are offline: arXiv responses use `httpx.MockTransport`, PDFs are generated
in-process by `rag/tests/pdf_factory.py`, and embeddings use `FakeEmbedder`.

```bash
cd rag
python -m pytest
ruff check .
ruff format --check .
```

## Known PDF extraction limitations

- Scanned/image-only PDFs have no text layer and fail with `no_extractable_text`;
  OCR is out of scope.
- Encrypted PDFs are rejected rather than decrypted.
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
