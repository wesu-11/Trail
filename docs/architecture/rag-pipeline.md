# Trail RAG Pipeline (Single-Paper Baseline)

Status: contract-and-fixture baseline for implementation. This document defines the first working version: arXiv discovery, explicit paper selection, synchronous PDF processing with measured timing and failure handling, local all-MiniLM-L6-v2 embeddings loaded inside the FastAPI process, Gemini-first LLM access through a provider interface, single-paper search and question answering with citation validation, and a small evaluation over 3 to 5 papers. Multi-paper behavior, tables/figures/equations, workers, and separate vector infrastructure are out of scope now. `system-design.md` holds the schema and API contracts; `decisions.md` records the reasons for the choices.

## 1. Purpose and scope

Retrieval-Augmented Generation (RAG) means finding relevant passages in a paper, giving them to a language model as context, and returning an answer that points back to those passages. Trail does this for one paper at a time.

There are two halves:

- Ingestion/processing: acquire the arXiv PDF, extract text and structure, preprocess, chunk, extract basic metadata and references, embed chunks with the local model, and store them in PostgreSQL.
- Question answering: embed the question, retrieve chunks from the selected paper, build context, generate a structured answer through an LLM provider, validate citations, and return the answer with evidence.

Evaluation runs across both halves. Retrieval problems cannot be fixed by better generation, and generation cannot create evidence that was not retrieved.

Scope: English academic papers, a single-user local library, arXiv PDF-only acquisition, text/abstract/section structure/basic references, local all-MiniLM-L6-v2 embeddings inside the API process, a provider-independent LLM interface (Gemini initially, OpenRouter as an alternative), semantic-only single-paper retrieval, synchronous ingestion with a loading indicator and measured processing time, basic ID/quote citation validation, and a 30-question evaluation across 3 to 5 papers. Tables, figures, equations, multi-paper reasoning, citation graphs, hybrid search, reranking, workers, queues, and separate vector infrastructure are deferred.

## 2. Pipeline map

```text
INGESTION / PROCESSING (synchronous, one paper)
arXiv PDF
  -> download and store original
  -> extract text, abstract, sections, basic references
  -> preprocess and build section structure
  -> chunk with section context (references excluded)
  -> embed chunks with local all-MiniLM-L6-v2
  -> write chunks + 384-dimensional vectors to PostgreSQL/pgvector
  -> mark paper ready only after all chunks are complete

SINGLE-PAPER QUESTION ANSWERING
question + paper ID
  -> embed question with the same local model
  -> retrieve top chunks from that paper
  -> build bounded, labeled context
  -> generate structured answer + claims + citations via LLM provider
  -> validate citations against retrieved chunks
  -> persist and return answer + evidence

EVALUATION (30 single-paper questions)
question set with gold chunks
  -> retrieval-only run
  -> end-to-end run
  -> metrics and reports
```

The ingestion and query paths share the chunk model, embedding model, and database. They do not share the LLM. Ingestion does not call the generator. The evaluation harness uses the same retrieval and generation interfaces as the application.

One API process owns the embedding model, so embedding loading, query embedding, and ingestion run in one place. There is no worker process. A long ingestion is visible to the user through a loading indicator and measured elapsed time; the request either returns a ready/failed result or a controlled timeout/failure response.

## 3. Exact single-paper workflow

### 3.1 Add and process a paper

1. The user searches arXiv and selects a paper.
2. The frontend sends the external arXiv ID to `POST /api/v1/library/papers`.
3. The API finds or creates a paper record with an internal UUID and sets it to processing.
4. The service downloads the arXiv PDF, stores it in the local data directory, and computes a SHA-256 content hash.
5. Extraction reads the PDF and produces text blocks, the abstract, section headings, page/character offsets, and a basic reference list.
6. Preprocessing cleans text, builds the section tree, and separates the reference list from answer text.
7. Chunking creates section-aware chunks with deterministic IDs, section metadata, page/character spans, and quality flags. The abstract is kept as a chunk or chunks. References are document metadata and are not chunks.
8. Embedding generates a vector for every chunk with `all-MiniLM-L6-v2` inside the API process.
9. The service writes the paper, document, chunks, and vectors in a transaction, then marks the paper ready. If any step fails or the processing deadline is exceeded, it marks the paper/document failed with a specific error, cleans up partial work, and does not mark it ready.
10. The API returns the internal paper ID, status, document/chunk/references counts, actual processing time, or an error. The frontend shows a loading indicator and elapsed time. The user can retry a failed paper by adding it again; the system reprocesses it without duplicating chunks.

Adding behavior:

- Ready paper: return current state. Do not reprocess or duplicate chunks.
- Failed paper: reprocess it. Replace/clean the old document and chunks transactionally so partial work does not remain.
- Processing already underway: return a clear 409 `paper_processing` response with the current status, or wait briefly for the first request. The recommended behavior is a quick 409; the client retries. Do not start two ingests for the same paper.
- Duplicate requests are safe by these rules. A retry after a failure reprocesses and replaces the failed index. A retry after success does not create a second document or chunk set.

Timeout and cleanup rules:

- Set an ingestion deadline (for example 120 seconds, adjustable) and shorter HTTP/arXiv timeouts. Measure actual processing time and return it.
- If ingestion exceeds the deadline, mark the paper failed with `ingestion_timeout`, clean up partial document/chunk rows, and return a failure. Do not leave a paper ready with partial chunks.
- If the process crashes while processing, the paper may remain in `processing`. Use a processing timestamp/lease so a retry after a defined stale period can take over. Document the recovery rule.
- Use a database transaction for the final write. Embedding happens before the final insert where practical, so a failure before the write leaves no partial chunks. If rows are written incrementally, clean them up on failure.
- The frontend should show elapsed time, a retry action, and a clear failure message. The API response should include `processing_time_ms` when available.

### 3.2 Ask a question about that paper

1. The user selects a ready paper and enters a question.
2. The frontend sends the internal paper UUID and question to `POST /api/v1/ask`.
3. The API validates the request and checks that the paper is ready and on the current index version.
4. The answer service embeds the question with the same `all-MiniLM-L6-v2` model used for chunks.
5. Retrieval queries pgvector for the most similar chunks from that paper only, returning a small candidate set such as 8 to 12.
6. If there are no chunks or no results, the service returns insufficient evidence and logs the query.
7. The context builder selects, deduplicates, caps, and formats the chunks with paper title, section path, and chunk ID. It respects a token budget. Page metadata may be shown for context, but the model output schema must not accept page fields; the system enriches final citations with page numbers from chunk metadata.
8. Generation calls the configured LLM provider with the question and context, requesting a structured answer: an answer, claims with one chunk ID and exact quote each, and an insufficient-evidence flag.
9. If the provider fails after a limited retry, the service returns a safe error or unavailable response. It does not return an unverified answer.
10. Citation validation enforces the schema, checks that every cited chunk ID is in the retrieved set, and checks that every quote is an exact normalized substring of that chunk. Unsupported claims are dropped. If verified claims remain, the response is partial with a safe message and verified evidence; if none are verified, it is insufficient evidence.
11. The service persists the query, paper ID, retrieved chunk IDs, answer, validated claims, provider/model, prompt version, embedding/index/chunking versions, verification status, and citations with quotes and support status.
12. The API returns the answer, citations, paper/section/page metadata, verification status, warnings, and timing. The frontend shows the answer and an evidence panel with the quoted passage, section, page, and paper link. It also shows the paper's basic References section when the user asks for it.
13. The run is logged for evaluation and debugging, including retrieved candidates and final context.

The paper is fixed for the whole request. Retrieval has one paper filter. The answer schema can hold multiple citations, but they all come from that paper. Multi-paper support would change scope and API/UI, not the core chunk or citation model.

## 4. Stage 1: Paper acquisition

Purpose: obtain a stable copy of the arXiv PDF and its metadata.

Input: an external arXiv ID and metadata from discovery.

Process:

- Resolve the arXiv ID and fetch the PDF URL with a timeout, size limit, and bounded retries for transient failures.
- Store the original PDF in the local data directory. Compute a content hash.
- Record the source URL, retrieval time, content type, and any error.
- Do not persist discovery results until the user adds the paper. The add operation is where a paper record is created.
- Respect arXiv terms and rate limits.

Output: a stored document reference with path, content hash, page count if known, and acquisition status.

Alternatives and trade-offs:

- PDF only: simplest for the first version and the common arXiv format. Extraction is still fragile for two-column layouts, but the scope excludes special table/figure/equation handling.
- HTML: often cleaner text, but not every paper has it and quality varies. A later fallback.
- LaTeX: good structure/equations when available, but full LaTeX parsing is a separate project. Later or supplementary.
- Multiple sources: more robust, but adds duplication and complexity. Not needed for one paper and one PDF.

Recommendation: PDF only for the first version. If a paper has no usable PDF, fail clearly rather than silently switching formats. This keeps ingestion, extraction, and evaluation consistent.

Failure modes: missing PDF, rate limits, timeouts, huge files, encrypted or scanned PDFs, and broken links. Use bounded retries for transient errors and a clear permanent failure for unusable sources. Test with real papers, including a two-column layout and a paper with little extractable text.

## 5. Stage 2: Extraction (PDF)

Purpose: convert the PDF into normalized text with location and structure information.

Input: a stored PDF and paper metadata.

Process:

- Extract text in reading order where possible, with page numbers and character offsets.
- Identify the abstract, title, authors, and section headings. Build a section tree.
- Separate running headers, footers, page numbers, and the reference list from answer text.
- Extract a basic reference list as raw or lightly normalized entries. Store it as document metadata; do not chunk it for retrieval.
- Preserve footnotes, caveats, definitions, and qualifications where possible. Do not over-clean.
- Do not implement special table, figure, or equation handling in the first version. If the PDF text layer includes such content as plain text, it may appear in text, but the system makes no structured promise about it. Flag extraction warnings instead of pretending the structure is understood.
- Record quality flags: low text, possible two-column layout, missing sections, or parser warnings.

Output: normalized text blocks with type, page, character offsets, section path, and quality flags; basic document metadata; and a basic reference list.

Alternatives and trade-offs:

- pypdf: permissive license, simple, often weaker on layout.
- pdfplumber: permissive license, good text extraction, slower; a reasonable core choice.
- PyMuPDF: fast and strong, but AGPL/commercial licensed. It may be technically better; licensing is a real decision for a distributed app.
- OCR: needed only for scanned documents. Not in the first version.
- HTML/LaTeX parsers: later or supplementary, not core.

Recommendation: use pdfplumber as the primary PDF parser and pypdf as the secondary parser, selected per document by measured extraction quality on signals comparable across both parsers (reading order, broken hyphenation, failed pages), gated on content coverage, with the scores and decision recorded in warnings. Keep extraction deterministic and record parser/version and warnings. Do not promise table/figure/equation understanding.

Failure modes: encrypted PDFs, corrupt files, scanned pages, two-column reading-order problems, and math-heavy text. Store warnings and make failures visible. Do not create chunks from garbage.

## 6. Stage 3: Text preprocessing

Purpose: make text consistent for chunking and retrieval without destroying evidence.

Input: normalized blocks and section structure.

Process:

- Normalize Unicode, soft hyphens, obvious line-break hyphenation, and excessive whitespace. Be careful not to join intentionally separated words.
- Remove or separate headers, footers, page numbers, and repeated boilerplate.
- Build and preserve the section tree. Use it for chunk context and citation display.
- Keep the abstract separate from the body. Keep references separate and out of retrieval.
- Preserve footnotes, caveats, and qualifications where possible.
- Assume English; flag or skip non-English documents rather than mixing them silently.
- Use one normalization policy for indexing and quote validation. If text is normalized, the quote check must use the same normalization.

Output: cleaned blocks, a section tree, separated references, and language/quality metadata.

Alternatives and trade-offs:

- Minimal cleaning: preserves fidelity but leaves noise.
- Aggressive cleaning: improves readability but can remove evidence or alter quotes.
- LLM cleaning: flexible but expensive and risky for scientific text; not core.

Recommendation: deterministic, conservative cleaning. Define the rules once and apply them identically at indexing and validation.

## 7. Stage 4: Chunking

Purpose: turn cleaned text into retrieval units that are meaningful but small enough to retrieve precisely.

Input: cleaned blocks and the section tree.

Process:

- Use section-aware chunking. Start at section boundaries and split within sections at paragraph, sentence, or clause boundaries.
- Use a 512-token maximum, with a target around 384 to 512. Use a consistent tokenizer or documented approximation.
- Use about 10 percent overlap if it helps continuity. Start simple; overlap can create near-duplicates.
- Keep the abstract as its own chunk or chunks.
- Exclude the reference list and boilerplate from retrieval.
- Include context in the embedded text, such as paper title, year, and section path. Keep the stored `text` exact for quote verification. Define whether the embedding input is "section context + text" and use the same rule at query time.
- Use deterministic chunk IDs from document ID and chunk index, or a content hash plus position.
- Record chunk index, token count, section path/level, page/character spans, and quality flags.

Output: chunks with exact text, embedding input policy, metadata, and stable IDs.

Alternatives and trade-offs:

- Fixed-size windows: simple, but can split sections and produce context-poor chunks.
- Semantic chunking: better topic grouping sometimes, but adds a model/heuristic and inconsistency risk.
- Section-aware structural chunking: best fit for academic papers, but depends on extraction quality.
- Parent-child retrieval: retrieve small chunks, supply a larger parent section as context; better context, more complexity. Later.
- Very large chunks: more context, weaker precision and higher cost. Very small chunks: precise but possibly uninterprettable.

Recommendation: section-aware structural chunking with a 512-token maximum, sentence/paragraph boundaries, about 10 percent overlap, abstract separation, and references excluded. Start with flat chunks. Add parent-child retrieval later if evaluation shows chunks lack context.

Later: contextual embeddings, adaptive sizes, table-aware records, and multi-vector retrieval.

## 8. Stage 5: Metadata extraction

Purpose: attach stable metadata to papers, documents, sections, and chunks.

Input: discovery metadata, parsed PDF, and section structure.

Process:

- Use arXiv metadata for title, authors, abstract, date, venue, DOI if present, categories, and PDF URL.
- Use the parser for page count, section headings, and basic reference entries.
- Attach chunk metadata: section path/level, page, character span, chunk index, and quality flags.
- Record provenance: source API, parser, or LLM. Do not let an LLM invent bibliographic details.
- Keep queryable fields as columns where possible: year, venue, source, paper ID. Use JSONB for flexible extras.
- Store the basic reference list as document metadata, not chunks.

Output: paper metadata, document metadata/reference list, section structure, and chunk metadata.

Alternatives and trade-offs:

- API metadata only: reliable but may lack PDF-specific details.
- Parser metadata: good for pages/structure but can be noisy.
- LLM metadata: flexible for gaps, but expensive and hallucination-prone. Not for core bibliographic data.
- Manual metadata: accurate but not scalable.

Recommendation: arXiv metadata plus parser metadata. No LLM bibliographic extraction. Metadata supports citations and display, not a knowledge graph, in the first version.

## 9. Stage 6: Embedding generation with a local model

Purpose: map chunk text and question text into a shared vector space.

Input: chunk texts for indexing; a question for retrieval.

Process:

- Use one local Sentence Transformers model: `all-MiniLM-L6-v2` initially. `BAAI/bge-small-en-v1.5` is an alternative to benchmark later. Both are commonly around 384 dimensions; verify the model card and use that dimension. The database must match the chosen dimension.
- Define document and query input conventions. Some models need different instructions or prefixes; follow the model card. If none are needed, use plain text consistently.
- Load the model once in the FastAPI process and reuse it. The first run may download model files; cache them locally.
- Embed every chunk and the question with the same model and normalization. Use cosine similarity.
- Store model name, revision/fingerprint, dimension, normalization, and index version on each chunk. Re-embed and reindex when the model or chunking policy changes.
- Do not embed references or excluded boilerplate.
- Fail ingestion if any chunk cannot be embedded; do not mark the paper ready with a partial index.

Output: vectors for chunks and a query vector at retrieval time.

Provider-independent interface:

- `embed_documents(texts)` returns a list of vectors in the same order.
- `embed_query(text)` returns one vector.
- The provider exposes model name, revision/fingerprint, dimension, normalization behavior, and index version.
- The core does not care whether the implementation is local, API-based, or fake. The default is local Sentence Transformers; a hosted implementation can be added later behind the same interface.

Alternatives and trade-offs:

- Local Sentence Transformers: free per token, private, runs on CPU for a small model; requires disk/model download and some compute. Good fit for the stated preference. A 384-dimensional MiniLM model is small; benchmark CPU latency on the target machine.
- Hosted embeddings: fast and low operational work, but per-token cost, vendor dependence, and data terms. A later option behind the interface.
- Larger local models: potentially better quality, slower and heavier. Not first version.
- Fine-tuning/domain adaptation: later, if evaluation shows a clear gap.

Recommendation: `all-MiniLM-L6-v2` initially, with `bge-small-en-v1.5` as the benchmark alternative. Do not mix models or index versions in one retrieval query.

Failure modes: model download failure, insufficient disk/RAM, dimension mismatch, and partial embedding failures. Use retries for transient model/IO issues where appropriate, and fail the document if the index would be incomplete.

## 10. Stage 7: Vector storage

Purpose: store chunk text, metadata, and vectors for similarity search.

Input: chunks with text and vectors.

Process:

- Use PostgreSQL with pgvector. Store text and metadata relationally; store the vector in a typed column.
- Use a 384-dimensional column for `all-MiniLM-L6-v2`; use the chosen model's dimension if it differs.
- Use cosine similarity. Use exact search initially. Add HNSW later only if measurements require it.
- Filter by paper ID for single-paper retrieval.
- Write chunks and vectors in a transaction with the document status. A paper is ready only when its chunks are complete.
- Use an index version. Reindex into a new version rather than mixing models.
- Keep chunk text for quote verification. Deleting chunks must remove or invalidate vectors.

Output: stored chunks retrievable by similarity and paper filter.

Alternatives and trade-offs:

- PostgreSQL + pgvector: one database, relational integrity, simple operations, enough for a single-user pilot. Recommended.
- Dedicated vector database: more scale/features, but another datastore and consistency concerns. Not needed now.
- SQLite + sqlite-vec: prototype-only, weaker for this stack. Not the recommendation.
- Keyword-only search: fails semantic retrieval.

Recommendation: local PostgreSQL with pgvector, preferably through Docker for PostgreSQL only. Use manual `pg_dump` backups and test a restore. The API and frontend can run locally; do not introduce object storage.

Later: ANN indexes, advanced filtering, and multi-paper scope tables.

## 11. Stage 8: Semantic retrieval

Purpose: find the most relevant chunks from one paper.

Input: a question and one paper UUID.

Process:

- Embed the question with the same local model and conventions.
- Query pgvector for cosine similarity over chunks filtered to that paper and the current index version.
- Return a small candidate set, for example 8 to 12, with scores and metadata.
- Do not apply a hard similarity threshold initially; it can cause unnecessary abstention.
- If no chunks exist, return an empty list and let the answer service produce insufficient evidence.
- Log the question, paper ID, candidate IDs, scores, model, and index version.

Output: an ordered list of scored chunks from one paper.

Internally, retrieval can accept a list of paper IDs. The first API passes one. This is the main seam for later multi-paper support without changing the chunk schema.

Alternatives and trade-offs:

- Pure semantic search: good for paraphrase and conceptual queries; weaker on exact acronyms, numbers, and identifiers.
- Hybrid lexical plus dense: often better for exact terms, but needs a lexical index and fusion tuning. Later.
- Keyword only: strong for exact terms, weak for paraphrase.
- Metadata filters: useful for year/venue, but overly aggressive filters reduce recall.

Recommendation: pure semantic retrieval for one paper. Add hybrid retrieval only if evaluation shows exact-term failures that matter.

Later: hybrid search, reranking, query expansion, and multi-paper filters.

## 12. Stage 9: Context construction

Purpose: build a bounded, labeled context from the retrieved chunks of one paper.

Input: retrieved chunks, the question, and a token budget.

Process:

- Deduplicate overlapping chunks.
- Cap total chunks, for example 8, and fit a token budget of roughly 4,000 to 6,000 tokens including instructions.
- Include a source header: paper title, authors/year/venue when available, section path, and chunk ID. Page numbers may be included for context, but the LLM output schema must not accept page fields; the system enriches final citations with page numbers from chunk metadata.
- Preserve exact chunk text for quote verification. Do not paraphrase.
- Exclude references and boilerplate.
- If there are no usable chunks, return an empty context and an insufficient-evidence result.

Output: a formatted context string and metadata about included chunks and estimated tokens.

Alternatives and trade-offs:

- More chunks: more evidence, higher cost and dilution.
- Fewer chunks: cheaper, more focused, but risk missing evidence.
- Reranking before context: better ordering/precision, extra latency/cost. Deferred.
- Multi-paper context: later; would need per-paper caps and clear source separation.

Recommendation: deterministic selection with a total cap, source headers, and a conservative token budget. Make it testable with fixture chunks and a fake token counter.

## 13. Stage 10: LLM generation through a provider interface

Purpose: synthesize the question and context into a structured answer with claims and citations.

Input: assembled context, question, and a response schema.

Process:

- Use an `LLMProvider` implementation. The core defines the interface; a Gemini adapter implements it initially, with an OpenRouter adapter as an alternative. The provider and model are configuration, not hard-coded core logic.
- Use structured output when available. If a provider cannot enforce a schema, prompt for JSON, parse it, and validate strictly.
- Instruct the model to answer only from the context, cite every substantive claim, avoid outside facts, and say when evidence is insufficient.
- Use low temperature, for example 0 to 0.2.
- Make at most one retry for transient provider failures, then return a safe error. Do not return a fabricated answer.
- Treat retrieved text as untrusted data. Papers may contain instructions aimed at the model. The prompt says document text is evidence, not commands. This reduces but does not eliminate prompt-injection risk.
- No streaming in the first version.

Output: a structured object with an answer, claims, cited chunk IDs, quotes, and an insufficient-evidence flag.

Provider-independent interface:

- `generate_structured(prompt, schema)` returns a plain dictionary, or an equivalent portable method.
- Adapters may use native JSON/structured output or prompt-and-parse. The core always validates the result.
- The core should not import provider SDKs or accept provider-specific types.
- Configuration selects the provider/model. API keys come from environment/secret storage.
- Use fakes in tests to return fixed valid/invalid JSON.

Alternatives and trade-offs:

- Free/low-cost hosted models: fit the budget preference, but rate limits, data terms, and model availability vary. Gemini is the initial choice; OpenRouter is an alternative. Verify current model availability and structured-output support.
- Local open-weight LLM: privacy/control, but hardware and speed are concerns; not the first version.
- Multiple providers/routing: useful later for cost/availability, not needed first.
- Fine-tuning: not a substitute for retrieval; later only if justified.

Recommendation: Gemini initially through a provider adapter; OpenRouter as an alternative behind the same interface. Pin the model and prompt version. Keep at least one fake provider for tests.

Failure modes: provider downtime, malformed JSON, hallucinated citations, over-broad claims, and inability to answer. Distinguish "no evidence" from "provider failure." Neither should be presented as a confident answer.

## 14. Stage 11: Citation generation and validation

Purpose: ensure every shown claim is tied to a real retrieved passage and that the quote exists in that passage.

Input: structured model output and the exact retrieved chunks.

Process:

1. Validate the JSON schema and required fields.
2. Check that every cited chunk ID is in the retrieved set for that answer.
3. Normalize quotes and chunk text with the same rules: Unicode, whitespace, hyphens, line breaks.
4. Check that the quote is a substring of the cited chunk text.
5. Mark claims/citations verified or unsupported. Drop unsupported claims.
6. If verified claims remain, return a verified or partial answer with a warning. If none remain, return insufficient evidence with retrieved sources, not a fabricated answer.
7. Store the verification status, method, and dropped claims for evaluation/debugging.

Output: a validated answer, citations with support status, a verification status, and unsupported-claim records.

Alternatives and trade-offs:

- Model self-report only: cheap but unreliable.
- ID plus quote matching: cheap, deterministic, catches fabricated IDs/quotes; does not catch misattribution where a real quote supports a different claim.
- Entailment/NLI or LLM judge: can catch some misattribution, but has false positives/negatives and needs calibration. Later.
- Regeneration/repair: one bounded repair attempt for partially validated answers, with every repaired claim revalidated by the same citation checker and merged only when verified. It adds one provider call only when claims were rejected.
- Human review: accurate but not scalable; useful for evaluation.

Recommendation: ID plus quote matching in the first version. Document the misattribution limitation. Do not claim factual truth verification; this verifies citation form and quote presence.

Failure modes: whitespace/hyphen normalization differences, paraphrased quotes, multiple citations per claim, and model output that cites a chunk but paraphrases heavily. Keep normalization consistent. Exact quotes are required in the first version because they are verifiable and displayable.

## 15. Citation validation rules

The LLM output schema is intentionally narrow:

```json
{
  "answer": "string",
  "claims": [
    {"text": "string", "chunk_id": "UUID", "quote": "string"}
  ],
  "insufficient_evidence": false,
  "reason": null
}
```

Rules:

1. Strict schema. The output may contain only these fields. Do not accept `page`, `page_number`, `url`, `title`, `author`, or similar fields in claims or citations. Unknown fields invalidate the response. This prevents invented evidence metadata.
2. Insufficient-evidence mode. If `insufficient_evidence` is true, `claims` must be empty and `reason` should explain why. Return insufficient evidence with no citations. If the model claims insufficient evidence but also provides claims, reject or ignore the insufficient flag and validate the claims.
3. Answer mode. If `insufficient_evidence` is false, there must be at least one claim. Each claim must have non-empty text and exactly one citation with a non-empty quote.
4. Chunk ID membership. Every `chunk_id` must be in the retrieved chunk IDs for this answer and must belong to the same paper. An invented or stale ID invalidates that claim.
5. Quote presence. Normalize quote and chunk text with the same rules (Unicode, whitespace, hyphens, line breaks). The quote must be an exact normalized substring of the chunk. A paraphrased quote is invalid. Require a minimum quote length, for example 10 characters, and a maximum reasonable length, for example 1,000 characters, to avoid trivial or enormous quotes.
6. No URLs in claims or quotes. If a claim or quote contains an http/https URL, treat it as invalid. The system constructs the arXiv URL from the paper ID; the model should not supply it.
7. Page numbers. The model output has no page field. Page numbers are added by the system from chunk/document metadata. If the answer prose mentions a page, it is not treated as evidence; the UI uses the chunk's page. The prompt should tell the model not to state page numbers as evidence.
8. Drop invalid claims. If a claim has an invalid chunk ID, missing quote, paraphrased quote, URL, or schema problem, drop that claim. Do not return its citation.
9. Partial answer. If at least one claim is valid, return `verification_status = "partial"` with a safe message and only verified claims/citations. Do not present the original answer text if it contains dropped claims. The frontend can show verified evidence.
10. Insufficient answer. If no claim is valid, return `verification_status = "insufficient"`, a clear message, no citations, and optionally the retrieved chunk IDs/sources for debugging. Do not fabricate an answer.
11. Storage. Store checked citations, including unsupported ones for audit, with `support_status`. Return only verified citations. Store the validated claims and dropped-claim count in `answer_json`.
12. Prompt injection. Retrieved text is untrusted. The schema and ID/quote checks still apply. The model has no tools and cannot cite a chunk outside the retrieved set. This reduces but does not eliminate prompt-injection risk.
13. Bounded repair. If validation is partial (some claims verified, some rejected), make at most one repair generation using the original evidence, the previous response and the precise rejection reasons. Revalidate every repaired claim and citation with the same checker, preserve already verified claims, and merge only verified repaired claims. Never accept a claim because the model generated it during repair, never repair provider failures, safety blocks or abstentions, and keep the single persistence point so repair cannot duplicate rows. If repair fails or adds nothing, return the original partial/insufficient result.

## 16. Stage 12: Evaluation

Purpose: determine whether retrieval and single-paper answers work, and provide evidence for later changes.

Input: a versioned single-paper question set with gold chunks and answer expectations, the configured system, and run parameters.

Core setup:

- 30 questions across the 3 to 5 papers. Each question targets one paper.
- Suggested distribution: 22 answerable (5 abstract, 7 methods/results, 5 multi-sentence/cross-section, 4 exact-term/identifier) and 8 unanswerable or limitation probes (6 questions whose answer is not in the paper, and 2 table/figure/equation questions that should be treated as insufficient because the first version does not specially handle them).
- Include factual, multi-sentence, exact-term/identifier, abstract, methods/results, and unanswerable questions.
- Unanswerable means the answer is not in the paper/corpus, not merely difficult. Include some questions answerable from general knowledge but not from the paper to test grounding.
- Record gold chunk IDs or evidence locations for answerable questions.
- Split into a development set for tuning and a frozen test set for reporting. Do not tune on the test set. Treat small-set results as preliminary.
- Run retrieval-only and end-to-end. Retrieval-only checks whether gold chunks are returned; end-to-end checks answers and citations.

Metrics:

- Retrieval recall at the candidate depth: fraction of gold chunks retrieved. For multi-evidence questions, require all important gold chunks.
- Citation validity: fraction of citations with a valid chunk ID and a quote present in the chunk. This can be automated.
- Citation support: whether the cited passage supports the claim. Start with manual review; add an LLM/NLI judge later with calibration.
- Answer correctness: manual rubric (correct/complete, partial, incorrect/incomplete), reported as a distribution.
- Abstention: correct abstention on unanswerable questions and correct answering on answerable questions. Over-abstention is a failure.
- Latency and cost: p50/p95 latency, token use, and cost per question where relevant.
- Failure examples: inspect missed retrieval, invalid citations, and wrong answers. Averages can hide important failures.

Process: pin provider/model, prompt, index, and chunking versions for a run. Store answers, retrieved chunk IDs, and citations. Compare before/after changes using the dev set, and report the frozen test set separately. If an LLM judge is used, define a rubric and validate it against manual labels. Report per-category results and examples.

Alternatives and trade-offs:

- Manual evaluation: reliable for a small set, slow/subjective. Good for the first 30.
- LLM-as-judge: scalable but biased/non-deterministic; supplement later, not ground truth.
- Existing frameworks: useful for some metrics, but citation/evidence checks need custom logic. Do not adopt blindly.
- Large benchmark: may not match Trail's corpus/style. Build a small domain-specific set first.

Later: larger sets, multi-paper questions, nDCG/MRR, calibrated judges, human studies, and CI regression gates.

## 17. Provider-independent interfaces

The core should define small interfaces and keep provider specifics in adapters.

Embedding:

- `embed_documents(texts) -> list[vector]`
- `embed_query(text) -> vector`
- metadata: model name, revision/fingerprint, dimension, normalization, index version
- default implementation: local Sentence Transformers, model loaded inside the FastAPI process
- optional later: hosted embeddings behind the same interface

LLM:

- `generate_structured(prompt, schema) -> dict` or an equivalent portable method
- the core supplies the prompt and schema; the adapter handles provider-specific structured output or JSON fallback
- metadata: provider name and model
- adapters: Gemini initially, OpenRouter later, and a fake for tests
- the core validates the returned dictionary against its own schema and never trusts provider-side guarantees alone

Rules:

- No provider SDK imports in the core or RAG modules.
- Configuration selects provider/model; secrets come from environment/secret storage.
- Pass plain data, not HTTP requests or ORM objects.
- Use fakes for deterministic tests.
- Keep provider quirks in adapters; keep prompt/context construction and validation in the core.
- Record provider/model and prompt/index/chunking versions with answers.
- The embedding model loads inside the FastAPI process, not in a separate worker, so index and query use one model instance.

## 18. Identifiers and provenance in the pipeline

- External arXiv ID: used by discovery and addition. It is not the internal key.
- Internal paper UUID: created when a paper is added; used by library, search, ask, and citations.
- Document UUID: the stored PDF; one active PDF per paper in the first version.
- Chunk ID: deterministic from document ID and chunk position, or content hash plus position. Stable for the same document and chunking policy; changes when content or chunking changes.
- Section metadata: section path, level, page/character spans. Abstract is identifiable. Basic references are document metadata, not chunks.
- Citations: answer ID, chunk ID, quote, character spans, support status, and method. The UI resolves chunk -> document -> paper -> arXiv URL. The model never supplies URLs or page numbers.
- Versions: embedding model/revision/dimension/index/chunking on chunks; provider/model/prompt/index/chunking on answers. This supports debugging, evaluation, and reindexing.
- Answers store whether the response is verified, partial, insufficient, or failed, so the UI and evaluation can distinguish a valid refusal from an error.

## 19. Later expansion to multiple papers

The first version is single-paper, but the data model and interfaces can support multi-paper without a major redesign:

- Chunks already belong to a paper. Answers and citations can reference multiple chunks.
- Retrieval can accept a list of paper IDs internally, even though the first API passes one.
- The answer schema can hold multiple claims and citations; the context builder can include multiple papers with per-paper caps.
- The main changes would be in the API/UI scope (one paper vs a selection), retrieval filtering, context ordering/caps, and evaluation with multi-paper questions.
- No need to rewrite chunk IDs, citation validation, or the provider interfaces.

Do not build multi-paper UI, scope tables, or evaluation now. Add them when the single-paper workflow is stable and the user need is clear.

## 20. Deferred and removed features

Removed from the first version:

- Worker process, job table, queue, retries across processes, and background status polling. Ingestion is synchronous and measured.
- Object storage. A local data directory and manual `pg_dump` backups are sufficient.
- Multi-paper APIs, scope join tables, and multi-paper UI.
- Hybrid search, reranking, advanced citation verification, multi-hop reasoning, and citation-graph analysis.
- Table/figure/equation structured handling.
- Streaming, chat history, authentication, multi-user libraries, and public deployment hardening.

Later, only when evaluation or usage justifies them:

- Hybrid retrieval, reranking, advanced verification, multi-hop/connection discovery, parent-child retrieval, table/figure/equation support, streaming, multi-user/auth, additional sources/uploads, and deployment hardening.
- A background worker/queue if ingestion consistently exceeds request limits or throughput grows.
- Hosted embeddings or additional LLM providers if local/cost limits become real.

## 21. Operational notes and assumptions

- Pin model names, revisions, dimensions, prompt versions, chunking versions, and index versions. Record them with answers and eval runs.
- Cache model files locally; local embeddings avoid per-token embedding costs but use CPU/memory. The LLM is the main per-question cost.
- Use bounded retries for transient provider/network errors. Distinguish transient from permanent failures.
- Log query, paper ID, retrieved IDs, final context IDs, provider/model, prompt version, verification status, and errors. Avoid unnecessary sensitive text.
- Reindex when the embedding model, revision, dimension, normalization, or chunking policy changes.
- Treat retrieved text as untrusted input. Prompt injection from papers is a real risk; the prompt reduces but does not eliminate it.
- The environment has no GPU. A 384-dimensional MiniLM model should run on CPU, but benchmark it. If it is too slow, consider a smaller model or a hosted embedding provider behind the interface.
- Local PostgreSQL with pgvector, preferably Docker for PostgreSQL, and manual backups are part of the baseline. Keep a restore test.

Assumptions: single user, local/portfolio use; arXiv PDF-only; English text-focused papers; basic references stored and displayed; local all-MiniLM-L6-v2 embeddings inside the API process; Gemini-first LLM through a provider interface; single-paper QA; synchronous ingestion with loading and measured time; no auth; a 30-question evaluation across 3 to 5 papers. Remaining choices are exact fixture papers, the exact Gemini model/version, and the Docker/PostgreSQL backup setup details.