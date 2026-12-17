# Semantic search validation

## Production state

Read-only inspection of the configured Supabase database on 2026-12-17 reported
PostgreSQL 17.12 and pgvector 0.8.2. After loading the vector operator, the
backend registered `hnsw.ef_search`, `hnsw.iterative_scan`,
`hnsw.max_scan_tuples`, and `hnsw.scan_mem_multiplier`; setting
`hnsw.iterative_scan` to `strict_order` succeeded. pgvector 0.8.2 therefore
supports the HNSW and iterative-scan features used by the optional migration
and retriever.

There is no `ix_chunks_embedding_hnsw` index on Supabase, so production
currently uses exact cosine search. The `alembic_version` table exists but has
no rows, so the live Alembic revision cannot be established from that table;
the index is confirmed absent, while migration history is unverified. No
production schema or data was changed during this validation.

Supabase contained 539 chunk rows when inspected:

| Stored chunk index | Rows | Papers with matching index |
|---|---:|---:|
| v2 | 500 | 10 |
| v4 | 39 | 1 |

All 539 chunks belonged to ready papers whose index version matched. Of these,
427 chunks had the same session ID as their paper; 112 v2 chunks had a NULL
`chunks.session_id`. Retrieval scopes by session-owned paper IDs, paper ID, and
index version, so those legacy chunk session values are not used to widen the
paper scope. There were 16 sessions and 19 papers overall. PostgreSQL's
`reltuples` estimate for `chunks` was 478; the grouped row count above is the
observed count. The existing chunks heap was 663,552 bytes and the whole
relation, including its existing indexes, was 1,794,048 bytes.

## Real-embedding comparison

The benchmark read normalized 384-dimensional embeddings from Supabase in a
read-only transaction, copied the vectors and filter identifiers to a
disposable local PostgreSQL database, and built HNSW locally. The local copy
contained 539 vectors and used PostgreSQL 18.7/pgvector 1.0.0; it was removed
afterward. The query scope matched one real v4 paper, session, and index version
(39 chunks). Thirty stored chunk vectors were used as query vectors, excluding
each source chunk from its own results. Exact search and HNSW were compared with
the same cosine ordering and a 40-candidate limit.

| Measurement | Exact | HNSW |
|---|---:|---:|
| Warmed, interleaved p50 | 0.100 ms | 0.102 ms |
| Warmed, interleaved p95 | 0.111 ms | 0.129 ms |
| `EXPLAIN (ANALYZE, BUFFERS)` | 0.378 ms, 138 buffers | 0.584 ms, 1,093 buffers |

The HNSW query returned all 38 eligible rows, so the top-ten rankings matched
exact search: recall@10, MRR@10, and NDCG@10 were all 1.00. This is exhaustive
agreement on a tiny filtered set, not a relevance evaluation. The query vectors
were document-chunk embeddings rather than embedded user questions, and there
are no human relevance judgments for the comparison.

The local HNSW index occupied 557,056 bytes versus a 1,105,920-byte table. This
is an estimate from the local mirror, not an index measured on Supabase. At the
current corpus size, the search was already sub-millisecond and HNSW was
slightly slower with substantially more buffer activity.

The database contains 21 citations recorded as `verified`; all 21 referenced
chunks also appeared in their answers' stored `retrieved_chunk_ids`. This is a
historical consistency check, not evidence that HNSW preserves citation
coverage or that the quoted evidence is relevant to a user question.

## Synthetic comparison

A separate disposable benchmark used 50,000 random normalized 384-dimensional
vectors, an approximately 0.5% paper/version filter, and 30 independent random
query vectors. Exact versus HNSW warmed p50/p95 latency was 5.645/8.218 ms and
5.129/7.990 ms, about 1.10x median speedup. Recall@10, MRR@10, and NDCG@10 were
1.00 against the exact top-ten neighbors, which are synthetic ranking labels,
not relevance judgments. The HNSW index occupied 98 MB and the table 79 MB.
These synthetic results do not establish a production speedup.

## Memory and decision

Supabase reported `shared_buffers=224 MB`, `work_mem` about 2.13 MB,
`maintenance_work_mem=32 MB`, and `effective_cache_size=384 MB`. These are
PostgreSQL settings, not measured process memory or peak use. Supabase process
RSS/PSS, HNSW resident memory, Railway application RSS/PSS, and peak cgroup
memory were not measured. Concurrent Search and ingestion memory was not
measured either. Railway application RAM and Supabase database resources are
separate; these results do not establish a 1 GB Railway limit is safe.

Keep migration 0006, its model metadata, and filtered HNSW retrieval as an
**unapplied future optimization**. Do not apply it to production at the current
corpus size. The live v4 scope has only 39 rows, exact retrieval is already
sub-millisecond in the local mirror, and the real-embedding comparison showed
no HNSW latency benefit. Reconsider after the active corpus grows and
representative user-question relevance tests show exact retrieval is a
bottleneck. Do not use the synthetic metrics as a deployment performance or
quality claim.
