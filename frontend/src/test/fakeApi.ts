import type { TrailApi } from '../api/client'
import { ApiError } from '../api/errors'
import type {
  AddPaperResponse,
  AskResponse,
  IngestionJobInfo,
  Citation,
  DiscoveryItem,
  DocumentInfo,
  LibraryItem,
  PaperDetail,
  PaperStatus,
  SearchResult,
} from '../api/types'
import { CORPUS_PAPERS, FIXTURE_PAPERS, type ChunkFixture, type CorpusPaper, type PaperFixture } from './fixtures'

/**
 * In-memory test double for TrailApi. It follows the documented contracts:
 * success shapes, error envelope (`{error: {code, message, details}}`), status
 * codes, idempotent adds, 409 while processing, 422 when not ready, and
 * insufficient-evidence answers with an empty citation list.
 *
 * Deterministic triggers (documented here for test authors):
 * - question contains "table", "figure", "equation", or "weather" → insufficient
 * - question contains "caveat" or "partial" → verification_status "partial"
 * - question contains "outage" → 502 provider_unavailable
 * - a question with no word overlap with the paper → insufficient
 * - fixture `1409.0473` fails its first add, then succeeds on retry
 */

export interface FakeLatency {
  health: number
  discovery: number
  add: number
  library: number
  paper: number
  search: number
  ask: number
}

export interface FakeApiOptions {
  /** Per-endpoint simulated latency in ms; tests pass 0. */
  latency?: Partial<FakeLatency>
  fixtures?: PaperFixture[]
}

const DEFAULT_LATENCY: FakeLatency = {
  health: 50,
  discovery: 350,
  add: 1800,
  library: 250,
  paper: 250,
  search: 400,
  ask: 1400,
}

const STOPWORDS = new Set([
  'the', 'a', 'an', 'of', 'in', 'on', 'for', 'and', 'or', 'to', 'is', 'was', 'are', 'were',
  'what', 'how', 'why', 'when', 'who', 'which', 'does', 'did', 'do', 'with', 'from', 'by',
  'that', 'this', 'it', 'be', 'can', 'could', 'would', 'should', 'at', 'as', 'we', 'our',
  'their', 'its', 'into', 'than', 'then', 'them', 'these', 'those', 'about', 'over',
])

const INSUFFICIENT_PATTERN = /\b(table|figure|equation|weather|recipe|stock)\b/i
const PARTIAL_PATTERN = /\b(caveat|partial)\b/i
const OUTAGE_PATTERN = /\boutage\b/i

/**
 * Query expansion for research acronyms and near-synonyms. This is what makes
 * short queries like "RAG" or "CV" meaningful: without it a three-letter
 * acronym rarely appears verbatim in an abstract. Expansions are only extra
 * matching terms — the original tokens still count.
 */
const SYNONYMS: Record<string, string[]> = {
  rag: ['retrieval', 'augmented', 'generation'],
  llm: ['language', 'model'],
  llms: ['language', 'models'],
  lm: ['language', 'model'],
  gpt: ['language', 'model', 'generative'],
  nlp: ['language', 'processing'],
  cv: ['vision', 'visual'],
  rl: ['reinforcement', 'learning'],
  rlhf: ['reinforcement', 'human', 'feedback'],
  ml: ['machine', 'learning'],
  dl: ['deep', 'learning'],
  nn: ['neural', 'network'],
  ir: ['retrieval', 'information'],
  qa: ['question', 'answering'],
  mt: ['machine', 'translation'],
  asr: ['speech', 'recognition'],
  tts: ['speech', 'synthesis'],
  gan: ['generative', 'adversarial'],
  vae: ['variational', 'autoencoding'],
  ae: ['autoencoder', 'autoencoding'],
  cnn: ['convolutional', 'network'],
  rnn: ['recurrent', 'neural'],
  lstm: ['long', 'short-term', 'memory'],
  gru: ['gated', 'recurrent'],
  dqn: ['deep', 'reinforcement'],
  ppo: ['policy', 'optimization'],
  sft: ['fine-tuning', 'supervised'],
  nerf: ['radiance', 'fields'],
  vit: ['vision', 'transformer'],
  wm: ['world', 'model'],
  cot: ['chain-of-thought', 'reasoning'],
  peft: ['parameter-efficient', 'fine-tuning'],
}

/** Light suffix folding so "networks"/"network" and "learning"/"learn" meet. */
function stem(word: string): string {
  if (word.length > 5 && word.endsWith('ing')) return word.slice(0, -3)
  if (word.length > 4 && word.endsWith('ies')) return `${word.slice(0, -3)}y`
  if (word.length > 4 && word.endsWith('es')) return word.slice(0, -2)
  if (word.length > 3 && word.endsWith('s') && !word.endsWith('ss')) return word.slice(0, -1)
  return word
}

function tokenize(text: string): string[] {
  const words = text.toLowerCase().match(/[a-z0-9]+/g) ?? []
  return words.filter((word) => !STOPWORDS.has(word)).map(stem)
}

/** Original query tokens plus acronym/synonym expansions. */
function expandQuery(query: string): string[] {
  const base = tokenize(query)
  const expanded = new Set(base)
  for (const token of base) {
    for (const extra of SYNONYMS[token] ?? []) expanded.add(stem(extra))
  }
  return [...expanded]
}

interface TextField {
  text: string
  weight: number
}

/**
 * Weighted overlap score in [0, 1]: how much of the expanded query is covered,
 * with title/authors matches counting more than abstract matches.
 */
function scoreFields(queryTokens: string[], fields: TextField[]): number {
  if (queryTokens.length === 0) return 0
  let total = 0
  for (const token of queryTokens) {
    let best = 0
    for (const field of fields) {
      const haystack = field.text.toLowerCase()
      if (haystack.includes(token)) best = Math.max(best, field.weight)
    }
    total += best
  }
  return total / queryTokens.length
}

/** Deterministic 0-1 pseudo-random from a string (stable result ordering). */
function hashUnit(seed: string): number {
  let h = 2166136261
  for (const ch of seed) h = Math.imul(h ^ ch.charCodeAt(0), 16777619)
  return ((h >>> 0) % 1000) / 1000
}

function sleep(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  return new Promise((resolve) => setTimeout(resolve, ms))
}

/** Deterministic UUID-shaped ids so mock ids look like the real contract. */
function detUuid(seed: string): string {
  const hex = (n: number) => (n >>> 0).toString(16).padStart(8, '0')
  let a = 2166136261
  for (const ch of seed) {
    a ^= ch.charCodeAt(0)
    a = Math.imul(a, 16777619)
  }
  let b = 0
  for (let i = seed.length - 1; i >= 0; i--) {
    b ^= seed.charCodeAt(i)
    b = Math.imul(b, 2246822519)
  }
  let c = 0
  for (let i = 0; i < seed.length; i++) c = (c * 31 + seed.charCodeAt(i)) >>> 0
  const s = hex(a) + hex(b) + hex(c) + hex(a ^ b ^ c)
  return `${s.slice(0, 8)}-${s.slice(8, 12)}-4${s.slice(13, 16)}-8${s.slice(17, 20)}-${s.slice(20, 32)}`
}

function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+/)
    .map((sentence) => sentence.trim())
    .filter(Boolean)
}

function overlapScore(queryTokens: string[], text: string): number {
  if (queryTokens.length === 0) return 0
  const haystack = text.toLowerCase()
  const hits = queryTokens.filter((token) => haystack.includes(token)).length
  return hits / queryTokens.length
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(Math.max(value, min), max)
}

interface LibraryRecord {
  paper_id: string
  fixture: PaperFixture
  status: PaperStatus
  error: string | null
  added_at: string
  processing_time_ms: number | null
  /** Only present once processing succeeded (the backend creates it then). */
  document_id: string | null
}

/** Minimal document derived from a metadata-only corpus entry's abstract. */
function deriveDocument(corpus: CorpusPaper): PaperFixture {
  const fixture: PaperFixture = { ...corpus, categories: [], references: [], chunks: [] }
  const sentences = splitSentences(fixture.abstract)
  const groups: string[] = []
  for (let i = 0; i < sentences.length; i += 2) {
    groups.push(sentences.slice(i, i + 2).join(' '))
  }
  const chunks: ChunkFixture[] = (groups.length > 0 ? groups : [fixture.abstract]).map(
    (text, index) => ({
      section_path: 'Abstract',
      section_level: 0,
      page_start: index + 1,
      page_end: index + 1,
      text,
    }),
  )
  return { ...fixture, references: [], chunks }
}

export function createFakeApi(options: FakeApiOptions = {}): TrailApi {
  const fixtures: PaperFixture[] = options.fixtures ?? [
    ...FIXTURE_PAPERS,
    ...CORPUS_PAPERS.map(deriveDocument),
  ]
  const latency: FakeLatency = { ...DEFAULT_LATENCY, ...options.latency }

  /** external_id → record (every library row, any status). */
  const records = new Map<string, LibraryRecord>()
  /** external_id → number of completed processing attempts. */
  const attempts = new Map<string, number>()
  /** answer_id → stored answer for GET /answers/{id}. */
  const answers = new Map<string, AskResponse>()
  let answerCounter = 0

  function findByExternalId(externalId: string): PaperFixture {
    const fixture = fixtures.find((paper) => paper.external_id === externalId)
    if (!fixture) {
      throw new ApiError(404, 'paper_not_found', `No paper found for id "${externalId}".`, {
        external_id: externalId,
      })
    }
    return fixture
  }

  function findByPaperId(paperId: string): LibraryRecord {
    for (const record of records.values()) {
      if (record.paper_id === paperId) return record
    }
    throw new ApiError(404, 'paper_not_found', `Paper ${paperId} was not found.`, { paper_id: paperId })
  }

  function requireReady(paperId: string): LibraryRecord {
    const record = findByPaperId(paperId)
    if (record.status !== 'ready') {
      throw new ApiError(422, 'paper_not_ready', 'Paper is not ready for retrieval.', {
        paper_id: paperId,
        status: record.status,
      })
    }
    return record
  }

  function chunkIdFor(fixture: PaperFixture, index: number): string {
    return detUuid(`chunk:${fixture.external_id}:${index}`)
  }

  function scoreChunks(fixture: PaperFixture, query: string): Array<{ index: number; score: number }> {
    const tokens = tokenize(query)
    return fixture.chunks
      .map((chunk, index) => {
        const haystack = `${chunk.section_path} ${chunk.text}`
        return { index, score: Math.round(overlapScore(tokens, haystack) * 100) / 100 }
      })
      .sort((x, y) => y.score - x.score || x.index - y.index)
  }

  function insufficientAnswer(record: LibraryRecord, question: string): AskResponse {
    const answerId = detUuid(`answer:${record.paper_id}:${answerCounter++}`)
    const response: AskResponse = {
      answer_id: answerId,
      answer: 'Trail could not find enough evidence in this paper to answer that question.',
      insufficient_evidence: true,
      verification_status: 'insufficient',
      paper_id: record.paper_id,
      title: record.fixture.title,
      citations: [],
      warnings: [],
      provider: 'gemini',
      model: 'gemini-mock-001',
      prompt_version: 'v1',
      embedding_model: 'all-MiniLM-L6-v2',
      index_version: 'minilm-v1',
      chunking_version: 'v1',
      latency_ms: latency.ask,
    }
    answers.set(answerId, response)
    void question
    return response
  }

  return {
    async health() {
      await sleep(latency.health)
      return { status: 'ok' }
    },

    async discovery(params) {
      await sleep(latency.discovery)
      const query = params.q.trim()
      if (!query) {
        throw new ApiError(400, 'invalid_query', 'Query parameter "q" must be a non-empty string.')
      }
      const limit = clamp(params.limit ?? 10, 1, 50)
      const offset = Math.max(params.offset ?? 0, 0)
      const tokens = expandQuery(query)

      // Rank by weighted coverage instead of requiring every token: arbitrary
      // topics match partially and still return the most relevant papers first.
      const leadsWithQuery = (fixture: PaperFixture) => {
        const title = fixture.title.toLowerCase()
        return tokens.some((token) => title.startsWith(token)) ? 1 : 0
      }
      const ranked = fixtures
        .map((fixture) => ({
          fixture,
          score: scoreFields(tokens, [
            { text: `${fixture.title} ${fixture.title}`, weight: 1 },
            { text: fixture.abstract, weight: 0.6 },
            { text: fixture.authors.join(' '), weight: 0.5 },
            { text: fixture.external_id, weight: 1 },
          ]),
        }))
        .filter((entry) => entry.score > 0)
        .sort(
          (a, b) =>
            b.score - a.score ||
            leadsWithQuery(b.fixture) - leadsWithQuery(a.fixture) ||
            hashUnit(a.fixture.external_id) - hashUnit(b.fixture.external_id),
        )
        .map((entry) => entry.fixture)

      const items: DiscoveryItem[] = ranked.slice(offset, offset + limit).map((fixture) => ({
        external_id: fixture.external_id,
        title: fixture.title,
        authors: fixture.authors,
        published: fixture.published,
        abstract: fixture.abstract,
        url: `https://arxiv.org/abs/${fixture.external_id}`,
        pdf_url: `https://arxiv.org/pdf/${fixture.external_id}`,
        source: 'arxiv',
      }))
      return { items }
    },

    async addLibraryPaper(externalId): Promise<AddPaperResponse> {
      const trimmed = externalId.trim()
      if (!trimmed) {
        throw new ApiError(400, 'invalid_external_id', 'external_id must be a non-empty string.')
      }
      await sleep(10)
      const fixture = findByExternalId(trimmed)

      const existing = records.get(trimmed)
      if (existing && existing.status === 'processing') {
        throw new ApiError(409, 'paper_processing', 'Paper is already being processed.', {
          paper_id: existing.paper_id,
          status: 'processing',
        })
      }

      // Idempotent: an already-ready paper returns current state, no reprocess.
      if (existing && existing.status === 'ready') {
        await sleep(Math.min(latency.add, 150))
        return {
          paper_id: existing.paper_id,
          status: 'ready',
          document_id: existing.document_id,
          chunk_count: fixture.chunks.length,
          references_count: fixture.references.length,
          processing_time_ms: null,
          error: null,
          reused: true,
        }
      }

      // New paper, or a failed paper being retried: process synchronously.
      const attempt = (attempts.get(trimmed) ?? 0) + 1
      attempts.set(trimmed, attempt)
      const paperId = existing?.paper_id ?? detUuid(`paper:${trimmed}`)
      const startedAt = Date.now()

      // Record exists with status processing before the first await, so a
      // concurrent add hits the 409 branch above.
      const processing: LibraryRecord = {
        paper_id: paperId,
        fixture,
        status: 'processing',
        error: null,
        added_at: existing?.added_at ?? new Date().toISOString(),
        processing_time_ms: null,
        document_id: null,
      }
      records.set(trimmed, processing)

      await sleep(latency.add)
      const processingTimeMs = Date.now() - startedAt

      const shouldFail = fixture.failFirstAdd === true && attempt === 1
      if (shouldFail) {
        const failed: LibraryRecord = {
          ...processing,
          status: 'failed',
          error: fixture.failErrorMessage ?? 'Processing failed',
          processing_time_ms: processingTimeMs,
        }
        records.set(trimmed, failed)
        return {
          paper_id: paperId,
          status: 'failed',
          document_id: null,
          chunk_count: 0,
          references_count: 0,
          processing_time_ms: processingTimeMs,
          error: failed.error,
        }
      }

      const ready: LibraryRecord = {
        ...processing,
        status: 'ready',
        error: null,
        processing_time_ms: processingTimeMs,
        document_id: detUuid(`document:${trimmed}`),
      }
      records.set(trimmed, ready)
      return {
        paper_id: paperId,
        status: 'ready',
        document_id: ready.document_id,
        chunk_count: fixture.chunks.length,
        references_count: fixture.references.length,
        processing_time_ms: processingTimeMs,
        error: null,
      }
    },

    async getIngestionJob(jobId): Promise<IngestionJobInfo> {
      const record = [...records.values()].find((item) => item.paper_id === jobId)
      if (!record) throw new ApiError(404, 'ingestion_job_not_found', 'Job not found.')
      return {
        job_id: jobId,
        paper_id: record.paper_id,
        status: record.status === 'ready' ? 'succeeded' : record.status === 'failed' ? 'failed' : 'running',
        attempts: 1,
        max_attempts: 3,
        force: false,
      }
    },

    async retryLibraryPaper(paperId): Promise<AddPaperResponse> {
      const record = [...records.values()].find((item) => item.paper_id === paperId)
      if (!record) throw new ApiError(404, 'paper_not_found', 'Paper not found.')
      return this.addLibraryPaper(record.fixture.external_id)
    },

    async listLibrary(params = {}) {
      await sleep(latency.library)
      const limit = clamp(params.limit ?? 20, 1, 100)
      const offset = Math.max(params.offset ?? 0, 0)
      const sorted = [...records.values()].sort((a, b) => b.added_at.localeCompare(a.added_at))
      const items: LibraryItem[] = sorted.slice(offset, offset + limit).map((record) => ({
        paper_id: record.paper_id,
        title: record.fixture.title,
        status: record.status,
        chunk_count: record.status === 'ready' ? record.fixture.chunks.length : 0,
        references_count: record.status === 'ready' ? record.fixture.references.length : 0,
        added_at: record.added_at,
      }))
      return { items }
    },

    async getPaper(paperId): Promise<PaperDetail> {
      await sleep(latency.paper)
      const record = findByPaperId(paperId)
      const fixture = record.fixture
      const ready = record.status === 'ready'
      const pageCount = fixture.chunks.reduce((max, chunk) => Math.max(max, chunk.page_end), 0)
      const document: DocumentInfo | null =
        ready && record.document_id
          ? {
              document_id: record.document_id,
              status: 'extracted',
              page_count: pageCount,
              // The backend stores a SHA-256 hex digest (64 characters).
              content_hash: detUuid(`hash:${fixture.external_id}`).replace(/-/g, '').repeat(2),
              parser_name: 'mock-pdf-parser',
              parser_version: '1.0.0',
              warnings: [],
              extracted_at: record.added_at,
              error: null,
            }
          : null
      return {
        paper_id: record.paper_id,
        external_id: fixture.external_id,
        source: 'arxiv',
        title: fixture.title,
        abstract: fixture.abstract,
        authors: fixture.authors,
        published_at: fixture.published,
        year: fixture.year,
        venue: null,
        doi: null,
        pdf_url: `https://arxiv.org/pdf/${fixture.external_id}`,
        status: record.status,
        error: record.error,
        index_version: 'minilm-v1',
        processing_started_at: record.status === 'processing' ? record.added_at : null,
        added_at: record.added_at,
        document,
        chunk_count: ready ? fixture.chunks.length : 0,
        references: ready ? fixture.references : [],
      }
    },

    async deleteLibraryPaper(paperId) {
      await sleep(latency.paper)
      const record = findByPaperId(paperId)
      if (record.status === 'processing') {
        throw new ApiError(409, 'paper_processing', 'Paper is already being processed.', {
          paper_id: paperId,
          status: 'processing',
        })
      }
      records.delete(record.fixture.external_id)
      for (const [answerId, stored] of answers) {
        if (stored.paper_id === paperId) answers.delete(answerId)
      }
    },

    async searchPaper(request) {
      await sleep(latency.search)
      const query = request.query.trim()
      if (!query) {
        throw new ApiError(400, 'invalid_request', 'Search query must be a non-empty string.')
      }
      const record = requireReady(request.paper_id)
      const fixture = record.fixture
      const limit = clamp(request.limit ?? 10, 1, 50)

      const scored = scoreChunks(fixture, query).filter((entry) => entry.score > 0).slice(0, limit)
      let charOffset = 0
      const offsets = fixture.chunks.map((chunk) => {
        const start = charOffset
        charOffset += chunk.text.length
        return start
      })

      const results: SearchResult[] = scored.map(({ index, score }) => {
        const chunk = fixture.chunks[index]
        return {
          chunk_id: chunkIdFor(fixture, index),
          paper_id: record.paper_id,
          title: fixture.title,
          score,
          text: chunk.text,
          section_path: chunk.section_path,
          page_start: chunk.page_start,
          page_end: chunk.page_end,
          char_start: offsets[index],
          char_end: offsets[index] + chunk.text.length,
        }
      })
      return { query, results }
    },

    async ask(request): Promise<AskResponse> {
      const question = request.question.trim()
      if (!question) {
        throw new ApiError(400, 'invalid_request', 'Question must be a non-empty string.')
      }
      const record = requireReady(request.paper_id)
      const fixture = record.fixture

      await sleep(latency.ask)

      if (OUTAGE_PATTERN.test(question)) {
        throw new ApiError(502, 'provider_unavailable', 'LLM provider is unavailable.')
      }
      if (INSUFFICIENT_PATTERN.test(question)) {
        return insufficientAnswer(record, question)
      }

      const ranked = scoreChunks(fixture, question).filter((entry) => entry.score > 0).slice(0, 3)
      if (ranked.length === 0) {
        return insufficientAnswer(record, question)
      }

      const tokens = tokenize(question)
      const claims = ranked.map(({ index }) => {
        const chunk = fixture.chunks[index]
        const sentences = splitSentences(chunk.text)
        const best =
          sentences
            .map((text, sentenceIndex) => ({ text, sentenceIndex, score: overlapScore(tokens, text) }))
            .sort((a, b) => b.score - a.score)[0] ?? null
        const quote = (best && best.score > 0 ? best.text : sentences[0]) ?? chunk.text
        const citation: Citation = {
          chunk_id: chunkIdFor(fixture, index),
          paper_id: record.paper_id,
          title: fixture.title,
          section_path: chunk.section_path,
          page_start: chunk.page_start,
          page_end: chunk.page_end,
          quote,
          support_status: 'verified',
        }
        return { quote, citation }
      })

      const isPartial = PARTIAL_PATTERN.test(question)
      const kept = isPartial ? claims.slice(0, 1) : claims
      const answerText = kept.map((claim, index) => `${claim.quote} [${index + 1}]`).join(' ')
      const answerId = detUuid(`answer:${record.paper_id}:${question}:${answerCounter++}`)

      const response: AskResponse = {
        answer_id: answerId,
        answer: answerText,
        insufficient_evidence: false,
        verification_status: isPartial ? 'partial' : 'verified',
        paper_id: record.paper_id,
        title: fixture.title,
        citations: kept.map((claim) => claim.citation),
        warnings: isPartial
          ? ['Some claims could not be verified against the retrieved passages and were dropped.']
          : [],
        provider: 'gemini',
        model: 'gemini-mock-001',
        prompt_version: 'v1',
        embedding_model: 'all-MiniLM-L6-v2',
        index_version: 'minilm-v1',
        chunking_version: 'v1',
        latency_ms: latency.ask,
      }
      answers.set(answerId, response)
      return response
    },

    async getAnswer(answerId) {
      await sleep(latency.ask / 4)
      const stored = answers.get(answerId)
      if (!stored) {
        throw new ApiError(404, 'answer_not_found', `Answer ${answerId} was not found.`)
      }
      return stored
    },
  }
}
