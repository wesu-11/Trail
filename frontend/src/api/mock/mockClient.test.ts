import { describe, expect, it } from 'vitest'
import { ApiError } from '../errors'
import { createMockClient } from './mockClient'

function fastClient(addLatency = 0) {
  return createMockClient({
    latency: { health: 0, discovery: 0, add: addLatency, library: 0, paper: 0, search: 0, ask: 0 },
  })
}

async function expectApiError(promise: Promise<unknown>, status: number, code: string) {
  const error = await promise.then(
    () => null,
    (e: unknown) => e,
  )
  expect(error).toBeInstanceOf(ApiError)
  expect(error).toMatchObject({ status, code })
  return error as ApiError
}

describe('mockClient: discovery', () => {
  it('returns health status', async () => {
    await expect(fastClient().health()).resolves.toEqual({ status: 'ok' })
  })

  it('rejects an empty query with 400', async () => {
    await expectApiError(fastClient().discovery({ q: '   ' }), 400, 'invalid_query')
  })

  it('finds papers by title keywords', async () => {
    const { items } = await fastClient().discovery({ q: 'attention' })
    expect(items.length).toBeGreaterThan(0)
    expect(items[0]).toMatchObject({
      external_id: '1706.03762',
      source: 'arxiv',
      url: 'https://arxiv.org/abs/1706.03762',
      pdf_url: 'https://arxiv.org/pdf/1706.03762',
    })
    expect(items[0].authors?.length).toBeGreaterThan(0)
    expect(items[0].abstract).toBeTruthy()
  })

  it('returns an empty list when nothing matches', async () => {
    const { items } = await fastClient().discovery({ q: 'zzzqqxx nobody' })
    expect(items).toEqual([])
  })

  it('finds relevant papers for arbitrary topics, not just the handcrafted fixtures', async () => {
    const api = fastClient()
    const cases: Array<[string, string]> = [
      ['RAG', '2005.11401'],
      ['computer vision', '2010.11929'],
      ['diffusion', '2006.11239'],
      ['reinforcement learning', '1312.5602'],
    ]
    for (const [query, expectedId] of cases) {
      const { items } = await api.discovery({ q: query })
      expect(items.length, query).toBeGreaterThan(0)
      expect(
        items.map((item) => item.external_id),
        query,
      ).toContain(expectedId)
    }
  })

  it('expands acronyms so short queries like RAG still match', async () => {
    const { items } = await fastClient().discovery({ q: 'RAG' })
    expect(items[0].external_id).toBe('2005.11401')
    expect(items[0].title).toMatch(/Retrieval-Augmented Generation/)
  })

  it('ranks by relevance instead of requiring every query token', async () => {
    // "retrieval systems" has no single paper containing both words; OR
    // matching with coverage ranking still returns retrieval papers.
    const { items } = await fastClient().discovery({ q: 'retrieval systems' })
    expect(items.length).toBeGreaterThan(0)
    expect(items.some((item) => /Retrieval/i.test(item.title))).toBe(true)
  })

  it('can add and query a paper from the broader corpus', async () => {
    const api = fastClient()
    const added = await api.addLibraryPaper('2005.11401')
    expect(added.status).toBe('ready')
    expect(added.chunk_count).toBeGreaterThan(0)

    const detail = await api.getPaper(added.paper_id)
    expect(detail.title).toMatch(/Retrieval-Augmented Generation/)
    expect(detail.published_at).toBeTruthy()
    expect(detail.document?.document_id).toBe(added.document_id)

    const search = await api.searchPaper({ paper_id: added.paper_id, query: 'retrieval' })
    expect(search.results.length).toBeGreaterThan(0)

    const answer = await api.ask({
      paper_id: added.paper_id,
      question: 'How does retrieval augmented generation work?',
    })
    expect(answer.insufficient_evidence).toBe(false)
    expect(answer.citations.length).toBeGreaterThan(0)
  })

  it('applies limit and offset', async () => {
    const api = fastClient()
    const all = await api.discovery({ q: 'learning', limit: 50 })
    if (all.items.length >= 2) {
      const page = await api.discovery({ q: 'learning', limit: 1, offset: 1 })
      expect(page.items).toHaveLength(1)
      expect(page.items[0].external_id).toBe(all.items[1].external_id)
    }
  })
})

describe('mockClient: add and library', () => {
  it('rejects an empty external_id with 400', async () => {
    await expectApiError(fastClient().addLibraryPaper('  '), 400, 'invalid_external_id')
  })

  it('404s for an unknown arXiv id', async () => {
    await expectApiError(fastClient().addLibraryPaper('9999.99999'), 404, 'paper_not_found')
  })

  it('processes a paper to ready with counts and timing', async () => {
    const api = fastClient()
    const result = await api.addLibraryPaper('1706.03762')

    expect(result.status).toBe('ready')
    expect(result.chunk_count).toBe(7)
    expect(result.references_count).toBe(4)
    expect(result.paper_id).toBeTruthy()
    expect(result.document_id).toBeTruthy()
    expect(result.processing_time_ms).toBeGreaterThanOrEqual(0)
    expect(result.error).toBeNull()
  })

  it('is idempotent: adding a ready paper reuses it without reprocessing', async () => {
    const api = fastClient()
    const first = await api.addLibraryPaper('1706.03762')
    const second = await api.addLibraryPaper('1706.03762')

    expect(second.paper_id).toBe(first.paper_id)
    expect(second.reused).toBe(true)
    expect(second.status).toBe('ready')

    const library = await api.listLibrary()
    expect(library.items.filter((item) => item.paper_id === first.paper_id)).toHaveLength(1)
  })

  it('fails the first add of the poor-extraction fixture, then succeeds on retry', async () => {
    const api = fastClient()
    const failed = await api.addLibraryPaper('1409.0473')

    expect(failed.status).toBe('failed')
    expect(failed.error).toBe('No extractable text found in PDF')
    expect(failed.chunk_count).toBe(0)

    const retried = await api.addLibraryPaper('1409.0473')
    expect(retried.status).toBe('ready')
    expect(retried.paper_id).toBe(failed.paper_id)
    expect(retried.chunk_count).toBe(5)
  })

  it('returns 409 paper_processing for a concurrent add', async () => {
    const api = fastClient(60)
    const first = api.addLibraryPaper('1810.04805')
    // Give the first call a chance to mark the record as processing.
    await new Promise((resolve) => setTimeout(resolve, 5))

    const conflict = await expectApiError(api.addLibraryPaper('1810.04805'), 409, 'paper_processing')
    expect(conflict.details).toMatchObject({ status: 'processing' })
    expect(typeof conflict.details.paper_id).toBe('string')

    await expect(first).resolves.toMatchObject({ status: 'ready' })
  })

  it('lists library entries with status and counts', async () => {
    const api = fastClient()
    await api.addLibraryPaper('1706.03762')
    await api.addLibraryPaper('1512.03385')

    const { items } = await api.listLibrary()
    expect(items).toHaveLength(2)
    for (const item of items) {
      expect(item.status).toBe('ready')
      expect(item.title).toBeTruthy()
      expect(item.chunk_count).toBeGreaterThan(0)
      expect(item.added_at).toBeTruthy()
    }
  })

  it('returns an empty library before anything is added', async () => {
    const { items } = await fastClient().listLibrary()
    expect(items).toEqual([])
  })
})

describe('mockClient: paper detail', () => {
  it('404s for an unknown paper id', async () => {
    await expectApiError(fastClient().getPaper('nope'), 404, 'paper_not_found')
  })

  it('returns metadata, nested document info and references', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const detail = await api.getPaper(paper_id)

    expect(detail).toMatchObject({
      paper_id,
      title: 'Attention Is All You Need',
      status: 'ready',
      external_id: '1706.03762',
      source: 'arxiv',
      published_at: '2017-06-12',
    })
    expect(detail.abstract).toContain('Transformer')
    expect(detail.document?.status).toBe('extracted')
    expect(detail.document?.page_count).toBeGreaterThan(0)
    expect(detail.references?.length).toBe(4)
    expect(detail.chunk_count).toBeGreaterThan(0)
    expect(detail).not.toHaveProperty('sections')
    expect(detail).not.toHaveProperty('url')
    expect(detail).not.toHaveProperty('published')
  })
})

describe('mockClient: search', () => {
  it('rejects an empty query with 400', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    await expectApiError(api.searchPaper({ paper_id, query: ' ' }), 400, 'invalid_request')
  })

  it('404s for an unknown paper and 422s when not ready', async () => {
    const api = fastClient()
    await expectApiError(
      api.searchPaper({ paper_id: 'missing', query: 'anything' }),
      404,
      'paper_not_found',
    )

    const { paper_id } = await api.addLibraryPaper('1409.0473') // fails first add
    await expectApiError(api.searchPaper({ paper_id, query: 'anything' }), 422, 'paper_not_ready')
  })

  it('returns scored passages with section and page metadata', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const response = await api.searchPaper({ paper_id, query: 'BLEU score English German' })

    expect(response.query).toBe('BLEU score English German')
    expect(response.results.length).toBeGreaterThan(0)
    const top = response.results[0]
    expect(top.score).toBeGreaterThan(0)
    expect(top.paper_id).toBe(paper_id)
    expect(top.title).toBe('Attention Is All You Need')
    expect(top.text).toContain('BLEU')
    expect(top.section_path).toBeTruthy()
    expect(top.page_start).toBeGreaterThan(0)
    expect(top.char_start).toBeLessThan(top.char_end as number)
  })

  it('returns no results when nothing is relevant', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const response = await api.searchPaper({ paper_id, query: 'zzzqqxx' })
    expect(response.results).toEqual([])
  })
})

describe('mockClient: ask', () => {
  it('rejects an empty question with 400', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    await expectApiError(api.ask({ paper_id, question: '' }), 400, 'invalid_request')
  })

  it('422s when the paper is not ready', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1409.0473')
    await expectApiError(api.ask({ paper_id, question: 'What BLEU score?' }), 422, 'paper_not_ready')
  })

  it('answers with verified citations whose quotes exist in the paper', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const response = await api.ask({
      paper_id,
      question: 'What BLEU score did the model achieve on English-to-German?',
    })

    expect(response.insufficient_evidence).toBe(false)
    expect(response.verification_status).toBe('verified')
    expect(response.citations.length).toBeGreaterThan(0)
    expect(response.answer).toContain('[1]')
    expect(response.title).toBe('Attention Is All You Need')
    expect(response.provider).toBe('gemini')
    expect(response.embedding_model).toBe('all-MiniLM-L6-v2')
    expect(response.prompt_version).toBe('v1')

    for (const citation of response.citations) {
      expect(citation.support_status).toBe('verified')
      expect(citation.quote.length).toBeGreaterThan(10)
      expect(citation.section_path).toBeTruthy()
      // Quote must be an exact substring of some passage in the same paper.
      const passages = await api.searchPaper({ paper_id, query: citation.quote.slice(0, 40) })
      const found = passages.results.some((result) => result.text.includes(citation.quote))
      expect(found).toBe(true)
    }
  })

  it('returns insufficient evidence with no citations for out-of-scope questions', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')

    for (const question of ['What does the table show?', 'xylophone quantum zeppelin?']) {
      const response = await api.ask({ paper_id, question })
      expect(response.insufficient_evidence).toBe(true)
      expect(response.verification_status).toBe('insufficient')
      expect(response.citations).toEqual([])
      expect(response.answer.length).toBeGreaterThan(0)
    }
  })

  it('returns a partial answer with warnings when only some claims verify', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const response = await api.ask({ paper_id, question: 'Describe the results with a caveat' })

    expect(response.verification_status).toBe('partial')
    expect(response.citations).toHaveLength(1)
    expect(response.warnings?.length).toBeGreaterThan(0)
  })

  it('502s on a simulated provider outage', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    await expectApiError(api.ask({ paper_id, question: 'Tell me about the outage' }), 502, 'provider_unavailable')
  })

  it('stores answers for GET /answers/{id}', async () => {
    const api = fastClient()
    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const response = await api.ask({ paper_id, question: 'What BLEU score on English-to-German?' })

    const fetched = await api.getAnswer(response.answer_id)
    expect(fetched.answer_id).toBe(response.answer_id)
    expect(fetched.citations).toEqual(response.citations)

    await expectApiError(api.getAnswer('missing-answer'), 404, 'answer_not_found')
  })
})
