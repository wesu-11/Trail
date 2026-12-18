import { describe, expect, it, vi } from 'vitest'
import { ApiError } from './errors'
import { createHttpClient, resolveApiBaseUrl } from './httpClient'

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeClient(fetchImpl: ReturnType<typeof vi.fn>) {
  return createHttpClient({ baseUrl: 'http://api.test', fetchImpl: fetchImpl as unknown as typeof fetch })
}

describe('httpClient', () => {
  it('builds discovery requests with query parameters', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ items: [] }))
    const api = makeClient(fetchImpl)

    await api.discovery({ q: 'attention', limit: 5, offset: 10 })

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://api.test/api/v1/discovery/papers?q=attention&limit=5&offset=10')
    expect(init.method).toBeUndefined()
  })

  it('omits optional parameters that were not provided', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ items: [] }))
    const api = makeClient(fetchImpl)

    await api.discovery({ q: 'bert' })

    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/api/v1/discovery/papers?q=bert')
  })

  it('POSTs add with the documented body shape', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(
      jsonResponse({ paper_id: 'p-1', status: 'ready' }),
    )
    const api = makeClient(fetchImpl)

    const result = await api.addLibraryPaper('1706.03762')

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://api.test/api/v1/library/papers')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body)).toEqual({ external_id: '1706.03762' })
    expect(init.headers['Content-Type']).toBe('application/json')
    expect(result).toEqual({ paper_id: 'p-1', status: 'ready' })
  })

  it('parses the documented error envelope into ApiError', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(
      jsonResponse(
        { error: { code: 'paper_processing', message: 'Already processing', details: { status: 'processing' } } },
        409,
      ),
    )
    const api = makeClient(fetchImpl)

    const error = await api.addLibraryPaper('1706.03762').catch((e: unknown) => e)

    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({
      status: 409,
      code: 'paper_processing',
      message: 'Already processing',
      details: { status: 'processing' },
    })
  })

  it('maps network failures to a network_error ApiError', async () => {
    const fetchImpl = vi.fn().mockRejectedValue(new TypeError('fetch failed'))
    const api = makeClient(fetchImpl)

    const error = await api.listLibrary().catch((e: unknown) => e)

    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: 0, code: 'network_error' })
  })

  it('handles non-envelope error bodies without crashing', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response('oops', { status: 500 }))
    const api = makeClient(fetchImpl)

    const error = await api.health().catch((e: unknown) => e)

    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ status: 500, code: 'server_error' })
  })

  it('encodes path parameters for paper and answer lookups', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ paper_id: 'x', title: 't', status: 'ready' }))
    const api = makeClient(fetchImpl)

    await api.getPaper('id with space')
    await api.getAnswer('answer/1')

    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/api/v1/library/papers/id%20with%20space')
    expect(fetchImpl.mock.calls[1][0]).toBe('http://api.test/api/v1/answers/answer%2F1')
  })

  it('sends credentials with every request so the session cookie flows', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ items: [] }))
    const api = makeClient(fetchImpl)

    await api.listLibrary()
    await api.health()

    for (const [, init] of fetchImpl.mock.calls) {
      expect(init.credentials).toBe('include')
    }
  })

  it('DELETEs a library paper with an encoded id and credentials', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    const api = makeClient(fetchImpl)

    await expect(api.deleteLibraryPaper('id with space')).resolves.toBeNull()

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://api.test/api/v1/library/papers/id%20with%20space')
    expect(init.method).toBe('DELETE')
    expect(init.credentials).toBe('include')
  })


  it('forwards abort signals and preserves AbortError instead of masking it', async () => {
    const controller = new AbortController()
    const abortError = new DOMException('Aborted', 'AbortError')
    const fetchImpl = vi.fn().mockRejectedValue(abortError)
    const api = makeClient(fetchImpl)
    controller.abort()

    const error = await api.getPaper('p1', controller.signal).catch((e: unknown) => e)

    expect(fetchImpl.mock.calls[0][1].signal).toBe(controller.signal)
    expect(error).toBe(abortError)
    expect(error).not.toBeInstanceOf(ApiError)
  })

  it('passes the signal through to library, search and ask requests', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ items: [] }))
    const api = makeClient(fetchImpl)
    const controller = new AbortController()

    await api.listLibrary({ limit: 1 }, controller.signal)
    await api.searchPaper({ paper_id: 'p1', query: 'q' }, controller.signal)
    await api.ask({ paper_id: 'p1', question: 'q?' }, controller.signal)

    for (const [, init] of fetchImpl.mock.calls) {
      expect(init.signal).toBe(controller.signal)
    }
  })

  it('resolves relative URLs in production, whatever a stale build-time URL says', () => {
    expect(resolveApiBaseUrl(undefined, { PROD: true })).toBe('')
    expect(
      resolveApiBaseUrl(undefined, {
        PROD: true,
        VITE_API_BASE_URL: 'https://trail-production-a18e2cdd.up.railway.app',
      }),
    ).toBe('')
  })

  it('resolves the local FastAPI URL in development, honouring VITE_API_BASE_URL', () => {
    expect(resolveApiBaseUrl(undefined, { PROD: false })).toBe('http://localhost:8000')
    expect(resolveApiBaseUrl(undefined, { PROD: false, VITE_API_BASE_URL: 'http://localhost:8000' })).toBe(
      'http://localhost:8000',
    )
    expect(
      resolveApiBaseUrl(undefined, { PROD: false, VITE_API_BASE_URL: 'http://localhost:9000/' }),
    ).toBe('http://localhost:9000')
  })

  it('lets an explicit baseUrl win in both production and development', () => {
    expect(resolveApiBaseUrl('http://api.test/', { PROD: true })).toBe('http://api.test')
    expect(resolveApiBaseUrl('http://api.test/', { PROD: false })).toBe('http://api.test')
    expect(resolveApiBaseUrl('', { PROD: true })).toBe('')
  })

  it('uses relative /api URLs with credentials in production (Pages proxy)', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ items: [] }))
    const api = createHttpClient({
      env: {
        PROD: true,
        VITE_API_BASE_URL: 'https://trail-production-a18e2cdd.up.railway.app',
      },
      fetchImpl: fetchImpl as unknown as typeof fetch,
    })

    await api.listLibrary()
    await api.addLibraryPaper('1706.03762').catch(() => undefined)

    const [getUrl, getInit] = fetchImpl.mock.calls[0]
    expect(getUrl).toBe('/api/v1/library/papers')
    expect(getInit.credentials).toBe('include')

    const [postUrl, postInit] = fetchImpl.mock.calls[1]
    expect(postUrl).toBe('/api/v1/library/papers')
    expect(postInit.method).toBe('POST')
    expect(postInit.credentials).toBe('include')
  })

  it('keeps using localhost:8000 in local development', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ status: 'ok' }))
    const api = createHttpClient({
      env: { PROD: false },
      fetchImpl: fetchImpl as unknown as typeof fetch,
    })

    await api.health()

    const [url, init] = fetchImpl.mock.calls[0]
    expect(url).toBe('http://localhost:8000/api/v1/health')
    expect(init.credentials).toBe('include')
  })

  it('POSTs search and ask with the documented bodies', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse({ query: 'q', results: [] }))
    const api = makeClient(fetchImpl)

    await api.searchPaper({ paper_id: 'p1', query: 'dropout', limit: 5 })
    expect(fetchImpl.mock.calls[0][0]).toBe('http://api.test/api/v1/search')
    expect(JSON.parse(fetchImpl.mock.calls[0][1].body)).toEqual({
      paper_id: 'p1',
      query: 'dropout',
      limit: 5,
    })

    fetchImpl.mockResolvedValue(jsonResponse({}))
    await api.ask({ paper_id: 'p1', question: 'What?' })
    expect(JSON.parse(fetchImpl.mock.calls[1][1].body)).toEqual({
      paper_id: 'p1',
      question: 'What?',
    })
  })
})
