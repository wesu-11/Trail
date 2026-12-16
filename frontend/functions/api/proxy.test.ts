import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { handleApiProxy, onRequest, type Env } from './[[path]]'

const BACKEND_ORIGIN = 'https://trail-production-a18e2cdd.up.railway.app'
const PAGES_ORIGIN = 'https://trail-8hu.pages.dev'
const env: Env = { TRAIL_API_ORIGIN: BACKEND_ORIGIN }

const SESSION_COOKIE =
  'trail_session=tok-123; Path=/; HttpOnly; Secure; SameSite=None'

function jsonResponse(
  body: unknown,
  init: { status?: number; headers?: Headers } = {},
): Response {
  const headers = init.headers ?? new Headers()
  if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  return new Response(JSON.stringify(body), { status: init.status ?? 200, headers })
}

function upstreamWithCookies(...cookies: string[]): Headers {
  const headers = new Headers({ 'Content-Type': 'application/json' })
  for (const cookie of cookies) headers.append('set-cookie', cookie)
  return headers
}

type FetchMock = ReturnType<typeof vi.fn<typeof fetch>>

function capturedCall(fetchImpl: FetchMock): { url: string; init: RequestInit } {
  expect(fetchImpl).toHaveBeenCalledTimes(1)
  const [url, init] = fetchImpl.mock.calls[0] as [string, RequestInit]
  return { url: String(url), init }
}

function forwardedHeader(init: RequestInit, name: string): string | null {
  return new Headers(init.headers).get(name)
}

async function forwardedBodyText(init: RequestInit): Promise<string> {
  if (init.body == null) return ''
  return new Response(init.body as BodyInit).text()
}

function responseSetCookies(headers: Headers): string[] {
  const candidate = (headers as Headers & { getSetCookie?: unknown }).getSetCookie
  if (typeof candidate === 'function') {
    return (candidate as () => string[]).call(headers)
  }
  const single = headers.get('set-cookie')
  return single ? [single] : []
}

describe('Pages Function API proxy', () => {
  it('proxies GET requests to the fixed backend, preserving path and query', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({ items: [] }))

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers?limit=1&offset=0`),
      env,
      fetchImpl,
    )

    const { url, init } = capturedCall(fetchImpl)
    expect(url).toBe(`${BACKEND_ORIGIN}/api/v1/library/papers?limit=1&offset=0`)
    expect(init.method).toBe('GET')
    expect(await forwardedBodyText(init)).toBe('')
    expect(response.status).toBe(200)
    await expect(response.json()).resolves.toEqual({ items: [] })
  })

  it('forwards query strings verbatim, including encoded values', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({ items: [] }))

    await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/discovery/papers?q=attention%20is%20all&limit=5`),
      env,
      fetchImpl,
    )

    const { url } = capturedCall(fetchImpl)
    expect(url).toBe(`${BACKEND_ORIGIN}/api/v1/discovery/papers?q=attention%20is%20all&limit=5`)
  })

  it('proxies POST requests with the JSON body and Content-Type preserved', async () => {
    const fetchImpl = vi
      .fn<typeof fetch>()
      .mockResolvedValue(jsonResponse({ paper_id: 'p-1', status: 'ready' }))

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ external_id: '1706.03762' }),
      }),
      env,
      fetchImpl,
    )

    const { url, init } = capturedCall(fetchImpl)
    expect(url).toBe(`${BACKEND_ORIGIN}/api/v1/library/papers`)
    expect(init.method).toBe('POST')
    expect(forwardedHeader(init, 'content-type')).toBe('application/json')
    expect(JSON.parse(await forwardedBodyText(init))).toEqual({ external_id: '1706.03762' })
    expect(response.status).toBe(200)
    await expect(response.json()).resolves.toEqual({ paper_id: 'p-1', status: 'ready' })
  })

  it('proxies DELETE requests and passes 204 responses through', async () => {
    const fetchImpl = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response(null, { status: 204 }))

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers/p-1`, { method: 'DELETE' }),
      env,
      fetchImpl,
    )

    const { url, init } = capturedCall(fetchImpl)
    expect(url).toBe(`${BACKEND_ORIGIN}/api/v1/library/papers/p-1`)
    expect(init.method).toBe('DELETE')
    expect(response.status).toBe(204)
    expect(await response.text()).toBe('')
  })

  it('forwards the browser Cookie header to Railway', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({ items: [] }))

    await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`, {
        headers: { Cookie: 'trail_session=tok-123; other_pref=dark' },
      }),
      env,
      fetchImpl,
    )

    const { init } = capturedCall(fetchImpl)
    expect(forwardedHeader(init, 'cookie')).toBe('trail_session=tok-123; other_pref=dark')
  })

  it('forwards relevant request headers and drops the Pages Host', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}))

    await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/search`, {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
          'X-Trace-Id': 'trace-1',
        },
        body: JSON.stringify({ paper_id: 'p-1', query: 'dropout' }),
      }),
      env,
      fetchImpl,
    )

    const { init } = capturedCall(fetchImpl)
    expect(forwardedHeader(init, 'accept')).toBe('application/json')
    expect(forwardedHeader(init, 'x-trace-id')).toBe('trace-1')
    expect(forwardedHeader(init, 'host')).toBeNull()
  })

  it('preserves a single session Set-Cookie with all of its attributes', async () => {
    const fetchImpl = vi
      .fn<typeof fetch>()
      .mockResolvedValue(jsonResponse({}, { headers: upstreamWithCookies(SESSION_COOKIE) }))

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`),
      env,
      fetchImpl,
    )

    expect(responseSetCookies(response.headers)).toEqual([SESSION_COOKIE])
    expect(responseSetCookies(response.headers)[0]).toContain('HttpOnly')
    expect(responseSetCookies(response.headers)[0]).toContain('Secure')
    expect(responseSetCookies(response.headers)[0]).toContain('SameSite=None')
    expect(responseSetCookies(response.headers)[0]).toContain('Path=/')
  })

  it('preserves multiple Set-Cookie headers as separate cookies', async () => {
    const secondCookie = 'other_pref=dark; Path=/; SameSite=Lax'
    const fetchImpl = vi
      .fn<typeof fetch>()
      .mockResolvedValue(
        jsonResponse({}, { headers: upstreamWithCookies(SESSION_COOKIE, secondCookie) }),
      )

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`),
      env,
      fetchImpl,
    )

    expect(responseSetCookies(response.headers)).toEqual([SESSION_COOKIE, secondCookie])
  })

  it("preserves multiple cookies via the Workers Headers.getAll('Set-Cookie') fallback", async () => {
    // The second cookie's Expires attribute contains a comma: any
    // comma-joining/splitting (the Headers.get() path) would corrupt it.
    const expiringCookie =
      'other_pref=dark; Path=/; Expires=Wed, 21 Oct 2026 07:28:00 GMT; SameSite=Lax'
    const headers = upstreamWithCookies(SESSION_COOKIE, expiringCookie)
    // Simulate a Cloudflare Workers runtime without getSetCookie(): the
    // only per-cookie read is getAll('Set-Cookie'), while get() would
    // return both cookies comma-joined into a single string.
    Object.defineProperty(headers, 'getSetCookie', { value: undefined })
    Object.defineProperty(headers, 'getAll', {
      value: (name: string) =>
        name.toLowerCase() === 'set-cookie' ? [SESSION_COOKIE, expiringCookie] : [],
    })
    expect(headers.get('set-cookie')).toContain(', ') // the joined form we must avoid

    const upstream = {
      status: 200,
      statusText: 'OK',
      headers,
      body: new Response(JSON.stringify({})).body,
    } as unknown as Response
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(upstream)

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`),
      env,
      fetchImpl,
    )

    expect(responseSetCookies(response.headers)).toEqual([SESSION_COOKIE, expiringCookie])
  })

  it('passes backend error responses through with status, body and cookies intact', async () => {
    const errorBody = {
      error: { code: 'paper_not_found', message: 'Paper was not found.', details: {} },
    }
    const fetchImpl = vi
      .fn<typeof fetch>()
      .mockResolvedValue(
        jsonResponse(errorBody, {
          status: 404,
          headers: upstreamWithCookies(SESSION_COOKIE),
        }),
      )

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers/missing`),
      env,
      fetchImpl,
    )

    expect(response.status).toBe(404)
    await expect(response.json()).resolves.toEqual(errorBody)
    expect(responseSetCookies(response.headers)).toEqual([SESSION_COOKIE])
    expect(response.headers.get('cache-control')).toBe('no-store')
  })

  it('never caches session-related responses, even when the backend allows caching', async () => {
    const headers = new Headers({
      'Content-Type': 'application/json',
      'Cache-Control': 'public, max-age=3600',
    })
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}, { headers }))

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`),
      env,
      fetchImpl,
    )

    expect(response.headers.get('cache-control')).toBe('no-store')
    expect(response.headers.get('vary')).toContain('Cookie')
  })

  it('returns a graceful 502 JSON error when the backend is unreachable', async () => {
    const fetchImpl = vi
      .fn<typeof fetch>()
      .mockRejectedValue(new TypeError('fetch failed'))

    const response = await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/library/papers`),
      env,
      fetchImpl,
    )

    expect(response.status).toBe(502)
    expect(response.headers.get('cache-control')).toBe('no-store')
    await expect(response.json()).resolves.toEqual({
      error: { code: 'bad_gateway', message: 'Could not reach the Trail API.' },
    })
  })

  it('fails closed with 500 when TRAIL_API_ORIGIN is missing or invalid', async () => {
    for (const badEnv of [{}, { TRAIL_API_ORIGIN: '   ' }, { TRAIL_API_ORIGIN: 'not a url' }, { TRAIL_API_ORIGIN: 'ftp://backend.test' }]) {
      const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}))
      const response = await handleApiProxy(
        new Request(`${PAGES_ORIGIN}/api/v1/library/papers`),
        badEnv,
        fetchImpl,
      )
      expect(response.status).toBe(500)
      expect(response.headers.get('cache-control')).toBe('no-store')
      await expect(response.json()).resolves.toMatchObject({
        error: { code: 'proxy_not_configured' },
      })
      expect(fetchImpl).not.toHaveBeenCalled()
    }
  })

  it('honours only the origin of TRAIL_API_ORIGIN, discarding any path or query in it', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}))

    await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api/v1/health`),
      { TRAIL_API_ORIGIN: `${BACKEND_ORIGIN}/some/prefix?ignored=1` },
      fetchImpl,
    )

    const { url } = capturedCall(fetchImpl)
    expect(url).toBe(`${BACKEND_ORIGIN}/api/v1/health`)
  })

  it('never proxies to an arbitrary upstream from query, headers, params or path tricks', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}))

    vi.stubGlobal('fetch', fetchImpl)
    try {
      await onRequest({
        request: new Request(
          `${PAGES_ORIGIN}/api/v1/library/papers?next=https://evil.example/steal`,
          { headers: { 'X-Target-URL': 'https://evil.example', 'X-Upstream': 'evil.example' } },
        ),
        env,
        params: { path: ['https://evil.example'] },
      })
    } finally {
      vi.unstubAllGlobals()
    }
    expect(new URL(capturedCall(fetchImpl).url).host).toBe(new URL(BACKEND_ORIGIN).host)

    const fetchImpl2 = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}))
    await handleApiProxy(
      new Request(`${PAGES_ORIGIN}/api//evil.example/library/papers`),
      env,
      fetchImpl2,
    )
    expect(new URL(capturedCall(fetchImpl2).url).host).toBe(new URL(BACKEND_ORIGIN).host)
  })

  it('does not proxy non-API paths (static assets and React routes bypass the Function)', async () => {
    for (const path of ['/', '/library', '/library/p-1', '/discover', '/assets/index-abc.js', '/favicon.svg']) {
      const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}))
      const response = await handleApiProxy(new Request(`${PAGES_ORIGIN}${path}`), env, fetchImpl)
      expect(response.status).toBe(404)
      expect(fetchImpl).not.toHaveBeenCalled()
    }
  })

  it('exports a Pages Function onRequest handler that proxies via handleApiProxy', async () => {
    const fetchImpl = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({ status: 'ok' }))
    vi.stubGlobal('fetch', fetchImpl)
    try {
      const response = await onRequest({
        request: new Request(`${PAGES_ORIGIN}/api/v1/health`),
        env,
      })
      expect(response.status).toBe(200)
      await expect(response.json()).resolves.toEqual({ status: 'ok' })
      expect(capturedCall(fetchImpl).url).toBe(`${BACKEND_ORIGIN}/api/v1/health`)
    } finally {
      vi.unstubAllGlobals()
    }
  })
})

describe('_routes.json', () => {
  // import.meta.url is not a file: URL under the jsdom test environment, so
  // resolve the file from the working directory instead (vitest runs from
  // frontend/, and the repo-root layout is covered too).
  function loadRoutesJson(): { version: number; include: string[]; exclude: string[] } {
    const candidates = [
      join(process.cwd(), 'public', '_routes.json'),
      join(process.cwd(), 'frontend', 'public', '_routes.json'),
    ]
    for (const candidate of candidates) {
      if (existsSync(candidate)) {
        return JSON.parse(readFileSync(candidate, 'utf8'))
      }
    }
    throw new Error(`_routes.json not found in any of: ${candidates.join(', ')}`)
  }

  const routes = loadRoutesJson()

  function invokesFunction(path: string): boolean {
    return routes.include.some((pattern) =>
      pattern.endsWith('/*') ? path.startsWith(pattern.slice(0, -1)) : path === pattern,
    )
  }

  it('invokes the Pages Function only for /api/*', () => {
    expect(routes.version).toBe(1)
    expect(routes.include).toEqual(['/api/*'])
    expect(routes.exclude).toEqual([])
  })

  it('matches API calls but not static assets or React routes', () => {
    expect(invokesFunction('/api/v1/library/papers')).toBe(true)
    expect(invokesFunction('/api/v1/health')).toBe(true)
    expect(invokesFunction('/api/v1/answers/abc')).toBe(true)

    for (const path of ['/', '/library', '/library/p-1', '/discover', '/assets/index-abc.js', '/favicon.svg', '/icons.svg']) {
      expect(invokesFunction(path)).toBe(false)
    }
  })
})
