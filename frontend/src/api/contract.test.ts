/**
 * Contract tests against the backend OpenAPI schema.
 *
 * `contracts/backendSchemas.json` is a snapshot of
 * `app.openapi()['components']['schemas']` from the Trail backend FastAPI app
 * (branch `feature/backend`). It is the source of truth for this frontend:
 * regenerate it whenever the backend contract changes, from the backend repo:
 *
 *   cd backend
 *   ENVIRONMENT=test ALLOW_SQLITE=true python - <<'PY'
 *   import json
 *   from app.main import create_app
 *   schemas = create_app().openapi()["components"]["schemas"]
 *   print(json.dumps(schemas, indent=2, sort_keys=True))
 *   PY
 *
 * The `expectTypeOf` assertions are compile-time and checked by `tsc -b`; the
 * runtime assertions validate real mock-client responses against the schema.
 */
import Ajv from 'ajv'
import { describe, expect, expectTypeOf, it } from 'vitest'
import backendSchemas from './contracts/backendSchemas.json'
import { ApiError } from './errors'
import { createMockClient } from './mock/mockClient'
import type {
  AddPaperRequest,
  AddPaperResponse,
  ApiErrorEnvelope,
  AskRequest,
  AskResponse,
  Citation,
  DiscoveryItem,
  DocumentInfo,
  HealthResponse,
  LibraryItem,
  PaperDetail,
  SearchRequest,
  SearchResult,
} from './types'

const ajv = new Ajv({ strict: false, allErrors: true, validateFormats: false })

type SchemaName = keyof typeof backendSchemas

function validate(schemaName: SchemaName, value: unknown): void {
  const validator = ajv.compile({
    $ref: `#/components/schemas/${schemaName}`,
    components: { schemas: backendSchemas },
  })
  const valid = validator(value)
  expect(valid, `${schemaName}: ${ajv.errorsText(validator.errors, { separator: '\n' })}`).toBe(true)
}

function schemaProperties(schemaName: SchemaName): Record<string, unknown> {
  return (backendSchemas[schemaName] as { properties: Record<string, unknown> }).properties
}

/** Pydantic omits unknown fields; the frontend must not invent any either. */
function expectOnlySchemaKeys(schemaName: SchemaName, value: object): void {
  const allowed = new Set(Object.keys(schemaProperties(schemaName)))
  const extra = Object.keys(value).filter((key) => !allowed.has(key))
  expect(extra, `${schemaName} has fields the backend never returns`).toEqual([])
}

function fastClient() {
  return createMockClient({
    latency: { health: 0, discovery: 0, add: 0, library: 0, paper: 0, search: 0, ask: 0 },
  })
}

describe('backend OpenAPI contract: TypeScript types', () => {
  it('mirrors the schema property names exactly', () => {
    expectTypeOf<keyof HealthResponse>().toEqualTypeOf<
      keyof typeof backendSchemas.HealthResponse.properties
    >()
    expectTypeOf<keyof DiscoveryItem>().toEqualTypeOf<
      keyof typeof backendSchemas.DiscoveryPaperOut.properties
    >()
    expectTypeOf<keyof AddPaperRequest>().toEqualTypeOf<
      keyof typeof backendSchemas.AddPaperRequest.properties
    >()
    expectTypeOf<keyof AddPaperResponse>().toEqualTypeOf<
      keyof typeof backendSchemas.AddPaperResponse.properties
    >()
    expectTypeOf<keyof LibraryItem>().toEqualTypeOf<
      keyof typeof backendSchemas.PaperSummary.properties
    >()
    expectTypeOf<keyof DocumentInfo>().toEqualTypeOf<
      keyof typeof backendSchemas.DocumentInfo.properties
    >()
    expectTypeOf<keyof PaperDetail>().toEqualTypeOf<
      keyof typeof backendSchemas.PaperDetail.properties
    >()
    expectTypeOf<keyof SearchRequest>().toEqualTypeOf<
      keyof typeof backendSchemas.SearchRequest.properties
    >()
    expectTypeOf<keyof SearchResult>().toEqualTypeOf<
      keyof typeof backendSchemas.SearchResult.properties
    >()
    expectTypeOf<keyof AskRequest>().toEqualTypeOf<keyof typeof backendSchemas.AskRequest.properties>()
    expectTypeOf<keyof Citation>().toEqualTypeOf<
      keyof typeof backendSchemas.AskCitation.properties
    >()
    expectTypeOf<keyof AskResponse>().toEqualTypeOf<
      keyof typeof backendSchemas.AskResponse.properties
    >()
    expectTypeOf<keyof ApiErrorEnvelope>().toEqualTypeOf<
      keyof typeof backendSchemas.ErrorResponse.properties
    >()
    expectTypeOf<keyof ApiErrorEnvelope['error']>().toEqualTypeOf<
      keyof typeof backendSchemas.ErrorDetail.properties
    >()
  })
})

describe('backend OpenAPI contract: mock responses', () => {
  it('validates every mock response shape against the backend schema', async () => {
    const api = fastClient()

    validate('HealthResponse', await api.health())

    const discovery = await api.discovery({ q: 'attention' })
    validate('DiscoveryResponse', discovery)
    for (const item of discovery.items) {
      validate('DiscoveryPaperOut', item)
      expectOnlySchemaKeys('DiscoveryPaperOut', item)
    }

    const added = await api.addLibraryPaper('1706.03762')
    validate('AddPaperResponse', added)
    expectOnlySchemaKeys('AddPaperResponse', added)

    // 1409.0473 fails its first add in the mock, exercising the failed branch.
    const failed = await api.addLibraryPaper('1409.0473')
    expect(failed.status).toBe('failed')
    validate('AddPaperResponse', failed)

    const library = await api.listLibrary()
    validate('PaperListResponse', library)
    for (const item of library.items) {
      validate('PaperSummary', item)
      expectOnlySchemaKeys('PaperSummary', item)
    }

    const detail = await api.getPaper(added.paper_id)
    validate('PaperDetail', detail)
    expectOnlySchemaKeys('PaperDetail', detail)
    expect(detail.document).not.toBeNull()
    validate('DocumentInfo', detail.document)
    expectOnlySchemaKeys('DocumentInfo', detail.document as DocumentInfo)

    const search = await api.searchPaper({ paper_id: added.paper_id, query: 'attention' })
    validate('SearchResponse', search)
    for (const result of search.results) {
      validate('SearchResult', result)
      expectOnlySchemaKeys('SearchResult', result)
    }

    const answer = await api.ask({ paper_id: added.paper_id, question: 'What is attention?' })
    validate('AskResponse', answer)
    expectOnlySchemaKeys('AskResponse', answer)
    for (const citation of answer.citations) {
      validate('AskCitation', citation)
      expectOnlySchemaKeys('AskCitation', citation)
    }

    validate('AskResponse', await api.getAnswer(answer.answer_id))
  })

  it('keeps API errors in the backend error envelope', async () => {
    const api = fastClient()
    const error = await api.getPaper('missing-paper').catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(ApiError)

    const apiError = error as ApiError
    const envelope: ApiErrorEnvelope = {
      error: { code: apiError.code, message: apiError.message, details: apiError.details },
    }
    validate('ErrorResponse', envelope)
    expectOnlySchemaKeys('ErrorResponse', envelope)
    expectOnlySchemaKeys('ErrorDetail', envelope.error)
  })
})
