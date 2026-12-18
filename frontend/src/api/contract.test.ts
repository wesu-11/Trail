/**
 * Contract tests against the backend OpenAPI schema.
 *
 * `contracts/backendSchemas.ts` is a snapshot of
 * `app.openapi()['components']['schemas']` from the Trail backend FastAPI app
 * (branch `feature/backend`). It is the source of truth for this frontend:
 * regenerate it whenever the backend contract changes, from the backend repo:
 *
 *   cd backend
 *   ENVIRONMENT=test ALLOW_SQLITE=true python - <<'PY'
 *   import json
 *   from app.main import create_app
 *   schemas = create_app().openapi()["components"]["schemas"]
 *   print("export const backendSchemas = " + json.dumps(schemas, indent=2) + " as const")
 *   PY
 *
 * The `expectTypeOf` assertions are compile-time and checked by `tsc -b`: they
 * derive TypeScript types from the schema (including optionality, nullability
 * and value types), so drift in either direction fails the typecheck. The
 * runtime assertions validate real mock-client responses against the schema.
 */
import Ajv from 'ajv'
import { describe, expect, expectTypeOf, it } from 'vitest'
import { backendSchemas } from './contracts/backendSchemas'
import { ApiError } from './errors'
import { createFakeApi } from '../test/fakeApi'
import type {
  AddPaperRequest,
  AddPaperResponse,
  ApiErrorEnvelope,
  AskRequest,
  AskResponse,
  Citation,
  DiscoveryItem,
  DiscoveryResponse,
  DocumentInfo,
  HealthResponse,
  IngestionJobInfo,
  LibraryItem,
  LibraryResponse,
  PaperDetail,
  SearchRequest,
  SearchResponse,
  SearchResult,
} from './types'

// ---------------------------------------------------------------------------
// Type-level: derive TS types from the OpenAPI JSON Schema and compare.
// ---------------------------------------------------------------------------

type Schemas = typeof backendSchemas
type SchemaName = keyof Schemas

type Simplify<T> = { [K in keyof T]: T[K] } & {}

type SimpleType<T> = T extends 'string'
  ? string
  : T extends 'integer' | 'number'
    ? number
    : T extends 'boolean'
      ? boolean
      : T extends 'null'
        ? null
        : unknown

type RefToTs<Ref extends string, Root> = Ref extends `#/components/schemas/${infer Name}`
  ? Name extends keyof Root
    ? JsonSchemaToTs<Root[Name], Root>
    : never
  : never

type ObjectFromProperties<Properties, Required extends string, Root> = Simplify<
  {
    -readonly [K in keyof Properties as K extends Required ? K : never]: JsonSchemaToTs<
      Properties[K],
      Root
    >
  } & {
    -readonly [K in keyof Properties as K extends Required ? never : K]?: JsonSchemaToTs<
      Properties[K],
      Root
    >
  }
>

type JsonSchemaToTs<S, Root> = S extends { $ref: infer Ref extends string }
  ? RefToTs<Ref, Root>
  : S extends { anyOf: infer Any extends readonly unknown[] }
    ? JsonSchemaToTs<Any[number], Root>
    : S extends { enum: infer Values extends readonly unknown[] }
      ? Values[number]
      : S extends { type: 'array'; items: infer Items }
        ? JsonSchemaToTs<Items, Root>[]
        : S extends { type: 'object'; additionalProperties: infer Additional }
          ? Record<string, JsonSchemaToTs<Additional, Root>>
          : S extends { type: 'object'; properties: infer Properties }
            ? ObjectFromProperties<
                Properties,
                S extends { required: infer Required extends readonly string[] }
                  ? Required[number]
                  : never,
                Root
              >
            : S extends { type: readonly (infer Kind)[] }
              ? SimpleType<Kind>
              : S extends { type: infer Kind }
                ? SimpleType<Kind>
                : unknown

type SchemaObject<Name extends SchemaName> = JsonSchemaToTs<Schemas[Name], Schemas>

// ---------------------------------------------------------------------------
// Runtime: validate mock responses against the same schema.
// ---------------------------------------------------------------------------

const ajv = new Ajv({ strict: false, allErrors: true, validateFormats: false })

function validate(schemaName: SchemaName, value: unknown): void {
  const validator = ajv.compile({
    $ref: `#/components/schemas/${schemaName}`,
    components: { schemas: backendSchemas },
  })
  const valid = validator(value)
  expect(valid, `${schemaName}: ${ajv.errorsText(validator.errors, { separator: '\n' })}`).toBe(true)
}

function schemaProperties(schemaName: SchemaName): Record<string, unknown> {
  const schema = backendSchemas[schemaName] as unknown as {
    properties?: Record<string, unknown>
  }
  return schema.properties ?? {}
}

/** Pydantic omits unknown fields; the frontend must not invent any either. */
function expectOnlySchemaKeys(schemaName: SchemaName, value: object): void {
  const allowed = new Set(Object.keys(schemaProperties(schemaName)))
  const extra = Object.keys(value).filter((key) => !allowed.has(key))
  expect(extra, `${schemaName} has fields the backend never returns`).toEqual([])
}

function fastClient() {
  return createFakeApi({
    latency: { health: 0, discovery: 0, add: 0, library: 0, paper: 0, search: 0, ask: 0 },
  })
}

describe('backend OpenAPI contract: TypeScript types', () => {
  it('mirrors the schema shape, including optionality and nullability', () => {
    expectTypeOf<HealthResponse>().toEqualTypeOf<SchemaObject<'HealthResponse'>>()
    expectTypeOf<DiscoveryItem>().toEqualTypeOf<SchemaObject<'DiscoveryPaperOut'>>()
    expectTypeOf<DiscoveryResponse>().toEqualTypeOf<SchemaObject<'DiscoveryResponse'>>()
    expectTypeOf<AddPaperRequest>().toEqualTypeOf<SchemaObject<'AddPaperRequest'>>()
    expectTypeOf<AddPaperResponse>().toEqualTypeOf<SchemaObject<'AddPaperResponse'>>()
    expectTypeOf<LibraryItem>().toEqualTypeOf<SchemaObject<'PaperSummary'>>()
    expectTypeOf<LibraryResponse>().toEqualTypeOf<SchemaObject<'PaperListResponse'>>()
    expectTypeOf<IngestionJobInfo>().toEqualTypeOf<SchemaObject<'IngestionJobInfo'>>()
    expectTypeOf<DocumentInfo>().toEqualTypeOf<SchemaObject<'DocumentInfo'>>()
    expectTypeOf<PaperDetail>().toEqualTypeOf<SchemaObject<'PaperDetail'>>()
    expectTypeOf<SearchRequest>().toEqualTypeOf<SchemaObject<'SearchRequest'>>()
    expectTypeOf<SearchResult>().toEqualTypeOf<SchemaObject<'SearchResult'>>()
    expectTypeOf<SearchResponse>().toEqualTypeOf<SchemaObject<'SearchResponse'>>()
    expectTypeOf<AskRequest>().toEqualTypeOf<SchemaObject<'AskRequest'>>()
    expectTypeOf<Citation>().toEqualTypeOf<SchemaObject<'AskCitation'>>()
    expectTypeOf<AskResponse>().toEqualTypeOf<SchemaObject<'AskResponse'>>()
    expectTypeOf<ApiErrorEnvelope>().toEqualTypeOf<SchemaObject<'ErrorResponse'>>()
    expectTypeOf<ApiErrorEnvelope['error']>().toEqualTypeOf<SchemaObject<'ErrorDetail'>>()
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

describe('backend OpenAPI contract: wire formats and nesting', () => {
  const isDate = (value: string) => /^\d{4}-\d{2}-\d{2}$/.test(value)
  const isDateTime = (value: string) =>
    /^\d{4}-\d{2}-\d{2}T/.test(value) && !Number.isNaN(Date.parse(value))

  it('returns date-only publication dates and date-time processing timestamps', async () => {
    const api = fastClient()

    const discovery = await api.discovery({ q: 'attention' })
    const published = discovery.items.find((item) => item.published != null)?.published
    expect(published).toBeDefined()
    expect(isDate(published as string)).toBe(true)

    const { paper_id } = await api.addLibraryPaper('1706.03762')
    const detail = await api.getPaper(paper_id)
    expect(isDate(detail.published_at as string)).toBe(true)
    expect(isDateTime(detail.added_at as string)).toBe(true)
    expect(isDateTime(detail.document?.extracted_at as string)).toBe(true)
    // A ready paper has no in-flight processing timestamp.
    expect(detail.processing_started_at).toBeNull()
  })

  it('nests document metadata and returns references on the detail response', async () => {
    const api = fastClient()
    const added = await api.addLibraryPaper('1706.03762')
    const detail = await api.getPaper(added.paper_id)

    expect(detail.document?.document_id).toBe(added.document_id)
    expect(detail.document?.page_count).toBeGreaterThan(0)
    expect(detail.document?.content_hash).toMatch(/^[0-9a-f]{64}$/)
    expect(detail.references).toBeInstanceOf(Array)
    expect(detail.references?.length).toBeGreaterThan(0)

    // Fields from the pre-contract paper detail shape must never reappear.
    for (const legacy of [
      'document_id',
      'document_status',
      'page_count',
      'sections',
      'references_count',
      'processing_time_ms',
      'url',
      'published',
    ]) {
      expect(detail).not.toHaveProperty(legacy)
    }
  })
})
