# Trail Frontend

React + TypeScript + Vite single-page client for [Trail](../README.md): arXiv discovery, a personal paper library, paper details (abstract, document metadata, references), in-paper search, and single-paper Q&A with clickable citations.

## Quick start

```bash
npm install
npm run dev        # http://localhost:5173
```

The app talks to the Trail backend over HTTP. Point it at the backend with `VITE_API_BASE_URL` (see `.env.example`); it defaults to `http://localhost:8000`. Start the backend first (see the [root README](../README.md)).

Other scripts:

| Command | Purpose |
|---|---|
| `npm run dev` | Start the dev server |
| `npm run build` | Type-check (`tsc -b`) and production build |
| `npm run typecheck` | TypeScript project check only |
| `npm run lint` | oxlint |
| `npm test` | Run the Vitest suite once |
| `npm run test:watch` | Vitest in watch mode |

## API client

All requests go through the `TrailApi` interface (`src/api/client.ts`). The application implementation is `createHttpClient()` (`src/api/httpClient.ts`), which calls the backend's `/api/v1/...` endpoints with `credentials: 'include'` so the backend's HttpOnly anonymous-session cookie scopes the library to this browser session. On open, the app makes one lightweight library call to establish that session; there is no login. Each library/paper row has a **Delete** button with inline confirmation, backed by `DELETE /api/v1/library/papers/{paper_id}`. Backend error envelopes surface as `ApiError`; the UI shows retryable error banners and never falls back to fixture data.

- `src/api/types.ts` — contract types, aligned field-for-field with the backend OpenAPI schema
- `src/api/contracts/` + `src/api/contract.test.ts` — backend schema snapshot and the contract tests that guard it
- `src/test/fakeApi.ts` + `src/test/fixtures.ts` — deterministic in-memory `TrailApi` double and fixtures, used only by tests

## Structure

```text
src/
├── api/            # Contract types, errors, TrailApi interface, HTTP client
├── components/     # Layout, shared state blocks (error/empty/skeleton), AnswerView (citations)
│   └── paper/      # Overview (abstract/details), References, Search, Ask panels
├── lib/            # Styles, query client, formatting helpers
├── pages/          # Discover, Library, Paper detail, 404
├── routes.tsx      # Route table
└── test/           # Vitest setup, render helpers, fake API and fixtures
```

## States

Every data surface handles: **loading** (skeletons + elapsed-time timers for synchronous ingestion/answering), **error** (code-aware banner + retry), **empty**, and **insufficient-evidence / partial** answers with verification badges and an evidence panel.
