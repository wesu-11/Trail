# Trail Frontend

React + TypeScript + Vite single-page client for [Trail](../README.md): arXiv discovery, a personal paper library, paper details (abstract, document metadata, references), in-paper search, and single-paper Q&A with clickable citations.

## Quick start

```bash
npm install
npm run dev        # http://localhost:5173
```

Other scripts:

| Command | Purpose |
|---|---|
| `npm run dev` | Start the dev server |
| `npm run build` | Type-check (`tsc -b`) and production build |
| `npm run typecheck` | TypeScript project check only |
| `npm run lint` | oxlint |
| `npm test` | Run the Vitest suite once |
| `npm run test:watch` | Vitest in watch mode |

## Mock vs. real backend

The backend is developed separately, so the app ships with a **mock API client** that implements the contracts in `docs/architecture/system-design.md` §7 and the backend OpenAPI schema (shapes, status codes, error envelope, idempotent adds, 409-while-processing, 422-not-ready, insufficient-evidence answers). The backend schema snapshot lives in `src/api/contracts/backendSchemas.json`; `src/api/contract.test.ts` fails if the TypeScript types or mock responses drift from it.

Switching modes:

1. **Header toggle** — the "Mock API / Real API" control in the header switches at runtime and persists to `localStorage` (`trail.api.mode`).
2. **Environment** — set in `.env` / `.env.local` (see `.env.example`):
   - `VITE_API_MODE=mock|real` — startup mode (default `mock`)
   - `VITE_API_BASE_URL=http://localhost:8000` — backend origin for real mode

All requests go through the `TrailApi` interface (`src/api/client.ts`). Components never import an implementation directly, so pointing at the real backend is configuration, not code:

- `src/api/httpClient.ts` — real HTTP client (`/api/v1/...` paths exactly as documented)
- `src/api/mock/` — in-memory demo corpus and behaviors. Discovery runs a real
  scoring search (tokenized, acronym expansion such as RAG → retrieval augmented
  generation, weighted title/abstract/author matching) over a demo corpus of
  real arXiv records, so arbitrary topics resolve offline. Discover labels mock
  results as a demo corpus to distinguish them from live arXiv results.
- `src/api/types.ts` — the single place contract types live, aligned field-for-field with the backend OpenAPI schema
- `src/api/contracts/` + `src/api/contract.test.ts` — backend schema snapshot and the contract tests that guard it

## Mock demo triggers

The mock client is deterministic. Useful things to try:

- Add **any** paper from discovery — processing takes ~2s with a live elapsed-time indicator
- **Sequence to Sequence Learning (1409.0473)** fails its first add (simulated bad PDF); retry succeeds
- Ask *"What does the table show?"* → insufficient-evidence state
- Ask a question containing **caveat** → partial answer with warnings
- Ask a question containing **outage** → simulated 502 provider failure
- A question with no word overlap with the paper → insufficient evidence

## Structure

```text
src/
├── api/            # Contract types, errors, TrailApi interface, http/mock clients, mode switch
├── components/     # Layout, shared state blocks (error/empty/skeleton), AnswerView (citations)
│   └── paper/      # Overview (abstract/details), References, Search, Ask panels
├── lib/            # Styles, query client, formatting helpers
├── pages/          # Discover, Library, Paper detail, 404
├── routes.tsx      # Route table
└── test/           # Vitest setup + render helpers
```

## States

Every data surface handles: **loading** (skeletons + elapsed-time timers for synchronous ingestion/answering), **error** (code-aware banner + retry), **empty**, and **insufficient-evidence / partial** answers with verification badges and an evidence panel.
