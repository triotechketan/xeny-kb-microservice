# Xeny Knowledge Base

Hosted retrieval microservice for Xeny. It ingests documents, pins each corpus to an embedding model, and returns ranked passages with citations. The calling voice or chat brain writes the answer. This service does not.

The HTTP contract follows section 8 of the Classic RAG architecture pack: corpora, documents, jobs, hybrid retrieve, agent bindings, and usage. The same routes are available at `/v1/...` and, through a gateway rewrite, at `/api/v1/kb/...`.

## Pipelines

Ingestion is asynchronous. A client receives `202 Accepted` and a `jobId` immediately. A worker then parses the file, sends only low-text pages to OCR, chunks the text, embeds it with the corpus pin, and upserts vectors.

Retrieval is synchronous. Dense search and BM25 run in parallel. Reciprocal rank fusion merges them. There is no cross-encoder re-ranker. The default client deadline is 350 ms. If that deadline is missed, or the embedding provider fails, `POST /v1/retrieve` still returns `200` with `degraded: true` and no passages, so a live call can fall back to the agent's sticky preamble.

Every query is filtered by the organisation on the API key. A caller cannot supply a different `orgId`.

## Prerequisites

- Python 3.11 or newer
- Docker Desktop, with the Docker engine running (PostgreSQL and Redis come from `docker-compose.yml`)
- Git
- Node.js 20 or newer, only for the tester page in `widget/`

Optional: an [OpenRouter](https://openrouter.ai) API key if you want real embeddings. Leave `KB_OPENROUTER_API_KEY` empty to use the offline `local-hash` embedder.

## Installation

Clone the repository and install it into a virtual environment from the repo root.

```powershell
git clone https://github.com/triotechketan/xeny-kb-microservice.git
cd xeny-kb-microservice
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
copy .env.example .env
```

On macOS or Linux, use `python3 -m venv .venv`, `source .venv/bin/activate`, `pip install -e ".[dev]"`, and `cp .env.example .env`.

Start Redis and PostgreSQL, then the API. PostgreSQL listens on `127.0.0.1:5432` (database `xeny_kb`, user `xeny`). Redis listens on `127.0.0.1:6379`. Uploaded files stay on disk under `data/`. Ingestion runs inside the API process.

```powershell
docker compose up -d
.\.venv\Scripts\python.exe main.py
```

The API listens on `http://localhost:8000`. Development seeds the API key `xeny_dev_local` on organisation `org_dev` with a credit balance. With `KB_OPENROUTER_API_KEY` set, new corpora pin `text-embedding-3-small` and the vectors are requested from OpenRouter as `openai/text-embedding-3-small`. Leave the key empty to stay on the offline `local-hash` embedder. Corpora, jobs, the credit ledger, and vectors are written to the `xeny_kb` database. Production refuses to start on `local-hash`.

Confirm it is up:

```powershell
curl.exe -s http://localhost:8000/health
```

The tester page is a separate Next.js app in [widget](widget/README.md). It uses shadcn/ui. The API on port 8000 does not serve that page. `GET /widget` is not a route. With the API already running:

```powershell
cd widget
npm install
npm run dev
```

Open `http://localhost:3000`. The key field starts as `xeny_dev_local`. The page stores the key and corpus id in the browser and proxies `/health`, `/ready`, and `/v1` to the API. Set `KB_API_ORIGIN` when the API is not on `http://127.0.0.1:8000`.

Install the Python SDK from this repo when you want the client in the same environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e sdk/python
```

Create a corpus:

```powershell
curl.exe -s -X POST http://localhost:8000/v1/corpora ^
  -H "X-API-Key: xeny_dev_local" ^
  -H "Idempotency-Key: corpus-1" ^
  -H "Content-Type: application/json" ^
  -d "{\"name\":\"Enterprise SLA\"}"
```

Upload a text file to the returned corpus id, then poll `GET /v1/jobs/{jobId}` until `state` is `ready`. Retrieve with:

```powershell
curl.exe -s -X POST http://localhost:8000/v1/retrieve ^
  -H "X-API-Key: xeny_dev_local" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"What happens when uptime falls below 99.9%?\",\"corpusId\":\"crp_...\",\"timeoutMs\":350}"
```

Interactive docs: `http://localhost:8000/docs`. The OpenAPI document is `http://localhost:8000/openapi.json`.

To exercise every route in Postman, import [postman/Xeny-KB.postman_collection.json](postman/Xeny-KB.postman_collection.json). The collection talks to `http://localhost:8000` with `xeny_dev_local` and saves the corpus, document, and job ids as it goes. Run the folder from top to bottom with the service already started. The contract write-up is [docs/api-contracts.md](docs/api-contracts.md).

`.\.venv\Scripts\python.exe -m pytest` runs the contract, tenant-isolation, billing, and fail-open tests.

## Stack

| Concern | v1 choice |
| --- | --- |
| API | Python, FastAPI, Pydantic v2 |
| Metadata and credit ledger | PostgreSQL in Docker, database `xeny_kb`, schema `xeny_kb`, port 5432. Tests use an in-memory store. |
| Vectors | The same PostgreSQL database, table `kb_chunks`, with an in-process cosine scan. |
| Objects | Local disk under `data/` |
| Queue | In-process ingest. Redis is a separate container on `127.0.0.1:6379` and caches query embeddings. |
| Embeddings | `text-embedding-3-small` via OpenRouter at 1024 dimensions when `KB_OPENROUTER_API_KEY` is set. `local-hash` is the offline pin. |
| Parsing | PDF, DOCX, HTML, TXT. PyMuPDF when installed, pypdf otherwise. OCR only when a page is below the text-density gate. |

`KB_VECTOR_BACKEND=postgres` is the local default. See [docs/adr/0002-vector-backend.md](docs/adr/0002-vector-backend.md).

## SDKs

Two thin clients sit on the same paths. They are hand-written against this service's OpenAPI document, with a test that fails if those paths drift. Generated Speakeasy or Stainless clients can replace them later without changing the HTTP contract.

Install the Python client from this repo with `pip install -e sdk/python`. Package name `xeny-kb`:

```python
from xeny.kb import XenyKB, should_retrieve, wrap_evidence

with XenyKB("http://localhost:8000", "xeny_dev_local") as kb:
    if should_retrieve(transcript):
        found = kb.retrieve_or_fallback(query=transcript, corpus_id=corpus_id, timeout_ms=350)
        evidence = wrap_evidence(found["results"], max_tokens=1200)
```

`retrieve_or_fallback` never raises for timeouts, transport errors, or HTTP failures. The voice adapter appends `evidence` under the token cap, or nothing when retrieval degrades.

TypeScript package `@xeny/kb-sdk` exports `XenyKB`, `shouldRetrieve`, `wrapEvidence`, and `verifyWebhook` from `sdk/typescript/src/index.ts`.

## API

Write calls require `Idempotency-Key`. Retrieve bills one credit on success and zero credits when it degrades. A zero balance rejects new uploads with `402 insufficient_credits` and degrades retrieve instead of failing the call.

| Method | Path | Scope |
| --- | --- | --- |
| GET | `/health` | public |
| GET | `/ready` | public |
| POST | `/v1/corpora` | `kb:write` |
| POST | `/v1/corpora/{id}/documents` | `kb:write` |
| GET | `/v1/jobs/{jobId}` | `kb:read` |
| DELETE | `/v1/documents/{id}` | `kb:write` |
| POST | `/v1/retrieve` | `kb:retrieve` |
| POST | `/v1/agents/{agentId}/bindings` | `kb:write` |
| GET | `/v1/usage` | `kb:read` |

Errors use `application/problem+json` with a stable `code` such as `corpus_not_found`, `insufficient_credits`, `embedding_version_mismatch`, or `rate_limited`.

Details: [docs/api-contracts.md](docs/api-contracts.md), [docs/architecture.md](docs/architecture.md), [docs/operations.md](docs/operations.md).

## Production notes

`KB_ENVIRONMENT=production` refuses the memory vector backend, the local object store, inline ingestion, seeded API keys, and `local-hash`. Issue keys with:

```powershell
python -m api.bootstrap --org-id org_acme --name "Acme" --credits 10000
```

The raw key is printed once. Only its SHA-256 is stored.

Credit amounts in the sample config are placeholders. Finance still has to set the ingest, OCR, retrieve, and storage list prices.

## Layout

```
main.py             starts the API
src/ingestion       parse, jobs, and the ingest pipeline
src/chunking        page-aware chunks
src/embeddings      model pin, OpenRouter, query cache
src/vectordb        chunk vectors
src/db              PostgreSQL ledger and vector table
src/retrieval       cosine plus BM25, fused with RRF
src/prompts         evidence wrapper for the caller's model
src/llm             chat messages for that model; no model call is made here
src/api             routes, auth, and the FastAPI app
src/utils           config, metadata, billing, object storage
logs/               xeny-kb.log written at startup
tests/              contract and isolation tests
sdk/                Python and TypeScript clients
postman/            collection for every route
widget/             Next.js tester page (shadcn/ui), served on port 3000
```
