# Operations

## Configuration

Every setting is an environment variable with the `KB_` prefix. `.env.example` lists them. The important switches:

| Variable | Safe local value | Production |
| --- | --- | --- |
| `KB_ENVIRONMENT` | `development` | `production` |
| `KB_METADATA_BACKEND` | `postgres` | `postgres` |
| `KB_POSTGRES_URL` | `postgresql://xeny:xeny_local@127.0.0.1:5432/xeny_kb` | your PostgreSQL URI |
| `KB_VECTOR_BACKEND` | `postgres` | `postgres` |
| `KB_OBJECT_STORE` | `local` | `local` |
| `KB_INGEST_BACKEND` | `inline` | `redis` |
| `KB_REDIS_URL` | `redis://127.0.0.1:6379/0` (`docker compose up -d`) | your Redis URI |
| `KB_EMBEDDING_DIMENSIONS` | `1024` for `text-embedding-3-*` | `1024` |
| `KB_DEFAULT_EMBEDDING_MODEL` | `text-embedding-3-small` when `KB_OPENROUTER_API_KEY` is set, otherwise `local-hash` | `text-embedding-3-small` or another registry model |
| `KB_OPENROUTER_API_KEY` | your OpenRouter key, or empty | secret store |
| `KB_DEFAULT_TIMEOUT_MS` | `15000` while embeddings leave the machine | `350` on the voice path |

Production startup fails if any of the local-only values above are still set, and if `KB_SEED_API_KEYS` is set. Create keys with `python -m api.bootstrap`.

## Schema

On startup the service creates schema `xeny_kb` in PostgreSQL. The ledger tables match the Mongo collections: `organizations`, `api_keys`, `corpora`, `documents`, `chunks`, `ingest_jobs`, `agent_bindings`, `usage_events`, `idempotency_records`, and `upload_grants`. Vectors stay in `kb_chunks`. There is no separate migration command. Start the containers with `docker compose up -d` before `python main.py`.

## Processes

- API: `python main.py`. Logs are written to `logs/xeny-kb.log` and to the terminal.
- Worker: `python -m ingestion.worker` with `KB_REDIS_URL` set and `KB_INGEST_BACKEND=redis`. Failed crashes are pushed to the Redis list `xeny:kb:ingest:dlq`. Business failures (`parse_failed`, `insufficient_credits`, `no_extractable_text`) are stored on the job and are not retried forever. Transient embedding errors retry up to `KB_INGEST_MAX_ATTEMPTS`.

## Credits

`usage_events` is unique on `(request_id, meter)`. A retried ingest job does not debit twice. Retrieve uses the response `requestId`, and an `Idempotency-Key` on retrieve returns the stored payload instead of charging again.

Uploads are rejected with HTTP 402 when the balance is already zero. Retrieve degrades instead. OCR pages are counted against `ocr_page_cap` per calendar month.

The four rates (`KB_CREDIT_PER_INGESTED_PAGE`, `KB_CREDIT_PER_OCR_PAGE`, `KB_CREDIT_PER_RETRIEVE`, `KB_CREDIT_PER_GB_STORED`) are placeholders.

## Data deletion

`DELETE /v1/documents/{id}` removes the database row, chunk rows, vector points for that document, and the stored object before it returns. That is the 60-second deletion path: it finishes inside the request.

## Regions

`KB_REGION` is stored on the organisation (default `ap-south-1`). The service does not itself route across regions. Run a separate stack in Mumbai and in UAE North, with the embedding endpoint in the same region, so document bytes and vectors stay in-region.

## Local PostgreSQL

PostgreSQL and Redis are services in `docker-compose.yml`. PostgreSQL listens on `127.0.0.1:5432`, database `xeny_kb`, user `xeny`. Vectors live in `xeny_kb.kb_chunks`. Dense search is an in-process cosine scan filtered by organisation and corpus. BM25 still reads chunk text from the ledger.

`python -m retrieval.evaluate` prints recall@5 for a six-question fixture using BM25 and the hash embedder. It is a smoke check, not the multilingual golden set. The P0 gate still needs a labeled set of at least 100 questions, including Arabic and Hindi, run against the pinned production model.

## Logging

Logs are JSON when `KB_LOG_JSON=true`. Each request gets `X-Request-Id`. Query text is not logged. PII detection logs the flag names (`aadhaar`, `pan`, `emirates_id`, `payment_card`) and the document id.
