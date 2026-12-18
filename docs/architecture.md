# Architecture

The knowledge base is a separate process from the Xeny Node.js monolith. The monolith, and any external product, calls one HTTP contract. Heavy parsing never runs on the voice servers.

```
Third-party / Xeny backend
        |  X-API-Key, Idempotency-Key
        v
FastAPI  /v1                         (gateway rewrite from /api/v1/kb)
        |                         \
        | sync retrieve            \ async ingest (202 + job)
        v                           v
query embed + hybrid search      parse -> OCR gate -> chunk -> embed
        |                           |
        +--> dense ANN (vector port)
        +--> BM25 over chunk text
        |
        v
top 5 citations, usage event, credit debit
```

## What the service returns

Ranked chunk text, a hybrid score, and a citation (`filename`, `pageFrom`, `pageTo`). Synthesis stays in the voice model. The SDK wraps passages in `<retrieved_evidence>`. Any instruction text is supplied by the caller as `systemPrompt` and `rules` on retrieve.

## Tenant isolation

`orgId` is taken from the API key. Corpus, document, job, chunk, and vector queries all include that id. A key for organisation B receives `404 corpus_not_found` for organisation A's corpus id, including on retrieve. CI covers this in `tests/test_api.py`.

Every tenant shares the `kb_chunks` collection. Each query filters on `orgId` and `corpusId`.

## Embedding pin

A corpus stores `embeddingModel`, `embeddingVersion`, dimension, and vector namespace. Queries use that pin. Sending a different model on retrieve returns `409 embedding_version_mismatch`. Changing the pin is `POST /v1/corpora/{id}/reindex`, which re-embeds existing chunks and only then swaps the namespace.

## Hybrid search

1. Embed the query with the pinned model. Identical queries are cached for `KB_EMBEDDING_CACHE_TTL_SECONDS`.
2. In parallel, take the top dense neighbours and the top BM25 chunks. Both default to 5.
3. Fuse the two lists with reciprocal rank fusion (`k = 60`).
4. Drop hits under `minScore`, stop at `topK`, and stop when `maxContextTokens` is reached.
5. The reported `hybridScore` is a 0–1 blend of the normalised fusion rank and the leg scores.

BM25 reads chunk text from MongoDB. Dense search reads the vectors in `kb_chunks`. Atlas `$vectorSearch` is used only when `KB_MONGO_VECTOR_INDEX` is set.

## Ingestion

Accepted uploads persist a `pending` document and a `queued` job, then return `202`. The worker:

1. Loads bytes from object storage, or downloads `sourceUrl` after rejecting private and link-local addresses.
2. Extracts text per page. PDF uses PyMuPDF when that extra is installed, otherwise pypdf.
3. Pages under `KB_OCR_DENSITY_THRESHOLD` characters go to Tesseract, or to Azure Document Intelligence when that endpoint is configured and Tesseract is absent.
4. Recursive chunking targets 400–512 tokens with about 10% overlap. Chunks do not cross pages. A section heading is prefixed onto the chunks beneath it.
5. PII patterns (Aadhaar, PAN, Emirates ID, payment cards) are flagged on the document and written to the audit log. The corpus text is not redacted.
6. The credit balance and the monthly OCR cap are checked before vectors are committed. Usage rows are unique on `(requestId, meter)`.
7. On success the worker sends an HMAC-signed `document.ready` webhook. A failed webhook does not fail the document.

Inline files are capped (`KB_MAX_INLINE_BYTES`, default 20 MB). Larger files use `POST /v1/corpora/{id}/uploads`, which returns a one-time upload URL. The bytes are written under `data/objects`.

## Fail-open retrieve

`timeoutMs` defaults to 350. On deadline expiry the handler returns HTTP 200:

```json
{ "degraded": true, "degradeReason": "deadline", "results": [], "usage": { "billableUnits": 0 } }
```

An embedding-provider failure uses `degradeReason: "embedding_unavailable"`. A zero balance uses `insufficient_credits` and does not charge. New uploads in that state return `402`.

## Billing

Meters are `ingest` (pages), `ocr` (pages), `retrieve` (one unit per successful search), and `storage` (object bytes, charged at ingest). Amounts in configuration are placeholders until Finance sets list prices. Charges are documents in the `usage_events` collection.
