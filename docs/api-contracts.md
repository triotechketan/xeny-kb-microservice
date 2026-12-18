# API contracts

Base path: `/v1`. The public gateway accepts the same routes under `/api/v1/kb` (the `/v1` prefix is added when it is missing, and left in place when the caller already sent `/api/v1/kb/v1/...`).

To call these routes locally, start MongoDB, then `python main.py`, then import `postman/Xeny-KB.postman_collection.json`. The collection variable `apiKey` is `xeny_dev_local`. Run the requests in order. Swagger UI is `http://localhost:8000/docs` and the machine-readable document is `http://localhost:8000/openapi.json`.

Authentication: `X-API-Key`. Scopes: `kb:read`, `kb:write`, `kb:retrieve`.

Writes require `Idempotency-Key`. Replaying the same key and body returns the original response. Replaying it with a different body returns `409 idempotency_conflict`.

JSON fields are camelCase.

## Resources

| Resource | Fields |
| --- | --- |
| Corpus | `id`, `orgId`, `name`, `embeddingModel`, `embeddingVersion`, `embeddingDim`, `chunkStrategy`, `status`, `bytesStored`, `createdAt` |
| Document | `id`, `corpusId`, `filename`, `mimeType`, `bytes`, `pageCount`, `ocrPages`, `status`, `contentHash`, `errorCode`, `jobId` |
| Job | `id`, `documentId`, `state` (`queued`, `processing`, `ready`, `failed`), `attempts`, `metrics.chunks`, `metrics.embedTokens`, `metrics.ocrPages` |
| Binding | `agentId`, `corpusIds`, `retrieveDefaults.topK`, `retrieveDefaults.minScore`, `retrieveDefaults.maxContextTokens` |
| Usage | `orgId`, `from`, `to`, `series[]` of `{meter, quantity, creditCost, events}`, `totalCredits` |

`orgId` is returned on a corpus and ignored if a client sends it. The key decides the organisation.

## Endpoints

### Create a corpus

`POST /v1/corpora` → `201`

```json
{
  "name": "Enterprise SLA",
  "embeddingModel": "text-embedding-3-small",
  "embeddingVersion": "2024-02",
  "chunkStrategy": "recursive_structure_aware",
  "chunkSizeTokens": 480,
  "chunkOverlapRatio": 0.1,
  "webhookUrl": "https://example.com/hooks/kb"
}
```

`chunkSizeTokens` must be between 400 and 512. When `webhookUrl` is set, the `201` body includes `webhookSecret` once. Later reads only report `webhookConfigured`.

### Upload a document

`POST /v1/corpora/{corpusId}/documents` → `202`

Multipart field `file`, or JSON:

```json
{ "sourceUrl": "https://example.com/sla.pdf", "filename": "sla.pdf" }
```

The body is the document plus `jobId`. Poll `GET /v1/jobs/{jobId}`.

`POST /v1/corpora/{corpusId}/uploads` → `201` returns `uploadUrl`, `objectKey`, and `expiresAt`. After the PUT, register the object with `objectKey` on the documents endpoint.

`DELETE /v1/documents/{id}` → `204`. The row, chunks, vectors, and object are removed. A second delete is `404`.

### Retrieve

`POST /v1/retrieve` → `200`

```json
{
  "query": "What happens when uptime falls below 99.9%?",
  "corpusId": "crp_enterprise_sla",
  "timeoutMs": 350,
  "topK": 5
}
```

`corpusId`, `corpusIds`, or `agentId` is required. `agentId` uses the binding and its defaults.

Optional per call: `systemPrompt`, `rules` (a list of strings), `denseK`, `sparseK`, `rrfK`, `bm25K1`, `bm25B`, and `timeoutMs` up to 60000. The response `messages` array contains only the prompt and rules from that request, plus the passages. An empty `systemPrompt` omits the system message. Changing the prompt does not run retrieval again when the question and the retrieval numbers are unchanged.

```json
{
  "requestId": "req_98f7a2c10e",
  "corpusId": "crp_enterprise_sla",
  "model": "text-embedding-3-small@2024-02",
  "searchMode": "hybrid_rrf",
  "latencyMs": 142,
  "degraded": false,
  "degradeReason": null,
  "results": [
    {
      "chunkId": "chk_0419",
      "documentId": "doc_8821",
      "text": "Enterprise SLA credits apply automatically when monthly uptime falls below 99.9%.",
      "hybridScore": 0.91,
      "citation": { "filename": "enterprise_msa_2026.pdf", "pageFrom": 14, "pageTo": 14 }
    }
  ],
  "usage": { "embedTokens": 38, "candidatesEvaluated": 20, "returned": 1, "billableUnits": 1 }
}
```

`hybridScore` in a live response is the fused 0–1 score, not a fixed example value. `degraded: true` still uses HTTP 200. `billableUnits` is 0 in that case.

A client `model` that does not match the corpus pin returns `409 embedding_version_mismatch`.

### Bindings and usage

`POST /v1/agents/{agentId}/bindings` → `200`

```json
{ "corpusIds": ["crp_enterprise_sla"], "retrieveDefaults": { "topK": 5, "minScore": 0, "maxContextTokens": 1200 } }
```

`GET /v1/usage?from=2026-12-01T00:00:00Z&to=2026-12-13T00:00:00Z&meter=retrieve` → `200`

## Errors

`Content-Type: application/problem+json`

```json
{
  "type": "https://docs.xeny.ai/kb/problems/corpus-not-found",
  "title": "Corpus not found",
  "status": 404,
  "detail": "No corpus with that id exists for this organisation.",
  "code": "corpus_not_found",
  "instance": "/v1/corpora/crp_missing",
  "requestId": "req_..."
}
```

Codes include `unauthorized`, `insufficient_scope`, `idempotency_key_required`, `idempotency_conflict`, `validation_error`, `corpus_not_found`, `document_not_found`, `job_not_found`, `binding_not_found`, `insufficient_credits`, `embedding_version_mismatch`, `embedding_provider_unavailable`, `unsupported_embedding_model`, `unsupported_media_type`, `rate_limited`, `source_url_blocked`, and `upload_too_large`.

## Webhooks

`document.ready` and `document.failed` are POSTed as JSON. The signature header is `X-Xeny-Signature: t=<unix>,v1=<hex>` over the string `"{timestamp}.{raw body}"` using HMAC-SHA256 and the corpus webhook secret. `X-Xeny-Event` names the event. SDK helpers reject signatures older than five minutes.

## Operational routes

`GET /health` is liveness. `GET /ready` checks the database, the vector backend, and Redis when ingestion is queued. `GET /metrics` is a small counter export. Set `KB_METRICS_TOKEN` to require `Authorization: Bearer`.
