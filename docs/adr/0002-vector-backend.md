# ADR 0002 — Vector backend is a port

## Status

Accepted for v1. Local and hosted runs use MongoDB for the ledger and for vectors. Atlas `$vectorSearch` is optional; without an index name the service ranks the tenant's vectors in process.

## Context

The baseline diagram stores chunks in one shared MongoDB collection and runs dense search plus BM25 in parallel. This service follows that diagram: corpora, jobs, credits, chunk text, and vectors all live in the `xeny_kb` database on the local MongoDB instance. Files stay on disk.

## Decision

Callers depend on `VectorStore` with `upsert`, `dense_search`, `delete_document`, and `delete_corpus`.

| Backend | When |
| --- | --- |
| `mongo` | Local default and the shared `kb_chunks` collection. In-process cosine scan unless `KB_MONGO_VECTOR_INDEX` names an Atlas index. |
| `memory` | Automated tests only. Refused in production. |

BM25 does not move with the backend. It ranks chunk text in the metadata store. A bake-off that changes only `KB_VECTOR_BACKEND` is comparing dense retrieval, not two different sparse rankers.

## Consequences

Switching backends does not change the section 8 JSON. It does require a reindex, because point ids and namespaces are rebuilt by `POST /v1/corpora/{id}/reindex`. Do not point a production corpus at `memory`.
