# ADR 0001 — Python FastAPI service, thin SDK

## Status

Accepted for v1.

## Decision

The knowledge base is a Python 3.11+ FastAPI service. The Xeny Node.js monolith and external products integrate through the HTTP contract and the thin SDKs (`xeny-kb` for Python, `@xeny/kb-sdk` for TypeScript). v1 does not ship a customer-hosted embedded runtime.

## Why

The architecture pack compares Go, Node.js, and Python. Python is the leading candidate because parsing, OCR, token counting, and embedding clients are native libraries rather than sidecars. The voice process stays free of that work. FastAPI gives the OpenAPI 3 document that the SDKs are pinned to.

The SDKs in this repo are thin and written against the live routes. A test fails if a path the Python client calls disappears from the service OpenAPI document. A later Speakeasy or Stainless generation can replace the client packages without a contract change.

## Consequences

- Ingestion runs in a worker, not in the voice server.
- The service returns citations. The SDK's `wrapEvidence` / `wrap_evidence` helper is what the voice prompt includes, inside a token cap.
- `retrieve_or_fallback` is the call-path method. It does not throw when retrieval misses the deadline.
