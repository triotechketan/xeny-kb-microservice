"""Hand-written client pinned to the service OpenAPI paths.

Voice turns should call `retrieve_or_fallback`. It applies the 350 ms deadline and
returns an empty degraded payload when the network, the deadline, or the service fails,
so the call adapter can keep the sticky preamble instead of throwing.
"""

from __future__ import annotations

import uuid
from typing import Any

import httpx

API_PATHS = (
    "/v1/corpora",
    "/v1/corpora/{corpus_id}/documents",
    "/v1/jobs/{job_id}",
    "/v1/documents/{document_id}",
    "/v1/retrieve",
    "/v1/agents/{agent_id}/bindings",
    "/v1/usage",
)


class XenyKBError(Exception):
    def __init__(self, status: int, code: str, detail: str, body: dict[str, Any] | None = None) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.body = body or {}


class XenyKB:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_ms: int = 350,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_ms = timeout_ms
        self._client = client or httpx.Client(timeout=30, trust_env=False)
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> XenyKB:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def create_corpus(self, name: str, *, embedding_model: str | None = None, idempotency_key: str | None = None) -> dict:
        body: dict[str, Any] = {"name": name}
        if embedding_model:
            body["embeddingModel"] = embedding_model
        return self._json("POST", "/v1/corpora", json=body, idempotency_key=idempotency_key)

    def upload_document(
        self,
        corpus_id: str,
        *,
        filename: str,
        content: bytes,
        mime_type: str = "text/plain",
        idempotency_key: str | None = None,
    ) -> dict:
        response = self._client.post(
            f"{self.base_url}/v1/corpora/{corpus_id}/documents",
            headers=self._headers(idempotency_key, json_body=False),
            files={"file": (filename, content, mime_type)},
        )
        return self._parse(response)

    def get_job(self, job_id: str) -> dict:
        return self._json("GET", f"/v1/jobs/{job_id}", idempotency_key="")

    def delete_document(self, document_id: str) -> None:
        response = self._client.delete(
            f"{self.base_url}/v1/documents/{document_id}",
            headers={"X-API-Key": self.api_key},
        )
        if response.status_code >= 400:
            self._raise(response)

    def retrieve(
        self,
        *,
        query: str,
        corpus_id: str | None = None,
        agent_id: str | None = None,
        timeout_ms: int | None = None,
        idempotency_key: str | None = None,
        system_prompt: str | None = None,
        rules: list[str] | None = None,
        top_k: int | None = None,
        dense_k: int | None = None,
        sparse_k: int | None = None,
        rrf_k: int | None = None,
        bm25_k1: float | None = None,
        bm25_b: float | None = None,
    ) -> dict:
        body: dict[str, Any] = {"query": query, "timeoutMs": timeout_ms or self.timeout_ms}
        if corpus_id:
            body["corpusId"] = corpus_id
        if agent_id:
            body["agentId"] = agent_id
        if system_prompt:
            body["systemPrompt"] = system_prompt
        if rules:
            body["rules"] = rules
        if top_k is not None:
            body["topK"] = top_k
        if dense_k is not None:
            body["denseK"] = dense_k
        if sparse_k is not None:
            body["sparseK"] = sparse_k
        if rrf_k is not None:
            body["rrfK"] = rrf_k
        if bm25_k1 is not None:
            body["bm25K1"] = bm25_k1
        if bm25_b is not None:
            body["bm25B"] = bm25_b
        deadline = (timeout_ms or self.timeout_ms) / 1000
        return self._json("POST", "/v1/retrieve", json=body, idempotency_key=idempotency_key, timeout=deadline)

    def retrieve_or_fallback(self, *, query: str, corpus_id: str | None = None, agent_id: str | None = None, timeout_ms: int | None = None) -> dict:
        """Fail open. A live call must not throw when retrieval misses its deadline."""
        try:
            return self.retrieve(
                query=query,
                corpus_id=corpus_id,
                agent_id=agent_id,
                timeout_ms=timeout_ms,
                idempotency_key=str(uuid.uuid4()),
            )
        except XenyKBError as exc:
            return self._degraded(exc.code or "upstream", corpus_id)
        except httpx.HTTPError:
            return self._degraded("deadline", corpus_id)

    def bind_agent(self, agent_id: str, corpus_ids: list[str], *, idempotency_key: str | None = None) -> dict:
        return self._json(
            "POST",
            f"/v1/agents/{agent_id}/bindings",
            json={"corpusIds": corpus_ids},
            idempotency_key=idempotency_key,
        )

    def get_usage(self) -> dict:
        return self._json("GET", "/v1/usage", idempotency_key="")

    def wait_until_ready(self, job_id: str, *, timeout_s: float = 60, interval_s: float = 0.5) -> dict:
        import time

        deadline = time.monotonic() + timeout_s
        last: dict = {}
        while time.monotonic() < deadline:
            last = self.get_job(job_id)
            if last.get("state") in {"ready", "failed"}:
                return last
            time.sleep(interval_s)
        return last

    def _headers(self, idempotency_key: str | None, *, json_body: bool = True) -> dict[str, str]:
        headers = {"X-API-Key": self.api_key}
        if json_body:
            headers["Content-Type"] = "application/json"
        if idempotency_key is None:
            headers["Idempotency-Key"] = str(uuid.uuid4())
        elif idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    def _json(self, method: str, path: str, *, json: dict | None = None, idempotency_key: str | None = None, timeout: float | None = None) -> dict:
        response = self._client.request(
            method,
            f"{self.base_url}{path}",
            headers=self._headers(idempotency_key),
            json=json,
            timeout=timeout,
        )
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> dict:
        if response.status_code >= 400:
            self._raise(response)
        if response.status_code == 204 or not response.content:
            return {}
        return response.json()

    def _raise(self, response: httpx.Response) -> None:
        body: dict[str, Any] = {}
        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                body = parsed
        except Exception:
            body = {}
        raise XenyKBError(
            response.status_code,
            str(body.get("code", "")),
            str(body.get("detail") or response.reason_phrase),
            body,
        )

    def _degraded(self, reason: str, corpus_id: str | None) -> dict:
        return {
            "requestId": "",
            "corpusId": corpus_id or "",
            "model": "",
            "searchMode": "hybrid_rrf",
            "latencyMs": self.timeout_ms,
            "degraded": True,
            "degradeReason": reason,
            "results": [],
            "usage": {"embedTokens": 0, "candidatesEvaluated": 0, "returned": 0, "billableUnits": 0},
            "failOpen": True,
        }
