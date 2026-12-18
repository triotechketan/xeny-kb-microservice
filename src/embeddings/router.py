"""Pinned embedding providers.

`local-hash` is a deterministic development embedder so the service runs without
an API key. Production corpora must pin a real model. A corpus never changes
model silently: retrieval embeds the query with the pin stored on the corpus.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import httpx

from utils.config import Settings
from utils.errors import IngestFailed, Problem
from chunking.splitter import TokenCounter, tokenize

_COUNTER = TokenCounter()


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    version: str
    dim: int | None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "local-hash": ModelSpec("hash", "1", None),
    "text-embedding-3-small": ModelSpec("openai", "2024-02", 1536),
    "text-embedding-3-large": ModelSpec("openai", "2024-02", 3072),
}


def l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def hash_embed(text: str, dim: int) -> list[float]:
    """Feature hashing. Shared tokens pull vectors together, which is enough for dev retrieval."""
    vector = [0.0] * dim
    for token in tokenize(text) or [" "]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "little")
        index = number % dim
        sign = 1.0 if (number >> 8) & 1 else -1.0
        vector[index] += sign
    return l2_normalize(vector)


def namespace_for(model: str, version: str, dim: int) -> str:
    raw = f"{model}__{version}__{dim}"
    slug = []
    for char in raw:
        slug.append(char if char.isalnum() else "_")
    return "".join(slug)[:96]


class EmbeddingRouter:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def describe(self, model: str, version: str | None = None) -> tuple[str, str, int | None, str]:
        spec = MODEL_REGISTRY.get(model)
        if spec is None:
            known = ", ".join(sorted(MODEL_REGISTRY))
            raise Problem(
                400,
                "unsupported_embedding_model",
                "Unsupported embedding model",
                f"Model '{model}' is not in the v1 registry. Known models: {known}.",
            )
        resolved_version = version or spec.version
        dim = self._output_dim(model, spec)
        self._require_provider(spec.provider)
        return model, resolved_version, dim, spec.provider

    def _output_dim(self, model: str, spec: ModelSpec) -> int | None:
        if spec.provider == "hash":
            return self.settings.hash_embedding_dim
        requested = self.settings.embedding_dimensions
        if spec.provider == "openai" and "text-embedding-3" in model and requested > 0:
            if spec.dim is not None and requested > spec.dim:
                raise Problem(
                    400,
                    "unsupported_embedding_model",
                    "Unsupported embedding dimension",
                    f"{model} supports at most {spec.dim} dimensions.",
                )
            return requested
        return spec.dim

    def _with_dimensions(self, payload: dict[str, object], model: str) -> dict[str, object]:
        if self.settings.embedding_dimensions > 0 and "text-embedding-3" in model:
            return {**payload, "dimensions": self.settings.embedding_dimensions}
        return payload

    def _require_provider(self, provider: str) -> None:
        if provider == "hash":
            return
        if provider == "openai":
            if self.settings.openrouter_api_key or self.settings.openai_api_key:
                return
            raise Problem(
                400,
                "embedding_provider_unavailable",
                "Embedding provider is not configured",
                "Set KB_OPENROUTER_API_KEY or KB_OPENAI_API_KEY, or pin local-hash for development.",
            )

    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        version: str,
        purpose: str,
    ) -> tuple[list[list[float]], int]:
        _model, _version, _dim, provider = self.describe(model, version)
        prepared = [text if text.strip() else " " for text in texts]
        token_count = sum(_COUNTER.count(text) for text in prepared)
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            if provider == "hash":
                vectors.extend(hash_embed(text, self.settings.hash_embedding_dim) for text in batch)
            elif provider == "openai":
                vectors.extend(await self._embed_openai(batch, model))
            else:
                raise Problem(400, "unsupported_embedding_model", "Unsupported embedding model", provider)
        return [l2_normalize(vector) for vector in vectors], token_count

    def _openrouter_model(self, model: str) -> str:
        if "/" in model:
            return model
        return f"openai/{model}"

    async def _embed_openai(self, texts: list[str], model: str) -> list[list[float]]:
        if self.settings.openrouter_api_key:
            url = self.settings.openrouter_base_url.rstrip("/") + "/embeddings"
            headers = {
                "Authorization": f"Bearer {self.settings.openrouter_api_key}",
                "HTTP-Referer": self.settings.openrouter_site_url or self.settings.public_base_url,
                "X-OpenRouter-Title": self.settings.openrouter_app_title or "Xeny KB",
            }
            payload = self._with_dimensions(
                {
                    "input": texts,
                    "model": self._openrouter_model(model),
                    "encoding_format": "float",
                },
                self._openrouter_model(model),
            )
            return await self._post_openai_shape(url, headers, payload, None)
        url = self.settings.openai_base_url.rstrip("/") + "/embeddings"
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        payload = self._with_dimensions({"input": texts, "model": model}, model)
        return await self._post_openai_shape(url, headers, payload, None)

    async def _post_openai_shape(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
        params: dict[str, str] | None,
    ) -> list[list[float]]:
        try:
            async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
                response = await client.post(url, headers=headers, params=params, json=payload)
        except httpx.HTTPError as exc:
            raise IngestFailed("embedding_unavailable", "The embedding provider could not be reached.", transient=True) from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise IngestFailed("embedding_unavailable", "The embedding provider is unavailable.", transient=True)
        if response.status_code >= 400:
            raise IngestFailed("embedding_rejected", "The embedding provider rejected the request.", transient=False)
        rows = sorted(response.json().get("data", []), key=lambda item: item.get("index", 0))
        return [list(item["embedding"]) for item in rows]
