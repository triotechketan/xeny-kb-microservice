"""Caches backed by Redis when `KB_REDIS_URL` is set, otherwise the API process.

`xeny:kb:qemb:` stores query vectors. `xeny:kb:answer:` stores a finished
retrieve response so a repeated question does not embed or search again.
"""

from __future__ import annotations

import json
import time
from typing import Protocol

import structlog

log = structlog.get_logger(__name__)

_KEY_PREFIX = "xeny:kb:qemb:"
_ANSWER_PREFIX = "xeny:kb:answer:"


class QueryEmbeddingCache(Protocol):
    async def get(self, key: str) -> list[float] | None: ...

    async def put(self, key: str, vector: list[float]) -> None: ...


class MemoryQueryEmbeddingCache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._items: dict[str, tuple[float, list[float]]] = {}

    async def get(self, key: str) -> list[float] | None:
        found = self._items.get(key)
        if found is None:
            return None
        expires_at, vector = found
        if expires_at < time.time():
            self._items.pop(key, None)
            return None
        return vector

    async def put(self, key: str, vector: list[float]) -> None:
        if len(self._items) > 2048:
            self._items.clear()
        self._items[key] = (time.time() + self.ttl_seconds, list(vector))


class RedisQueryEmbeddingCache:
    def __init__(self, client, ttl_seconds: int) -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds

    async def get(self, key: str) -> list[float] | None:
        try:
            raw = await self.client.get(_KEY_PREFIX + key)
        except Exception:
            log.warning("query_cache_read_failed")
            return None
        if not raw:
            return None
        try:
            values = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list):
            return None
        return [float(value) for value in values]

    async def put(self, key: str, vector: list[float]) -> None:
        try:
            await self.client.set(_KEY_PREFIX + key, json.dumps(vector), ex=self.ttl_seconds)
        except Exception:
            log.warning("query_cache_write_failed")


def build_query_cache(ttl_seconds: int, redis) -> QueryEmbeddingCache:
    if redis is None:
        return MemoryQueryEmbeddingCache(ttl_seconds)
    return RedisQueryEmbeddingCache(redis, ttl_seconds)


class AnswerCache(Protocol):
    async def get(self, key: str) -> dict | None: ...

    async def put(self, key: str, payload: dict, org_id: str) -> None: ...

    async def invalidate(self, org_id: str, corpus_id: str) -> None: ...


class MemoryAnswerCache:
    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._items: dict[str, tuple[float, dict, str]] = {}

    async def get(self, key: str) -> dict | None:
        found = self._items.get(key)
        if found is None:
            return None
        expires_at, payload, _org_id = found
        if expires_at < time.time():
            self._items.pop(key, None)
            return None
        return json.loads(json.dumps(payload))

    async def put(self, key: str, payload: dict, org_id: str) -> None:
        if len(self._items) > 2048:
            self._items.clear()
        self._items[key] = (time.time() + self.ttl_seconds, json.loads(json.dumps(payload)), org_id)

    async def invalidate(self, org_id: str, corpus_id: str) -> None:
        del corpus_id
        self._items = {key: item for key, item in self._items.items() if item[2] != org_id}


class RedisAnswerCache:
    def __init__(self, client, ttl_seconds: int) -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds

    async def get(self, key: str) -> dict | None:
        try:
            raw = await self.client.get(_ANSWER_PREFIX + key)
        except Exception:
            log.warning("answer_cache_read_failed")
            return None
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        return payload

    async def put(self, key: str, payload: dict, org_id: str) -> None:
        del org_id
        try:
            await self.client.set(_ANSWER_PREFIX + key, json.dumps(payload), ex=self.ttl_seconds)
        except Exception:
            log.warning("answer_cache_write_failed")

    async def invalidate(self, org_id: str, corpus_id: str) -> None:
        del corpus_id
        prefix = f"{_ANSWER_PREFIX}{org_id}:"
        try:
            keys = [key async for key in self.client.scan_iter(match=prefix + "*")]
            if keys:
                await self.client.delete(*keys)
        except Exception:
            log.warning("answer_cache_invalidate_failed")


def build_answer_cache(ttl_seconds: int, redis) -> AnswerCache:
    if redis is None:
        return MemoryAnswerCache(ttl_seconds)
    return RedisAnswerCache(redis, ttl_seconds)
