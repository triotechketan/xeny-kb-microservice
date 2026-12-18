"""Query-embedding cache: process memory by default, Redis when a client is supplied."""

from __future__ import annotations

import time

from embeddings.cache import (
    MemoryAnswerCache,
    MemoryQueryEmbeddingCache,
    RedisAnswerCache,
    RedisQueryEmbeddingCache,
    build_answer_cache,
    build_query_cache,
)


class _FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, tuple[str, float | None]] = {}

    async def get(self, key: str) -> str | None:
        found = self.values.get(key)
        if found is None:
            return None
        raw, expires_at = found
        if expires_at is not None and expires_at < time.time():
            self.values.pop(key, None)
            return None
        return raw

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        expires_at = None if ex is None else time.time() + ex
        self.values[key] = (value, expires_at)

    async def scan_iter(self, match: str | None = None):
        prefix = "" if not match else match.removesuffix("*")
        for key in list(self.values):
            if key.startswith(prefix):
                yield key

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if self.values.pop(key, None) is not None:
                removed += 1
        return removed


async def test_memory_cache_round_trip_and_expiry() -> None:
    cache = MemoryQueryEmbeddingCache(ttl_seconds=60)
    assert await cache.get("missing") is None
    await cache.put("q1", [0.5, -0.5])
    assert await cache.get("q1") == [0.5, -0.5]
    cache._items["q1"] = (time.time() - 1, [0.5, -0.5])
    assert await cache.get("q1") is None


async def test_redis_cache_uses_prefixed_key() -> None:
    client = _FakeRedis()
    cache = RedisQueryEmbeddingCache(client, ttl_seconds=600)
    await cache.put("abc", [1.0, 0.0, -1.0])
    assert await cache.get("abc") == [1.0, 0.0, -1.0]
    assert any(key.startswith("xeny:kb:qemb:") for key in client.values)


async def test_answer_cache_skips_repeat_and_drops_on_corpus_change() -> None:
    cache = MemoryAnswerCache(ttl_seconds=60)
    await cache.put("org_a:q1", {"results": [{"text": "sla"}]}, "org_a")
    assert (await cache.get("org_a:q1"))["results"][0]["text"] == "sla"
    await cache.invalidate("org_a", "crp_1")
    assert await cache.get("org_a:q1") is None


async def test_redis_answer_cache_round_trip() -> None:
    client = _FakeRedis()
    cache = RedisAnswerCache(client, ttl_seconds=60)
    await cache.put("org_a:digest", {"cached": True, "results": []}, "org_a")
    assert await cache.get("org_a:digest") == {"cached": True, "results": []}
    await cache.invalidate("org_a", "crp_1")
    assert await cache.get("org_a:digest") is None
    assert not any(key.startswith("xeny:kb:answer:org_a:") for key in client.values)


def test_build_query_cache_selects_backend() -> None:
    assert isinstance(build_query_cache(10, None), MemoryQueryEmbeddingCache)
    assert isinstance(build_query_cache(10, _FakeRedis()), RedisQueryEmbeddingCache)
    assert isinstance(build_answer_cache(10, None), MemoryAnswerCache)
    assert isinstance(build_answer_cache(10, _FakeRedis()), RedisAnswerCache)
