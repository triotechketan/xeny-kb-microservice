"""Process-wide dependencies: database, vector store, object store, caches, and seed keys."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx
import structlog

from embeddings.cache import AnswerCache, QueryEmbeddingCache, build_answer_cache, build_query_cache
from utils.config import Settings, assert_production_safe, mongo_database_name
from embeddings.router import EmbeddingRouter
from api.security import insert_api_key, parse_seed_keys
from utils.storage import build_object_store
from utils.store import MetadataStore, build_metadata_store
from retrieval.rank import BM25Index
from vectordb.vectors import VectorStore, build_vector_store

log = structlog.get_logger(__name__)

INGEST_QUEUE = "xeny:kb:ingest"
INGEST_DLQ = "xeny:kb:ingest:dlq"


class RateLimiter:
    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)

    async def allow(self, key: str, limit: int, window_s: float) -> bool:
        now = time.monotonic()
        queue = self._events[key]
        while queue and now - queue[0] > window_s:
            queue.popleft()
        if len(queue) >= limit:
            return False
        queue.append(now)
        return True


class BM25Cache:
    def __init__(self) -> None:
        self._entries: dict[str, tuple[int, BM25Index]] = {}

    async def search(
        self,
        db: MetadataStore,
        org_id: str,
        corpus_id: str,
        query: str,
        k: int,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[tuple[str, float]]:
        key = f"{org_id}:{corpus_id}:{k1}:{b}"
        rows = await db.list_chunk_text(org_id, corpus_id)
        cached = self._entries.get(key)
        if cached is not None and cached[0] == len(rows):
            return cached[1].search(query, k)
        index = BM25Index.build(rows, k1=k1, b=b)
        self._entries[key] = (len(rows), index)
        return index.search(query, k)

    def invalidate(self, org_id: str, corpus_id: str) -> None:
        prefix = f"{org_id}:{corpus_id}:"
        for key in [key for key in self._entries if key.startswith(prefix)]:
            self._entries.pop(key, None)


class Metrics:
    def __init__(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)

    def inc(self, name: str, amount: int = 1) -> None:
        self.counts[name] += amount

    def render(self) -> str:
        lines = ["# TYPE xeny_kb_events counter"]
        for name, value in sorted(self.counts.items()):
            lines.append(f'xeny_kb_events{{name="{name}"}} {value}')
        return "\n".join(lines) + "\n"


@dataclass
class AppContext:
    settings: Settings
    db: MetadataStore
    vectors: VectorStore
    objects: Any
    embedder: EmbeddingRouter
    limiter: RateLimiter
    bm25: BM25Cache
    query_cache: QueryEmbeddingCache
    answer_cache: AnswerCache
    metrics: Metrics
    http_factory: Callable[[], httpx.AsyncClient]
    redis: Any | None = None

    async def aclose(self) -> None:
        await self.vectors.aclose()
        if self.redis is not None:
            await self.redis.aclose()
        await self.db.close()


def default_http_factory() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=30, trust_env=False, follow_redirects=False)


async def build_context(
    settings: Settings,
    *,
    http_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> AppContext:
    assert_production_safe(settings)
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    if settings.metadata_backend == "postgres":
        store_url, store_name = settings.postgres_url, ""
    else:
        store_url, store_name = settings.mongo_url, mongo_database_name(settings)
    db = build_metadata_store(settings.metadata_backend, store_url, store_name)
    try:
        await db.ping()
        await db.ensure_indexes()
    except Exception as exc:
        await db.close()
        if settings.metadata_backend == "mongo":
            raise RuntimeError(
                f"MongoDB is not reachable at {settings.mongo_url}. Start the local MongoDB service and retry."
            ) from exc
        if settings.metadata_backend == "postgres":
            raise RuntimeError(
                "PostgreSQL is not reachable at 127.0.0.1:5432. Run `docker compose up -d postgres` and retry."
            ) from exc
        raise
    redis = None
    if settings.redis_url:
        from redis.asyncio import Redis

        redis = Redis.from_url(settings.redis_url, decode_responses=True)
    context = AppContext(
        settings=settings,
        db=db,
        vectors=build_vector_store(settings),
        objects=build_object_store(settings),
        embedder=EmbeddingRouter(settings),
        limiter=RateLimiter(),
        bm25=BM25Cache(),
        query_cache=build_query_cache(settings.embedding_cache_ttl_seconds, redis),
        answer_cache=build_answer_cache(settings.embedding_cache_ttl_seconds, redis),
        metrics=Metrics(),
        http_factory=http_factory or default_http_factory,
        redis=redis,
    )
    await seed_development_keys(context)
    return context


async def seed_development_keys(context: AppContext) -> None:
    settings = context.settings
    if settings.environment == "production":
        return
    raw = settings.seed_api_keys
    if settings.environment == "development" and not raw:
        raw = "xeny_dev_local|org_dev|Xeny Development|10000"
    if not raw:
        return
    for entry in parse_seed_keys(raw):
        await insert_api_key(
            context.db,
            raw_key=entry.raw_key,
            org_id=entry.org_id,
            org_name=entry.org_name,
            credits=entry.credits,
            scopes=entry.scopes,
            region=settings.region,
            ocr_page_cap=settings.ocr_page_cap_default,
        )
    log.info("development_keys_ready", environment=settings.environment)


async def readiness(context: AppContext) -> None:
    await context.db.ping()
    await context.vectors.ping()
    if context.settings.redis_url:
        if context.redis is None:
            raise RuntimeError("Redis is required when KB_REDIS_URL is set")
        await context.redis.ping()
