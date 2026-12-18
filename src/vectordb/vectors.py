"""Dense vector stores.

Memory is the reference implementation used by tests. Qdrant is the engineering
default from the architecture pack. MongoDB is the shared-collection design in
the baseline diagram, with an Atlas `$vectorSearch` path and a local cosine
scan so the bake-off can run without Atlas Search.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import structlog

log = structlog.get_logger(__name__)

_POINT_NAMESPACE = uuid.UUID("6f1b0c3a-5d4e-4a1b-9c2d-8e3f4a5b6c7d")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


def _dot(left: list[float], right: list[float]) -> float:
    return float(sum(a * b for a, b in zip(left, right, strict=False)))


@dataclass
class VectorPoint:
    chunk_id: str
    org_id: str
    corpus_id: str
    document_id: str
    vector: list[float]
    text: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DenseHit:
    chunk_id: str
    score: float


class VectorStore(ABC):
    @abstractmethod
    async def upsert(self, namespace: str, points: list[VectorPoint]) -> None: ...

    @abstractmethod
    async def delete_document(self, namespace: str, org_id: str, document_id: str) -> None: ...

    @abstractmethod
    async def dense_search(
        self,
        namespace: str,
        org_id: str,
        corpus_id: str,
        vector: list[float],
        limit: int,
    ) -> list[DenseHit]: ...

    @abstractmethod
    async def delete_corpus(self, namespace: str, org_id: str, corpus_id: str) -> None: ...

    async def ping(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


class MemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._points: dict[str, VectorPoint] = {}

    def _key(self, namespace: str, chunk_id: str) -> str:
        return f"{namespace}:{chunk_id}"

    async def upsert(self, namespace: str, points: list[VectorPoint]) -> None:
        for point in points:
            self._points[self._key(namespace, point.chunk_id)] = point

    async def delete_document(self, namespace: str, org_id: str, document_id: str) -> None:
        stale = [
            key
            for key, point in self._points.items()
            if key.startswith(f"{namespace}:") and point.org_id == org_id and point.document_id == document_id
        ]
        for key in stale:
            self._points.pop(key, None)

    async def dense_search(
        self,
        namespace: str,
        org_id: str,
        corpus_id: str,
        vector: list[float],
        limit: int,
    ) -> list[DenseHit]:
        hits: list[DenseHit] = []
        prefix = f"{namespace}:"
        for key, point in self._points.items():
            if not key.startswith(prefix):
                continue
            if point.org_id != org_id or point.corpus_id != corpus_id:
                continue
            if len(point.vector) != len(vector):
                continue
            hits.append(DenseHit(point.chunk_id, _dot(vector, point.vector)))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return hits[:limit]

    async def delete_corpus(self, namespace: str, org_id: str, corpus_id: str) -> None:
        stale = [
            key
            for key, point in self._points.items()
            if key.startswith(f"{namespace}:") and point.org_id == org_id and point.corpus_id == corpus_id
        ]
        for key in stale:
            self._points.pop(key, None)


class MongoVectorStore(VectorStore):
    """One shared collection. Tenant isolation is an orgId filter on every query."""

    def __init__(self, url: str, database: str, collection: str, vector_index: str = "") -> None:
        from motor.motor_asyncio import AsyncIOMotorClient

        self.client = AsyncIOMotorClient(url)
        self.collection = self.client[database][collection]
        self.vector_index = vector_index
        self._indexes_ready = False

    async def ping(self) -> None:
        await self.client.admin.command("ping")

    async def aclose(self) -> None:
        self.client.close()

    async def _ensure_indexes(self) -> None:
        if self._indexes_ready:
            return
        await self.collection.create_index("chunkId", unique=True)
        await self.collection.create_index([("orgId", 1), ("corpusId", 1), ("namespace", 1)])
        await self.collection.create_index("documentId")
        self._indexes_ready = True

    async def upsert(self, namespace: str, points: list[VectorPoint]) -> None:
        if not points:
            return
        await self._ensure_indexes()
        from pymongo import UpdateOne

        operations = [
            UpdateOne(
                {"chunkId": point.chunk_id},
                {
                    "$set": {
                        "chunkId": point.chunk_id,
                        "orgId": point.org_id,
                        "corpusId": point.corpus_id,
                        "documentId": point.document_id,
                        "namespace": namespace,
                        "text": point.text,
                        "embedding": point.vector,
                        "metadata": point.payload,
                    }
                },
                upsert=True,
            )
            for point in points
        ]
        await self.collection.bulk_write(operations, ordered=False)

    async def delete_document(self, namespace: str, org_id: str, document_id: str) -> None:
        await self.collection.delete_many({"orgId": org_id, "documentId": document_id, "namespace": namespace})

    async def dense_search(
        self,
        namespace: str,
        org_id: str,
        corpus_id: str,
        vector: list[float],
        limit: int,
    ) -> list[DenseHit]:
        if self.vector_index:
            try:
                return await self._atlas_search(namespace, org_id, corpus_id, vector, limit)
            except Exception:
                log.warning("mongo_vector_search_fallback", index=self.vector_index)
        cursor = self.collection.find(
            {"orgId": org_id, "corpusId": corpus_id, "namespace": namespace},
            {"chunkId": 1, "embedding": 1},
        )
        hits: list[DenseHit] = []
        async for document in cursor:
            embedding = document.get("embedding") or []
            if len(embedding) != len(vector):
                continue
            hits.append(DenseHit(str(document["chunkId"]), _dot(vector, embedding)))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return hits[:limit]

    async def delete_corpus(self, namespace: str, org_id: str, corpus_id: str) -> None:
        await self.collection.delete_many({"orgId": org_id, "corpusId": corpus_id, "namespace": namespace})

    async def _atlas_search(
        self,
        namespace: str,
        org_id: str,
        corpus_id: str,
        vector: list[float],
        limit: int,
    ) -> list[DenseHit]:
        pipeline = [
            {
                "$vectorSearch": {
                    "index": self.vector_index,
                    "path": "embedding",
                    "queryVector": vector,
                    "numCandidates": max(limit * 20, 100),
                    "limit": limit,
                    "filter": {"orgId": org_id, "corpusId": corpus_id, "namespace": namespace},
                }
            },
            {"$project": {"chunkId": 1, "score": {"$meta": "vectorSearchScore"}}},
        ]
        hits: list[DenseHit] = []
        async for document in self.collection.aggregate(pipeline):
            hits.append(DenseHit(str(document["chunkId"]), float(document.get("score", 0))))
        return hits


def build_vector_store(settings: Any) -> VectorStore:
    backend = settings.vector_backend
    if backend == "memory":
        return MemoryVectorStore()
    if backend == "mongo":
        try:
            from utils.config import mongo_database_name

            return MongoVectorStore(
                settings.mongo_url,
                mongo_database_name(settings),
                settings.mongo_collection,
                settings.mongo_vector_index,
            )
        except ImportError as exc:
            raise RuntimeError("KB_VECTOR_BACKEND=mongo requires motor and pymongo.") from exc
    if backend == "postgres":
        from db.postgres import PostgresVectorStore

        return PostgresVectorStore(settings.postgres_url)
    raise RuntimeError(f"Unknown KB_VECTOR_BACKEND '{backend}'. Use postgres, memory, or mongo.")
