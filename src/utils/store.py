"""Metadata ledger on local MongoDB.

Standalone MongoDB does not offer multi-document transactions, so writes that
must stay together take `MetadataStore.lock` inside one API process. Tests use
the in-memory backend and never open a socket.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from decimal import Decimal
from typing import Any

from utils.db import (
    AgentBinding,
    ApiKey,
    Chunk,
    Corpus,
    Document,
    IdempotencyRecord,
    IngestJob,
    Organization,
    UploadGrant,
    UsageEvent,
)

_COLLECTIONS = (
    "organizations",
    "api_keys",
    "corpora",
    "documents",
    "chunks",
    "ingest_jobs",
    "agent_bindings",
    "usage_events",
    "idempotency_records",
    "upload_grants",
)


class DuplicateKeyError(Exception):
    pass


def _dec(value: Any) -> Decimal:
    return Decimal(str(value))


def _match(document: dict, filt: dict) -> bool:
    for key, expected in filt.items():
        value = document.get(key)
        if isinstance(expected, dict):
            if "$in" in expected and value not in expected["$in"]:
                return False
            if "$ne" in expected and value == expected["$ne"]:
                return False
            if "$gte" in expected and (value is None or value < expected["$gte"]):
                return False
            if "$lte" in expected and (value is None or value > expected["$lte"]):
                return False
            continue
        if value != expected:
            return False
    return True


class _MemoryBags:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, dict]] = {name: {} for name in _COLLECTIONS}

    async def ping(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ensure_indexes(self) -> None:
        return None

    async def find_one(self, name: str, filt: dict) -> dict | None:
        for row in self.rows[name].values():
            if _match(row, filt):
                return dict(row)
        return None

    async def find(self, name: str, filt: dict, sort: list[tuple[str, int]] | None = None) -> list[dict]:
        rows = [dict(row) for row in self.rows[name].values() if _match(row, filt)]
        if sort:
            for field_name, direction in reversed(sort):
                rows.sort(key=lambda row: (row.get(field_name) is None, row.get(field_name)), reverse=direction < 0)
        return rows

    async def insert(self, name: str, document: dict, unique: list[tuple[str, ...]] | None = None) -> None:
        bag = self.rows[name]
        if document["_id"] in bag:
            raise DuplicateKeyError(name)
        for fields in unique or []:
            probe = {field_name: document.get(field_name) for field_name in fields}
            if any(_match(row, probe) for row in bag.values()):
                raise DuplicateKeyError(name)
        bag[document["_id"]] = dict(document)

    async def replace(self, name: str, filt: dict, document: dict) -> None:
        bag = self.rows[name]
        for key, row in bag.items():
            if _match(row, filt):
                bag[key] = dict(document)
                return
        bag[document["_id"]] = dict(document)

    async def delete_many(self, name: str, filt: dict) -> None:
        bag = self.rows[name]
        doomed = [key for key, row in bag.items() if _match(row, filt)]
        for key in doomed:
            del bag[key]


class _MongoBags:
    def __init__(self, url: str, database: str) -> None:
        from motor.motor_asyncio import AsyncIOMotorClient

        self.client = AsyncIOMotorClient(url, serverSelectionTimeoutMS=3000)
        self.database = self.client[database]

    async def ping(self) -> None:
        await self.client.admin.command("ping")

    async def close(self) -> None:
        self.client.close()

    async def ensure_indexes(self) -> None:
        await self.database["api_keys"].create_index("key_hash", unique=True)
        await self.database["idempotency_records"].create_index(
            [("org_id", 1), ("idempotency_key", 1)],
            unique=True,
        )
        await self.database["usage_events"].create_index([("request_id", 1), ("meter", 1)], unique=True)
        await self.database["chunks"].create_index([("document_id", 1), ("ordinal", 1)], unique=True)
        await self.database["chunks"].create_index([("org_id", 1), ("corpus_id", 1)])
        await self.database["documents"].create_index([("org_id", 1), ("corpus_id", 1)])
        await self.database["corpora"].create_index("org_id")
        await self.database["ingest_jobs"].create_index([("org_id", 1), ("document_id", 1)])
        await self.database["usage_events"].create_index([("org_id", 1), ("settled_at", 1)])

    def _col(self, name: str):
        return self.database[name]

    async def find_one(self, name: str, filt: dict) -> dict | None:
        return await self._col(name).find_one(filt)

    async def find(self, name: str, filt: dict, sort: list[tuple[str, int]] | None = None) -> list[dict]:
        cursor = self._col(name).find(filt)
        if sort:
            cursor = cursor.sort(sort)
        return await cursor.to_list(length=100_000)

    async def insert(self, name: str, document: dict, unique: list[tuple[str, ...]] | None = None) -> None:
        del unique
        from pymongo.errors import DuplicateKeyError as MongoDuplicate

        try:
            await self._col(name).insert_one(document)
        except MongoDuplicate as exc:
            raise DuplicateKeyError(name) from exc

    async def replace(self, name: str, filt: dict, document: dict) -> None:
        await self._col(name).replace_one(filt, document, upsert=True)

    async def delete_many(self, name: str, filt: dict) -> None:
        await self._col(name).delete_many(filt)


def _org(document: dict) -> Organization:
    return Organization(
        id=document["_id"],
        name=document["name"],
        credits_balance=_dec(document["credits_balance"]),
        ocr_pages_this_month=int(document.get("ocr_pages_this_month") or 0),
        ocr_period=document.get("ocr_period") or "",
        ocr_page_cap=int(document.get("ocr_page_cap") or 5000),
        region=document.get("region") or "ap-south-1",
        created_at=document["created_at"],
    )


def _org_doc(org: Organization) -> dict:
    return {
        "_id": org.id,
        "name": org.name,
        "credits_balance": format(org.credits_balance, "f"),
        "ocr_pages_this_month": org.ocr_pages_this_month,
        "ocr_period": org.ocr_period,
        "ocr_page_cap": org.ocr_page_cap,
        "region": org.region,
        "created_at": org.created_at,
    }


def _key(document: dict) -> ApiKey:
    return ApiKey(
        id=document["_id"],
        org_id=document["org_id"],
        name=document["name"],
        key_hash=document["key_hash"],
        key_prefix=document["key_prefix"],
        scopes=list(document.get("scopes") or []),
        created_at=document["created_at"],
        revoked_at=document.get("revoked_at"),
    )


def _key_doc(record: ApiKey) -> dict:
    return {
        "_id": record.id,
        "org_id": record.org_id,
        "name": record.name,
        "key_hash": record.key_hash,
        "key_prefix": record.key_prefix,
        "scopes": list(record.scopes),
        "created_at": record.created_at,
        "revoked_at": record.revoked_at,
    }


def _corpus(document: dict) -> Corpus:
    return Corpus(
        id=document["_id"],
        org_id=document["org_id"],
        name=document["name"],
        embedding_model=document["embedding_model"],
        embedding_version=document["embedding_version"],
        embedding_dim=int(document["embedding_dim"]),
        vector_namespace=document["vector_namespace"],
        chunk_strategy=document["chunk_strategy"],
        chunk_size_tokens=int(document.get("chunk_size_tokens") or 480),
        chunk_overlap_ratio=float(document.get("chunk_overlap_ratio") or 0.10),
        status=document.get("status") or "active",
        bytes_stored=int(document.get("bytes_stored") or 0),
        webhook_url=document.get("webhook_url"),
        webhook_secret=document.get("webhook_secret"),
        created_at=document["created_at"],
        updated_at=document.get("updated_at") or document["created_at"],
    )


def _corpus_doc(corpus: Corpus) -> dict:
    return {
        "_id": corpus.id,
        "org_id": corpus.org_id,
        "name": corpus.name,
        "embedding_model": corpus.embedding_model,
        "embedding_version": corpus.embedding_version,
        "embedding_dim": corpus.embedding_dim,
        "vector_namespace": corpus.vector_namespace,
        "chunk_strategy": corpus.chunk_strategy,
        "chunk_size_tokens": corpus.chunk_size_tokens,
        "chunk_overlap_ratio": corpus.chunk_overlap_ratio,
        "status": corpus.status,
        "bytes_stored": corpus.bytes_stored,
        "webhook_url": corpus.webhook_url,
        "webhook_secret": corpus.webhook_secret,
        "created_at": corpus.created_at,
        "updated_at": corpus.updated_at,
    }


def _document(row: dict) -> Document:
    return Document(
        id=row["_id"],
        org_id=row["org_id"],
        corpus_id=row["corpus_id"],
        filename=row["filename"],
        mime_type=row["mime_type"],
        byte_size=int(row.get("byte_size") or 0),
        page_count=int(row.get("page_count") or 0),
        ocr_pages=int(row.get("ocr_pages") or 0),
        status=row.get("status") or "pending",
        content_hash=row.get("content_hash"),
        error_code=row.get("error_code"),
        error_detail=row.get("error_detail"),
        source_url=row.get("source_url"),
        object_key=row.get("object_key"),
        pii_flags=list(row.get("pii_flags") or []),
        created_at=row["created_at"],
        updated_at=row.get("updated_at") or row["created_at"],
    )


def _document_doc(document: Document) -> dict:
    return {
        "_id": document.id,
        "org_id": document.org_id,
        "corpus_id": document.corpus_id,
        "filename": document.filename,
        "mime_type": document.mime_type,
        "byte_size": document.byte_size,
        "page_count": document.page_count,
        "ocr_pages": document.ocr_pages,
        "status": document.status,
        "content_hash": document.content_hash,
        "error_code": document.error_code,
        "error_detail": document.error_detail,
        "source_url": document.source_url,
        "object_key": document.object_key,
        "pii_flags": list(document.pii_flags or []),
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


def _chunk(row: dict) -> Chunk:
    return Chunk(
        id=row["_id"],
        org_id=row["org_id"],
        corpus_id=row["corpus_id"],
        document_id=row["document_id"],
        ordinal=int(row["ordinal"]),
        text=row["text"],
        token_count=int(row["token_count"]),
        page_from=int(row["page_from"]),
        page_to=int(row["page_to"]),
        section=row.get("section"),
        content_hash=row["content_hash"],
        vector_id=row["vector_id"],
        chunk_metadata=dict(row.get("chunk_metadata") or {}),
        created_at=row["created_at"],
    )


def _chunk_doc(chunk: Chunk) -> dict:
    return {
        "_id": chunk.id,
        "org_id": chunk.org_id,
        "corpus_id": chunk.corpus_id,
        "document_id": chunk.document_id,
        "ordinal": chunk.ordinal,
        "text": chunk.text,
        "token_count": chunk.token_count,
        "page_from": chunk.page_from,
        "page_to": chunk.page_to,
        "section": chunk.section,
        "content_hash": chunk.content_hash,
        "vector_id": chunk.vector_id,
        "chunk_metadata": dict(chunk.chunk_metadata or {}),
        "created_at": chunk.created_at,
    }


def _job(row: dict) -> IngestJob:
    return IngestJob(
        id=row["_id"],
        org_id=row["org_id"],
        corpus_id=row["corpus_id"],
        document_id=row.get("document_id"),
        kind=row.get("kind") or "ingest",
        state=row.get("state") or "queued",
        attempts=int(row.get("attempts") or 0),
        metrics=dict(row.get("metrics") or {}),
        error_code=row.get("error_code"),
        error_detail=row.get("error_detail"),
        created_at=row["created_at"],
        updated_at=row.get("updated_at") or row["created_at"],
    )


def _job_doc(job: IngestJob) -> dict:
    return {
        "_id": job.id,
        "org_id": job.org_id,
        "corpus_id": job.corpus_id,
        "document_id": job.document_id,
        "kind": job.kind,
        "state": job.state,
        "attempts": job.attempts,
        "metrics": dict(job.metrics or {}),
        "error_code": job.error_code,
        "error_detail": job.error_detail,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def _binding(row: dict) -> AgentBinding:
    return AgentBinding(
        agent_id=row["agent_id"],
        org_id=row["org_id"],
        corpus_ids=list(row.get("corpus_ids") or []),
        top_k=int(row.get("top_k") or 5),
        min_score=float(row.get("min_score") or 0),
        max_context_tokens=int(row.get("max_context_tokens") or 1200),
        created_at=row["created_at"],
        updated_at=row.get("updated_at") or row["created_at"],
    )


def _binding_doc(binding: AgentBinding) -> dict:
    return {
        "_id": f"{binding.org_id}:{binding.agent_id}",
        "agent_id": binding.agent_id,
        "org_id": binding.org_id,
        "corpus_ids": list(binding.corpus_ids),
        "top_k": binding.top_k,
        "min_score": binding.min_score,
        "max_context_tokens": binding.max_context_tokens,
        "created_at": binding.created_at,
        "updated_at": binding.updated_at,
    }


def _usage(row: dict) -> UsageEvent:
    return UsageEvent(
        id=row["_id"],
        request_id=row["request_id"],
        org_id=row["org_id"],
        meter=row["meter"],
        quantity=_dec(row["quantity"]),
        credit_cost=_dec(row["credit_cost"]),
        corpus_id=row.get("corpus_id"),
        document_id=row.get("document_id"),
        settled_at=row["settled_at"],
    )


def _usage_doc(event: UsageEvent) -> dict:
    return {
        "_id": event.id,
        "request_id": event.request_id,
        "org_id": event.org_id,
        "meter": event.meter,
        "quantity": format(event.quantity, "f"),
        "credit_cost": format(event.credit_cost, "f"),
        "corpus_id": event.corpus_id,
        "document_id": event.document_id,
        "settled_at": event.settled_at,
    }


def _idem(row: dict) -> IdempotencyRecord:
    return IdempotencyRecord(
        id=row["_id"],
        org_id=row["org_id"],
        idempotency_key=row["idempotency_key"],
        method=row["method"],
        path=row["path"],
        request_hash=row["request_hash"],
        status_code=int(row["status_code"]),
        response_body=dict(row.get("response_body") or {}),
        created_at=row["created_at"],
    )


def _idem_doc(row: IdempotencyRecord) -> dict:
    return {
        "_id": row.id,
        "org_id": row.org_id,
        "idempotency_key": row.idempotency_key,
        "method": row.method,
        "path": row.path,
        "request_hash": row.request_hash,
        "status_code": row.status_code,
        "response_body": dict(row.response_body),
        "created_at": row.created_at,
    }


def _grant(row: dict) -> UploadGrant:
    return UploadGrant(
        token=row["_id"],
        org_id=row["org_id"],
        corpus_id=row["corpus_id"],
        object_key=row["object_key"],
        content_type=row["content_type"],
        expires_at=row["expires_at"],
        consumed_at=row.get("consumed_at"),
        created_at=row["created_at"],
    )


def _grant_doc(grant: UploadGrant) -> dict:
    return {
        "_id": grant.token,
        "org_id": grant.org_id,
        "corpus_id": grant.corpus_id,
        "object_key": grant.object_key,
        "content_type": grant.content_type,
        "expires_at": grant.expires_at,
        "consumed_at": grant.consumed_at,
        "created_at": grant.created_at,
    }


class MetadataStore:
    def __init__(self, bags: _MemoryBags | _MongoBags) -> None:
        self._bags = bags
        self.lock = asyncio.Lock()

    async def ping(self) -> None:
        await self._bags.ping()

    async def close(self) -> None:
        await self._bags.close()

    async def ensure_indexes(self) -> None:
        await self._bags.ensure_indexes()

    async def get_org(self, org_id: str) -> Organization | None:
        row = await self._bags.find_one("organizations", {"_id": org_id})
        return _org(row) if row else None

    async def insert_org(self, org: Organization) -> None:
        await self._bags.insert("organizations", _org_doc(org))

    async def save_org(self, org: Organization) -> None:
        await self._bags.replace("organizations", {"_id": org.id}, _org_doc(org))

    async def get_api_key_by_hash(self, key_hash: str) -> ApiKey | None:
        row = await self._bags.find_one("api_keys", {"key_hash": key_hash})
        return _key(row) if row else None

    async def insert_api_key(self, record: ApiKey) -> None:
        await self._bags.insert("api_keys", _key_doc(record), unique=[("key_hash",)])

    async def get_corpus(self, org_id: str, corpus_id: str) -> Corpus | None:
        row = await self._bags.find_one("corpora", {"_id": corpus_id, "org_id": org_id})
        return _corpus(row) if row else None

    async def insert_corpus(self, corpus: Corpus) -> None:
        await self._bags.insert("corpora", _corpus_doc(corpus))

    async def save_corpus(self, corpus: Corpus) -> None:
        await self._bags.replace("corpora", {"_id": corpus.id}, _corpus_doc(corpus))

    async def list_corpora(self, org_id: str) -> list[Corpus]:
        rows = await self._bags.find("corpora", {"org_id": org_id}, [("created_at", -1)])
        return [_corpus(row) for row in rows]

    async def get_document(self, org_id: str, document_id: str) -> Document | None:
        row = await self._bags.find_one("documents", {"_id": document_id, "org_id": org_id})
        return _document(row) if row else None

    async def insert_document(self, document: Document) -> None:
        await self._bags.insert("documents", _document_doc(document))

    async def save_document(self, document: Document) -> None:
        await self._bags.replace("documents", {"_id": document.id}, _document_doc(document))

    async def list_documents(self, org_id: str, corpus_id: str) -> list[Document]:
        rows = await self._bags.find(
            "documents",
            {"org_id": org_id, "corpus_id": corpus_id, "status": {"$ne": "deleted"}},
            [("created_at", -1)],
        )
        return [_document(row) for row in rows]

    async def delete_document_row(self, org_id: str, document_id: str) -> None:
        await self._bags.delete_many("documents", {"_id": document_id, "org_id": org_id})

    async def sum_ready_bytes(self, org_id: str, corpus_id: str) -> int:
        rows = await self._bags.find(
            "documents",
            {"org_id": org_id, "corpus_id": corpus_id, "status": "ready"},
        )
        return sum(int(row.get("byte_size") or 0) for row in rows)

    async def replace_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        first = chunks[0]
        await self._bags.delete_many(
            "chunks",
            {"org_id": first.org_id, "document_id": first.document_id},
        )
        for chunk in chunks:
            await self._bags.insert("chunks", _chunk_doc(chunk), unique=[("document_id", "ordinal")])

    async def delete_chunks(self, org_id: str, document_id: str) -> None:
        await self._bags.delete_many("chunks", {"org_id": org_id, "document_id": document_id})

    async def list_chunk_text(self, org_id: str, corpus_id: str) -> list[tuple[str, str]]:
        rows = await self._bags.find("chunks", {"org_id": org_id, "corpus_id": corpus_id})
        return [(row["_id"], row["text"]) for row in rows]

    async def list_chunks(self, org_id: str, corpus_id: str) -> list[Chunk]:
        rows = await self._bags.find("chunks", {"org_id": org_id, "corpus_id": corpus_id}, [("_id", 1)])
        return [_chunk(row) for row in rows]

    async def chunks_with_documents(self, org_id: str, chunk_ids: list[str]) -> list[tuple[Chunk, Document]]:
        if not chunk_ids:
            return []
        rows = await self._bags.find("chunks", {"org_id": org_id, "_id": {"$in": chunk_ids}})
        document_ids = list({row["document_id"] for row in rows})
        documents = await self._bags.find("documents", {"org_id": org_id, "_id": {"$in": document_ids}})
        by_document = {row["_id"]: _document(row) for row in documents}
        paired: list[tuple[Chunk, Document]] = []
        for row in rows:
            document = by_document.get(row["document_id"])
            if document is not None:
                paired.append((_chunk(row), document))
        return paired

    async def get_job(self, job_id: str) -> IngestJob | None:
        row = await self._bags.find_one("ingest_jobs", {"_id": job_id})
        return _job(row) if row else None

    async def get_job_for_org(self, org_id: str, job_id: str) -> IngestJob | None:
        row = await self._bags.find_one("ingest_jobs", {"_id": job_id, "org_id": org_id})
        return _job(row) if row else None

    async def insert_job(self, job: IngestJob) -> None:
        await self._bags.insert("ingest_jobs", _job_doc(job))

    async def save_job(self, job: IngestJob) -> None:
        await self._bags.replace("ingest_jobs", {"_id": job.id}, _job_doc(job))

    async def latest_job(self, org_id: str, document_id: str) -> IngestJob | None:
        rows = await self._bags.find(
            "ingest_jobs",
            {"org_id": org_id, "document_id": document_id},
            [("created_at", -1)],
        )
        return _job(rows[0]) if rows else None

    async def delete_jobs(self, org_id: str, document_id: str) -> None:
        await self._bags.delete_many("ingest_jobs", {"org_id": org_id, "document_id": document_id})

    async def get_binding(self, org_id: str, agent_id: str) -> AgentBinding | None:
        row = await self._bags.find_one("agent_bindings", {"org_id": org_id, "agent_id": agent_id})
        return _binding(row) if row else None

    async def save_binding(self, binding: AgentBinding) -> None:
        await self._bags.replace(
            "agent_bindings",
            {"_id": f"{binding.org_id}:{binding.agent_id}"},
            _binding_doc(binding),
        )

    async def get_idempotency(self, org_id: str, key: str) -> IdempotencyRecord | None:
        row = await self._bags.find_one("idempotency_records", {"org_id": org_id, "idempotency_key": key})
        return _idem(row) if row else None

    async def insert_idempotency(self, row: IdempotencyRecord) -> None:
        await self._bags.insert(
            "idempotency_records",
            _idem_doc(row),
            unique=[("org_id", "idempotency_key")],
        )

    async def find_usage(self, request_id: str, meter: str) -> UsageEvent | None:
        row = await self._bags.find_one("usage_events", {"request_id": request_id, "meter": meter})
        return _usage(row) if row else None

    async def insert_usage(self, event: UsageEvent) -> None:
        await self._bags.insert("usage_events", _usage_doc(event), unique=[("request_id", "meter")])

    async def usage_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
        meter: str | None,
    ) -> list[tuple[str, Decimal, Decimal, int]]:
        filt: dict[str, Any] = {"org_id": org_id, "settled_at": {"$gte": start, "$lte": end}}
        if meter:
            filt["meter"] = meter
        rows = await self._bags.find("usage_events", filt)
        grouped: dict[str, list[Decimal | int]] = {}
        for row in rows:
            bucket = grouped.setdefault(row["meter"], [Decimal("0"), Decimal("0"), 0])
            bucket[0] = _dec(bucket[0]) + _dec(row["quantity"])
            bucket[1] = _dec(bucket[1]) + _dec(row["credit_cost"])
            bucket[2] = int(bucket[2]) + 1
        return [(name, _dec(values[0]), _dec(values[1]), int(values[2])) for name, values in grouped.items()]

    async def get_grant(self, token: str) -> UploadGrant | None:
        row = await self._bags.find_one("upload_grants", {"_id": token})
        return _grant(row) if row else None

    async def insert_grant(self, grant: UploadGrant) -> None:
        await self._bags.insert("upload_grants", _grant_doc(grant))

    async def save_grant(self, grant: UploadGrant) -> None:
        await self._bags.replace("upload_grants", {"_id": grant.token}, _grant_doc(grant))


def build_metadata_store(backend: str, url: str, database: str) -> MetadataStore:
    if backend == "memory":
        return MetadataStore(_MemoryBags())
    if backend == "mongo":
        try:
            return MetadataStore(_MongoBags(url, database))
        except ImportError as exc:
            raise RuntimeError("MongoDB metadata requires the motor and pymongo packages.") from exc
    if backend == "postgres":
        from db.postgres import PostgresBags

        return MetadataStore(PostgresBags(url))
    raise RuntimeError(f"Unknown KB_METADATA_BACKEND '{backend}'. Use postgres, mongo, or memory.")
