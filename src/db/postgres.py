"""PostgreSQL ledger and chunk vectors for the Docker database on port 5432.

Each Mongo collection is its own table in schema xeny_kb. Chunk vectors stay
in kb_chunks as double precision[]. Search ranks them in this process.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime

from utils.store import DuplicateKeyError, _match
from vectordb.vectors import DenseHit, VectorPoint, _dot

_SCHEMA = "xeny_kb"
_TIMES = {"created_at", "updated_at", "settled_at", "revoked_at", "expires_at", "consumed_at"}
_JSON = {
    "scopes": list,
    "pii_flags": list,
    "chunk_metadata": dict,
    "metrics": dict,
    "corpus_ids": list,
    "response_body": dict,
}

_COLUMNS = {
    "organizations": (
        "id", "name", "credits_balance", "ocr_pages_this_month", "ocr_period",
        "ocr_page_cap", "region", "created_at",
    ),
    "api_keys": (
        "id", "org_id", "name", "key_hash", "key_prefix", "scopes", "created_at", "revoked_at",
    ),
    "corpora": (
        "id", "org_id", "name", "embedding_model", "embedding_version", "embedding_dim",
        "vector_namespace", "chunk_strategy", "chunk_size_tokens", "chunk_overlap_ratio",
        "status", "bytes_stored", "webhook_url", "webhook_secret", "created_at", "updated_at",
    ),
    "documents": (
        "id", "org_id", "corpus_id", "filename", "mime_type", "byte_size", "page_count",
        "ocr_pages", "status", "content_hash", "error_code", "error_detail", "source_url",
        "object_key", "pii_flags", "created_at", "updated_at",
    ),
    "chunks": (
        "id", "org_id", "corpus_id", "document_id", "ordinal", "text", "token_count",
        "page_from", "page_to", "section", "content_hash", "vector_id", "chunk_metadata", "created_at",
    ),
    "ingest_jobs": (
        "id", "org_id", "corpus_id", "document_id", "kind", "state", "attempts", "metrics",
        "error_code", "error_detail", "created_at", "updated_at",
    ),
    "agent_bindings": (
        "id", "agent_id", "org_id", "corpus_ids", "top_k", "min_score", "max_context_tokens",
        "created_at", "updated_at",
    ),
    "usage_events": (
        "id", "request_id", "org_id", "meter", "quantity", "credit_cost", "corpus_id",
        "document_id", "settled_at",
    ),
    "idempotency_records": (
        "id", "org_id", "idempotency_key", "method", "path", "request_hash", "status_code",
        "response_body", "created_at",
    ),
    "upload_grants": (
        "id", "org_id", "corpus_id", "object_key", "content_type", "expires_at", "consumed_at", "created_at",
    ),
}

_TABLES = f"""
CREATE SCHEMA IF NOT EXISTS {_SCHEMA};
CREATE TABLE IF NOT EXISTS {_SCHEMA}.organizations (
    id text PRIMARY KEY,
    name text NOT NULL,
    credits_balance numeric NOT NULL,
    ocr_pages_this_month integer NOT NULL DEFAULT 0,
    ocr_period text NOT NULL DEFAULT '',
    ocr_page_cap integer NOT NULL DEFAULT 5000,
    region text NOT NULL DEFAULT 'ap-south-1',
    created_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.api_keys (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    name text NOT NULL,
    key_hash text NOT NULL UNIQUE,
    key_prefix text NOT NULL,
    scopes jsonb NOT NULL,
    created_at timestamptz NOT NULL,
    revoked_at timestamptz
);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.corpora (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    name text NOT NULL,
    embedding_model text NOT NULL,
    embedding_version text NOT NULL,
    embedding_dim integer NOT NULL,
    vector_namespace text NOT NULL,
    chunk_strategy text NOT NULL,
    chunk_size_tokens integer NOT NULL,
    chunk_overlap_ratio double precision NOT NULL,
    status text NOT NULL,
    bytes_stored bigint NOT NULL,
    webhook_url text,
    webhook_secret text,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS corpora_org ON {_SCHEMA}.corpora (org_id, created_at DESC);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.documents (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    corpus_id text NOT NULL,
    filename text NOT NULL,
    mime_type text NOT NULL,
    byte_size bigint NOT NULL,
    page_count integer NOT NULL,
    ocr_pages integer NOT NULL,
    status text NOT NULL,
    content_hash text,
    error_code text,
    error_detail text,
    source_url text,
    object_key text,
    pii_flags jsonb NOT NULL,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_org_corpus ON {_SCHEMA}.documents (org_id, corpus_id);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.chunks (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    corpus_id text NOT NULL,
    document_id text NOT NULL,
    ordinal integer NOT NULL,
    text text NOT NULL,
    token_count integer NOT NULL,
    page_from integer NOT NULL,
    page_to integer NOT NULL,
    section text,
    content_hash text NOT NULL,
    vector_id text NOT NULL,
    chunk_metadata jsonb NOT NULL,
    created_at timestamptz NOT NULL,
    UNIQUE (document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_scope ON {_SCHEMA}.chunks (org_id, corpus_id);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.ingest_jobs (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    corpus_id text NOT NULL,
    document_id text,
    kind text NOT NULL,
    state text NOT NULL,
    attempts integer NOT NULL,
    metrics jsonb NOT NULL,
    error_code text,
    error_detail text,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL
);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.agent_bindings (
    id text PRIMARY KEY,
    agent_id text NOT NULL,
    org_id text NOT NULL,
    corpus_ids jsonb NOT NULL,
    top_k integer NOT NULL,
    min_score double precision NOT NULL,
    max_context_tokens integer NOT NULL,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL,
    UNIQUE (org_id, agent_id)
);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.usage_events (
    id text PRIMARY KEY,
    request_id text NOT NULL,
    org_id text NOT NULL,
    meter text NOT NULL,
    quantity numeric NOT NULL,
    credit_cost numeric NOT NULL,
    corpus_id text,
    document_id text,
    settled_at timestamptz NOT NULL,
    UNIQUE (request_id, meter)
);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.idempotency_records (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    idempotency_key text NOT NULL,
    method text NOT NULL,
    path text NOT NULL,
    request_hash text NOT NULL,
    status_code integer NOT NULL,
    response_body jsonb NOT NULL,
    created_at timestamptz NOT NULL,
    UNIQUE (org_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS {_SCHEMA}.upload_grants (
    id text PRIMARY KEY,
    org_id text NOT NULL,
    corpus_id text NOT NULL,
    object_key text NOT NULL,
    content_type text NOT NULL,
    expires_at timestamptz NOT NULL,
    consumed_at timestamptz,
    created_at timestamptz NOT NULL
);
"""

_VECTORS = f"""
CREATE SCHEMA IF NOT EXISTS {_SCHEMA};
CREATE TABLE IF NOT EXISTS {_SCHEMA}.kb_chunks (
    chunk_id text PRIMARY KEY,
    org_id text NOT NULL,
    corpus_id text NOT NULL,
    document_id text NOT NULL,
    namespace text NOT NULL,
    content text NOT NULL,
    embedding double precision[] NOT NULL,
    metadata jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS kb_chunks_scope
    ON {_SCHEMA}.kb_chunks (org_id, corpus_id, namespace);
"""


def _revive(body: dict) -> dict:
    for key in _TIMES:
        value = body.get(key)
        if isinstance(value, str) and value:
            body[key] = datetime.fromisoformat(value)
    return body


class _Connection:
    """Sync psycopg inside a worker thread.

    The API runs on Windows, whose default asyncio loop cannot host psycopg's
    async connections.
    """

    def __init__(self, url: str) -> None:
        self.url = url

    async def close(self) -> None:
        return None

    def _execute(self, sql: str, params: tuple, many: bool):
        import psycopg
        from psycopg.errors import UniqueViolation

        try:
            with psycopg.connect(self.url, autocommit=True) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(sql, params)
                    if cursor.description is None:
                        return None
                    rows = cursor.fetchall()
                    return rows if many else (rows[0] if rows else None)
        except UniqueViolation as exc:
            raise DuplicateKeyError(sql) from exc

    async def run(self, sql: str, params: tuple = (), *, many: bool = False):
        return await asyncio.to_thread(self._execute, sql, params, many)


class PostgresBags:
    def __init__(self, url: str) -> None:
        self._db = _Connection(url)

    async def ping(self) -> None:
        await self._db.run("SELECT 1")

    async def close(self) -> None:
        await self._db.close()

    async def ensure_indexes(self) -> None:
        for statement in _TABLES.split(";"):
            sql = statement.strip()
            if sql:
                await self._db.run(sql)
        await self._migrate_records()

    async def _migrate_records(self) -> None:
        """Copy the old single JSON table into the collection tables, then drop it."""
        exists = await self._db.run("SELECT to_regclass(%s)", (f"{_SCHEMA}.records",))
        if exists is None or exists[0] is None:
            return
        found = await self._db.run(
            f"SELECT collection, body FROM {_SCHEMA}.records",
            many=True,
        )
        for collection, body in found or []:
            if collection not in _COLUMNS:
                continue
            if isinstance(body, str):
                body = json.loads(body)
            await self._write(collection, _revive(dict(body)), conflict="nothing")
        await self._db.run(f"DROP TABLE {_SCHEMA}.records")

    async def _rows(self, name: str) -> list[dict]:
        columns = _COLUMNS[name]
        found = await self._db.run(
            f"SELECT {', '.join(columns)} FROM {_SCHEMA}.{name}",
            many=True,
        )
        rows: list[dict] = []
        for record in found or []:
            document = {}
            for column, value in zip(columns, record, strict=True):
                document["_id" if column == "id" else column] = value
            rows.append(document)
        return rows

    def _bound(self, name: str, document: dict) -> tuple:
        from psycopg.types.json import Jsonb

        values = []
        for column in _COLUMNS[name]:
            value = document.get("_id") if column == "id" else document.get(column)
            if column in _TIMES and isinstance(value, str) and value:
                value = datetime.fromisoformat(value)
            if column in _JSON:
                values.append(Jsonb(value if value is not None else _JSON[column]()))
            else:
                values.append(value)
        return tuple(values)

    async def find_one(self, name: str, filt: dict) -> dict | None:
        for row in await self._rows(name):
            if _match(row, filt):
                return row
        return None

    async def find(self, name: str, filt: dict, sort: list[tuple[str, int]] | None = None) -> list[dict]:
        rows = [row for row in await self._rows(name) if _match(row, filt)]
        if sort:
            for field_name, direction in reversed(sort):
                rows.sort(key=lambda row: (row.get(field_name) is None, row.get(field_name)), reverse=direction < 0)
        return rows

    async def insert(self, name: str, document: dict, unique: list[tuple[str, ...]] | None = None) -> None:
        existing = await self._rows(name)
        if any(row.get("_id") == document["_id"] for row in existing):
            raise DuplicateKeyError(name)
        for fields in unique or []:
            probe = {field_name: document.get(field_name) for field_name in fields}
            if any(_match(row, probe) for row in existing):
                raise DuplicateKeyError(name)
        await self._write(name, document, conflict="error")

    async def _write(self, name: str, document: dict, *, conflict: str) -> None:
        columns = _COLUMNS[name]
        assignments = ", ".join(f"{column} = EXCLUDED.{column}" for column in columns if column != "id")
        if conflict == "nothing":
            suffix = "ON CONFLICT (id) DO NOTHING"
        else:
            suffix = f"ON CONFLICT (id) DO UPDATE SET {assignments}" if conflict == "update" else ""
        await self._db.run(
            f"INSERT INTO {_SCHEMA}.{name} ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))}) {suffix}",
            self._bound(name, document),
        )

    async def replace(self, name: str, filt: dict, document: dict) -> None:
        current = await self.find_one(name, filt)
        if current is not None:
            document = {**document, "_id": current["_id"]}
        await self._write(name, document, conflict="update")

    async def delete_many(self, name: str, filt: dict) -> None:
        doomed = [str(row["_id"]) for row in await self._rows(name) if _match(row, filt)]
        if not doomed:
            return
        await self._db.run(
            f"DELETE FROM {_SCHEMA}.{name} WHERE id = ANY(%s)",
            (doomed,),
        )


class PostgresVectorStore:
    def __init__(self, url: str) -> None:
        self._db = _Connection(url)
        self._ready = False

    async def ping(self) -> None:
        await self._ensure()
        await self._db.run("SELECT 1")

    async def aclose(self) -> None:
        await self._db.close()

    async def _ensure(self) -> None:
        if self._ready:
            return
        for statement in _VECTORS.split(";"):
            sql = statement.strip()
            if sql:
                await self._db.run(sql)
        self._ready = True

    async def upsert(self, namespace: str, points: list[VectorPoint]) -> None:
        if not points:
            return
        await self._ensure()
        for point in points:
            await self._db.run(
                f"""
                INSERT INTO {_SCHEMA}.kb_chunks
                    (chunk_id, org_id, corpus_id, document_id, namespace, content, embedding, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    org_id = EXCLUDED.org_id,
                    corpus_id = EXCLUDED.corpus_id,
                    document_id = EXCLUDED.document_id,
                    namespace = EXCLUDED.namespace,
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata
                """,
                (
                    point.chunk_id,
                    point.org_id,
                    point.corpus_id,
                    point.document_id,
                    namespace,
                    point.text,
                    point.vector,
                    json.dumps(point.payload),
                ),
            )

    async def delete_document(self, namespace: str, org_id: str, document_id: str) -> None:
        await self._ensure()
        await self._db.run(
            f"DELETE FROM {_SCHEMA}.kb_chunks WHERE namespace = %s AND org_id = %s AND document_id = %s",
            (namespace, org_id, document_id),
        )

    async def delete_corpus(self, namespace: str, org_id: str, corpus_id: str) -> None:
        await self._ensure()
        await self._db.run(
            f"DELETE FROM {_SCHEMA}.kb_chunks WHERE namespace = %s AND org_id = %s AND corpus_id = %s",
            (namespace, org_id, corpus_id),
        )

    async def dense_search(
        self,
        namespace: str,
        org_id: str,
        corpus_id: str,
        vector: list[float],
        limit: int,
    ) -> list[DenseHit]:
        await self._ensure()
        rows = await self._db.run(
            f"""
            SELECT chunk_id, embedding FROM {_SCHEMA}.kb_chunks
            WHERE namespace = %s AND org_id = %s AND corpus_id = %s
            """,
            (namespace, org_id, corpus_id),
            many=True,
        )
        hits: list[DenseHit] = []
        for chunk_id, embedding in rows or []:
            values = [float(item) for item in embedding]
            if len(values) != len(vector):
                continue
            hits.append(DenseHit(str(chunk_id), _dot(vector, values)))
        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return hits[:limit]
