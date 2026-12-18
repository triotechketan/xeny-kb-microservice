"""Document shapes stored in MongoDB. Field names match the previous ledger."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal


def utcnow() -> datetime:
    return datetime.now(UTC)


def touch(entity: object) -> None:
    if hasattr(entity, "updated_at"):
        entity.updated_at = utcnow()


@dataclass
class Organization:
    id: str
    name: str
    credits_balance: Decimal
    ocr_pages_this_month: int = 0
    ocr_period: str = ""
    ocr_page_cap: int = 5000
    region: str = "ap-south-1"
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class ApiKey:
    id: str
    org_id: str
    name: str
    key_hash: str
    key_prefix: str
    scopes: list
    created_at: datetime = field(default_factory=utcnow)
    revoked_at: datetime | None = None


@dataclass
class Corpus:
    id: str
    org_id: str
    name: str
    embedding_model: str
    embedding_version: str
    embedding_dim: int
    vector_namespace: str
    chunk_strategy: str
    chunk_size_tokens: int = 480
    chunk_overlap_ratio: float = 0.10
    status: str = "active"
    bytes_stored: int = 0
    webhook_url: str | None = None
    webhook_secret: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class Document:
    id: str
    org_id: str
    corpus_id: str
    filename: str
    mime_type: str
    byte_size: int = 0
    page_count: int = 0
    ocr_pages: int = 0
    status: str = "pending"
    content_hash: str | None = None
    error_code: str | None = None
    error_detail: str | None = None
    source_url: str | None = None
    object_key: str | None = None
    pii_flags: list = field(default_factory=list)
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class Chunk:
    id: str
    org_id: str
    corpus_id: str
    document_id: str
    ordinal: int
    text: str
    token_count: int
    page_from: int
    page_to: int
    section: str | None
    content_hash: str
    vector_id: str
    chunk_metadata: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class IngestJob:
    id: str
    org_id: str
    corpus_id: str
    document_id: str | None
    kind: str = "ingest"
    state: str = "queued"
    attempts: int = 0
    metrics: dict = field(default_factory=dict)
    error_code: str | None = None
    error_detail: str | None = None
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class AgentBinding:
    agent_id: str
    org_id: str
    corpus_ids: list
    top_k: int = 5
    min_score: float = 0.0
    max_context_tokens: int = 1200
    created_at: datetime = field(default_factory=utcnow)
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class UsageEvent:
    id: str
    request_id: str
    org_id: str
    meter: str
    quantity: Decimal
    credit_cost: Decimal
    corpus_id: str | None = None
    document_id: str | None = None
    settled_at: datetime = field(default_factory=utcnow)


@dataclass
class IdempotencyRecord:
    id: str
    org_id: str
    idempotency_key: str
    method: str
    path: str
    request_hash: str
    status_code: int
    response_body: dict
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class UploadGrant:
    token: str
    org_id: str
    corpus_id: str
    object_key: str
    content_type: str
    expires_at: datetime
    consumed_at: datetime | None = None
    created_at: datetime = field(default_factory=utcnow)
