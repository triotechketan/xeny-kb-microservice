"""API models. JSON is camelCase, matching the section 8 contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field


def to_camel(name: str) -> str:
    head, *tail = name.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in tail)


class APIModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        ser_json_by_alias=True,
        extra="ignore",
    )


def dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", by_alias=True)


class CorpusCreate(APIModel):
    name: str = Field(min_length=1, max_length=200)
    embedding_model: str | None = None
    embedding_version: str | None = None
    chunk_strategy: str = "recursive_structure_aware"
    chunk_size_tokens: int = Field(default=480, ge=400, le=512)
    chunk_overlap_ratio: float = Field(default=0.10, ge=0.0, le=0.20)
    webhook_url: str | None = None


class CorpusOut(APIModel):
    id: str
    org_id: str
    name: str
    embedding_model: str
    embedding_version: str
    embedding_dim: int
    chunk_strategy: str
    status: str
    bytes_stored: int
    created_at: datetime
    webhook_configured: bool = False


class CorpusCreated(CorpusOut):
    webhook_secret: str | None = None


class CorpusList(APIModel):
    items: list[CorpusOut]
    total: int


class DocumentCreate(APIModel):
    source_url: str | None = None
    filename: str | None = None
    mime_type: str | None = None
    object_key: str | None = None


class DocumentOut(APIModel):
    id: str
    corpus_id: str
    filename: str
    mime_type: str
    bytes: int
    page_count: int
    ocr_pages: int
    status: str
    content_hash: str | None = None
    error_code: str | None = None
    job_id: str | None = None


class DocumentList(APIModel):
    items: list[DocumentOut]
    total: int


class UploadCreate(APIModel):
    filename: str = Field(min_length=1, max_length=240)
    mime_type: str | None = None
    byte_size: int | None = Field(default=None, alias="bytes", ge=1)


class UploadGrantOut(APIModel):
    upload_url: str
    object_key: str
    token: str
    method: str = "PUT"
    expires_at: datetime
    headers: dict[str, str]


class JobMetrics(APIModel):
    chunks: int = 0
    embed_tokens: int = 0
    ocr_pages: int = 0


class JobOut(APIModel):
    id: str
    document_id: str | None = None
    state: str
    attempts: int
    metrics: JobMetrics
    error_code: str | None = None


class RetrieveDefaults(APIModel):
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    max_context_tokens: int = Field(default=1200, ge=64, le=8000)


class BindingWrite(APIModel):
    corpus_ids: list[str] = Field(min_length=1, max_length=20)
    retrieve_defaults: RetrieveDefaults | None = None


class BindingOut(APIModel):
    agent_id: str
    corpus_ids: list[str]
    retrieve_defaults: RetrieveDefaults


class RetrieveRequest(APIModel):
    query: str = Field(min_length=1, max_length=4000)
    corpus_id: str | None = None
    corpus_ids: list[str] | None = None
    agent_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout_ms: int | None = Field(default=None, ge=50, le=60_000)
    max_context_tokens: int | None = Field(default=None, ge=64, le=8000)
    dense_k: int | None = Field(default=None, ge=1, le=50)
    sparse_k: int | None = Field(default=None, ge=1, le=50)
    rrf_k: int | None = Field(default=None, ge=1, le=200)
    bm25_k1: float | None = Field(default=None, ge=0.0, le=3.0)
    bm25_b: float | None = Field(default=None, ge=0.0, le=1.0)
    system_prompt: str | None = Field(default=None, max_length=8000)
    rules: list[Annotated[str, Field(min_length=1, max_length=500)]] = Field(default_factory=list, max_length=32)
    model: str | None = None


class Citation(APIModel):
    filename: str
    page_from: int
    page_to: int
    section: str | None = None


class RetrievalMethod(APIModel):
    """The three steps behind searchMode=hybrid_rrf."""

    dense: str = "cosine"
    sparse: str = "okapi_bm25"
    fusion: str = "reciprocal_rank_fusion"
    rrf_k: int = 60


class ChatMessage(APIModel):
    role: str
    content: str


class RetrieveHit(APIModel):
    chunk_id: str
    document_id: str
    text: str
    hybrid_score: float
    citation: Citation


class RetrieveUsage(APIModel):
    embed_tokens: int
    candidates_evaluated: int
    returned: int
    billable_units: int


class RetrieveResponse(APIModel):
    request_id: str
    corpus_id: str
    model: str
    search_mode: str = "hybrid_rrf"
    retrieval: RetrievalMethod = Field(default_factory=RetrievalMethod)
    latency_ms: int
    degraded: bool
    degrade_reason: str | None = None
    cached: bool = False
    results: list[RetrieveHit]
    messages: list[ChatMessage] = Field(default_factory=list)
    usage: RetrieveUsage


class UsagePoint(APIModel):
    meter: str
    quantity: float
    credit_cost: float
    events: int


class UsageReport(APIModel):
    org_id: str
    period_from: datetime = Field(alias="from", serialization_alias="from")
    period_to: datetime = Field(alias="to", serialization_alias="to")
    series: list[UsagePoint]
    total_credits: float


class ReindexRequest(APIModel):
    embedding_model: str | None = None
    embedding_version: str | None = None
