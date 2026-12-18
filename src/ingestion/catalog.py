"""Synchronous control-plane operations: corpora, documents, bindings, usage, idempotency."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta

from utils.billing import METERS, balance_of, money
from utils.db import (
    AgentBinding,
    Corpus,
    Document,
    IdempotencyRecord,
    IngestJob,
    UploadGrant,
    touch,
    utcnow,
)
from embeddings.router import namespace_for
from utils.errors import IngestFailed, Problem
from utils.ids import new_id
from utils.store import DuplicateKeyError, MetadataStore
from ingestion.parsing import canonical_mime
from utils.runtime import AppContext
from api.schemas import (
    BindingOut,
    BindingWrite,
    CorpusCreate,
    CorpusCreated,
    CorpusList,
    CorpusOut,
    DocumentList,
    DocumentOut,
    JobMetrics,
    JobOut,
    RetrieveDefaults,
    UploadCreate,
    UploadGrantOut,
    UsagePoint,
    UsageReport,
    dump,
)
from api.security import Principal, assert_safe_source_url
from utils.storage import safe_filename


class Accepted:
    def __init__(self, status: int, body: dict, job_id: str | None, should_run: bool) -> None:
        self.status = status
        self.body = body
        self.job_id = job_id
        self.should_run = should_run


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


async def load_idempotency(
    db: MetadataStore,
    *,
    org_id: str,
    key: str,
    method: str,
    path: str,
    hashed: str,
) -> tuple[int, dict] | None:
    row = await db.get_idempotency(org_id, key)
    if row is None:
        return None
    if row.request_hash != hashed or row.method != method or row.path != path:
        raise Problem(
            409,
            "idempotency_conflict",
            "Idempotency key reused",
            "This Idempotency-Key was already used for a different request.",
        )
    return row.status_code, dict(row.response_body)


async def save_idempotency(
    db: MetadataStore,
    *,
    org_id: str,
    key: str,
    method: str,
    path: str,
    hashed: str,
    status: int,
    body: dict,
) -> None:
    await db.insert_idempotency(
        IdempotencyRecord(
            id=new_id("idm"),
            org_id=org_id,
            idempotency_key=key,
            method=method,
            path=path,
            request_hash=hashed,
            status_code=status,
            response_body=body,
        )
    )


async def require_corpus(db: MetadataStore, org_id: str, corpus_id: str) -> Corpus:
    corpus = await db.get_corpus(org_id, corpus_id)
    if corpus is None:
        raise Problem(
            404,
            "corpus_not_found",
            "Corpus not found",
            "No corpus with that id exists for this organisation.",
        )
    return corpus


def corpus_created(corpus: Corpus, secret: str | None = None) -> dict:
    model = CorpusCreated(
        id=corpus.id,
        org_id=corpus.org_id,
        name=corpus.name,
        embedding_model=corpus.embedding_model,
        embedding_version=corpus.embedding_version,
        embedding_dim=corpus.embedding_dim,
        chunk_strategy=corpus.chunk_strategy,
        status=corpus.status,
        bytes_stored=corpus.bytes_stored,
        created_at=corpus.created_at,
        webhook_configured=bool(corpus.webhook_url),
        webhook_secret=secret,
    )
    return dump(model)


def corpus_out(corpus: Corpus) -> dict:
    return dump(
        CorpusOut(
            id=corpus.id,
            org_id=corpus.org_id,
            name=corpus.name,
            embedding_model=corpus.embedding_model,
            embedding_version=corpus.embedding_version,
            embedding_dim=corpus.embedding_dim,
            chunk_strategy=corpus.chunk_strategy,
            status=corpus.status,
            bytes_stored=corpus.bytes_stored,
            created_at=corpus.created_at,
            webhook_configured=bool(corpus.webhook_url),
        )
    )


def document_out(document: Document, job_id: str | None = None) -> dict:
    return dump(
        DocumentOut(
            id=document.id,
            corpus_id=document.corpus_id,
            filename=document.filename,
            mime_type=document.mime_type,
            bytes=document.byte_size,
            page_count=document.page_count,
            ocr_pages=document.ocr_pages,
            status=document.status,
            content_hash=document.content_hash,
            error_code=document.error_code,
            job_id=job_id,
        )
    )


def job_out(job: IngestJob) -> dict:
    metrics = job.metrics or {}
    return dump(
        JobOut(
            id=job.id,
            document_id=job.document_id,
            state=job.state,
            attempts=job.attempts,
            metrics=JobMetrics(
                chunks=int(metrics.get("chunks", 0) or 0),
                embed_tokens=int(metrics.get("embedTokens", 0) or 0),
                ocr_pages=int(metrics.get("ocrPages", 0) or 0),
            ),
            error_code=job.error_code,
        )
    )


async def create_corpus(
    context: AppContext,
    principal: Principal,
    payload: CorpusCreate,
    *,
    idempotency_key: str,
    hashed: str,
) -> tuple[int, dict]:
    model_name = payload.embedding_model or context.settings.default_embedding_model
    model, version, dim, _provider = context.embedder.describe(model_name, payload.embedding_version)
    if payload.chunk_strategy != "recursive_structure_aware":
        raise Problem(
            400,
            "unsupported_chunk_strategy",
            "Unsupported chunk strategy",
            "v1 supports recursive_structure_aware only.",
        )
    secret: str | None = None
    if payload.webhook_url:
        assert_safe_source_url(payload.webhook_url, allow_private=context.settings.allow_private_source_urls)
        secret = secrets.token_urlsafe(32)
    if dim is None:
        probed, _tokens = await context.embedder.embed(
            ["dimension"],
            model=model,
            version=version,
            purpose="document",
        )
        if not probed:
            raise Problem(
                400,
                "embedding_provider_unavailable",
                "Embedding provider is not configured",
                "The embedding provider returned no vector.",
            )
        dim = len(probed[0])
    path = "/v1/corpora"
    db = context.db
    async with db.lock:
        replay = await load_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
        )
        if replay:
            return replay
        corpus = Corpus(
            id=new_id("crp"),
            org_id=principal.org_id,
            name=payload.name.strip(),
            embedding_model=model,
            embedding_version=version,
            embedding_dim=dim,
            vector_namespace=namespace_for(model, version, dim),
            chunk_strategy=payload.chunk_strategy,
            chunk_size_tokens=payload.chunk_size_tokens,
            chunk_overlap_ratio=payload.chunk_overlap_ratio,
            status="active",
            bytes_stored=0,
            webhook_url=payload.webhook_url,
            webhook_secret=secret,
        )
        body = corpus_created(corpus, secret)
        try:
            await save_idempotency(
                db,
                org_id=principal.org_id,
                key=idempotency_key,
                method="POST",
                path=path,
                hashed=hashed,
                status=201,
                body=body,
            )
        except DuplicateKeyError:
            replay = await load_idempotency(
                db,
                org_id=principal.org_id,
                key=idempotency_key,
                method="POST",
                path=path,
                hashed=hashed,
            )
            if replay:
                return replay
            raise
        await db.insert_corpus(corpus)
        context.metrics.inc("corpus_created")
        return 201, body


async def list_corpora(context: AppContext, principal: Principal) -> dict:
    rows = await context.db.list_corpora(principal.org_id)
    return dump(CorpusList(items=[CorpusOut.model_validate(corpus_out(row)) for row in rows], total=len(rows)))


async def get_corpus(context: AppContext, principal: Principal, corpus_id: str) -> dict:
    corpus = await require_corpus(context.db, principal.org_id, corpus_id)
    return corpus_out(corpus)


async def list_documents(context: AppContext, principal: Principal, corpus_id: str) -> dict:
    db = context.db
    await require_corpus(db, principal.org_id, corpus_id)
    rows = await db.list_documents(principal.org_id, corpus_id)
    items = []
    for document in rows:
        job = await db.latest_job(principal.org_id, document.id)
        items.append(DocumentOut.model_validate(document_out(document, job.id if job else None)))
    return dump(DocumentList(items=items, total=len(items)))


async def get_document(context: AppContext, principal: Principal, document_id: str) -> dict:
    db = context.db
    document = await db.get_document(principal.org_id, document_id)
    if document is None or document.status == "deleted":
        raise Problem(404, "document_not_found", "Document not found", "No document with that id exists for this organisation.")
    job = await db.latest_job(principal.org_id, document.id)
    return document_out(document, job.id if job else None)


async def get_job(context: AppContext, principal: Principal, job_id: str) -> dict:
    job = await context.db.get_job_for_org(principal.org_id, job_id)
    if job is None:
        raise Problem(404, "job_not_found", "Job not found", "No ingestion job with that id exists for this organisation.")
    return job_out(job)


def _media_or_problem(filename: str, declared: str | None) -> str:
    try:
        return canonical_mime(filename, declared)
    except IngestFailed as exc:
        raise Problem(415, exc.code, "Unsupported media type", exc.detail) from exc


async def accept_document(
    context: AppContext,
    principal: Principal,
    corpus_id: str,
    *,
    filename: str,
    declared_mime: str | None,
    data: bytes | None,
    source_url: str | None,
    object_key: str | None,
    idempotency_key: str,
    hashed: str,
) -> Accepted:
    path = f"/v1/corpora/{corpus_id}/documents"
    filename = safe_filename(filename)
    mime = _media_or_problem(filename, declared_mime)
    if source_url:
        source_url = assert_safe_source_url(source_url, allow_private=context.settings.allow_private_source_urls)
    if data is not None and len(data) > context.settings.max_inline_bytes:
        raise Problem(
            413,
            "upload_too_large",
            "Upload is too large",
            "Inline uploads are limited. Request a pre-signed upload URL for larger files.",
        )
    if data is None and not source_url and not object_key:
        raise Problem(422, "validation_error", "Request validation failed", "Provide a file, sourceUrl, or objectKey.")
    if object_key and not object_key.startswith(f"{principal.org_id}/{corpus_id}/"):
        raise Problem(404, "object_not_found", "Object not found", "The uploaded object is not in storage.")
    if object_key:
        await context.objects.get(object_key)

    db = context.db
    replay = await load_idempotency(
        db,
        org_id=principal.org_id,
        key=idempotency_key,
        method="POST",
        path=path,
        hashed=hashed,
    )
    if replay:
        return Accepted(replay[0], replay[1], replay[1].get("jobId"), False)

    document_id = new_id("doc")
    job_id = new_id("job")
    key = object_key or f"{principal.org_id}/{corpus_id}/{document_id}/{filename}"
    if data is not None:
        await context.objects.put(key, data, mime)

    try:
        async with db.lock:
            replay = await load_idempotency(
                db,
                org_id=principal.org_id,
                key=idempotency_key,
                method="POST",
                path=path,
                hashed=hashed,
            )
            if replay:
                return Accepted(replay[0], replay[1], replay[1].get("jobId"), False)
            await require_corpus(db, principal.org_id, corpus_id)
            org = await db.get_org(principal.org_id)
            if org is None or money(org.credits_balance) <= 0:
                raise Problem(
                    402,
                    "insufficient_credits",
                    "Insufficient credits",
                    "Document uploads are paused until the credit balance is restored.",
                )
            document = Document(
                id=document_id,
                org_id=principal.org_id,
                corpus_id=corpus_id,
                filename=filename,
                mime_type=mime,
                byte_size=len(data or b""),
                page_count=0,
                ocr_pages=0,
                status="pending",
                source_url=source_url,
                object_key=key if data is not None or object_key else None,
                pii_flags=[],
            )
            job = IngestJob(
                id=job_id,
                org_id=principal.org_id,
                corpus_id=corpus_id,
                document_id=document_id,
                kind="ingest",
                state="queued",
                attempts=0,
                metrics={"chunks": 0, "embedTokens": 0, "ocrPages": 0},
            )
            body = document_out(document, job.id)
            try:
                await save_idempotency(
                    db,
                    org_id=principal.org_id,
                    key=idempotency_key,
                    method="POST",
                    path=path,
                    hashed=hashed,
                    status=202,
                    body=body,
                )
            except DuplicateKeyError:
                replay = await load_idempotency(
                    db,
                    org_id=principal.org_id,
                    key=idempotency_key,
                    method="POST",
                    path=path,
                    hashed=hashed,
                )
                if replay:
                    return Accepted(replay[0], replay[1], replay[1].get("jobId"), False)
                raise
            await db.insert_document(document)
            await db.insert_job(job)
            context.metrics.inc("document_accepted")
            return Accepted(202, body, job.id, True)
    except Problem:
        if data is not None:
            await context.objects.delete(key)
        raise


async def create_upload_grant(
    context: AppContext,
    principal: Principal,
    corpus_id: str,
    payload: UploadCreate,
    *,
    idempotency_key: str,
    hashed: str,
) -> tuple[int, dict]:
    filename = safe_filename(payload.filename)
    mime = _media_or_problem(filename, payload.mime_type)
    if payload.byte_size and payload.byte_size > context.settings.max_object_bytes:
        raise Problem(413, "upload_too_large", "Upload is too large", "The object exceeds the configured maximum size.")
    path = f"/v1/corpora/{corpus_id}/uploads"
    token = secrets.token_urlsafe(32)
    document_id = new_id("doc")
    object_key = f"{principal.org_id}/{corpus_id}/{document_id}/{filename}"
    presigned = await context.objects.presign_put(object_key, mime, context.settings.upload_url_ttl_seconds)
    upload_url = presigned or (
        context.settings.public_base_url.rstrip("/") + f"/v1/uploads/{token}"
    )
    db = context.db
    async with db.lock:
        replay = await load_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
        )
        if replay:
            return replay
        await require_corpus(db, principal.org_id, corpus_id)
        expires_at = utcnow() + timedelta(seconds=context.settings.upload_url_ttl_seconds)
        await db.insert_grant(
            UploadGrant(
                token=token,
                org_id=principal.org_id,
                corpus_id=corpus_id,
                object_key=object_key,
                content_type=mime,
                expires_at=expires_at,
            )
        )
        body = dump(
            UploadGrantOut(
                upload_url=upload_url,
                object_key=object_key,
                token=token,
                expires_at=expires_at,
                headers={"Content-Type": mime},
            )
        )
        await save_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
            status=201,
            body=body,
        )
        return 201, body


async def consume_upload(context: AppContext, token: str, data: bytes) -> None:
    if len(data) > context.settings.max_object_bytes:
        raise Problem(413, "upload_too_large", "Upload is too large", "The object exceeds the configured maximum size.")
    db = context.db
    grant = await db.get_grant(token)
    if grant is None or grant.consumed_at is not None or _aware(grant.expires_at) < utcnow():
        raise Problem(
            404,
            "upload_grant_invalid",
            "Upload grant is invalid",
            "The upload URL is unknown, expired, or already used.",
        )
    object_key = grant.object_key
    content_type = grant.content_type
    await context.objects.put(object_key, data, content_type)
    async with db.lock:
        grant = await db.get_grant(token)
        if grant is None or grant.consumed_at is not None:
            raise Problem(404, "upload_grant_invalid", "Upload grant is invalid", "The upload URL was already used.")
        grant.consumed_at = utcnow()
        await db.save_grant(grant)


async def delete_document(context: AppContext, principal: Principal, document_id: str) -> None:
    db = context.db
    async with db.lock:
        document = await db.get_document(principal.org_id, document_id)
        if document is None:
            raise Problem(
                404,
                "document_not_found",
                "Document not found",
                "No document with that id exists for this organisation.",
            )
        corpus = await require_corpus(db, principal.org_id, document.corpus_id)
        namespace = corpus.vector_namespace
        object_key = document.object_key
        corpus_id = document.corpus_id
        await db.delete_chunks(principal.org_id, document_id)
        await db.delete_jobs(principal.org_id, document_id)
        await db.delete_document_row(principal.org_id, document_id)
        corpus.bytes_stored = await db.sum_ready_bytes(principal.org_id, corpus_id)
        touch(corpus)
        await db.save_corpus(corpus)
    await context.vectors.delete_document(namespace, principal.org_id, document_id)
    if object_key:
        await context.objects.delete(object_key)
    context.bm25.invalidate(principal.org_id, corpus_id)
    await context.answer_cache.invalidate(principal.org_id, corpus_id)
    context.metrics.inc("document_deleted")


async def write_binding(
    context: AppContext,
    principal: Principal,
    agent_id: str,
    payload: BindingWrite,
    *,
    idempotency_key: str,
    hashed: str,
) -> tuple[int, dict]:
    defaults = payload.retrieve_defaults or RetrieveDefaults()
    path = f"/v1/agents/{agent_id}/bindings"
    db = context.db
    async with db.lock:
        replay = await load_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
        )
        if replay:
            return replay
        for corpus_id in payload.corpus_ids:
            await require_corpus(db, principal.org_id, corpus_id)
        binding = await db.get_binding(principal.org_id, agent_id)
        if binding is None:
            binding = AgentBinding(
                agent_id=agent_id,
                org_id=principal.org_id,
                corpus_ids=list(payload.corpus_ids),
                top_k=defaults.top_k,
                min_score=defaults.min_score,
                max_context_tokens=defaults.max_context_tokens,
            )
        else:
            binding.corpus_ids = list(payload.corpus_ids)
            binding.top_k = defaults.top_k
            binding.min_score = defaults.min_score
            binding.max_context_tokens = defaults.max_context_tokens
            touch(binding)
        await db.save_binding(binding)
        body = dump(
            BindingOut(
                agent_id=agent_id,
                corpus_ids=list(binding.corpus_ids),
                retrieve_defaults=RetrieveDefaults(
                    top_k=binding.top_k,
                    min_score=binding.min_score,
                    max_context_tokens=binding.max_context_tokens,
                ),
            )
        )
        await save_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
            status=200,
            body=body,
        )
        return 200, body


async def read_binding(context: AppContext, principal: Principal, agent_id: str) -> dict:
    binding = await context.db.get_binding(principal.org_id, agent_id)
    if binding is None:
        raise Problem(
            404,
            "binding_not_found",
            "Binding not found",
            "This agent has no knowledge-base binding in the organisation.",
        )
    return dump(
        BindingOut(
            agent_id=agent_id,
            corpus_ids=list(binding.corpus_ids),
            retrieve_defaults=RetrieveDefaults(
                top_k=binding.top_k,
                min_score=binding.min_score,
                max_context_tokens=binding.max_context_tokens,
            ),
        )
    )


async def usage_report(
    context: AppContext,
    principal: Principal,
    *,
    period_from: datetime | None,
    period_to: datetime | None,
    meter: str | None,
) -> dict:
    if meter and meter not in METERS:
        raise Problem(422, "validation_error", "Request validation failed", f"meter must be one of {', '.join(METERS)}.")
    end = period_to or utcnow()
    start = period_from or (end - timedelta(days=30))
    rows = await context.db.usage_summary(principal.org_id, start, end, meter)
    series = [
        UsagePoint(meter=row[0], quantity=float(row[1] or 0), credit_cost=float(row[2] or 0), events=int(row[3] or 0))
        for row in rows
    ]
    return dump(
        UsageReport(
            org_id=principal.org_id,
            period_from=start,
            period_to=end,
            series=series,
            total_credits=float(sum(point.credit_cost for point in series)),
        )
    )


async def queue_reindex(
    context: AppContext,
    principal: Principal,
    corpus_id: str,
    *,
    embedding_model: str | None,
    embedding_version: str | None,
    idempotency_key: str,
    hashed: str,
) -> Accepted:
    path = f"/v1/corpora/{corpus_id}/reindex"
    db = context.db
    async with db.lock:
        replay = await load_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
        )
        if replay:
            return Accepted(replay[0], replay[1], replay[1].get("id"), False)
        corpus = await require_corpus(db, principal.org_id, corpus_id)
        target_model = embedding_model or corpus.embedding_model
        target_version = embedding_version or corpus.embedding_version
        context.embedder.describe(target_model, target_version)
        job = IngestJob(
            id=new_id("job"),
            org_id=principal.org_id,
            corpus_id=corpus_id,
            document_id=None,
            kind="reindex",
            state="queued",
            attempts=0,
            metrics={"chunks": 0, "embedTokens": 0, "ocrPages": 0, "targetModel": target_model, "targetVersion": target_version},
        )
        body = job_out(job)
        await save_idempotency(
            db,
            org_id=principal.org_id,
            key=idempotency_key,
            method="POST",
            path=path,
            hashed=hashed,
            status=202,
            body=body,
        )
        await db.insert_job(job)
        return Accepted(202, body, job.id, True)
