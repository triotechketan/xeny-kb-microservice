"""Asynchronous ingestion: parse, density-gated OCR, chunk, embed, upsert, meter, webhook."""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urljoin

import structlog
from fastapi import BackgroundTasks
from utils.billing import ingest_cost, money, roll_ocr_period, settle
from ingestion.catalog import job_out, require_corpus
from utils.db import Chunk, touch, utcnow
from embeddings.router import namespace_for
from utils.errors import IngestFailed, Problem
from utils.ids import chunk_id
from ingestion.parsing import parse_document
from utils.runtime import INGEST_DLQ, INGEST_QUEUE, AppContext
from api.security import assert_safe_source_url, detect_pii, sign_webhook
from chunking.splitter import TokenCounter, chunk_pages, content_hash
from vectordb.vectors import VectorPoint

log = structlog.get_logger(__name__)
_COUNTER = TokenCounter()


async def schedule_job(context: AppContext, job_id: str, background: BackgroundTasks | None) -> None:
    if context.settings.ingest_backend == "redis":
        if context.redis is None:
            raise Problem(503, "ingest_unavailable", "Ingest queue is unavailable", "Redis is not configured.")
        await context.redis.lpush(INGEST_QUEUE, job_id)
        return
    if context.settings.ingest_await or background is None:
        await execute_ingest(context, job_id)
        return
    background.add_task(execute_ingest, context, job_id)


async def execute_ingest(context: AppContext, job_id: str) -> None:
    last: IngestFailed | Problem | None = None
    for _attempt in range(context.settings.ingest_max_attempts):
        try:
            await _run_once(context, job_id)
            return
        except IngestFailed as exc:
            last = exc
            log.warning("ingest_attempt_failed", job_id=job_id, code=exc.code, transient=exc.transient)
            if not exc.transient:
                break
        except Problem as exc:
            last = exc
            break
        except Exception as exc:
            log.exception("ingest_attempt_crashed", job_id=job_id)
            last = IngestFailed("ingest_failed", "The ingestion job failed.", transient=True)
            del exc
    if isinstance(last, Problem):
        await _mark_failed(context, job_id, last.code, last.detail)
    elif isinstance(last, IngestFailed):
        await _mark_failed(context, job_id, last.code, last.detail)
    else:
        await _mark_failed(context, job_id, "ingest_failed", "The ingestion job failed.")


async def _run_once(context: AppContext, job_id: str) -> None:
    db = context.db
    job = await db.get_job(job_id)
    if job is None or job.state in {"ready", "failed"}:
        return
    kind = job.kind
    if kind == "reindex":
        await _reindex_once(context, job_id)
    else:
        await _ingest_once(context, job_id)


async def _mark_failed(context: AppContext, job_id: str, code: str, detail: str) -> None:
    webhook: tuple[str, str, dict] | None = None
    db = context.db
    async with db.lock:
        job = await db.get_job(job_id)
        if job is None or job.state in {"ready", "failed"}:
            return
        job.state = "failed"
        job.error_code = code
        job.error_detail = detail[:2000]
        touch(job)
        await db.save_job(job)
        if job.document_id:
            document = await db.get_document(job.org_id, job.document_id)
            if document is not None and document.status != "deleted":
                document.status = "failed"
                document.error_code = code
                document.error_detail = detail[:2000]
                touch(document)
                await db.save_document(document)
                corpus = await db.get_corpus(document.org_id, document.corpus_id)
                if corpus and corpus.webhook_url and corpus.webhook_secret:
                    webhook = (
                        corpus.webhook_url,
                        corpus.webhook_secret,
                        _webhook_body(corpus, document, job, "document.failed"),
                    )
        else:
            corpus = await db.get_corpus(job.org_id, job.corpus_id)
            if corpus is not None and corpus.status == "reindexing":
                corpus.status = "active"
                touch(corpus)
                await db.save_corpus(corpus)
    context.metrics.inc("ingest_failed")
    if webhook:
        await _send_webhook(context, job_id, webhook[0], webhook[1], "document.failed", webhook[2])


def _webhook_body(corpus: Corpus, document: Document, job: IngestJob, event: str) -> dict:
    return {
        "event": event,
        "createdAt": utcnow().isoformat(),
        "orgId": document.org_id,
        "corpusId": corpus.id,
        "documentId": document.id,
        "jobId": job.id,
        "status": document.status if event == "document.ready" else "failed",
        "errorCode": document.error_code,
    }


async def _send_webhook(
    context: AppContext,
    job_id: str,
    url: str,
    secret: str,
    event: str,
    payload: dict,
) -> None:
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    signature = sign_webhook(secret, body)
    outcome = "failed"
    try:
        async with context.http_factory() as client:
            response = await client.post(
                url,
                content=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Xeny-Signature": signature,
                    "X-Xeny-Event": event,
                },
                timeout=context.settings.webhook_timeout_seconds,
            )
        outcome = "delivered" if response.status_code < 400 else "failed"
    except Exception:
        log.warning("webhook_delivery_failed", job_id=job_id, event=event)
    db = context.db
    async with db.lock:
        job = await db.get_job(job_id)
        if job is None:
            return
        metrics = dict(job.metrics or {})
        metrics["webhookDelivery"] = outcome
        job.metrics = metrics
        await db.save_job(job)


async def _download(context: AppContext, url: str) -> bytes:
    current = assert_safe_source_url(url, allow_private=context.settings.allow_private_source_urls)
    async with context.http_factory() as client:
        for _hop in range(3):
            try:
                response = await client.get(current)
            except Exception as exc:
                raise IngestFailed("source_unreachable", "The source URL could not be downloaded.", transient=True) from exc
            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    raise IngestFailed("source_unreachable", "The source redirect had no location.")
                current = assert_safe_source_url(
                    urljoin(current, location),
                    allow_private=context.settings.allow_private_source_urls,
                )
                continue
            if response.status_code >= 400:
                raise IngestFailed("source_unreachable", f"The source returned HTTP {response.status_code}.")
            data = response.content
            if len(data) > context.settings.max_object_bytes:
                raise IngestFailed("upload_too_large", "The source exceeds the maximum object size.")
            return data
    raise IngestFailed("source_unreachable", "The source URL redirected too many times.")


async def _ingest_once(context: AppContext, job_id: str) -> None:
    db = context.db
    async with db.lock:
        job = await db.get_job(job_id)
        if job is None or job.state in {"ready", "failed"}:
            return
        document = await db.get_document(job.org_id, job.document_id) if job.document_id else None
        if document is None:
            return
        job.attempts += 1
        job.state = "processing"
        document.status = "processing"
        touch(job)
        touch(document)
        await db.save_job(job)
        await db.save_document(document)
        snapshot = {
            "org_id": document.org_id,
            "corpus_id": document.corpus_id,
            "document_id": document.id,
            "filename": document.filename,
            "mime_type": document.mime_type,
            "object_key": document.object_key,
            "source_url": document.source_url,
            "byte_size": document.byte_size,
        }
        corpus = await require_corpus(db, snapshot["org_id"], snapshot["corpus_id"])
        pin = {
            "model": corpus.embedding_model,
            "version": corpus.embedding_version,
            "namespace": corpus.vector_namespace,
            "size": corpus.chunk_size_tokens,
            "overlap": corpus.chunk_overlap_ratio,
            "webhook_url": corpus.webhook_url,
            "webhook_secret": corpus.webhook_secret,
        }

    data = await _load_bytes(context, snapshot)
    if len(data) > context.settings.max_object_bytes:
        raise IngestFailed("upload_too_large", "The object exceeds the maximum size.")
    if snapshot["object_key"] is None:
        key = f"{snapshot['org_id']}/{snapshot['corpus_id']}/{snapshot['document_id']}/{snapshot['filename']}"
        await context.objects.put(key, data, snapshot["mime_type"])
        snapshot["object_key"] = key
        snapshot["byte_size"] = len(data)

    parsed = await parse_document(
        data,
        filename=snapshot["filename"],
        mime_type=snapshot["mime_type"],
        settings=context.settings,
    )
    full_text = "\n\n".join(page.text for page in parsed.pages if page.text)
    flags = detect_pii(full_text)
    if flags:
        log.info("document_pii_flagged", document_id=snapshot["document_id"], flags=flags)
    chunks = chunk_pages(
        [(page.number, page.text) for page in parsed.pages if page.text],
        size=pin["size"],
        overlap_ratio=pin["overlap"],
        counter=_COUNTER,
    )
    if not chunks:
        raise IngestFailed("no_extractable_text", "No chunkable text was produced from the document.")

    costs = ingest_cost(
        context.settings,
        pages=len(parsed.pages),
        ocr_pages=parsed.ocr_pages,
        byte_size=len(data),
    )
    org = await context.db.get_org(snapshot["org_id"])
    if org is None:
        raise IngestFailed("ingest_failed", "The organisation no longer exists.")
    roll_ocr_period(org)
    if parsed.ocr_pages and org.ocr_pages_this_month + parsed.ocr_pages > org.ocr_page_cap:
        raise IngestFailed("ocr_cap_exceeded", "The monthly OCR page cap has been reached.")
    if money(org.credits_balance) < sum((part[1] for part in costs.values()), start=money(0)):
        raise IngestFailed("insufficient_credits", "The organisation credit balance cannot cover this ingest.")

    vectors, embed_tokens = await context.embedder.embed(
        [chunk.text for chunk in chunks],
        model=pin["model"],
        version=pin["version"],
        purpose="document",
    )
    if len(vectors) != len(chunks):
        raise IngestFailed("embedding_rejected", "The embedding provider returned an unexpected batch.")
    points = [
        VectorPoint(
            chunk_id=chunk_id(snapshot["document_id"], chunk.ordinal),
            org_id=snapshot["org_id"],
            corpus_id=snapshot["corpus_id"],
            document_id=snapshot["document_id"],
            vector=vector,
            text=chunk.text,
            payload={
                "filename": snapshot["filename"],
                "pageFrom": chunk.page_from,
                "pageTo": chunk.page_to,
                "section": chunk.section,
            },
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    await context.vectors.upsert(pin["namespace"], points)
    try:
        await _commit_ready(
            context,
            job_id=job_id,
            snapshot=snapshot,
            pin=pin,
            parsed_pages=len(parsed.pages),
            ocr_pages=parsed.ocr_pages,
            flags=flags,
            text_hash=content_hash(full_text),
            chunks=chunks,
            embed_tokens=embed_tokens,
            costs=costs,
            byte_size=len(data),
        )
    except Exception:
        await context.vectors.delete_document(pin["namespace"], snapshot["org_id"], snapshot["document_id"])
        raise
    context.bm25.invalidate(snapshot["org_id"], snapshot["corpus_id"])
    await context.answer_cache.invalidate(snapshot["org_id"], snapshot["corpus_id"])
    context.metrics.inc("document_ready")
    if pin["webhook_url"] and pin["webhook_secret"]:
        db = context.db
        document = await db.get_document(snapshot["org_id"], snapshot["document_id"])
        corpus = await db.get_corpus(snapshot["org_id"], snapshot["corpus_id"])
        job = await db.get_job(job_id)
        if document and corpus and job:
            payload = _webhook_body(corpus, document, job, "document.ready")
            payload["status"] = "ready"
            await _send_webhook(
                context,
                job_id,
                pin["webhook_url"],
                pin["webhook_secret"],
                "document.ready",
                payload,
            )


async def _load_bytes(context: AppContext, snapshot: dict) -> bytes:
    if snapshot["object_key"]:
        try:
            return await context.objects.get(snapshot["object_key"])
        except Problem as exc:
            raise IngestFailed("object_not_found", exc.detail) from exc
    if snapshot["source_url"]:
        return await _download(context, snapshot["source_url"])
    raise IngestFailed("object_not_found", "The document has no stored object and no source URL.")


async def _commit_ready(
    context: AppContext,
    *,
    job_id: str,
    snapshot: dict,
    pin: dict,
    parsed_pages: int,
    ocr_pages: int,
    flags: list[str],
    text_hash: str,
    chunks: list,
    embed_tokens: int,
    costs: dict,
    byte_size: int,
) -> None:
    db = context.db
    async with db.lock:
        document = await db.get_document(snapshot["org_id"], snapshot["document_id"])
        job = await db.get_job(job_id)
        if document is None or job is None:
            raise IngestFailed("ingest_failed", "The document was deleted during ingestion.", transient=False)
        org = await db.get_org(snapshot["org_id"])
        if org is None:
            raise IngestFailed("ingest_failed", "The organisation no longer exists.")
        roll_ocr_period(org)
        if ocr_pages and org.ocr_pages_this_month + ocr_pages > org.ocr_page_cap:
            raise IngestFailed("ocr_cap_exceeded", "The monthly OCR page cap has been reached.")
        await db.save_org(org)
        await db.replace_chunks(
            [
                Chunk(
                    id=chunk_id(document.id, chunk.ordinal),
                    org_id=document.org_id,
                    corpus_id=document.corpus_id,
                    document_id=document.id,
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    page_from=chunk.page_from,
                    page_to=chunk.page_to,
                    section=chunk.section,
                    content_hash=content_hash(chunk.text),
                    vector_id=chunk_id(document.id, chunk.ordinal),
                    chunk_metadata={"filename": document.filename},
                )
                for chunk in chunks
            ]
        )
        document.byte_size = byte_size
        document.page_count = parsed_pages
        document.ocr_pages = ocr_pages
        document.content_hash = text_hash
        document.pii_flags = flags
        document.status = "ready"
        document.error_code = None
        document.error_detail = None
        document.object_key = snapshot["object_key"]
        touch(document)
        await db.save_document(document)
        for meter, (quantity, cost) in costs.items():
            if meter == "ocr" and ocr_pages == 0:
                continue
            await settle(
                db,
                org_id=document.org_id,
                request_id=job_id,
                meter=meter,
                quantity=quantity,
                credit_cost=cost,
                corpus_id=document.corpus_id,
                document_id=document.id,
            )
        if ocr_pages:
            org = await db.get_org(document.org_id)
            if org is not None:
                org.ocr_pages_this_month += ocr_pages
                await db.save_org(org)
        corpus = await require_corpus(db, document.org_id, document.corpus_id)
        corpus.bytes_stored = await db.sum_ready_bytes(document.org_id, document.corpus_id)
        touch(corpus)
        await db.save_corpus(corpus)
        job.state = "ready"
        job.error_code = None
        job.error_detail = None
        job.metrics = {"chunks": len(chunks), "embedTokens": embed_tokens, "ocrPages": ocr_pages}
        touch(job)
        await db.save_job(job)
        del pin


async def _reindex_once(context: AppContext, job_id: str) -> None:
    db = context.db
    async with db.lock:
        job = await db.get_job(job_id)
        if job is None or job.state in {"ready", "failed"}:
            return
        corpus = await require_corpus(db, job.org_id, job.corpus_id)
        job.attempts += 1
        job.state = "processing"
        corpus.status = "reindexing"
        touch(job)
        touch(corpus)
        await db.save_job(job)
        await db.save_corpus(corpus)
        metrics = dict(job.metrics or {})
        target_model = metrics.get("targetModel") or corpus.embedding_model
        target_version = metrics.get("targetVersion") or corpus.embedding_version
        old_namespace = corpus.vector_namespace
        org_id = corpus.org_id
        corpus_id = corpus.id
        rows = await db.list_chunks(org_id, corpus_id)
        packed = [
            (
                row.id,
                row.text,
                row.document_id,
                {
                    "filename": (row.chunk_metadata or {}).get("filename"),
                    "pageFrom": row.page_from,
                    "pageTo": row.page_to,
                    "section": row.section,
                },
            )
            for row in rows
        ]

    model, version, dim, _provider = context.embedder.describe(target_model, target_version)
    embed_tokens = 0
    vectors: list[list[float]] = []
    if packed:
        vectors, embed_tokens = await context.embedder.embed(
            [item[1] for item in packed],
            model=model,
            version=version,
            purpose="document",
        )
    if dim is None:
        dim = len(vectors[0]) if vectors else context.settings.hash_embedding_dim
    new_namespace = namespace_for(model, version, dim)
    if vectors:
        points = [
            VectorPoint(
                chunk_id=item[0],
                org_id=org_id,
                corpus_id=corpus_id,
                document_id=item[2],
                vector=vector,
                text=item[1],
                payload=item[3],
            )
            for item, vector in zip(packed, vectors, strict=True)
        ]
        await context.vectors.upsert(new_namespace, points)
    if old_namespace != new_namespace:
        await context.vectors.delete_corpus(old_namespace, org_id, corpus_id)
    async with context.db.lock:
        corpus = await require_corpus(context.db, org_id, corpus_id)
        job = await context.db.get_job(job_id)
        if job is None:
            return
        corpus.embedding_model = model
        corpus.embedding_version = version
        corpus.embedding_dim = dim
        corpus.vector_namespace = new_namespace
        corpus.status = "active"
        touch(corpus)
        await context.db.save_corpus(corpus)
        job.state = "ready"
        job.metrics = {"chunks": len(packed), "embedTokens": embed_tokens, "ocrPages": 0}
        touch(job)
        await context.db.save_job(job)
    context.bm25.invalidate(org_id, corpus_id)
    await context.answer_cache.invalidate(org_id, corpus_id)
    context.metrics.inc("corpus_reindexed")


async def worker_loop(context: AppContext, stop: asyncio.Event) -> None:
    if context.redis is None:
        raise RuntimeError("The ingestion worker requires KB_REDIS_URL.")
    log.info("worker_started", queue=INGEST_QUEUE)
    while not stop.is_set():
        item = await context.redis.brpop(INGEST_QUEUE, timeout=5)
        if not item:
            continue
        job_id = item[1]
        try:
            await execute_ingest(context, job_id)
        except Exception:
            log.exception("worker_job_crashed", job_id=job_id)
            await context.redis.lpush(INGEST_DLQ, job_id)


_ = job_out
