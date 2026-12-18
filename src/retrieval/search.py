"""Synchronous hybrid retrieval. Dense ANN and BM25 run in parallel and fuse with RRF.

The voice path fails open: a deadline or an upstream embedding failure returns
HTTP 200 with degraded=true and no passages, instead of an error that would
stall the call.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass

from utils.billing import balance_of, money, settle
from ingestion.catalog import load_idempotency, require_corpus, save_idempotency
from utils.errors import Problem
from utils.ids import new_id
from utils.runtime import AppContext
from api.schemas import (
    ChatMessage,
    Citation,
    RetrievalMethod,
    RetrieveHit,
    RetrieveRequest,
    RetrieveResponse,
    RetrieveUsage,
    dump,
)
from llm.messages import evidence_messages
from api.security import Principal
from utils.store import DuplicateKeyError
from chunking.splitter import TokenCounter
from retrieval.rank import fuse_rrf

_COUNTER = TokenCounter()


@dataclass(frozen=True)
class _Pin:
    id: str
    model: str
    version: str
    namespace: str


def _response(
    *,
    request_id: str,
    corpus_id: str,
    model: str,
    latency_ms: int,
    degraded: bool,
    reason: str | None,
    results: list[RetrieveHit],
    embed_tokens: int,
    candidates: int,
    billable: int,
    rrf_k: int = 60,
) -> RetrieveResponse:
    return RetrieveResponse(
        request_id=request_id,
        corpus_id=corpus_id,
        model=model,
        search_mode="hybrid_rrf",
        retrieval=RetrievalMethod(rrf_k=rrf_k),
        latency_ms=latency_ms,
        degraded=degraded,
        degrade_reason=reason,
        results=results,
        usage=RetrieveUsage(
            embed_tokens=embed_tokens,
            candidates_evaluated=candidates,
            returned=len(results),
            billable_units=billable,
        ),
    )


def _answer_key(
    org_id: str,
    pins: list[_Pin],
    query: str,
    top_k: int,
    min_score: float,
    max_tokens: int,
    dense_k: int,
    sparse_k: int,
    rrf_k: int,
    bm25_k1: float,
    bm25_b: float,
) -> str:
    normalized = " ".join(query.casefold().split())
    material = "|".join(
        [
            org_id,
            ",".join(f"{pin.id}:{pin.namespace}" for pin in pins),
            normalized,
            str(top_k),
            str(min_score),
            str(max_tokens),
            str(dense_k),
            str(sparse_k),
            str(rrf_k),
            str(bm25_k1),
            str(bm25_b),
        ]
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return f"{org_id}:{digest}"


def _cached_body(response: RetrieveResponse) -> dict:
    body = dump(response)
    body.pop("requestId", None)
    body.pop("latencyMs", None)
    body.pop("messages", None)
    body["cached"] = True
    body["usage"]["billableUnits"] = 0
    body["usage"]["embedTokens"] = 0
    return body


def _best(rankings: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for chunk_id, score in ranking:
            current = scores.get(chunk_id)
            if current is None or score > current:
                scores[chunk_id] = score
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _tuning(context: AppContext, body: RetrieveRequest) -> tuple[int, int, int, float, float, int]:
    dense_k = body.dense_k or context.settings.dense_k
    sparse_k = body.sparse_k or context.settings.sparse_k
    rrf_k = body.rrf_k or context.settings.rrf_k
    bm25_k1 = 1.5 if body.bm25_k1 is None else body.bm25_k1
    bm25_b = 0.75 if body.bm25_b is None else body.bm25_b
    max_tokens = body.max_context_tokens or context.settings.default_max_context_tokens
    return dense_k, sparse_k, rrf_k, bm25_k1, bm25_b, max_tokens


def _apply_messages(response: RetrieveResponse, body: RetrieveRequest, max_tokens: int) -> RetrieveResponse:
    response.messages = [
        ChatMessage.model_validate(item)
        for item in evidence_messages(
            body.query,
            [dump(hit) for hit in response.results],
            system_prompt=body.system_prompt,
            rules=list(body.rules),
            max_tokens=max_tokens,
        )
    ]
    return response


async def retrieve(
    context: AppContext,
    principal: Principal,
    body: RetrieveRequest,
    *,
    idempotency_key: str | None,
    hashed: str,
) -> RetrieveResponse:
    request_id = new_id("req")
    started = time.perf_counter()
    timeout_s = (body.timeout_ms or context.settings.default_timeout_ms) / 1000

    def elapsed() -> int:
        return int((time.perf_counter() - started) * 1000)

    try:
        return await asyncio.wait_for(
            _retrieve(context, principal, body, idempotency_key, hashed, request_id, elapsed),
            timeout=timeout_s,
        )
    except TimeoutError:
        context.metrics.inc("retrieve_degraded")
        response = _response(
            request_id=request_id,
            corpus_id=body.corpus_id or "",
            model="",
            latency_ms=max(elapsed(), body.timeout_ms or context.settings.default_timeout_ms),
            degraded=True,
            reason="deadline",
            results=[],
            embed_tokens=0,
            candidates=0,
            billable=0,
            rrf_k=body.rrf_k or context.settings.rrf_k,
        )
        _apply_messages(response, body, body.max_context_tokens or context.settings.default_max_context_tokens)
        if idempotency_key:
            await _store_response(context, principal, idempotency_key, hashed, response)
        return response


async def _store_response(
    context: AppContext,
    principal: Principal,
    key: str,
    hashed: str,
    response: RetrieveResponse,
) -> None:
    try:
        db = context.db
        async with db.lock:
            existing = await load_idempotency(
                db,
                org_id=principal.org_id,
                key=key,
                method="POST",
                path="/v1/retrieve",
                hashed=hashed,
            )
            if existing:
                return
            await save_idempotency(
                db,
                org_id=principal.org_id,
                key=key,
                method="POST",
                path="/v1/retrieve",
                hashed=hashed,
                status=200,
                body=dump(response),
            )
    except (DuplicateKeyError, Problem):
        return


async def _retrieve(
    context: AppContext,
    principal: Principal,
    body: RetrieveRequest,
    idempotency_key: str | None,
    hashed: str,
    request_id: str,
    elapsed,
) -> RetrieveResponse:
    db = context.db
    async with db.lock:
        if idempotency_key:
            replay = await load_idempotency(
                db,
                org_id=principal.org_id,
                key=idempotency_key,
                method="POST",
                path="/v1/retrieve",
                hashed=hashed,
            )
            if replay:
                return RetrieveResponse.model_validate(replay[1])
        pins, top_k, min_score, max_tokens = await _resolve(db, context, principal, body)
    dense_k, sparse_k, rrf_k, bm25_k1, bm25_b, _declared_tokens = _tuning(context, body)
    cache_key = _answer_key(
        principal.org_id,
        pins,
        body.query,
        top_k,
        min_score,
        max_tokens,
        dense_k,
        sparse_k,
        rrf_k,
        bm25_k1,
        bm25_b,
    )
    cached = await context.answer_cache.get(cache_key)
    if cached is not None:
        cached["requestId"] = request_id
        cached["latencyMs"] = elapsed()
        cached["cached"] = True
        context.metrics.inc("retrieve_cache_hit")
        response = _apply_messages(RetrieveResponse.model_validate(cached), body, max_tokens)
        if idempotency_key:
            await _store_response(context, principal, idempotency_key, hashed, response)
        return response

    async with db.lock:
        price = money(context.settings.credit_per_retrieve)
        balance = await balance_of(db, principal.org_id)
        if price > 0 and balance < price:
            response = _response(
                request_id=request_id,
                corpus_id=pins[0].id,
                model=f"{pins[0].model}@{pins[0].version}",
                latency_ms=elapsed(),
                degraded=True,
                reason="insufficient_credits",
                results=[],
                embed_tokens=0,
                candidates=0,
                billable=0,
                rrf_k=rrf_k,
            )
            _apply_messages(response, body, max_tokens)
            if idempotency_key:
                await save_idempotency(
                    db,
                    org_id=principal.org_id,
                    key=idempotency_key,
                    method="POST",
                    path="/v1/retrieve",
                    hashed=hashed,
                    status=200,
                    body=dump(response),
                )
            context.metrics.inc("retrieve_degraded")
            return response

    try:
        vectors, embed_tokens = await _embed_query(context, body.query, pins)
    except Exception:
        log_degraded = _response(
            request_id=request_id,
            corpus_id=pins[0].id,
            model=f"{pins[0].model}@{pins[0].version}",
            latency_ms=elapsed(),
            degraded=True,
            reason="embedding_unavailable",
            results=[],
            embed_tokens=0,
            candidates=0,
            billable=0,
            rrf_k=rrf_k,
        )
        _apply_messages(log_degraded, body, max_tokens)
        context.metrics.inc("retrieve_degraded")
        if idempotency_key:
            await _store_response(context, principal, idempotency_key, hashed, log_degraded)
        return log_degraded

    dense_lists, sparse_lists = await asyncio.gather(
        _dense(context, principal.org_id, pins, vectors, dense_k),
        _sparse(context, principal.org_id, pins, body.query, sparse_k, bm25_k1, bm25_b),
    )
    dense = _best(dense_lists)
    sparse = _best(sparse_lists)
    fused = fuse_rrf(dense, sparse, rrf_k=rrf_k)
    candidates = len({chunk_id for chunk_id, _score in dense} | {chunk_id for chunk_id, _score in sparse})
    wanted = [chunk_id for chunk_id, score in fused if score >= min_score]

    db = context.db
    async with db.lock:
        rows = await db.chunks_with_documents(principal.org_id, wanted)
        by_id = {chunk.id: (chunk, document) for chunk, document in rows}
        results: list[RetrieveHit] = []
        used_tokens = 0
        for chunk_id, score in fused:
            if chunk_id not in by_id or score < min_score:
                continue
            if len(results) >= top_k:
                break
            chunk, document = by_id[chunk_id]
            if results and used_tokens + chunk.token_count > max_tokens:
                continue
            results.append(
                RetrieveHit(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    hybrid_score=round(score, 4),
                        citation=Citation(
                            filename=document.filename,
                            page_from=chunk.page_from,
                            page_to=chunk.page_to,
                            section=chunk.section,
                        ),
                )
            )
            used_tokens += chunk.token_count
        hit_corpus = pins[0].id
        hit_model = f"{pins[0].model}@{pins[0].version}"
        if results:
            chunk, _document = by_id[results[0].chunk_id]
            match = next((pin for pin in pins if pin.id == chunk.corpus_id), pins[0])
            hit_corpus = match.id
            hit_model = f"{match.model}@{match.version}"
        if len(pins) == 1:
            hit_corpus = pins[0].id
            hit_model = f"{pins[0].model}@{pins[0].version}"
        response = _response(
            request_id=request_id,
            corpus_id=hit_corpus,
            model=hit_model,
            latency_ms=elapsed(),
            degraded=False,
            reason=None,
            results=results,
            embed_tokens=embed_tokens,
            candidates=candidates,
            billable=1,
            rrf_k=rrf_k,
        )
        _apply_messages(response, body, max_tokens)
        await settle(
            db,
            org_id=principal.org_id,
            request_id=response.request_id,
            meter="retrieve",
            quantity=money(1),
            credit_cost=money(context.settings.credit_per_retrieve),
            corpus_id=hit_corpus,
        )
        if idempotency_key:
            await save_idempotency(
                db,
                org_id=principal.org_id,
                key=idempotency_key,
                method="POST",
                path="/v1/retrieve",
                hashed=hashed,
                status=200,
                body=dump(response),
            )
    context.metrics.inc("retrieve_ok")
    await context.answer_cache.put(cache_key, _cached_body(response), principal.org_id)
    return response


async def _resolve(db, context: AppContext, principal: Principal, body: RetrieveRequest):
    top_k = body.top_k
    min_score = body.min_score
    max_tokens = body.max_context_tokens
    corpus_ids: list[str] = []
    if body.agent_id:
        binding = await db.get_binding(principal.org_id, body.agent_id)
        if binding is None:
            raise Problem(
                404,
                "binding_not_found",
                "Binding not found",
                "This agent has no knowledge-base binding in the organisation.",
            )
        corpus_ids = list(binding.corpus_ids)
        top_k = body.top_k or binding.top_k
        min_score = binding.min_score if body.min_score is None else body.min_score
        max_tokens = body.max_context_tokens or binding.max_context_tokens
    elif body.corpus_ids:
        corpus_ids = list(body.corpus_ids)
    elif body.corpus_id:
        corpus_ids = [body.corpus_id]
    else:
        raise Problem(
            422,
            "validation_error",
            "Request validation failed",
            "Provide corpusId, corpusIds, or agentId.",
        )
    pins: list[_Pin] = []
    for corpus_id in corpus_ids:
        corpus = await require_corpus(db, principal.org_id, corpus_id)
        pin = f"{corpus.embedding_model}@{corpus.embedding_version}"
        if body.model and body.model not in {pin, corpus.embedding_model}:
            raise Problem(
                409,
                "embedding_version_mismatch",
                "Embedding version mismatch",
                f"Corpus {corpus.id} is pinned to {pin}.",
            )
        pins.append(
            _Pin(
                id=corpus.id,
                model=corpus.embedding_model,
                version=corpus.embedding_version,
                namespace=corpus.vector_namespace,
            )
        )
    return (
        pins,
        top_k or context.settings.default_top_k,
        context.settings.default_min_score if min_score is None else min_score,
        max_tokens or context.settings.default_max_context_tokens,
    )


async def _embed_query(context: AppContext, query: str, pins: list[_Pin]) -> tuple[dict[tuple[str, str], list[float]], int]:
    grouped: dict[tuple[str, str], list[float]] = {}
    tokens = 0
    seen: set[tuple[str, str]] = set()
    for pin in pins:
        key = (pin.model, pin.version)
        if key in seen:
            continue
        seen.add(key)
        cache_key = hashlib.sha256(f"{pin.model}|{pin.version}|{query.strip().lower()}".encode()).hexdigest()
        cached = await context.query_cache.get(cache_key)
        if cached is not None:
            grouped[key] = cached
            tokens += _COUNTER.count(query)
            context.metrics.inc("query_embedding_cache_hit")
            continue
        vectors, used = await context.embedder.embed([query], model=pin.model, version=pin.version, purpose="query")
        grouped[key] = vectors[0]
        tokens += used
        await context.query_cache.put(cache_key, vectors[0])
    return grouped, tokens


async def _dense(
    context: AppContext,
    org_id: str,
    pins: list[_Pin],
    vectors: dict[tuple[str, str], list[float]],
    dense_k: int,
):
    rankings = []
    for pin in pins:
        hits = await context.vectors.dense_search(
            pin.namespace,
            org_id,
            pin.id,
            vectors[(pin.model, pin.version)],
            dense_k,
        )
        rankings.append([(hit.chunk_id, hit.score) for hit in hits])
    return rankings


async def _sparse(
    context: AppContext,
    org_id: str,
    pins: list[_Pin],
    query: str,
    sparse_k: int,
    bm25_k1: float,
    bm25_b: float,
):
    rankings = []
    for pin in pins:
        rankings.append(
            await context.bm25.search(
                context.db,
                org_id,
                pin.id,
                query,
                sparse_k,
                k1=bm25_k1,
                b=bm25_b,
            )
        )
    return rankings
