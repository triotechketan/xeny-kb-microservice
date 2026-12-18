"""HTTP contract. Normative paths live under /v1 and match the architecture pack section 8."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import APIRouter, BackgroundTasks, Header, Query, Request, Response, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from ingestion.catalog import (
    accept_document,
    consume_upload,
    create_corpus,
    create_upload_grant,
    delete_document,
    get_corpus,
    get_document,
    get_job,
    list_corpora,
    list_documents,
    queue_reindex,
    read_binding,
    usage_report,
    write_binding,
)
from utils.errors import Problem
from ingestion.pipeline import schedule_job
from retrieval.search import retrieve
from utils.runtime import readiness
from api.schemas import BindingWrite, CorpusCreate, DocumentCreate, ReindexRequest, RetrieveRequest, UploadCreate, dump
from api.security import Principal, authenticate, request_hash
from utils.storage import safe_filename

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, scheme_name="ApiKeyAuth")

router = APIRouter(prefix="/v1", tags=["knowledge-base"])
public = APIRouter(tags=["operations"])


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "The request body is invalid."
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    message = str(first.get("msg", "invalid"))
    return f"{location}: {message}" if location else message


async def get_principal(
    request: Request,
    api_key: Annotated[str | None, Security(api_key_header)] = None,
) -> Principal:
    if not api_key:
        raise Problem(401, "unauthorized", "API key required", "Send the X-API-Key header.")
    context = request.app.state.ctx
    principal = await authenticate(context.db, api_key)
    path = request.url.path.rstrip("/")
    if path.endswith("/retrieve"):
        kind = "retrieve"
        limit = context.settings.rate_limit_retrieve
    elif request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        kind = "write"
        limit = context.settings.rate_limit_write
    else:
        kind = "read"
        limit = context.settings.rate_limit_read
    allowed = await context.limiter.allow(f"{principal.org_id}:{kind}", limit, 60)
    if not allowed:
        raise Problem(
            429,
            "rate_limited",
            "Rate limit exceeded",
            f"The organisation {kind} rate limit has been reached.",
            headers={"Retry-After": "60"},
        )
    return principal


async def require_idempotency(
    key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> str:
    if key is None or not key.strip():
        raise Problem(
            400,
            "idempotency_key_required",
            "Idempotency-Key is required",
            "Write requests must include an Idempotency-Key header.",
        )
    if len(key.strip()) > 200:
        raise Problem(400, "validation_error", "Invalid Idempotency-Key", "Use 200 characters or fewer.")
    return key.strip()


async def optional_idempotency(
    key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> str | None:
    if key is None:
        return None
    stripped = key.strip()
    if not stripped:
        return None
    if len(stripped) > 200:
        raise Problem(400, "validation_error", "Invalid Idempotency-Key", "Use 200 characters or fewer.")
    return stripped


def _json(status: int, body: dict) -> JSONResponse:
    return JSONResponse(status_code=status, content=body)


@router.post("/corpora", status_code=201)
async def post_corpus(
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
    idempotency_key: Annotated[str, Security(require_idempotency)],
) -> JSONResponse:
    principal.require("kb:write")
    raw = await request.body()
    try:
        payload = CorpusCreate.model_validate_json(raw or b"{}")
    except ValidationError as exc:
        raise Problem(422, "validation_error", "Request validation failed", _validation_detail(exc)) from exc
    status, body = await create_corpus(
        request.app.state.ctx,
        principal,
        payload,
        idempotency_key=idempotency_key,
        hashed=request_hash(raw),
    )
    return _json(status, body)


@router.get("/corpora")
async def get_corpora(request: Request, principal: Annotated[Principal, Security(get_principal)]) -> JSONResponse:
    principal.require("kb:read")
    return _json(200, await list_corpora(request.app.state.ctx, principal))


@router.get("/corpora/{corpus_id}")
async def get_one_corpus(
    corpus_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
) -> JSONResponse:
    principal.require("kb:read")
    return _json(200, await get_corpus(request.app.state.ctx, principal, corpus_id))


@router.get("/corpora/{corpus_id}/documents")
async def get_corpus_documents(
    corpus_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
) -> JSONResponse:
    principal.require("kb:read")
    return _json(200, await list_documents(request.app.state.ctx, principal, corpus_id))


@router.post(
    "/corpora/{corpus_id}/documents",
    status_code=202,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "string",
                                "format": "binary",
                                "description": "PDF, DOCX, HTML, TXT, or Markdown. Up to 20 MB.",
                            }
                        },
                        "required": ["file"],
                    }
                },
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "sourceUrl": {"type": "string"},
                            "filename": {"type": "string"},
                            "mimeType": {"type": "string"},
                            "objectKey": {"type": "string"},
                        },
                    }
                },
            },
        }
    },
)
async def post_document(
    corpus_id: str,
    request: Request,
    background: BackgroundTasks,
    principal: Annotated[Principal, Security(get_principal)],
    idempotency_key: Annotated[str, Security(require_idempotency)],
) -> JSONResponse:
    principal.require("kb:write")
    content_type = request.headers.get("content-type", "")
    data: bytes | None = None
    source_url: str | None = None
    object_key: str | None = None
    declared: str | None = None
    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = _first_upload(form)
        source_url = _form_text(form.get("sourceUrl")) or _form_text(form.get("source_url"))
        object_key = _form_text(form.get("objectKey")) or _form_text(form.get("object_key"))
        declared = _form_text(form.get("mimeType")) or _form_text(form.get("mime_type"))
        filename = _form_text(form.get("filename"))
        if upload is not None and hasattr(upload, "read"):
            data = await upload.read()
            filename = filename or getattr(upload, "filename", None) or "upload.bin"
        filename = safe_filename(filename or "upload.bin")
        hashed = request_hash(
            filename.encode()
            + b"\0"
            + (data or b"")
            + b"\0"
            + (source_url or "").encode()
            + b"\0"
            + (object_key or "").encode()
        )
    else:
        raw = await request.body()
        try:
            payload = DocumentCreate.model_validate_json(raw or b"{}")
        except ValidationError as exc:
            raise Problem(422, "validation_error", "Request validation failed", _validation_detail(exc)) from exc
        source_url = payload.source_url
        object_key = payload.object_key
        declared = payload.mime_type
        filename = payload.filename
        if not filename and source_url:
            filename = urlsplit(source_url).path.rsplit("/", 1)[-1]
        filename = safe_filename(filename or "upload.bin")
        hashed = request_hash(raw)
    accepted = await accept_document(
        request.app.state.ctx,
        principal,
        corpus_id,
        filename=filename,
        declared_mime=declared,
        data=data,
        source_url=source_url,
        object_key=object_key,
        idempotency_key=idempotency_key,
        hashed=hashed,
    )
    if accepted.should_run and accepted.job_id:
        await schedule_job(request.app.state.ctx, accepted.job_id, background)
    return _json(accepted.status, accepted.body)


@router.post("/corpora/{corpus_id}/uploads", status_code=201)
async def post_upload(
    corpus_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
    idempotency_key: Annotated[str, Security(require_idempotency)],
) -> JSONResponse:
    principal.require("kb:write")
    raw = await request.body()
    try:
        payload = UploadCreate.model_validate_json(raw or b"{}")
    except ValidationError as exc:
        raise Problem(422, "validation_error", "Request validation failed", _validation_detail(exc)) from exc
    status, body = await create_upload_grant(
        request.app.state.ctx,
        principal,
        corpus_id,
        payload,
        idempotency_key=idempotency_key,
        hashed=request_hash(raw),
    )
    return _json(status, body)


@router.post("/corpora/{corpus_id}/reindex", status_code=202)
async def post_reindex(
    corpus_id: str,
    request: Request,
    background: BackgroundTasks,
    principal: Annotated[Principal, Security(get_principal)],
    idempotency_key: Annotated[str, Security(require_idempotency)],
) -> JSONResponse:
    principal.require("kb:write")
    raw = await request.body()
    try:
        payload = ReindexRequest.model_validate_json(raw or b"{}")
    except ValidationError as exc:
        raise Problem(422, "validation_error", "Request validation failed", _validation_detail(exc)) from exc
    accepted = await queue_reindex(
        request.app.state.ctx,
        principal,
        corpus_id,
        embedding_model=payload.embedding_model,
        embedding_version=payload.embedding_version,
        idempotency_key=idempotency_key,
        hashed=request_hash(raw),
    )
    if accepted.should_run and accepted.job_id:
        await schedule_job(request.app.state.ctx, accepted.job_id, background)
    return _json(accepted.status, accepted.body)


@router.get("/documents/{document_id}")
async def get_one_document(
    document_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
) -> JSONResponse:
    principal.require("kb:read")
    return _json(200, await get_document(request.app.state.ctx, principal, document_id))


@router.delete("/documents/{document_id}", status_code=204)
async def remove_document(
    document_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
) -> Response:
    principal.require("kb:write")
    await delete_document(request.app.state.ctx, principal, document_id)
    return Response(status_code=204)


@router.get("/jobs/{job_id}")
async def get_one_job(
    job_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
) -> JSONResponse:
    principal.require("kb:read")
    return _json(200, await get_job(request.app.state.ctx, principal, job_id))


@router.post("/retrieve")
async def post_retrieve(
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
    idempotency_key: Annotated[str | None, Security(optional_idempotency)],
) -> JSONResponse:
    principal.require("kb:retrieve")
    raw = await request.body()
    try:
        payload = RetrieveRequest.model_validate_json(raw or b"{}")
    except ValidationError as exc:
        raise Problem(422, "validation_error", "Request validation failed", _validation_detail(exc)) from exc
    response = await retrieve(
        request.app.state.ctx,
        principal,
        payload,
        idempotency_key=idempotency_key,
        hashed=request_hash(raw),
    )
    return _json(200, dump(response))


@router.post("/agents/{agent_id}/bindings")
async def post_binding(
    agent_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
    idempotency_key: Annotated[str, Security(require_idempotency)],
) -> JSONResponse:
    principal.require("kb:write")
    raw = await request.body()
    try:
        payload = BindingWrite.model_validate_json(raw or b"{}")
    except ValidationError as exc:
        raise Problem(422, "validation_error", "Request validation failed", _validation_detail(exc)) from exc
    status, body = await write_binding(
        request.app.state.ctx,
        principal,
        agent_id,
        payload,
        idempotency_key=idempotency_key,
        hashed=request_hash(raw),
    )
    return _json(status, body)


@router.get("/agents/{agent_id}/bindings")
async def get_agent_binding(
    agent_id: str,
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
) -> JSONResponse:
    principal.require("kb:read")
    return _json(200, await read_binding(request.app.state.ctx, principal, agent_id))


@router.get("/usage")
async def get_usage(
    request: Request,
    principal: Annotated[Principal, Security(get_principal)],
    period_from: Annotated[datetime | None, Query(alias="from")] = None,
    period_to: Annotated[datetime | None, Query(alias="to")] = None,
    meter: str | None = None,
) -> JSONResponse:
    principal.require("kb:read")
    body = await usage_report(
        request.app.state.ctx,
        principal,
        period_from=period_from,
        period_to=period_to,
        meter=meter,
    )
    return _json(200, body)


@public.put("/v1/uploads/{token}", status_code=204)
async def put_upload(token: str, request: Request) -> Response:
    await consume_upload(request.app.state.ctx, token, await request.body())
    return Response(status_code=204)


@public.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@public.get("/ready")
async def ready(request: Request) -> JSONResponse:
    try:
        await readiness(request.app.state.ctx)
    except Exception:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return JSONResponse(status_code=200, content={"status": "ready"})


@public.get("/metrics")
async def metrics(request: Request) -> Response:
    expected = request.app.state.settings.metrics_token
    if expected:
        authorization = request.headers.get("authorization", "")
        if authorization != f"Bearer {expected}":
            raise Problem(401, "unauthorized", "Metrics token required", "Send Authorization: Bearer <token>.")
    return Response(content=request.app.state.ctx.metrics.render(), media_type="text/plain; version=0.0.4")


def _first_upload(form: object):
    """Prefer the field named file. Any other uploaded part is accepted too."""
    named = form.get("file") if hasattr(form, "get") else None
    if named is not None and hasattr(named, "read"):
        return named
    values = form.values() if hasattr(form, "values") else []
    for value in values:
        if hasattr(value, "read") and getattr(value, "filename", None):
            return value
    return named


def _form_text(value: object) -> str | None:
    if value is None or hasattr(value, "read"):
        return None
    text = str(value).strip()
    return text or None
