"""Application factory. The public gateway prefix /api/v1/kb rewrites onto /v1."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse

from api import __version__
from utils.config import Settings, get_settings
from utils.errors import Problem
from utils.ids import new_id, request_id_var
from api.routes import public, router
from utils.runtime import build_context

log = structlog.get_logger(__name__)
_GATEWAY_PREFIX = "/api/v1/kb"


def configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_dir / "xeny-kb.log", encoding="utf-8")
    file_handler.setLevel(level)
    logging.basicConfig(format="%(message)s", level=level, force=True, handlers=[file_handler, logging.StreamHandler()])
    processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.format_exc_info,
    ]
    if settings.log_json:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())
    structlog.configure(
        processors=processors,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(level),
        cache_logger_on_first_use=False,
    )


class RequestContextMiddleware:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode().lower(): value.decode() for key, value in scope.get("headers", [])}
        request_id = headers.get("x-request-id") or new_id("req")
        token = request_id_var.set(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()

        async def send_with_request_id(message) -> None:
            if message["type"] == "http.response.start":
                extra = [
                    (b"x-request-id", request_id.encode()),
                    (b"x-response-time-ms", str(int((time.perf_counter() - started) * 1000)).encode()),
                ]
                message = {**message, "headers": list(message.get("headers") or []) + extra}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            request_id_var.reset(token)
            structlog.contextvars.clear_contextvars()


class GatewayPrefixMiddleware:
    """Map /api/v1/kb/corpora and /api/v1/kb/v1/corpora onto the service's /v1 contract."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            path = scope.get("path") or ""
            if path == _GATEWAY_PREFIX or path.startswith(_GATEWAY_PREFIX + "/"):
                suffix = path[len(_GATEWAY_PREFIX) :]
                rewritten = suffix if suffix.startswith("/v1") else "/v1" + suffix
                scope = dict(scope)
                scope["path"] = rewritten or "/v1"
                scope["raw_path"] = scope["path"].encode()
        await self.app(scope, receive, send)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    description = (
        "Xeny Classic RAG Knowledge Base. The service returns ranked, source-cited "
        "passages. Conversational answers stay in the calling voice or chat brain. "
        "Normative routes are /v1/.... The public gateway prefix /api/v1/kb rewrites onto those routes."
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(app.state.settings)
        context = await build_context(app.state.settings, http_factory=app.state.http_factory)
        app.state.ctx = context
        log.info(
            "service_started",
            environment=app.state.settings.environment,
            vector_backend=app.state.settings.vector_backend,
            embedding_model=app.state.settings.default_embedding_model,
        )
        try:
            yield
        finally:
            await context.aclose()

    app = FastAPI(
        title="Xeny Knowledge Base",
        version=__version__,
        description=description,
        lifespan=lifespan,
        openapi_url="/openapi.json",
    )
    app.state.settings = settings
    app.state.http_factory = None

    @app.exception_handler(Problem)
    async def handle_problem(request: Request, exc: Problem) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content=exc.to_dict(request),
            media_type="application/problem+json",
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        problem = Problem(422, "validation_error", "Request validation failed", _first_validation(exc))
        return await handle_problem(request, problem)

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", path=request.url.path)
        detail = str(exc) if settings.environment != "production" else "The request could not be completed."
        problem = Problem(500, "internal_error", "Internal error", detail)
        return await handle_problem(request, problem)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {"service": "xeny-kb", "version": __version__, "openapi": "/openapi.json"}

    app.include_router(public)
    app.include_router(router)
    app.add_middleware(GatewayPrefixMiddleware)
    app.add_middleware(RequestContextMiddleware)

    def custom_openapi() -> dict:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )
        schema["components"].setdefault("schemas", {})
        schema["components"]["schemas"]["Problem"] = {
            "type": "object",
            "properties": {
                "type": {"type": "string"},
                "title": {"type": "string"},
                "status": {"type": "integer"},
                "detail": {"type": "string"},
                "code": {"type": "string"},
                "instance": {"type": "string"},
                "requestId": {"type": "string"},
            },
            "required": ["type", "title", "status", "detail", "code"],
        }
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]
    return app


def _first_validation(exc: RequestValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "The request is invalid."
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", []))
    return f"{location}: {first.get('msg', 'invalid')}"
