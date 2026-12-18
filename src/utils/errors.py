"""RFC 7807 problem responses. Every client-facing failure uses this shape."""

from __future__ import annotations

from fastapi import Request

from utils.ids import request_id_var


class Problem(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        title: str,
        detail: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail
        self.headers = headers or {}

    def to_dict(self, request: Request) -> dict[str, object]:
        request_id = request_id_var.get("") or getattr(request.state, "request_id", "")
        body: dict[str, object] = {
            "type": f"https://docs.xeny.ai/kb/problems/{self.code.replace('_', '-')}",
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
            "code": self.code,
            "instance": request.url.path,
        }
        if request_id:
            body["requestId"] = request_id
        return body


class IngestFailed(Exception):
    """A terminal or retryable ingestion failure. Never returned raw to clients."""

    def __init__(self, code: str, detail: str, *, transient: bool = False) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.transient = transient
