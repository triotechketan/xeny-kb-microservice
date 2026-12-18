"""Public identifiers and the per-request correlation id."""

from __future__ import annotations

import contextvars
import secrets

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


def chunk_id(document_id: str, ordinal: int) -> str:
    """Stable across ingest retries so vector upserts overwrite the same point."""
    bare = document_id.removeprefix("doc_")
    return f"chk_{bare}_{ordinal:04d}"
