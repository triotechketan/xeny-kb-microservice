"""Verify HMAC signatures minted by the ingestion worker."""

from __future__ import annotations

import hashlib
import hmac
import time


def verify_webhook(secret: str, body: bytes, header: str, *, tolerance_seconds: int = 300) -> bool:
    try:
        parts = dict(piece.split("=", 1) for piece in header.split(",") if "=" in piece)
        issued = int(parts["t"])
        given = parts["v1"]
    except (KeyError, ValueError):
        return False
    if abs(int(time.time()) - issued) > tolerance_seconds:
        return False
    expected = hmac.new(secret.encode("utf-8"), f"{issued}.".encode("ascii") + body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, given)
