"""Thin client for the Xeny Knowledge Base microservice."""

from xeny.kb.client import API_PATHS, XenyKB, XenyKBError
from xeny.kb.evidence import wrap_evidence
from xeny.kb.intent import should_retrieve
from xeny.kb.webhooks import verify_webhook

__all__ = [
    "API_PATHS",
    "XenyKB",
    "XenyKBError",
    "should_retrieve",
    "verify_webhook",
    "wrap_evidence",
]
