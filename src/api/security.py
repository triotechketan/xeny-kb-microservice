"""API keys, tenant principal, webhook HMAC, PII flags, and source-URL checks."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import socket
import time
from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import urlsplit

from utils.db import ApiKey, Organization, utcnow
from utils.errors import Problem
from utils.ids import new_id
from utils.store import MetadataStore

ALL_SCOPES = ("kb:read", "kb:write", "kb:retrieve")

_AADHAAR = re.compile(r"\b[2-9]\d{3}[-\s]?\d{4}[-\s]?\d{4}\b")
_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_EMIRATES = re.compile(r"\b784[-\s]?\d{4}[-\s]?\d{7}[-\s]?\d\b")
_CARD_RUN = re.compile(r"\b(?:\d[ -]?){13,19}\b")


@dataclass(frozen=True)
class Principal:
    org_id: str
    api_key_id: str
    scopes: frozenset[str]
    region: str

    def require(self, scope: str) -> None:
        if scope not in self.scopes:
            raise Problem(
                403,
                "insufficient_scope",
                "Insufficient scope",
                f"This API key is missing the {scope} scope.",
            )


@dataclass(frozen=True)
class SeedKey:
    raw_key: str
    org_id: str
    org_name: str
    credits: Decimal
    scopes: list[str]


def parse_seed_keys(raw: str) -> list[SeedKey]:
    parsed: list[SeedKey] = []
    for part in raw.split(";"):
        part = part.strip()
        if not part:
            continue
        bits = [bit.strip() for bit in part.split("|")]
        if len(bits) < 4:
            raise RuntimeError("KB_SEED_API_KEYS entries are rawKey|orgId|orgName|credits.")
        scopes = bits[4].split("+") if len(bits) > 4 and bits[4] else list(ALL_SCOPES)
        parsed.append(SeedKey(bits[0], bits[1], bits[2], Decimal(bits[3]), scopes))
    return parsed


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def request_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def authenticate(db: MetadataStore, raw_key: str) -> Principal:
    if not raw_key or not raw_key.strip():
        raise Problem(401, "unauthorized", "API key required", "Send the X-API-Key header.")
    key_hash = hash_api_key(raw_key.strip())
    record = await db.get_api_key_by_hash(key_hash)
    if record is None or record.revoked_at is not None:
        raise Problem(401, "unauthorized", "API key rejected", "The API key is unknown or revoked.")
    org = await db.get_org(record.org_id)
    if org is None:
        raise Problem(401, "unauthorized", "API key rejected", "The API key is not bound to an organisation.")
    scopes = frozenset(str(scope) for scope in (record.scopes or []))
    return Principal(org_id=org.id, api_key_id=record.id, scopes=scopes, region=org.region)


async def insert_api_key(
    db: MetadataStore,
    *,
    raw_key: str,
    org_id: str,
    org_name: str,
    credits: Decimal,
    scopes: list[str] | None = None,
    region: str = "ap-south-1",
    ocr_page_cap: int = 5000,
) -> ApiKey:
    org = await db.get_org(org_id)
    if org is None:
        await db.insert_org(
            Organization(
                id=org_id,
                name=org_name,
                credits_balance=credits,
                ocr_period=utcnow().strftime("%Y-%m"),
                ocr_page_cap=ocr_page_cap,
                region=region,
            )
        )
    existing = await db.get_api_key_by_hash(hash_api_key(raw_key))
    if existing is not None:
        return existing
    record = ApiKey(
        id=new_id("key"),
        org_id=org_id,
        name=org_name,
        key_hash=hash_api_key(raw_key),
        key_prefix=raw_key[:12],
        scopes=list(scopes or ALL_SCOPES),
    )
    await db.insert_api_key(record)
    return record


def sign_webhook(secret: str, body: bytes, timestamp: int | None = None) -> str:
    issued = int(time.time() if timestamp is None else timestamp)
    digest = hmac.new(secret.encode("utf-8"), f"{issued}.".encode("ascii") + body, hashlib.sha256).hexdigest()
    return f"t={issued},v1={digest}"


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


def _luhn_ok(number: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(number)):
        digit = int(char)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def detect_pii(text: str) -> list[str]:
    """Flag Aadhaar, PAN, Emirates ID, and payment-card patterns. Does not redact the corpus."""
    flags: list[str] = []
    if _AADHAAR.search(text):
        flags.append("aadhaar")
    if _PAN.search(text):
        flags.append("pan")
    if _EMIRATES.search(text):
        flags.append("emirates_id")
    for match in _CARD_RUN.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            flags.append("payment_card")
            break
    return flags


def assert_safe_source_url(url: str, *, allow_private: bool) -> str:
    parsed = urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise Problem(
            400,
            "source_url_blocked",
            "Source URL blocked",
            "Only absolute http and https URLs can be registered.",
        )
    if parsed.username or parsed.password:
        raise Problem(
            400,
            "source_url_blocked",
            "Source URL blocked",
            "Credentials embedded in the URL are not accepted.",
        )
    hostname = parsed.hostname.strip(".").lower()
    if hostname == "localhost":
        if allow_private:
            return url.strip()
        raise Problem(
            400,
            "source_url_blocked",
            "Source URL blocked",
            "Loopback and private addresses are not accepted.",
        )
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise Problem(
            400,
            "source_unreachable",
            "Source URL could not be resolved",
            "The source host did not resolve.",
        ) from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if allow_private:
            continue
        if not ip.is_global:
            raise Problem(
                400,
                "source_url_blocked",
                "Source URL blocked",
                "Loopback, link-local, and private addresses are not accepted.",
            )
    return url.strip()
