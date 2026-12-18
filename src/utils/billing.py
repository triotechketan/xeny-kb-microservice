"""Credit ledger. Charges settle inside the same transaction as the state change they pay for."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from utils.config import Settings
from utils.db import Organization, UsageEvent, utcnow
from utils.errors import IngestFailed, Problem
from utils.ids import new_id
from utils.store import DuplicateKeyError, MetadataStore

METERS = ("ingest", "ocr", "retrieve", "storage")
_QUANT = Decimal("0.000001")


def money(value: Decimal | float | int | str) -> Decimal:
    return Decimal(str(value)).quantize(_QUANT, rounding=ROUND_HALF_UP)


def ingest_cost(settings: Settings, *, pages: int, ocr_pages: int, byte_size: int) -> dict[str, tuple[Decimal, Decimal]]:
    """Return meter -> (quantity, credit_cost). Quantity units: pages, pages, bytes."""
    page_qty = Decimal(max(pages, 1))
    ocr_qty = Decimal(max(ocr_pages, 0))
    byte_qty = Decimal(max(byte_size, 0))
    gb = byte_qty / Decimal(1024**3)
    return {
        "ingest": (page_qty, money(page_qty * Decimal(str(settings.credit_per_ingested_page)))),
        "ocr": (ocr_qty, money(ocr_qty * Decimal(str(settings.credit_per_ocr_page)))),
        "storage": (byte_qty, money(gb * Decimal(str(settings.credit_per_gb_stored)))),
    }


def roll_ocr_period(org: Organization) -> None:
    period = utcnow().strftime("%Y-%m")
    if org.ocr_period != period:
        org.ocr_period = period
        org.ocr_pages_this_month = 0


async def balance_of(db: MetadataStore, org_id: str) -> Decimal:
    org = await db.get_org(org_id)
    if org is None:
        raise Problem(401, "unauthorized", "API key rejected", "The organisation no longer exists.")
    return money(org.credits_balance)


async def settle(
    db: MetadataStore,
    *,
    org_id: str,
    request_id: str,
    meter: str,
    quantity: Decimal,
    credit_cost: Decimal,
    corpus_id: str | None = None,
    document_id: str | None = None,
) -> None:
    existing = await db.find_usage(request_id, meter)
    if existing is not None:
        return
    org = await db.get_org(org_id)
    if org is None:
        raise Problem(401, "unauthorized", "API key rejected", "The organisation no longer exists.")
    cost = money(credit_cost)
    balance = money(org.credits_balance)
    if cost > 0 and balance < cost:
        raise IngestFailed(
            "insufficient_credits",
            "The organisation credit balance cannot cover this operation.",
        )
    org.credits_balance = balance - cost
    await db.save_org(org)
    try:
        await db.insert_usage(
            UsageEvent(
                id=new_id("use"),
                request_id=request_id,
                org_id=org_id,
                meter=meter,
                quantity=money(quantity),
                credit_cost=cost,
                corpus_id=corpus_id,
                document_id=document_id,
                settled_at=utcnow(),
            )
        )
    except DuplicateKeyError:
        return
