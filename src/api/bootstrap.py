"""Issue an organisation API key. The raw key is printed once and only the hash is stored."""

from __future__ import annotations

import argparse
import asyncio
import secrets
from decimal import Decimal

from utils.config import get_settings
from utils.runtime import build_context
from api.security import ALL_SCOPES, insert_api_key


async def _issue(org_id: str, name: str, credits: str, scopes: list[str]) -> str:
    settings = get_settings()
    context = await build_context(settings)
    raw_key = "xeny_live_" + secrets.token_urlsafe(32)
    try:
        await insert_api_key(
            context.db,
            raw_key=raw_key,
            org_id=org_id,
            org_name=name,
            credits=Decimal(credits),
            scopes=scopes,
            region=settings.region,
            ocr_page_cap=settings.ocr_page_cap_default,
        )
    finally:
        await context.aclose()
    return raw_key


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an organisation and print a new X-API-Key.")
    parser.add_argument("--org-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--credits", default="0")
    parser.add_argument("--scopes", default="+".join(ALL_SCOPES), help="Plus-separated scopes.")
    args = parser.parse_args()
    scopes = [scope for scope in args.scopes.split("+") if scope]
    raw_key = asyncio.run(_issue(args.org_id, args.name, args.credits, scopes))
    print(raw_key)


if __name__ == "__main__":
    main()
