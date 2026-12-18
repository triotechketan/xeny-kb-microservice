"""Idempotency keys are unique per organisation in the metadata store."""

import pytest

from utils.db import IdempotencyRecord, utcnow
from utils.ids import new_id
from utils.store import DuplicateKeyError, build_metadata_store


async def test_idempotency_key_is_unique() -> None:
    store = build_metadata_store("memory", "", "xeny_kb")
    row = IdempotencyRecord(
        id=new_id("idm"),
        org_id="org_a",
        idempotency_key="same",
        method="POST",
        path="/v1/corpora",
        request_hash="abc",
        status_code=201,
        response_body={"id": "crp_1"},
        created_at=utcnow(),
    )
    await store.insert_idempotency(row)
    again = IdempotencyRecord(
        id=new_id("idm"),
        org_id="org_a",
        idempotency_key="same",
        method="POST",
        path="/v1/corpora",
        request_hash="abc",
        status_code=201,
        response_body={"id": "crp_1"},
        created_at=utcnow(),
    )
    with pytest.raises(DuplicateKeyError):
        await store.insert_idempotency(again)
