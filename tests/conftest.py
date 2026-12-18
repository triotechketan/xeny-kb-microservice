from __future__ import annotations

import sys
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sdk" / "python" / "src"))

from api.app import create_app
from utils.config import Settings


@pytest.fixture
async def api(tmp_path):
    settings = Settings(
        _env_file=None,
        environment="test",
        log_level="WARNING",
        log_json=False,
        metadata_backend="memory",
        vector_backend="memory",
        object_store="local",
        data_dir=tmp_path / "data",
        public_base_url="http://test",
        ingest_backend="inline",
        ingest_await=True,
        default_embedding_model="local-hash",
        seed_api_keys=(
            "key-a|org_a|Org A|100;"
            "key-b|org_b|Org B|50;"
            "key-retrieve|org_a|Org A|100|kb:retrieve"
        ),
        allow_private_source_urls=True,
        rate_limit_read=10_000,
        rate_limit_write=10_000,
        rate_limit_retrieve=10_000,
    )
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield application, client


def auth(key: str, idempotency_key: str | None = None) -> dict[str, str]:
    headers = {"X-API-Key": key}
    if idempotency_key is not None:
        headers["Idempotency-Key"] = idempotency_key
    return headers
