"""OpenRouter hosts text-embedding-3-small when KB_OPENROUTER_API_KEY is set."""

from __future__ import annotations

from utils.config import Settings
from embeddings.router import EmbeddingRouter


class _Response:
    status_code = 200

    def json(self) -> dict:
        return {"data": [{"index": 0, "embedding": [0.0, 3.0, 4.0]}]}


class _Client:
    captured: dict = {}

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self) -> "_Client":
        return self

    async def __aexit__(self, *args) -> None:
        return None

    async def post(self, url, headers, params=None, json=None):
        _Client.captured = {"url": url, "headers": headers, "json": json}
        return _Response()


def test_openrouter_key_satisfies_the_openai_model() -> None:
    router = EmbeddingRouter(Settings(openrouter_api_key="test-key"))
    model, version, dim, provider = router.describe("text-embedding-3-small")
    assert (model, version, dim, provider) == ("text-embedding-3-small", "2024-02", 1024, "openai")


async def test_openrouter_request_shape(monkeypatch) -> None:
    monkeypatch.setattr("embeddings.router.httpx.AsyncClient", _Client)
    router = EmbeddingRouter(
        Settings(
            openrouter_api_key="test-key",
            openrouter_base_url="https://openrouter.ai/api/v1",
            public_base_url="http://localhost:8000",
            openrouter_app_title="Xeny KB",
        )
    )
    vectors, _tokens = await router.embed(
        ["refund policy"],
        model="text-embedding-3-small",
        version="2024-02",
        purpose="document",
    )
    sent = _Client.captured
    assert sent["url"] == "https://openrouter.ai/api/v1/embeddings"
    assert sent["headers"]["Authorization"] == "Bearer test-key"
    assert sent["headers"]["HTTP-Referer"] == "http://localhost:8000"
    assert sent["headers"]["X-OpenRouter-Title"] == "Xeny KB"
    assert sent["json"] == {
        "input": ["refund policy"],
        "model": "openai/text-embedding-3-small",
        "encoding_format": "float",
        "dimensions": 1024,
    }
    assert len(vectors[0]) == 3
    assert abs(sum(value * value for value in vectors[0]) - 1) < 1e-9
