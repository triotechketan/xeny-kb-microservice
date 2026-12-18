"""Runtime configuration.

Environment variables use the `KB_` prefix. List prices are placeholders until
Finance finalizes the credit meters from the architecture pack.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    log_json: bool = True
    public_base_url: str = "http://localhost:8000"
    region: str = "ap-south-1"

    metadata_backend: str = "mongo"
    # Verified local listener: 127.0.0.1:27017, database xeny_kb.
    mongo_url: str = "mongodb://127.0.0.1:27017/xeny_kb"
    mongo_database: str = "xeny_kb"

    vector_backend: str = "mongo"
    mongo_collection: str = "kb_chunks"
    mongo_vector_index: str = ""
    # Local Docker Postgres, published next to Redis. See docker-compose.yml.
    postgres_url: str = "postgresql://xeny:xeny_local@127.0.0.1:5432/xeny_kb"

    object_store: str = "local"
    data_dir: Path = Path("./data")

    redis_url: str = ""
    ingest_backend: str = "inline"
    ingest_await: bool = False
    ingest_max_attempts: int = 3

    default_embedding_model: str = "local-hash"
    hash_embedding_dim: int = 384
    # Matryoshka cut for text-embedding-3-*. 1024 is under the 1536 native size of text-embedding-3-small.
    embedding_dimensions: int = 1024
    embedding_cache_ttl_seconds: int = 600
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = ""
    openrouter_app_title: str = "Xeny KB"

    chunk_size_tokens: int = 480
    chunk_overlap_ratio: float = 0.10
    ocr_density_threshold: int = 40
    ocr_enabled: bool = True
    azure_di_endpoint: str = ""
    azure_di_key: str = ""

    max_inline_bytes: int = 20 * 1024 * 1024
    max_object_bytes: int = 100 * 1024 * 1024
    allow_private_source_urls: bool = False
    upload_url_ttl_seconds: int = 900

    # Placeholder credit list prices. Not Finance-final.
    credit_per_ingested_page: float = 0.5
    credit_per_ocr_page: float = 2.0
    credit_per_retrieve: float = 0.2
    credit_per_gb_stored: float = 1.0
    ocr_page_cap_default: int = 5000

    default_top_k: int = 5
    dense_k: int = 5
    sparse_k: int = 5
    rrf_k: int = 60
    default_timeout_ms: int = 350
    default_max_context_tokens: int = 1200
    default_min_score: float = 0.0

    rate_limit_read: int = 300
    rate_limit_write: int = 60
    rate_limit_retrieve: int = 120

    seed_api_keys: str = ""
    metrics_token: str = ""
    webhook_timeout_seconds: float = 5.0


def mongo_database_name(settings: Settings) -> str:
    """Database from the URI path, otherwise KB_MONGO_DATABASE."""
    path = urlsplit(settings.mongo_url).path.strip("/")
    name = path.split("/", 1)[0] if path else ""
    return name or settings.mongo_database


@lru_cache
def get_settings() -> Settings:
    return Settings()


def assert_production_safe(settings: Settings) -> None:
    if settings.environment != "production":
        return
    problems: list[str] = []
    if settings.default_embedding_model == "local-hash":
        problems.append("KB_DEFAULT_EMBEDDING_MODEL=local-hash is a development embedder")
    if settings.metadata_backend not in {"mongo", "postgres"}:
        problems.append("KB_METADATA_BACKEND must be postgres or mongo")
    if settings.vector_backend == "memory":
        problems.append("KB_VECTOR_BACKEND=memory is not durable")
    if settings.seed_api_keys:
        problems.append("KB_SEED_API_KEYS must be empty; use xeny-kb-bootstrap")
    if settings.ingest_backend == "inline":
        problems.append("KB_INGEST_BACKEND=inline runs parsing inside the API process")
    if problems:
        detail = "; ".join(problems)
        raise RuntimeError(f"Refusing to start in production: {detail}")
