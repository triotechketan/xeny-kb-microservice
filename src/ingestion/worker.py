"""Redis ingestion worker. Retries live in the job; crashes land on the dead-letter list."""

from __future__ import annotations

import asyncio
import signal

from utils.config import get_settings
from utils.runtime import build_context
from ingestion.pipeline import worker_loop


async def _serve() -> None:
    settings = get_settings()
    if settings.ingest_backend != "redis":
        settings = settings.model_copy(update={"ingest_backend": "redis"})
    context = await build_context(settings)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            # Windows event loops do not support add_signal_handler.
            pass
    try:
        await worker_loop(context, stop)
    finally:
        await context.aclose()


def main() -> None:
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
