"""Process entry used by `python main.py` and the xeny-kb console script."""

from __future__ import annotations

import uvicorn

from utils.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "api.app:create_app",
        host=settings.host,
        port=settings.port,
        factory=True,
        reload=False,
    )


if __name__ == "__main__":
    main()
