"""Original uploads on local disk, under data/objects."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from utils.errors import Problem


def safe_filename(filename: str) -> str:
    name = filename.replace("\\", "/").split("/")[-1].strip()
    name = "".join(char for char in name if char.isprintable() and char not in {'"', "'", ":", "*", "?", "<", ">", "|"})
    name = name.strip(" .") or "upload.bin"
    return name[:200]


class LocalObjectStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        relative = Path(key)
        if relative.is_absolute() or ".." in relative.parts:
            raise Problem(400, "object_not_found", "Object not found", "The object key is not valid.")
        path = (self.root / relative).resolve()
        if not str(path).startswith(str(self.root.resolve())):
            raise Problem(400, "object_not_found", "Object not found", "The object key is not valid.")
        return path

    async def put(self, key: str, data: bytes, content_type: str) -> None:
        del content_type
        path = self._path(key)
        await asyncio.to_thread(_write_bytes, path, data)

    async def get(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise Problem(404, "object_not_found", "Object not found", "The uploaded object is not in storage.")
        return await asyncio.to_thread(path.read_bytes)

    async def delete(self, key: str) -> None:
        path = self._path(key)
        if path.is_file():
            await asyncio.to_thread(path.unlink)

    async def presign_put(self, key: str, content_type: str, expires_s: int) -> str | None:
        del key, content_type, expires_s
        return None


def build_object_store(settings: Any) -> LocalObjectStore:
    if settings.object_store != "local":
        raise RuntimeError("KB_OBJECT_STORE must be local. Uploads are stored under KB_DATA_DIR.")
    return LocalObjectStore(Path(settings.data_dir) / "objects")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

