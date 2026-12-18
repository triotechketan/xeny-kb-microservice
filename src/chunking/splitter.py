"""Structure-aware chunking. A chunk does not cross a page, so citations keep an honest page range."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

# Letters and marks for Latin, Arabic, and Devanagari. Vowel signs sit outside \w,
# so a Hindi word would otherwise be split into single letters.
_TOKEN = re.compile(
    r"[0-9A-Za-z\u00C0-\u024F\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u0980-\u09FF]+"
)
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S")


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in _TOKEN.finditer(text)]


class TokenCounter:
    """cl100k counts when tiktoken is available. Whitespace counts are the offline fallback."""

    def __init__(self) -> None:
        self._encoding = None
        try:
            import tiktoken

            self._encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._encoding = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return len(text.split())

    def window(self, text: str, size: int, overlap: int) -> list[str]:
        size = max(1, size)
        overlap = max(0, min(overlap, size - 1))
        if self.count(text) <= size:
            stripped = text.strip()
            return [stripped] if stripped else []
        if self._encoding is not None:
            ids = self._encoding.encode(text)
            step = max(1, size - overlap)
            pieces: list[str] = []
            for start in range(0, len(ids), step):
                piece = self._encoding.decode(ids[start : start + size]).strip()
                if piece:
                    pieces.append(piece)
                if start + size >= len(ids):
                    break
            return pieces
        words = text.split()
        step = max(1, size - overlap)
        pieces = []
        for start in range(0, len(words), step):
            piece = " ".join(words[start : start + size]).strip()
            if piece:
                pieces.append(piece)
            if start + size >= len(words):
                break
        return pieces

    def tail(self, text: str, overlap: int) -> str:
        if overlap <= 0 or not text:
            return ""
        if self._encoding is not None:
            ids = self._encoding.encode(text)
            return self._encoding.decode(ids[-overlap:]).strip()
        words = text.split()
        return " ".join(words[-overlap:]).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    text: str
    token_count: int
    page_from: int
    page_to: int
    section: str | None


@dataclass(frozen=True)
class _Piece:
    page: int
    section: str | None
    text: str


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80 or stripped.endswith("."):
        return False
    if _MARKDOWN_HEADING.match(stripped):
        return True
    if stripped.endswith(":") and len(stripped.split()) <= 8:
        return True
    letters = [char for char in stripped if char.isalpha()]
    return len(letters) >= 4 and all(char.isupper() for char in letters)


def _clean_heading(line: str) -> str:
    stripped = line.strip().lstrip("#").strip()
    if stripped.endswith(":"):
        stripped = stripped[:-1].strip()
    return stripped[:80]


def _pieces_for_page(page: int, text: str, *, body_limit: int, counter: TokenCounter) -> list[_Piece]:
    section: str | None = None
    paragraph: list[str] = []
    pieces: list[_Piece] = []

    def flush_paragraph() -> None:
        body = " ".join(part.strip() for part in paragraph if part.strip()).strip()
        paragraph.clear()
        if not body:
            return
        for piece in counter.window(body, body_limit, 0):
            pieces.append(_Piece(page=page, section=section, text=piece))

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        if _is_heading(line):
            flush_paragraph()
            section = _clean_heading(line)
            continue
        paragraph.append(line)
    flush_paragraph()
    return pieces


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    size: int = 480,
    overlap_ratio: float = 0.10,
    counter: TokenCounter | None = None,
) -> list[TextChunk]:
    """Pack page text into chunks of about `size` tokens with ~10% overlap.

    Chunks do not cross pages, so a citation's page range stays honest.
    A section heading is prefixed onto each chunk that sits under it.
    """
    counter = counter or TokenCounter()
    size = max(8, size)
    overlap = max(0, min(int(size * overlap_ratio), size // 2))
    heading_reserve = 32
    body_limit = max(8, size - overlap - heading_reserve)
    pieces: list[_Piece] = []
    for page_number, page_text in pages:
        pieces.extend(_pieces_for_page(page_number, page_text, body_limit=body_limit, counter=counter))

    chunks: list[TextChunk] = []
    buf: list[_Piece] = []
    buf_tokens = 0
    carry = ""
    last_page: int | None = None

    def emit() -> None:
        nonlocal buf, buf_tokens, carry
        if not buf:
            return
        section = next((piece.section for piece in buf if piece.section), None)
        body_parts = [part for part in [carry, *[piece.text for piece in buf]] if part]
        body = "\n\n".join(body_parts).strip()
        buf_page_from = buf[0].page
        buf_page_to = buf[-1].page
        buf = []
        if not body:
            buf_tokens = 0
            carry = ""
            return
        text = f"{section}\n\n{body}" if section else body
        chunks.append(
            TextChunk(
                ordinal=len(chunks),
                text=text,
                token_count=counter.count(text),
                page_from=buf_page_from,
                page_to=buf_page_to,
                section=section,
            )
        )
        carry = counter.tail(body, overlap)
        buf_tokens = counter.count(carry) if carry else 0

    for piece in pieces:
        if last_page is not None and piece.page != last_page:
            if buf:
                emit()
            carry = ""
            buf_tokens = 0
        last_page = piece.page
        piece_tokens = counter.count(piece.text)
        projected = buf_tokens + piece_tokens
        if buf and projected > (size - heading_reserve):
            previous_section = buf[0].section
            emit()
            if piece.section != previous_section:
                carry = ""
                buf_tokens = 0
        buf.append(piece)
        buf_tokens += piece_tokens
    if buf:
        emit()
    return chunks

