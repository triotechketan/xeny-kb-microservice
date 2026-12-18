"""Document parsing with a text-density OCR gate.

Digital pages stay on the local parser. A page below the density threshold is the
only thing that can spend OCR. PyMuPDF is used when it is installed; pypdf covers
digital PDFs everywhere else.
"""

from __future__ import annotations

import asyncio
import io
import re
import shutil
from dataclasses import dataclass

import httpx

from utils.config import Settings
from utils.errors import IngestFailed

_MIME_BY_EXTENSION = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/plain",
    ".html": "text/html",
    ".htm": "text/html",
}


@dataclass(frozen=True)
class ParsedPage:
    number: int
    text: str
    used_ocr: bool


@dataclass(frozen=True)
class ParsedDocument:
    pages: list[ParsedPage]
    mime_type: str

    @property
    def ocr_pages(self) -> int:
        return sum(1 for page in self.pages if page.used_ocr)


def normalize_text(text: str) -> str:
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in cleaned.split("\n")]
    collapsed = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    return collapsed.strip()


def canonical_mime(filename: str, declared: str | None) -> str:
    ext = ""
    if "." in filename:
        ext = filename[filename.rfind(".") :].lower()
    if ext in _MIME_BY_EXTENSION:
        return _MIME_BY_EXTENSION[ext]
    if declared:
        base = declared.split(";", 1)[0].strip().lower()
        if base in set(_MIME_BY_EXTENSION.values()) or base in {"text/markdown", "application/octet-stream"}:
            if base == "application/octet-stream":
                return "text/plain"
            if base == "text/markdown":
                return "text/plain"
            return base
    raise IngestFailed(
        "unsupported_media_type",
        "Supported types are PDF, DOCX, HTML, and plain text. Legacy .doc is not accepted.",
    )


def needs_ocr(text: str, threshold: int) -> bool:
    compact = re.sub(r"\s+", "", text or "")
    return len(compact) < threshold


def _extract_pdf_texts(data: bytes) -> list[str]:
    try:
        import fitz

        document = fitz.open(stream=data, filetype="pdf")
        try:
            return [page.get_text("text") or "" for page in document]
        finally:
            document.close()
    except ImportError:
        pass
    except Exception as exc:
        if type(exc).__name__ in {"FileDataError", "EmptyFileError"}:
            raise IngestFailed("parse_failed", "The PDF could not be parsed.") from exc
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as exc:
                raise IngestFailed("parse_failed", "Encrypted PDFs are not supported.") from exc
        return [page.extract_text() or "" for page in reader.pages]
    except IngestFailed:
        raise
    except Exception as exc:
        raise IngestFailed("parse_failed", "The PDF could not be parsed.") from exc


def _extract_docx(data: bytes) -> str:
    try:
        import docx
    except ImportError as exc:
        raise IngestFailed("parse_failed", "DOCX parsing is not installed.") from exc
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise IngestFailed("parse_failed", "The DOCX file could not be parsed.") from exc
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def _extract_html(data: bytes) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n")


def _tesseract_available() -> bool:
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError:
        return False
    return True


async def _ocr_pdf_page(data: bytes, page_index: int) -> str:
    def _run() -> str:
        import fitz
        import pytesseract
        from PIL import Image

        document = fitz.open(stream=data, filetype="pdf")
        try:
            page = document[page_index]
            pixmap = page.get_pixmap(dpi=200)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        finally:
            document.close()
        return pytesseract.image_to_string(image) or ""

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:
        raise IngestFailed("ocr_unavailable", "OCR could not read this page.", transient=True) from exc


async def _azure_read_pdf(data: bytes, settings: Settings) -> list[str]:
    endpoint = settings.azure_di_endpoint.rstrip("/")
    url = f"{endpoint}/documentintelligence/documentModels/prebuilt-read:analyze"
    headers = {"Ocp-Apim-Subscription-Key": settings.azure_di_key, "Content-Type": "application/pdf"}
    async with httpx.AsyncClient(timeout=60) as client:
        started = await client.post(url, params={"api-version": "2024-11-30"}, headers=headers, content=data)
        if started.status_code >= 400:
            raise IngestFailed("ocr_unavailable", "Azure Document Intelligence rejected the document.", transient=True)
        operation = started.headers.get("operation-location")
        if not operation:
            raise IngestFailed("ocr_unavailable", "Azure Document Intelligence did not return an operation.", transient=True)
        for _ in range(30):
            await asyncio.sleep(1)
            poll = await client.get(operation, headers={"Ocp-Apim-Subscription-Key": settings.azure_di_key})
            body = poll.json()
            status = body.get("status")
            if status == "succeeded":
                pages: list[str] = []
                for page in body.get("analyzeResult", {}).get("pages", []):
                    lines = [line.get("content", "") for line in page.get("lines", [])]
                    pages.append("\n".join(lines))
                return pages
            if status == "failed":
                raise IngestFailed("ocr_unavailable", "Azure Document Intelligence failed.", transient=False)
    raise IngestFailed("ocr_unavailable", "Azure Document Intelligence timed out.", transient=True)


async def parse_document(data: bytes, *, filename: str, mime_type: str | None, settings: Settings) -> ParsedDocument:
    kind = canonical_mime(filename, mime_type)
    if kind == "text/plain":
        text = normalize_text(data.decode("utf-8", errors="replace"))
        return ParsedDocument([ParsedPage(1, text, False)], kind)
    if kind == "text/html":
        text = normalize_text(_extract_html(data))
        return ParsedDocument([ParsedPage(1, text, False)], kind)
    if kind == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        text = normalize_text(_extract_docx(data))
        return ParsedDocument([ParsedPage(1, text, False)], kind)
    if kind != "application/pdf":
        raise IngestFailed("unsupported_media_type", "Supported types are PDF, DOCX, HTML, and plain text.")

    raw_pages = _extract_pdf_texts(data)
    if not raw_pages:
        raise IngestFailed("parse_failed", "The PDF has no pages.")
    texts = [normalize_text(page) for page in raw_pages]
    used = [False] * len(texts)
    sparse = [needs_ocr(text, settings.ocr_density_threshold) for text in texts]
    if settings.ocr_enabled and any(sparse):
        if settings.azure_di_endpoint and settings.azure_di_key and not _tesseract_available():
            azure_pages = await _azure_read_pdf(data, settings)
            for index, flag in enumerate(sparse):
                if flag and index < len(azure_pages) and azure_pages[index].strip():
                    texts[index] = normalize_text(azure_pages[index])
                    used[index] = True
        elif _tesseract_available():
            for index, flag in enumerate(sparse):
                if not flag:
                    continue
                try:
                    recognized = normalize_text(await _ocr_pdf_page(data, index))
                except IngestFailed:
                    recognized = ""
                if recognized and not needs_ocr(recognized, settings.ocr_density_threshold):
                    texts[index] = recognized
                    used[index] = True
    pages = [ParsedPage(index + 1, text, used[index]) for index, text in enumerate(texts)]
    if not any(page.text for page in pages):
        raise IngestFailed(
            "no_extractable_text",
            "No text could be extracted. Scanned pages need Tesseract or Azure Document Intelligence.",
        )
    return ParsedDocument(pages, kind)
