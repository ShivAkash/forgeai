"""Load supported source documents into normalized plain text."""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pypdf import PdfReader

logger = logging.getLogger(__name__)


class LoadedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str
    kind: str
    content: str
    page_or_row_count: int


class DocumentLoadError(ValueError):
    """Raised when a document cannot be read or has no extractable text."""


class UnextractablePDFError(DocumentLoadError):
    """Raised when a PDF has no text layer, as with a scanned image-only PDF."""


def load_document(path: Path | str) -> LoadedDocument:
    source = Path(path)
    suffix = source.suffix.lower()
    try:
        if suffix == ".pdf":
            reader = PdfReader(str(source))
            pages = [page.extract_text() or "" for page in reader.pages]
            if not any(page.strip() for page in pages):
                raise UnextractablePDFError(
                    f"PDF contains no extractable text (possibly scanned): {source}"
                )
            text = "\n\n".join(f"[Page {i + 1}]\n{page}" for i, page in enumerate(pages))
            result = LoadedDocument(
                filename=source.name,
                kind="pdf",
                content=text,
                page_or_row_count=len(reader.pages),
            )
        elif suffix == ".csv":
            with source.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.reader(handle))
            if not rows:
                raise DocumentLoadError(f"CSV has no rows: {source}")
            text = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
            result = LoadedDocument(
                filename=source.name,
                kind="csv",
                content=text,
                page_or_row_count=max(0, len(rows) - 1),
            )
        elif suffix in {".txt", ".md"}:
            text = source.read_text(encoding="utf-8")
            result = LoadedDocument(
                filename=source.name,
                kind=suffix[1:],
                content=text,
                page_or_row_count=1 if text.strip() else 0,
            )
        else:
            raise DocumentLoadError(f"Unsupported document type {suffix!r}: {source}")
    except DocumentLoadError:
        raise
    except (OSError, UnicodeError, Exception) as exc:
        raise DocumentLoadError(f"Could not read document {source}: {exc}") from exc

    if not result.content.strip():
        if suffix == ".pdf":
            raise UnextractablePDFError(
                f"PDF contains no extractable text (possibly scanned): {source}"
            )
        raise DocumentLoadError(f"Document contains no extractable text: {source}")
    if suffix == ".pdf" and len(result.content.strip()) < 100:
        logger.warning(
            "PDF has very little extractable text and may be scanned or incomplete: %s",
            source,
        )
    return result


def load_folder(folder: Path | str) -> list[LoadedDocument]:
    directory = Path(folder)
    if not directory.is_dir():
        raise DocumentLoadError(f"Document folder does not exist: {directory}")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".csv", ".txt", ".md"}
    )
    if not paths:
        raise DocumentLoadError(f"No supported PDF, CSV, TXT, or MD documents in: {directory}")
    documents: list[LoadedDocument] = []
    for path in paths:
        try:
            documents.append(load_document(path))
        except UnextractablePDFError as exc:
            logger.warning("Skipping PDF without a usable text layer: %s", exc)
    if not documents:
        raise DocumentLoadError(
            f"No documents with extractable text in: {directory}"
        )
    return documents
