"""Deterministic word-window chunking with stable document-local identifiers."""

from __future__ import annotations

import re

from forgeai.ingest.loaders import LoadedDocument
from forgeai.schemas import Chunk


def chunk_document(
    document: LoadedDocument, chunk_size: int = 500, overlap: int = 80
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")
    words = re.findall(r"\S+", document.content)
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        ordinal = len(chunks)
        chunks.append(
            Chunk(
                id=f"{document.filename}#chunk-{ordinal}",
                doc=document.filename,
                text=" ".join(words[start:end]),
                ordinal=ordinal,
            )
        )
        if end == len(words):
            break
        start = end - overlap
    return chunks
