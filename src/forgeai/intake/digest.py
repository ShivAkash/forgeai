"""Create a bounded, typed document digest for brief intake."""

from __future__ import annotations

import re
from pathlib import Path

from forgeai.ingest.chunker import chunk_document
from forgeai.ingest.loaders import load_folder
from forgeai.schemas import Chunk, DocDigest, DocDigestBundle


def build_doc_digest(
    folder: Path | str,
    *,
    chunk_size: int = 500,
    overlap: int = 80,
    max_total_chars: int = 12_000,
    max_samples_per_doc: int = 3,
) -> DocDigestBundle:
    if max_total_chars < 1:
        raise ValueError("max_total_chars must be greater than zero")
    if max_samples_per_doc < 1:
        raise ValueError("max_samples_per_doc must be greater than zero")

    documents = load_folder(folder)
    digests: list[DocDigest] = []
    base_budget, extra_chars = divmod(max_total_chars, len(documents))
    for index, document in enumerate(documents):
        chunks = chunk_document(document, chunk_size, overlap)
        sampled_chunks = _sample_chunks(
            chunks,
            character_budget=base_budget + int(index < extra_chars),
            max_samples=max_samples_per_doc,
        )
        digests.append(
            DocDigest(
                filename=document.filename,
                type=document.kind,
                page_or_row_count=document.page_or_row_count,
                headings=_extract_headings(document.content),
                sampled_chunks=sampled_chunks,
            )
        )
    return DocDigestBundle(documents=digests)


def _sample_chunks(
    chunks: list[Chunk], *, character_budget: int, max_samples: int
) -> list[str]:
    if not chunks or character_budget <= 0:
        return []
    if len(chunks) <= max_samples:
        indices = list(range(len(chunks)))
    elif max_samples == 1:
        indices = [0]
    else:
        indices = sorted(
            {
                round(index * (len(chunks) - 1) / (max_samples - 1))
                for index in range(max_samples)
            }
        )

    remaining = character_budget
    samples: list[str] = []
    for index in indices:
        if remaining <= 0:
            break
        chunk = chunks[index]
        prefix = f"{chunk.id}: "
        if remaining <= len(prefix):
            break
        snippet = prefix + chunk.text[: remaining - len(prefix)]
        samples.append(snippet)
        remaining -= len(snippet)
    return samples


def _extract_headings(text: str, *, limit: int = 12) -> list[str]:
    headings: list[str] = []
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        markdown_heading = re.match(r"^#{1,6}\s+(.+?)\s*#*$", candidate)
        if markdown_heading:
            heading = markdown_heading.group(1).strip()
        elif (
            len(candidate) <= 100
            and candidate.isupper()
            and any(character.isalpha() for character in candidate)
        ):
            heading = candidate
        else:
            continue
        if heading and heading not in headings:
            headings.append(heading)
        if len(headings) == limit:
            break
    return headings
