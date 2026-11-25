"""Typed retrieval result wrapper around the hybrid index."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from forgeai.ingest.index import HybridIndex
from forgeai.schemas import Chunk


class RetrievalHit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk: Chunk
    score: float = Field(ge=0, le=1)


class Retriever:
    def __init__(self, index: HybridIndex, *, top_k: int = 5) -> None:
        self.index = index
        self.top_k = top_k

    def retrieve(self, query: str) -> list[RetrievalHit]:
        return [
            RetrievalHit(chunk=chunk, score=score)
            for chunk, score in self.index.search(query, self.top_k)
        ]
