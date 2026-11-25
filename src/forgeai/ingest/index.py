"""Hybrid BM25 and dense-vector search over document chunks."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
import logging
from typing import Protocol

from forgeai.config import RetrievalSettings
from forgeai.schemas import Chunk

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover - used only in minimal installations
    BM25Okapi = None

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Optional CPU sentence-transformers encoder, loaded only when requested."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install sentence-transformers to use the configured embedding model"
            ) from exc
        self._model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]


def configured_embedder(settings: RetrievalSettings) -> Embedder | None:
    if settings.embedding_backend != "sentence_transformers":
        return None
    try:
        return SentenceTransformerEmbedder(settings.embedding_model)
    except ImportError as exc:
        logger.warning(
            "Sentence-transformers is unavailable; using deterministic "
            "hashing vectors instead: %s",
            exc,
        )
        return None


class HybridIndex:
    """A small in-memory weighted hybrid index; hashing provides an offline fallback."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        alpha: float = 0.5,
        embedder: Embedder | None = None,
        dimensions: int = 512,
    ) -> None:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if not chunks:
            raise ValueError("At least one chunk is required to build an index")
        self.chunks = chunks
        self.alpha = alpha
        self.embedder = embedder
        self._tokens = [_tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(self._tokens) if BM25Okapi else None
        self._vectors = (
            embedder.encode([chunk.text for chunk in chunks])
            if embedder
            else [_hashed_vector(tokens, dimensions) for tokens in self._tokens]
        )

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        if self._bm25:
            sparse = [float(score) for score in self._bm25.get_scores(query_tokens)]
        else:
            sparse = [float(sum(token in tokens for token in query_tokens)) for tokens in self._tokens]

        query_vector = (
            self.embedder.encode([query])[0]
            if self.embedder
            else _hashed_vector(query_tokens, len(self._vectors[0]))
        )
        dense = [_cosine(query_vector, vector) for vector in self._vectors]
        sparse_max = max(sparse, default=0)
        sparse_scores = [score / sparse_max if sparse_max > 0 else 0 for score in sparse]
        dense_scores = [max(0.0, min(1.0, score)) for score in dense]
        combined = [
            self.alpha * sparse_score + (1 - self.alpha) * dense_score
            for sparse_score, dense_score in zip(sparse_scores, dense_scores, strict=True)
        ]
        ordered = sorted(
            enumerate(combined),
            key=lambda item: (-item[1], self.chunks[item[0]].id),
        )
        return [
            (self.chunks[index], score)
            for index, score in ordered[:top_k]
            if score > 0
        ]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _hashed_vector(tokens: list[str], dimensions: int) -> list[float]:
    counts = Counter(tokens)
    vector = [0.0] * dimensions
    for token, count in counts.items():
        slot = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big") % dimensions
        vector[slot] += 1 + math.log(count)
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    return sum(a * b for a, b in zip(left, right, strict=True))
