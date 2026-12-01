"""Embedding providers: local CPU BGE-small (via fastembed) and deterministic offline hash stub."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Any

from complaint_router.config import Settings
from complaint_router.providers.base import EmbeddingModel

_logger = logging.getLogger("complaint_router.embeddings")

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "have",
        "your",
        "about",
        "please",
        "hello",
        "dear",
        "team",
        "support",
        "customer",
        "thank",
        "thanks",
        "regards",
        "would",
        "could",
        "should",
        "there",
        "their",
        "been",
        "were",
        "will",
        "just",
    }
)


def tokenize_for_retrieval(text: str) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer shared by BM25 and hash embeddings."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class HashEmbeddingModel:
    """Deterministic 384-dim signed random-projection embedding model ($0, zero downloads)."""

    def __init__(self, dimensions: int = 384) -> None:
        self.model_id = f"stub/hash-embed-{dimensions}"
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimensions
            tokens = tokenize_for_retrieval(text)
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dimensions
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                vec[idx] += sign
                # Add bigram projection for slightly richer lexical sensitivity
                idx2 = int.from_bytes(digest[4:6], "big") % self.dimensions
                sign2 = 1.0 if digest[6] % 2 == 0 else -1.0
                vec[idx2] += 0.5 * sign2
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([round(v / norm, 6) for v in vec])
        return vectors


class LocalBGEEmbeddingModel:
    """CPU dense embedder backed by fastembed (`BAAI/bge-small-en-v1.5`, 384 dims).

    Loads the ONNX model lazily on first call so startup remains instant and
    offline tests never touch the network.
    """

    def __init__(
        self,
        model_id: str = "BAAI/bge-small-en-v1.5",
        dimensions: int = 384,
        fallback_to_hash: bool = True,
    ) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self._fallback_to_hash = fallback_to_hash
        self._model: Any = None
        self._hash_fallback = HashEmbeddingModel(dimensions=dimensions)

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            if self._fallback_to_hash:
                _logger.warning(
                    "fastembed not installed; falling back to HashEmbeddingModel. "
                    "Install with `uv sync --extra dense` for real BGE embeddings."
                )
                return None
            raise RuntimeError(
                "fastembed is not installed; install with `uv sync --extra dense` "
                "or set EMBEDDINGS_BACKEND=hash."
            ) from exc
        self._model = TextEmbedding(model_name=self.model_id)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_loaded()
        if model is None:
            return self._hash_fallback.embed(texts)
        raw_vecs = list(model.embed(texts))
        out: list[list[float]] = []
        for vec in raw_vecs:
            vals = [float(x) for x in vec]
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            out.append([v / norm for v in vals])
        return out


def build_embedding_model(settings: Settings) -> EmbeddingModel:
    """Select the configured embedding backend."""
    if settings.embeddings_backend == "bge":
        return LocalBGEEmbeddingModel(model_id=settings.embedding_model, fallback_to_hash=True)
    return HashEmbeddingModel(dimensions=384)
