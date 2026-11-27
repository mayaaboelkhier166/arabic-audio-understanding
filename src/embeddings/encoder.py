"""
High-level semantic encoding API.

Wraps embedding model wrappers and returns typed ``DocumentEmbedding``
dataclass instances.

Performance design:
- ``encode_texts(list)`` calls the underlying model exactly once with
  the full list — sentence-transformers batches internally.  Per-call
  overhead is amortised across the batch.
- A SHA-1 content-cache short-circuits repeated single-text calls
  (LRU-capped at 10k entries — bounded memory).  Hits are 100-1000×
  faster than re-encoding.
"""

import hashlib
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config.settings import EmbeddingConfig
from src.embeddings.models import create_embedder, BaseEmbedder

logger = logging.getLogger(__name__)

# LRU cache size for SHA-1 → embedding lookups.  10k entries × ~3 KB
# per 768-dim float32 vector ≈ 30 MB — bounded memory cost.
_EMBEDDING_CACHE_MAX = int(os.getenv("EMBEDDING_CACHE_SIZE", "10000"))


@dataclass
class DocumentEmbedding:
    """A document with its embedding vector."""

    doc_id: str
    text: str
    embedding: np.ndarray  # shape (dim,)
    model_id: str = ""

    @property
    def dimension(self) -> int:
        return self.embedding.shape[0]


class SemanticEncoder:
    """
    High-level API for encoding Arabic texts to semantic embeddings.

    Parameters
    ----------
    config : EmbeddingConfig, optional
    model_id : str, optional
        Override the model from config.
    """

    # Models that require query/passage prefixes (E5-style)
    _E5_FAMILY = {"intfloat/multilingual-e5-large", "BAAI/bge-m3"}

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        model_id: str | None = None,
    ):
        self.config = config or EmbeddingConfig()
        self._model_id = model_id or self.config.default_model
        self._model: BaseEmbedder | None = None
        # SHA-1 → ndarray cache for single-text encodes.  OrderedDict
        # so we can pop the LRU entry on overflow.
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    @staticmethod
    def _cache_key(text: str, prefix: str | None) -> str:
        """SHA-1 of (prefix-tag + text).  Cheap, collision-resistant enough."""
        h = hashlib.sha1()
        if prefix:
            h.update(prefix.encode("utf-8"))
        h.update(text.encode("utf-8"))
        return h.hexdigest()

    def _cache_get(self, key: str) -> np.ndarray | None:
        emb = self._cache.get(key)
        if emb is not None:
            self._cache.move_to_end(key)  # LRU bump
            self._cache_hits += 1
        return emb

    def _cache_put(self, key: str, emb: np.ndarray) -> None:
        self._cache[key] = emb
        self._cache.move_to_end(key)
        while len(self._cache) > _EMBEDDING_CACHE_MAX:
            self._cache.popitem(last=False)
        self._cache_misses += 1

    @property
    def cache_stats(self) -> dict:
        total = self._cache_hits + self._cache_misses
        return {
            "size": len(self._cache),
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_rate": (self._cache_hits / total) if total else 0.0,
        }

    @property
    def _needs_e5_prefix(self) -> bool:
        """Check if the current model requires query/passage prefixes."""
        return getattr(self.config, "use_e5_prefixes", False) and self._model_id in self._E5_FAMILY

    @property
    def model(self) -> BaseEmbedder:
        """Lazy-load the embedding model."""
        if self._model is None:
            self._model = create_embedder(self._model_id, self.config)
            self._model.load()
        return self._model

    @property
    def dimension(self) -> int:
        return self.model.dimension

    def encode_text(self, text: str, is_query: bool = True) -> np.ndarray:
        """Encode a single text to a vector.

        Cached by SHA-1 of ``(prefix, text)``.  Cache hits return in
        microseconds and skip the model entirely — useful when the same
        query / passage is re-encoded across requests (e.g. repeated
        searches for the same topic).
        """
        prefix = None
        if self._needs_e5_prefix:
            prefix = "query: " if is_query else "passage: "

        key = self._cache_key(text, prefix)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        full_text = (prefix + text) if prefix else text
        emb = self.model.encode(full_text)
        self._cache_put(key, emb)
        return emb

    def encode_texts(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        """Encode a batch of texts. Returns shape ``(n, dim)``.

        Sentence-transformers batches internally, so passing the whole
        list in one call (rather than looping) is the difference between
        ~50 ms/text and ~1 ms/text on CPU.

        Cache-aware: items already in the SHA-1 cache are skipped, only
        the misses are sent to the model, then results are stitched back
        in the original order.
        """
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        prefix = None
        if self._needs_e5_prefix:
            prefix = "query: " if is_query else "passage: "

        # Build cache lookup table.  ``order`` keeps the original index
        # of each text; ``misses`` is the list we actually feed to the model.
        n = len(texts)
        out: list[np.ndarray | None] = [None] * n
        misses_idx: list[int] = []
        misses_full_text: list[str] = []
        for i, t in enumerate(texts):
            key = self._cache_key(t, prefix)
            cached = self._cache_get(key)
            if cached is not None:
                out[i] = cached
            else:
                misses_idx.append(i)
                misses_full_text.append((prefix + t) if prefix else t)

        if misses_full_text:
            new_embs = self.model.encode(misses_full_text)
            # ``model.encode`` returns either np.ndarray or list of vectors;
            # normalise to ndarray for consistent indexing.
            new_embs = np.asarray(new_embs)
            for k, idx in enumerate(misses_idx):
                emb = new_embs[k]
                out[idx] = emb
                key = self._cache_key(texts[idx], prefix)
                self._cache_put(key, emb)

        return np.asarray(out)

    def encode_document(self, doc_id: str, text: str) -> DocumentEmbedding:
        """Encode a document and return a ``DocumentEmbedding``."""
        embedding = self.encode_text(text)
        return DocumentEmbedding(
            doc_id=doc_id,
            text=text,
            embedding=embedding,
            model_id=self._model_id,
        )

    def encode_documents(
        self,
        doc_ids: List[str],
        texts: List[str],
    ) -> List[DocumentEmbedding]:
        """Encode a batch of documents."""
        embeddings = self.encode_texts(texts)
        return [
            DocumentEmbedding(
                doc_id=doc_id,
                text=text,
                embedding=emb,
                model_id=self._model_id,
            )
            for doc_id, text, emb in zip(doc_ids, texts, embeddings)
        ]
