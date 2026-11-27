"""
Embedding model wrappers with factory pattern.

All models use ``sentence_transformers.SentenceTransformer`` and return
L2-normalised numpy arrays suitable for cosine / inner-product search.
"""

import logging
from abc import ABC, abstractmethod
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import EmbeddingConfig

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Base class for embedding model wrappers."""

    def __init__(self, model_id: str, config: EmbeddingConfig | None = None):
        self.model_id = model_id
        self.config = config or EmbeddingConfig()
        self.model: SentenceTransformer | None = None
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        """Embedding dimension for this model."""
        if self._dim is None:
            self._dim = self.config.MODEL_DIMS.get(self.model_id, 768)
        return self._dim

    @abstractmethod
    def load(self) -> "BaseEmbedder":
        """Load the model."""
        ...

    def is_loaded(self) -> bool:
        return self.model is not None

    def encode(
        self,
        texts: str | List[str],
        batch_size: int | None = None,
        normalize: bool | None = None,
    ) -> np.ndarray:
        """
        Encode text(s) to embeddings.

        Parameters
        ----------
        texts : str or list[str]
        batch_size : int, optional
        normalize : bool, optional

        Returns
        -------
        np.ndarray
            Shape ``(n, dim)`` for list input, ``(dim,)`` for single string.
        """
        if not self.is_loaded():
            self.load()

        single = isinstance(texts, str)
        if single:
            texts = [texts]

        batch_size = batch_size or self.config.batch_size
        normalize = normalize if normalize is not None else self.config.normalize_embeddings

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=self.config.show_progress_bar and len(texts) > 10,
            convert_to_numpy=True,
        )

        if single:
            return embeddings[0]
        return embeddings


class LaBSEEmbedder(BaseEmbedder):
    """Language-agnostic BERT Sentence Embeddings."""

    def load(self) -> "LaBSEEmbedder":
        logger.info("Loading LaBSE: %s", self.model_id)
        self.model = SentenceTransformer(self.model_id)
        self._dim = self.model.get_sentence_embedding_dimension()
        logger.info("LaBSE loaded (dim=%d)", self._dim)
        return self


class AraGemmaEmbedder(BaseEmbedder):
    """AraGemma Arabic embedding model (300-dim)."""

    def load(self) -> "AraGemmaEmbedder":
        logger.info("Loading AraGemma: %s", self.model_id)
        self.model = SentenceTransformer(self.model_id)
        self._dim = self.model.get_sentence_embedding_dimension()
        logger.info("AraGemma loaded (dim=%d)", self._dim)
        return self


class MPNetEmbedder(BaseEmbedder):
    """Multilingual MPNet embedding model."""

    def load(self) -> "MPNetEmbedder":
        logger.info("Loading MPNet: %s", self.model_id)
        self.model = SentenceTransformer(self.model_id)
        self._dim = self.model.get_sentence_embedding_dimension()
        logger.info("MPNet loaded (dim=%d)", self._dim)
        return self


# ── Factory ──────────────────────────────────────────────────────────────────

_MODEL_REGISTRY = {
    "sentence-transformers/LaBSE": LaBSEEmbedder,
    "Omartificial-Intelligence-Space/AraGemma-Embedding-300m": AraGemmaEmbedder,
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": MPNetEmbedder,
}


def create_embedder(
    model_id: str,
    config: EmbeddingConfig | None = None,
) -> BaseEmbedder:
    """
    Factory: create an embedding model wrapper.

    Parameters
    ----------
    model_id : str
        HuggingFace / sentence-transformers model ID.
    config : EmbeddingConfig, optional

    Returns
    -------
    BaseEmbedder
    """
    cls = _MODEL_REGISTRY.get(model_id)
    if cls is None:
        model_lower = model_id.lower()
        if "labse" in model_lower:
            cls = LaBSEEmbedder
        elif "aragemma" in model_lower:
            cls = AraGemmaEmbedder
        elif "mpnet" in model_lower:
            cls = MPNetEmbedder
        else:
            logger.warning("Unknown embedding model %s, using LaBSE wrapper", model_id)
            cls = LaBSEEmbedder

    return cls(model_id=model_id, config=config)
