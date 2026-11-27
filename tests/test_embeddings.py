"""
Tests for the Embeddings module.
"""

import pytest
import numpy as np


class TestEmbeddingModels:
    """Tests for src.embeddings.models factory."""

    def test_create_labse(self):
        from src.embeddings.models import create_embedder, LaBSEEmbedder
        model = create_embedder("sentence-transformers/LaBSE")
        assert isinstance(model, LaBSEEmbedder)
        assert not model.is_loaded()

    def test_create_mpnet(self):
        from src.embeddings.models import create_embedder, MPNetEmbedder
        model = create_embedder(
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        assert isinstance(model, MPNetEmbedder)

    def test_create_aragemma(self):
        from src.embeddings.models import create_embedder, AraGemmaEmbedder
        model = create_embedder(
            "Omartificial-Intelligence-Space/AraGemma-Embedding-300m"
        )
        assert isinstance(model, AraGemmaEmbedder)


class TestDocumentEmbedding:
    """Tests for the DocumentEmbedding dataclass."""

    def test_dimension(self):
        from src.embeddings.encoder import DocumentEmbedding
        emb = DocumentEmbedding(
            doc_id="test",
            text="hello",
            embedding=np.zeros(768),
        )
        assert emb.dimension == 768


class TestSemanticEncoder:
    """Tests for SemanticEncoder without loading models."""

    def test_init_default(self):
        from src.embeddings.encoder import SemanticEncoder
        encoder = SemanticEncoder()
        assert encoder._model_id == "sentence-transformers/LaBSE"
        assert encoder._model is None  # Not loaded yet

    def test_init_custom_model(self):
        from src.embeddings.encoder import SemanticEncoder
        encoder = SemanticEncoder(
            model_id="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
        )
        assert "mpnet" in encoder._model_id.lower()
