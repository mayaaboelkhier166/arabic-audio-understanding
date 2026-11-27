"""
Tests for the Search module (FAISS indexer + retriever).
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path


class TestFAISSIndexer:
    """Tests for src.search.indexer.FAISSIndexer."""

    def test_create_empty_index(self):
        from src.search.indexer import FAISSIndexer
        indexer = FAISSIndexer(dimension=768)
        assert indexer.size == 0

    def test_add_and_search(self, sample_embeddings, query_embedding):
        from src.search.indexer import FAISSIndexer, DocumentMetadata
        indexer = FAISSIndexer(dimension=768)

        metadata = [
            DocumentMetadata(doc_id=f"doc_{i}", text=f"Document {i}")
            for i in range(len(sample_embeddings))
        ]
        indexer.add(sample_embeddings, metadata)
        assert indexer.size == 10

        results = indexer.search(query_embedding, top_k=3)
        assert len(results) == 3
        assert all(isinstance(r[0], DocumentMetadata) for r in results)
        assert all(isinstance(r[1], float) for r in results)

    def test_add_single(self, query_embedding):
        from src.search.indexer import FAISSIndexer, DocumentMetadata
        indexer = FAISSIndexer(dimension=768)
        meta = DocumentMetadata(doc_id="single", text="Single doc")
        indexer.add_single(query_embedding, meta)
        assert indexer.size == 1

    def test_save_and_load(self, sample_embeddings):
        from src.search.indexer import FAISSIndexer, DocumentMetadata

        indexer = FAISSIndexer(dimension=768)
        metadata = [
            DocumentMetadata(doc_id=f"doc_{i}", text=f"Doc {i}")
            for i in range(len(sample_embeddings))
        ]
        indexer.add(sample_embeddings, metadata)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = indexer.save(name="test_index", directory=tmpdir)
            loaded = FAISSIndexer.load(saved)
            assert loaded.size == indexer.size
            assert loaded.dimension == indexer.dimension

    def test_search_empty_index(self, query_embedding):
        from src.search.indexer import FAISSIndexer
        indexer = FAISSIndexer(dimension=768)
        results = indexer.search(query_embedding, top_k=5)
        assert results == []

    def test_clear(self, sample_embeddings):
        from src.search.indexer import FAISSIndexer, DocumentMetadata
        indexer = FAISSIndexer(dimension=768)
        metadata = [DocumentMetadata(doc_id=f"d{i}") for i in range(len(sample_embeddings))]
        indexer.add(sample_embeddings, metadata)
        assert indexer.size == 10
        indexer.clear()
        assert indexer.size == 0


class TestSearchResult:
    """Tests for SearchResult and SearchResults dataclasses."""

    def test_search_results_count(self):
        from src.search.retriever import SearchResult, SearchResults
        sr = SearchResults(
            query="test",
            results=[
                SearchResult(doc_id="1", text="a", score=0.9, rank=1),
                SearchResult(doc_id="2", text="b", score=0.8, rank=2),
            ],
        )
        assert sr.num_results == 2


# ── End-to-end smoke test ──────────────────────────────────────────────────

import os as _os

_e2e_skip = pytest.mark.skipif(
    not _os.getenv("HF_TOKEN"),
    reason="HF_TOKEN not set — ARCD requires authentication",
)


@_e2e_skip
class TestSearchE2E:
    """Search E2E smoke test: MRR >= 0.50 on 20 ARCD questions."""

    @pytest.fixture(scope="class")
    def search_pipeline(self):
        from src.embeddings.encoder import SemanticEncoder
        from src.search.retriever import SemanticRetriever
        from config.settings import SearchConfig
        config = SearchConfig(top_k=10)
        encoder = SemanticEncoder()
        retriever = SemanticRetriever(encoder=encoder, config=config)
        return retriever

    @pytest.fixture(scope="class")
    def indexed_arcd(self, search_pipeline):
        from datasets import load_dataset
        ds = load_dataset("hsseinmz/arcd", split="validation", trust_remote_code=True)
        context_map = {}
        for item in ds:
            ctx = item["context"]
            if ctx not in context_map:
                context_map[ctx] = f"doc_{len(context_map)}"
        contexts = list(context_map.keys())
        doc_ids = [context_map[c] for c in contexts]
        search_pipeline.index_documents(doc_ids, contexts)
        return search_pipeline, ds, context_map

    def test_mrr_above_threshold(self, indexed_arcd):
        from src.utils.metrics import compute_mrr
        retriever, ds, context_map = indexed_arcd
        mrrs = []
        for item in list(ds)[:20]:
            rel_id = context_map[item["context"]]
            results = retriever.search(item["question"], top_k=10)
            retrieved_ids = [r.doc_id for r in results.results]
            mrrs.append(compute_mrr([rel_id], retrieved_ids))
        mrr = float(np.mean(mrrs))
        assert mrr >= 0.50, f"MRR {mrr:.4f} below 0.50"
