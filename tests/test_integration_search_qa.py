"""
Integration smoke tests for hybrid search and QA.

These tests would have caught the bugs fixed in this pass:
- ``DocumentMetadata(id=...)`` vs ``doc_id=...`` field mismatch
- ``FAISSIndexer.add`` called with a single (dim,) vector
- ``.metadata.id`` attribute access on tuple results
- Int-vs-str key collision when merging semantic and BM25 scores
- QA system returning ``top_result.metadata.id`` from a tuple

They use a deterministic fake encoder so they do not download any models and
run in milliseconds. External dependencies (``rank_bm25``, ``faiss``) must be
installed, otherwise the tests are skipped.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest


class _FakeEncoder:
    """Deterministic encoder: hashes the text into a fixed-dim unit vector."""

    dimension = 32

    def encode_text(self, text: str) -> np.ndarray:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        # Expand digest to cover `dimension` floats
        raw = (digest * ((self.dimension * 4) // len(digest) + 1))[: self.dimension * 4]
        vec = np.frombuffer(raw, dtype=np.uint8)[: self.dimension].astype(np.float32)
        vec = vec - vec.mean()
        norm = np.linalg.norm(vec) or 1.0
        return (vec / norm).astype(np.float32)

    def encode_texts(self, texts):
        return np.stack([self.encode_text(t) for t in texts])


ARABIC_DOCS = [
    "القاهرة هي عاصمة جمهورية مصر العربية وأكبر مدنها.",
    "النيل هو أطول نهر في العالم ويمر عبر مصر.",
    "الأهرامات من عجائب الدنيا السبع القديمة وتقع في الجيزة.",
    "اللغة العربية هي لغة القرآن الكريم ويتحدث بها الملايين.",
    "مصر من أقدم الحضارات في العالم مع تاريخ يمتد لآلاف السنين.",
]


@pytest.fixture
def fake_encoder():
    return _FakeEncoder()


def test_hybrid_searcher_indexes_and_searches(fake_encoder):
    """HybridSearcher must index and return ranked results without crashing."""
    pytest.importorskip("rank_bm25")
    pytest.importorskip("faiss")
    from src.search.hybrid_search import HybridSearcher

    searcher = HybridSearcher(encoder=fake_encoder, alpha=0.5, use_reranking=False)
    searcher.index_documents(ARABIC_DOCS)

    results = searcher.search("القاهرة عاصمة مصر", top_k=3)

    assert isinstance(results, list)
    assert len(results) == 3
    for rank, r in enumerate(results, start=1):
        assert r["rank"] == rank
        assert "document" in r and r["document"] in ARABIC_DOCS
        assert "metadata" in r and isinstance(r["metadata"], dict)
        # The metadata must use doc_id, not id (regression test)
        assert "doc_id" in r["metadata"]
        assert "id" not in r["metadata"] or r["metadata"].get("doc_id") is not None
        assert "semantic_score" in r and "keyword_score" in r
        assert r["score"] >= 0.0


def test_hybrid_searcher_custom_metadata(fake_encoder):
    """Custom metadata passed in must survive the round trip."""
    pytest.importorskip("rank_bm25")
    pytest.importorskip("faiss")
    from src.search.hybrid_search import HybridSearcher
    from src.search.indexer import DocumentMetadata

    metadata = [
        DocumentMetadata(doc_id=f"podcast_{i}", source="test_fixture")
        for i in range(len(ARABIC_DOCS))
    ]
    searcher = HybridSearcher(encoder=fake_encoder, alpha=0.7)
    searcher.index_documents(ARABIC_DOCS, metadata=metadata)

    results = searcher.search("النيل نهر مصر", top_k=2)
    assert len(results) == 2
    for r in results:
        assert r["metadata"]["source"] == "test_fixture"
        assert r["metadata"]["doc_id"].startswith("podcast_")


def test_qa_system_retrieval_roundtrip(fake_encoder):
    """QASystem.index + answer must not raise and must return a populated answer."""
    pytest.importorskip("faiss")
    from src.qa.qa_system import QASystem

    qa = QASystem(encoder=fake_encoder)
    qa.index_documents(ARABIC_DOCS)

    # The QA pipeline is heavy; patch it out so the test stays fast and offline.
    qa._qa_model_instance = None

    def _fake_loader():
        return None

    qa._get_qa_pipeline = _fake_loader  # type: ignore[assignment]

    result = qa.answer("ما هي عاصمة مصر؟", top_k=2)

    assert result.query == "ما هي عاصمة مصر؟"
    assert result.answer.context  # retrieval must have populated context
    assert result.answer.answer  # excerpt fallback must have populated answer
    assert 0.0 <= result.answer.confidence <= 1.0
